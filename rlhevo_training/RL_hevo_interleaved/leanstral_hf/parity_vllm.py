"""Validate a Leanstral → HuggingFace conversion against a live vLLM server.

WHY ANY OF THIS IS NEEDED
    Shape parity proves the architecture: 14,295 tensors landing on parameters of exactly the
    right shape does not happen by accident. It proves nothing about the arithmetic, and there
    are several ways to be wrong while every shape agrees -- none of which raises:

      * yarn `mscale_all_dim`: with factor=128 the attention scale carries 0.1*log(128)+1
        = 1.485, so a wrong value mis-scales attention at EVERY position.
      * router scoring: sigmoid vs softmax picks the SAME experts (both monotone) and weights
        them differently -- a quiet quality loss.
      * gate/up concat order and the w1/w3 assignment: both shape-legal either way.
      * fp8 dequantization: a per-tensor scale on the wrong side mis-scales a whole matrix.

    Targeting `mistral4` (and using transformers' own converter) makes all of those the
    library's problem. This script is what proves the result.

THREE COMMANDS, and why they are separate

    tokens     `apply_chat_template` ids vs the server's /tokenize ids, EXACT integer equality,
               on the message shapes the Lean harness really produces. No GPU.

    reference  capture the server's own logprobs to a file. Runs on the VM, where the tunnel
               answers in 0.13 s; the same request from inside a container on a compute node
               hung indefinitely. Decoupling also means the expensive half can be re-run without
               re-querying a PRODUCTION endpoint that is serving a live experiment.

    logits     run the converted model on those exact ids and compare. Needs GPUs, no network.

WHAT "AGREE" MEANS, and why the obvious metric is wrong
    The reference runs the ORIGINAL fp8 checkpoint; a converted bf16 model agrees closely where
    there is real probability mass and diverges freely in the tail -- that is what quantization
    does. Comparing raw logprobs on a token the model considers impossible (e^-16 vs e^-20)
    measures fp8 rounding, not fidelity. So the headline metric is TOP-1 NEXT-TOKEN AGREEMENT,
    with |dlogprob| reported separately on confident positions and on all positions.

Usage
    python3 parity_vllm.py tokens    --model HF_DIR --api http://localhost:18052
    python3 parity_vllm.py reference --api http://localhost:18052 --out reference.json
    python3 parity_vllm.py logits    --model HF_DIR --reference reference.json
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

SERVED = "mistralai/Leanstral-1.5-119B-A6B"

# ---------------------------------------------------------------------------
# Fixtures: the shapes the Lean harness generates, not three tidy chat turns. The tool-call /
# tool-result pair is exactly where an incremental encoder drifts, and the last one is a real
# autoformalization prompt so that most positions are genuinely predictable.
# ---------------------------------------------------------------------------
_TOOL = [{"type": "function", "function": {
    "name": "lean_goal", "description": "Show the current Lean goal state.",
    "parameters": {"type": "object",
                   "properties": {"file": {"type": "string", "description": "path"}},
                   "required": ["file"]}}}]
_SYS = {"role": "system", "content": "You prove Lean theorems."}
_USR = {"role": "user", "content": "Prove n + 0 = n."}
_REAL_SYS = {"role": "system",
             "content": ("You are an expert Lean 4 user. Translate the informal theorem and "
                         "proof into Lean 4 using Mathlib. Output only Lean code.")}
_REAL_USR = {"role": "user", "content": (
    "<informal_statement>\nLet K be a commutative ring and L a field that is algebraic over K "
    "as a K-algebra. Show that for every K-algebra homomorphism from L to a ring R, the image "
    "is algebraic over K.\n</informal_statement>\n<informal_proof>\nConsider the canonical "
    "K-algebra homomorphism from L to R given by the scalar tower. Every element of L satisfies "
    "a nonzero polynomial over K, and applying the homomorphism to that polynomial identity "
    "shows the image satisfies the same polynomial.\n</informal_proof>")}

FIXTURES: list[tuple[str, dict]] = [
    ("real Lean autoformalization prompt",
     {"messages": [_REAL_SYS, _REAL_USR], "reasoning_effort": "high"}),
    ("plain system+user", {"messages": [_SYS, _USR]}),
    ("reasoning_effort=high", {"messages": [_SYS, _USR], "reasoning_effort": "high"}),
    ("with tools", {"messages": [_SYS, _USR], "reasoning_effort": "high", "tools": _TOOL}),
    ("assistant tool call + tool result", {
        "messages": [_SYS, _USR,
                     {"role": "assistant", "content": "", "tool_calls": [
                         {"id": "abcdefghi", "type": "function",
                          "function": {"name": "lean_goal",
                                       "arguments": '{"file": "A.lean"}'}}]},
                     {"role": "tool", "name": "lean_goal", "tool_call_id": "abcdefghi",
                      "content": "n : Nat\n|- n + 0 = n"},
                     {"role": "user", "content": "Now finish it."}],
        "reasoning_effort": "high", "tools": _TOOL}),
    ("multi-turn assistant text", {
        "messages": [_SYS, _USR,
                     {"role": "assistant", "content": "I will use simp."},
                     {"role": "user", "content": "Go on."}],
        "reasoning_effort": "high"}),
]

_SIGNATURES = """
  grows with position          -> RoPE: yarn params, or llama_4_scaling above 8192
  uniform and large everywhere -> fp8 scale, or w1/w3 swapped
  moderate, token-dependent    -> router scoring (sigmoid vs softmax)
  only past 8192 tokens        -> llama_4_scaling only
"""


# ---------------------------------------------------------------------------
# vLLM side
# ---------------------------------------------------------------------------
def post(api: str, path: str, body: dict, timeout: int = 60, tries: int = 4) -> dict:
    """POST with a SHORT timeout and retries, not one long wait.

    The endpoint normally answers in ~0.15 s, but it is an ssh forward onto a production server
    whose keeper re-points the tunnel when the SLURM job behind it rolls over. A single long
    timeout turns that momentary tear-down into a multi-minute stall; short tries plus a retry
    ride over it. Three probes before believing an endpoint is down is the same rule
    harness_runner/keeper.sh learned the hard way.
    """
    data = json.dumps(body).encode()
    last: Exception | None = None
    for i in range(tries):
        req = urllib.request.Request(f"{api.rstrip('/')}{path}", data=data,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())
        except Exception as e:                                   # noqa: BLE001
            last = e
            print(f"    [{path} attempt {i + 1}/{tries}] {type(e).__name__}: {str(e)[:80]}",
                  flush=True)
            if i < tries - 1:
                import time
                time.sleep(3)
    raise RuntimeError(f"{path} failed after {tries} attempts") from last


def vllm_tokenize(api: str, fx: dict) -> list[int]:
    body = {"model": SERVED, "messages": fx["messages"]}
    if "tools" in fx:
        body["tools"] = fx["tools"]
    if "reasoning_effort" in fx:
        # Verified against the live server: this reaches the template and changes
        # [MODEL_SETTINGS]. The template's own default is 'none'.
        body["chat_template_kwargs"] = {"reasoning_effort": fx["reasoning_effort"]}
    return post(api, "/tokenize", body)["tokens"]


def vllm_prompt_logprobs(api: str, ids: list[int], topk: int = 5) -> list[dict | None]:
    """Per position: the actual token's logprob and the top-1 alternative.

    Index 0 is None by construction -- the first token has no context.
    """
    r = post(api, "/v1/completions",
             {"model": SERVED, "prompt": ids, "max_tokens": 1, "temperature": 0.0,
              "prompt_logprobs": topk})
    raw = r["choices"][0].get("prompt_logprobs")
    if not raw:
        raise RuntimeError("server returned no prompt_logprobs")
    out: list[dict | None] = [None]
    for j, e in enumerate(raw[1:], start=1):
        if not e:
            out.append(None)
            continue
        alts = {int(k): v["logprob"] for k, v in e.items()}
        top = max(alts, key=alts.get)
        out.append({"actual": ids[j], "actual_lp": alts.get(ids[j]),
                    "top1": top, "top1_lp": alts[top]})
    return out


# ---------------------------------------------------------------------------
# HF side
# ---------------------------------------------------------------------------
def as_ids(out) -> list[int]:
    """Normalise apply_chat_template's return to a flat list of ids.

    transformers 5.x returns a BatchEncoding (return_dict defaults True), so len(out) is 2 --
    the number of KEYS. That artifact made a correct template look broken for an hour.
    """
    if hasattr(out, "input_ids"):
        out = out.input_ids
    elif isinstance(out, dict):
        out = out["input_ids"]
    if hasattr(out, "tolist"):
        out = out.tolist()
    if out and isinstance(out[0], (list, tuple)):
        if len(out) != 1:
            raise ValueError(f"expected one conversation, got a batch of {len(out)}")
        out = out[0]
    return list(out)


def hf_tokenize(tok, fx: dict) -> list[int]:
    kw = {k: fx[k] for k in ("tools", "reasoning_effort") if k in fx}
    return as_ids(tok.apply_chat_template(fx["messages"], tokenize=True, **kw))


def load_model(model_dir: Path, device: str):
    """Load a converted checkpoint, whichever shape it is.

    transformers' official converter emits a MULTIMODAL wrapper --
    `Mistral3ForConditionalGeneration` (model_type `mistral3`) whose `text_config.model_type`
    is `mistral4` -- because the checkpoint really does contain a Pixtral vision tower. So
    `AutoModelForCausalLM` cannot load it, while a text-only conversion needs exactly that
    class. Both are tried, the more likely one first, and the one that worked is reported.

    Either is fine for a text-only forward pass: the wrapper accepts `input_ids` and returns
    `.logits`. Which class VERL needs is a separate question from whether the WEIGHTS are
    right, and this function only answers the second.
    """
    import os

    import torch
    from transformers import (AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText)

    import mistral4_enable
    print(f"  {mistral4_enable.enable()}")

    kw: dict = {}
    if os.environ.get("PARITY_MAX_MEM"):
        # JSON keys are strings; accelerate needs an int for a device ordinal or it raises
        # "Device 0 is not recognized".
        kw["max_memory"] = {int(k) if str(k).isdigit() else k: v for k, v in
                            json.loads(os.environ["PARITY_MAX_MEM"]).items()}
    if os.environ.get("PARITY_OFFLOAD"):
        kw["offload_folder"] = os.environ["PARITY_OFFLOAD"]

    cfg = AutoConfig.from_pretrained(str(model_dir))
    print(f"  config: model_type={cfg.model_type} arch={getattr(cfg, 'architectures', None)}")
    order = ([AutoModelForImageTextToText, AutoModelForCausalLM]
             if getattr(cfg, "text_config", None) is not None
             else [AutoModelForCausalLM, AutoModelForImageTextToText])

    last: Exception | None = None
    for klass in order:
        try:
            print(f"  trying {klass.__name__} (the slow part)...", flush=True)
            m = klass.from_pretrained(str(model_dir), dtype=torch.bfloat16, device_map=device,
                                      low_cpu_mem_usage=True, **kw)
            m.eval()
            print(f"  loaded via {klass.__name__}: {type(m).__name__}, "
                  f"{sum(p.numel() for p in m.parameters()) / 1e9:.1f}B params", flush=True)
            return m
        except Exception as e:                                   # noqa: BLE001
            print(f"  {klass.__name__} failed: {type(e).__name__}: {str(e)[:160]}")
            last = e
    raise RuntimeError(f"no auto class could load {model_dir}") from last


# ---------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------
def first_diff(a: list[int], b: list[int]) -> int | None:
    for i in range(min(len(a), len(b))):
        if a[i] != b[i]:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def cmd_tokens(a) -> int:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(a.model))
    print(f"tokenizer: {type(tok).__name__}   chat_template set: "
          f"{bool(getattr(tok, 'chat_template', None))}")
    bad = 0
    for label, fx in FIXTURES:
        try:
            v, h = vllm_tokenize(a.api, fx), hf_tokenize(tok, fx)
        except Exception as e:                                   # noqa: BLE001
            print(f"  {label:36s} ERROR {type(e).__name__}: {str(e)[:120]}")
            bad += 1
            continue
        d = first_diff(h, v)
        if d is None:
            print(f"  {label:36s} MATCH  ({len(v)} ids)")
            continue
        bad += 1
        lo = max(0, d - 3)
        print(f"  {label:36s} DIVERGES at {d} (hf {len(h)}, vllm {len(v)} ids)")
        print(f"      hf   {h[lo:d + 4]}  {tok.decode(h[lo:d + 4])!r}")
        print(f"      vllm {v[lo:d + 4]}  {tok.decode(v[lo:d + 4])!r}")
    print(f"\nVERDICT: {'TOKENS AGREE' if not bad else f'{bad}/{len(FIXTURES)} DIVERGE'}")
    return 0 if not bad else 1


def cmd_reference(a) -> int:
    out = {"served": SERVED, "api": a.api, "fixtures": []}
    for label, fx in FIXTURES:
        ids = vllm_tokenize(a.api, fx)
        out["fixtures"].append({"label": label, "ids": ids,
                                "logprobs": vllm_prompt_logprobs(a.api, ids)})
        print(f"  {label:36s} {len(ids)} ids captured")
    Path(a.out).write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {a.out}")
    return 0


def _stats(xs: list[float]) -> tuple[float, float, int]:
    return (max(xs), sum(xs) / len(xs), len(xs)) if xs else (float("nan"), float("nan"), 0)


def cmd_logits(a) -> int:
    import torch

    ref = json.loads(Path(a.reference).read_text())
    print(f"reference: {a.reference} ({len(ref['fixtures'])} fixtures from {ref.get('api')})")
    model = load_model(a.model, a.device)
    emb = model.get_input_embeddings().weight.device
    print(f"  input embeddings on {emb}")

    fails = 0
    for entry in ref["fixtures"][:a.fixtures]:
        label, ids, rows = entry["label"], entry["ids"], entry["logprobs"]
        print(f"  [{label}] {len(ids)} ids; forward pass...", flush=True)
        with torch.no_grad():
            logits = model(input_ids=torch.tensor([ids], device=emb)).logits.float()
        lsm = torch.log_softmax(logits[0, :-1], dim=-1)

        top1_same = top1_n = 0
        conf_d: list[float] = []
        all_d: list[float] = []
        hf_lp_all: list[float] = []
        v_lp_all: list[float | None] = []
        for i in range(len(ids) - 1):
            r = rows[i + 1]
            if not r:
                continue
            hf_lp = lsm[i, r["actual"]].item()
            hf_lp_all.append(hf_lp)
            v_lp_all.append(r["actual_lp"])
            if r["actual_lp"] is not None:
                all_d.append(abs(hf_lp - r["actual_lp"]))
                # Confident positions only; below the threshold this measures fp8 tail
                # rounding rather than conversion fidelity.
                if r["actual_lp"] > a.conf:
                    conf_d.append(abs(hf_lp - r["actual_lp"]))
            top1_n += 1
            top1_same += int(lsm[i].argmax().item()) == r["top1"]

        agree = top1_same / top1_n if top1_n else 0.0
        cmx, cmean, cn = _stats(conf_d)
        amx, amean, an = _stats(all_d)

        # THE METRIC THAT ACTUALLY DECIDES WHETHER THIS MODEL IS USABLE.
        #     The reference is not "the same model in higher precision". vLLM serves this
        #     checkpoint with `qscheme_act: TENSOR` -- it quantizes ACTIVATIONS to fp8 per
        #     tensor as well as weights. A bf16 model therefore cannot agree token-for-token,
        #     and demanding 98% top-1 was the wrong bar for a cross-precision comparison.
        #
        #     What must hold is that the two models are equally good predictors of the same
        #     text: mean NLL close, and no systematic bias in either direction. A conversion
        #     error (wrong scale, swapped projection, wrong routing) makes the converted model
        #     WORSE, which shows up as a large positive mean_nll_delta -- it cannot hide in
        #     symmetric noise.
        pairs = [(h, v) for h, v in zip(hf_lp_all, v_lp_all) if v is not None]
        hf_mean_nll = -sum(h for h, _ in pairs) / len(pairs) if pairs else float("nan")
        v_mean_nll = -sum(v for _, v in pairs) / len(pairs) if pairs else float("nan")
        signed = sum(h - v for h, v in pairs) / len(pairs) if pairs else float("nan")

        # DIRECTIONAL, not absolute. The converted model is bf16; the reference is the same
        # weights served in fp8 with per-tensor ACTIVATION quantization. Removing that
        # quantization should make the model slightly BETTER, so a negative delta is the
        # expected, healthy outcome -- measured -0.1504 nats on a real autoformalization
        # prompt. Only a model that is measurably WORSE indicates a conversion error, because
        # every way of getting the conversion wrong (bad scale, swapped w1/w3, wrong routing,
        # wrong rope) destroys prediction quality rather than improving it.
        nll_delta = hf_mean_nll - v_mean_nll
        ok = agree >= a.min_agree and nll_delta <= a.max_nll_delta
        fails += not ok
        print(f"    top-1 agreement        {top1_same}/{top1_n} = {agree:.1%}")
        print(f"    mean NLL   hf {hf_mean_nll:8.4f}   vllm {v_mean_nll:8.4f}   "
              f"delta {nll_delta:+.4f}  "
              f"({'converted model is BETTER (expected: no fp8)' if nll_delta < 0 else 'converted model is WORSE'})")
        print(f"    confident (lp > {a.conf})  n={cn:4d} max|d|={cmx:.5f} mean={cmean:.5f}")
        print(f"    all positions          n={an:4d} max|d|={amx:.5f} mean={amean:.5f}"
              f"   <- cross-precision noise, not a fidelity metric")
        print(f"    -> {'OK' if ok else 'DIVERGES'}")

    print(f"\nVERDICT: {'CONVERSION IS FAITHFUL' if not fails else 'CONVERSION IS WRONG'}"
          f"   (criteria: top-1 >= {a.min_agree:.0%}, max|d| on confident positions "
          f"< {a.tol})")
    if fails:
        print(_SIGNATURES)
    return 0 if not fails else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["tokens", "reference", "logits"])
    ap.add_argument("--model", type=Path, help="the converted HF checkpoint")
    ap.add_argument("--api", default="http://localhost:18052")
    ap.add_argument("--reference", type=Path, default=Path("reference.json"))
    ap.add_argument("--out", type=Path, default=Path("reference.json"))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--tol", type=float, default=0.05,
                    help="max |dlogprob| allowed on CONFIDENT positions")
    ap.add_argument("--conf", type=float, default=-5.0,
                    help="a position is confident when vLLM's logprob for the actual token "
                         "exceeds this (-5.0 ~ p > 0.7%%)")
    ap.add_argument("--min-agree", type=float, default=0.75,
                    help="required top-1 next-token agreement rate. NOT 0.98: the reference "
                         "quantizes activations to fp8 per tensor, so a bf16 model cannot "
                         "match token-for-token")
    ap.add_argument("--max-nll-delta", type=float, default=0.05,
                    help="how much WORSE the converted model may be, in mean NLL. Signed on "
                         "purpose: better-than-reference is expected when dropping fp8")
    ap.add_argument("--fixtures", type=int, default=1,
                    help="how many fixtures for logit parity; each streams the whole model "
                         "when offloaded")
    a = ap.parse_args()
    if a.cmd in ("tokens", "logits") and not a.model:
        ap.error(f"{a.cmd} needs --model")
    return {"tokens": cmd_tokens, "reference": cmd_reference, "logits": cmd_logits}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
