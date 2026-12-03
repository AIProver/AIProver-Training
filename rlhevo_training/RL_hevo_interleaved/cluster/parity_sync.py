#!/usr/bin/env python3
"""Does RL's SYNCED vLLM engine compute the same model as a known-good server?

WHY THIS EXISTS
    Job 998544 graded its first real step at mean reward 0.144 against ablation C's 0.7677 on the
    same problems, with the agent disoriented from its FIRST turn (invented paths, invented tool
    names) while thinking was verifiably on and its sampled-token logprobs looked confident. In the
    RL phase vLLM starts on `load_format: dummy` and receives every weight through verl's FSDP
    sync -- LoRA merged, then `unfuse_moe_params` via `patch_verl_merge_unfuse.py`. Nothing had
    ever compared that engine to a loader known to be right, and a fluent, confident, ungrounded
    model is what a partly mis-mapped MoE looks like. So measure it instead of inferring it.

WHAT IT MEASURES
    `turns.json` holds, per recorded RL rollout, the exact token ids the RL engine saw and
    generated (prompt + its first generated turns) and the logprob the RL engine assigned to each
    token it SAMPLED. A server loading the SAME bf16 weights through vLLM's native per-expert
    loader (`serve_policy_clustera.slurm`, no adapter) is asked for `prompt_logprobs` over those ids,
    and the two are compared at every sampled position.

    Same weights, so a correct sync agrees to numeric noise (TP 8 vs 4, different batching). A
    broken one assigns the RL engine's own confident samples low probability. Temperature was 1.0
    in the rollouts, so the recorded logprobs are the unscaled distribution either way.

    `--sample N` also draws N turn-1 continuations of the first case's prompt from the known-good
    server: if a correct model on the identical prompt goes to `/tmp/agent_workspace`, the prompt
    is fine and the RL engine is not; if it also invents `/tmp/proj_dir`, look at the prompt.

USAGE (anywhere that can reach the server; stdlib only)
    python3 parity_sync.py --api http://127.0.0.1:8061 --turns turns.json [--sample 4]
"""
from __future__ import annotations

import argparse
import json
import statistics
import urllib.request


def _post(api: str, path: str, body: dict, timeout: int = 1800) -> dict:
    req = urllib.request.Request(api + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _model(api: str) -> str:
    with urllib.request.urlopen(api + "/v1/models", timeout=60) as r:
        return json.loads(r.read())["data"][0]["id"]


def _ref_logprob(entry: dict | None, tok: int) -> float | None:
    """vLLM's per-position dict is keyed by token id STRING; the value is a dict or a float."""
    if not entry:
        return None
    v = entry.get(str(tok))
    if isinstance(v, dict):
        return v.get("logprob")
    return v


def _q(xs: list[float], f: float) -> float:
    s = sorted(xs)
    return s[int(f * (len(s) - 1))]


def compare(api: str, model: str, case: dict) -> dict:
    r = _post(api, "/v1/completions", {"model": model, "prompt": case["ids"], "max_tokens": 1,
                                       "temperature": 0.0, "prompt_logprobs": 1})
    pl = r["choices"][0]["prompt_logprobs"]
    if len(pl) != len(case["ids"]):
        raise RuntimeError(f"prompt_logprobs has {len(pl)} positions for {len(case['ids'])} ids")
    # EVERY position's logprob of the token actually there, prompt included, so two servers can be
    # compared offline by POSITION -- the signature of `llama_4_scaling` is a divergence that starts
    # at 8,192 tokens, which the generated positions alone (all past 15k) cannot show.
    all_positions = [_ref_logprob(pl[i], case["ids"][i]) for i in range(len(case["ids"]))]
    pairs, missing = [], 0
    for pos_s, rl_lp in case["rl_logprobs"].items():
        pos = int(pos_s)
        ref = _ref_logprob(pl[pos], case["ids"][pos])
        if ref is None:
            missing += 1
            continue
        pairs.append((pos, float(rl_lp), float(ref)))
    absd = [abs(a - b) for _, a, b in pairs]
    out = {
        "tag": case["tag"], "scored": len(pairs), "missing": missing,
        "mean_abs_delta": statistics.fmean(absd), "median_abs_delta": _q(absd, 0.5),
        "p90_abs_delta": _q(absd, 0.9),
        "frac_abs_delta_gt_0.5": sum(d > 0.5 for d in absd) / len(absd),
        "frac_abs_delta_gt_2": sum(d > 2 for d in absd) / len(absd),
        "mean_rl_logprob": statistics.fmean(a for _, a, _ in pairs),
        "mean_ref_logprob": statistics.fmean(b for _, _, b in pairs),
    }
    # Per generated segment, because a sync fault in ONE expert or layer shows up unevenly.
    by_seg = []
    for s, e in case["segments"]:
        lo, hi = case["prompt_len"] + s, case["prompt_len"] + e
        seg = [abs(a - b) for p, a, b in pairs if lo <= p < hi]
        if seg:
            by_seg.append({"segment": [s, e], "n": len(seg), "mean_abs_delta": statistics.fmean(seg),
                           "median_abs_delta": _q(seg, 0.5)})
    out["segments"] = by_seg
    # Healthy: same bf16 weights, so disagreement is TP/batching noise. The thresholds are loose on
    # purpose -- the failure this looks for is not subtle.
    out["verdict"] = ("AGREES" if out["median_abs_delta"] < 0.05 and out["frac_abs_delta_gt_0.5"] < 0.05
                      else "DIVERGES")
    return out, all_positions


def sample(api: str, model: str, case: dict, n: int) -> None:
    ids = case["ids"][:case["prompt_len"]]
    first_seg = case["segments"][0]
    rl_turn1 = case["ids"][case["prompt_len"] + first_seg[0]:case["prompt_len"] + first_seg[1]]
    try:
        rl_text = _post(api, "/detokenize", {"model": model, "tokens": rl_turn1}).get("prompt", "")
    except Exception as e:                                        # noqa: BLE001
        rl_text = f"(detokenize failed: {e})"
    print(f"\n=== RL engine's own turn 1 on {case['tag']} ===\n{rl_text[:1500]}")
    r = _post(api, "/v1/completions", {"model": model, "prompt": ids, "max_tokens": 700,
                                       "temperature": 1.0, "n": n, "skip_special_tokens": False})
    texts = [c["text"] for c in r["choices"]]
    for i, t in enumerate(texts):
        print(f"\n=== known-good server, sample {i} ===\n{t[:1500]}")
    print(f"\nSAMPLES: {n} | mention /tmp/agent_workspace: {sum('/tmp/agent_workspace' in t for t in texts)}"
          f" | invent /tmp/proj_dir: {sum('/tmp/proj_dir' in t for t in texts)}"
          f" | open with [THINK]: {sum(t.lstrip().startswith('[THINK]') for t in texts)}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://127.0.0.1:8061")
    ap.add_argument("--turns", default="/scratch/PROJECT/USER/parity_sync/turns.json")
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--out", default="")
    ap.add_argument("--dump", default="", help="write {tag: [logprob per position]} for parity_compare.py")
    a = ap.parse_args()
    model = _model(a.api)
    cases = json.load(open(a.turns))
    results, dumped = [], {}
    for c in cases:
        res, all_positions = compare(a.api, model, c)
        results.append(res)
        dumped[c["tag"]] = all_positions
        print(json.dumps(res, indent=2))
    if a.dump:
        json.dump(dumped, open(a.dump, "w"))
        print("dumped per-position logprobs ->", a.dump)
    print("\nOVERALL:", "SYNC AGREES" if all(r["verdict"] == "AGREES" for r in results)
          else "SYNC DIVERGES -- the RL engine is not computing the model the known-good loader computes")
    if a.out:
        json.dump(results, open(a.out, "w"), indent=2)
    if a.sample:
        sample(a.api, model, cases[0], a.sample)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
