#!/usr/bin/env python3
"""Fused 3-D MoE experts -> per-expert tensors, so vLLM's native loader reads them.

Merged checkpoints (Mistral3ForConditionalGeneration + deepseek_v3 text tower) store the
routed experts fused:
    model.language_model.layers.N.mlp.experts.gate_up_proj  [E, 2I, H]
    model.language_model.layers.N.mlp.experts.down_proj     [E, H,  I]
vLLM's deepseek_v2 loader only emits PER-EXPERT names, so the fused key falls through to
KeyError: layers.0.mlp.experts.down_proj. This splits them into
    ...experts.{e}.gate_proj.weight  [I, H]   (rows [0:I]   of the fused slice)
    ...experts.{e}.up_proj.weight    [I, H]   (rows [I:2I]  of the fused slice)
    ...experts.{e}.down_proj.weight  [H, I]   (w[e] directly)

The split direction is taken from modeling_deepseek_v3.py, NOT inferred from shapes: with
2*moe_intermediate == hidden == 4096, [E,2I,H] and [E,H,2I] are shape-indistinguishable, and a
wrong guess transposes every expert while loading cleanly. F.linear(x, W) wants W as [out,in],
and .chunk(2, dim=-1) on the output means rows [0:I] are gate and rows [I:2I] are up. No transpose.

Also patches config.json to declare the routing scheme vLLM reads from config:
    text_config.topk_method  = "noaux_tc"   (so vLLM builds e_score_correction_bias)
    text_config.scoring_func = "sigmoid"    (NOT softmax -- the scheme the model was built with)
and duplicates a top-level hidden_size (inert for vLLM; read by the SFT projection head).

Usage:  python unpack_experts_for_vllm.py <SRC_DIR> <DST_DIR>
Env:    SHARD_BYTES (default 5 GiB) -- shards flush only at layer boundaries regardless.
"""
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: unpack_experts_for_vllm.py <SRC_DIR> <DST_DIR>", file=sys.stderr)
        return 2
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    dst.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((src / "config.json").read_text())
    tc = cfg.get("text_config", cfg)
    E = int(tc["n_routed_experts"])
    I = int(tc["moe_intermediate_size"])
    H = int(tc["hidden_size"])
    print(f"[up] src={src}", flush=True)
    print(f"[up] dst={dst}", flush=True)
    print(f"[up] experts={E} moe_intermediate={I} hidden={H}", flush=True)

    index = json.loads((src / "model.safetensors.index.json").read_text())
    weight_map = index["weight_map"]
    shards = sorted(set(weight_map.values()))
    print(f"[up] {len(weight_map)} tensors across {len(shards)} shards", flush=True)

    # Shards must not split a layer's expert group: transformers re-packs per-expert tensors
    # shard by shard on load, so a layer straddling a boundary is seen as a handful of experts
    # and OOMs. vLLM does not care. Flush only between layers to satisfy both consumers.
    shard_bytes = int(os.environ.get("SHARD_BYTES", 5 * 1024**3))
    out_map: dict[str, str] = {}
    buf: dict[str, torch.Tensor] = {}
    state = {"buf_bytes": 0, "out_n": 0, "total_out": 0, "layer": "start"}
    t0 = time.time()

    def flush() -> None:
        if not buf:
            return
        state["out_n"] += 1
        name = f"model-{state['out_n']:05d}-of-XXXXX.safetensors"
        save_file(buf, str(dst / name), metadata={"format": "pt"})
        for k in buf:
            out_map[k] = name
        state["total_out"] += len(buf)
        print(f"[up]   wrote {name}  {len(buf)} tensors  {state['buf_bytes']/2**30:.1f} GiB  "
              f"({time.time()-t0:.0f}s)", flush=True)
        buf.clear()
        state["buf_bytes"] = 0

    def layer_of(key: str):
        m = re.search(r"\.layers\.(\d+)\.", key)
        return int(m.group(1)) if m else None

    def put(key: str, tensor: torch.Tensor) -> None:
        lay = layer_of(key)
        if lay != state["layer"]:
            if state["buf_bytes"] >= shard_bytes:
                flush()
            state["layer"] = lay
        buf[key] = tensor.contiguous()
        state["buf_bytes"] += tensor.numel() * tensor.element_size()

    packed_seen = 0
    for sh in shards:
        with safe_open(str(src / sh), framework="pt", device="cpu") as f:
            for key in f.keys():
                if key.endswith(".mlp.experts.gate_up_proj"):
                    w = f.get_tensor(key)                       # [E, 2I, H]
                    assert tuple(w.shape) == (E, 2 * I, H), (key, tuple(w.shape))
                    base = key[: -len("gate_up_proj")]
                    for e in range(E):
                        put(f"{base}{e}.gate_proj.weight", w[e, :I, :].clone())
                        put(f"{base}{e}.up_proj.weight", w[e, I:, :].clone())
                    del w
                    packed_seen += 1
                elif key.endswith(".mlp.experts.down_proj"):
                    w = f.get_tensor(key)                       # [E, H, I]
                    assert tuple(w.shape) == (E, H, I), (key, tuple(w.shape))
                    base = key[: -len("down_proj")]
                    for e in range(E):
                        put(f"{base}{e}.down_proj.weight", w[e].clone())
                    del w
                    packed_seen += 1
                else:
                    put(key, f.get_tensor(key))
        print(f"[up] {sh} done ({time.time()-t0:.0f}s)", flush=True)
    flush()

    # Resolve the shard-count placeholder now that every tensor is written.
    final: dict[str, str] = {}
    out_n = state["out_n"]
    for k, v in out_map.items():
        n = int(v.split("-")[1])
        final[k] = f"model-{n:05d}-of-{out_n:05d}.safetensors"
    for n in range(1, out_n + 1):
        os.rename(dst / f"model-{n:05d}-of-XXXXX.safetensors",
                  dst / f"model-{n:05d}-of-{out_n:05d}.safetensors")

    (dst / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": index.get("metadata", {}), "weight_map": final}, indent=2) + "\n")

    # Copy config, tokenizer, chat template, params.json / tekken.json (mistral tokenizer).
    for p in src.iterdir():
        if p.is_file() and not p.name.endswith(".safetensors") \
                and p.name != "model.safetensors.index.json":
            shutil.copy2(p, dst / p.name)

    # Declare the routing scheme vLLM reads from config (the model's real scheme, not softmax).
    cfg_out = json.loads((dst / "config.json").read_text())
    tc_out = cfg_out["text_config"] if "text_config" in cfg_out else cfg_out
    tc_out["topk_method"] = "noaux_tc"
    tc_out["scoring_func"] = "sigmoid"          # NOT softmax -- modeling_deepseek_v3.py
    cfg_out["hidden_size"] = tc_out["hidden_size"]   # inert for vLLM; read by SFT proj head
    (dst / "config.json").write_text(json.dumps(cfg_out, indent=2) + "\n")
    print("[up] declared topk_method=noaux_tc scoring_func=sigmoid", flush=True)

    print(f"[up] packed tensors expanded : {packed_seen}  (expect 2 per MoE layer)")
    print(f"[up] tensors in  : {len(weight_map)}")
    print(f"[up] tensors out : {state['total_out']}  (expect experts = 36*128*3 = 13824 + rest)")
    print(f"[up] shards out  : {out_n}")
    print(f"[up] elapsed     : {time.time()-t0:.0f}s")

    # Self-check: no fused keys left, expected per-expert count.
    ex = [k for k in final if ".mlp.experts." in k]
    left = [k for k in final if k.endswith("experts.gate_up_proj") or k.endswith("experts.down_proj")]
    print(f"[up] expert tensors: {len(ex)} (expect 13824)  fused-left: {len(left)}")
    if left:
        print(f"[up] ERROR fused keys remain: {left[:3]}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
