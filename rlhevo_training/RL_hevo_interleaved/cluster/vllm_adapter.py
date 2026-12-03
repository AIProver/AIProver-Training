#!/usr/bin/env python3
"""Repack a trained PEFT adapter into the module layout vLLM SERVES, exactly.

    python3 vllm_adapter.py <lora_adapter> <out_dir>

WHY. verl trains Leanstral's MLA attention with two separate low-rank input projections,
`q_a_proj` and `kv_a_proj_with_mqa`, and the adapter it exports targets both. vLLM 0.27.1 never
builds those two layers: `DeepseekV2MLAAttention` fuses them into ONE `fused_qkv_a_proj`
(`DeepSeekV2FusedQkvAProjLinear`, output = [q_a ; kv_a]), and the packing that would let it accept
the two sub-LoRAs is declared on `DeepseekV2ForCausalLM` -- not on the `Mistral3` wrapper Leanstral
is served through. Measured, job 1002248: the load died with

    expected target modules in {..., 'fused_qkv_a_proj', ...} but received
    [...self_attn.kv_a_proj_with_mqa, ...self_attn.q_a_proj, ...]

THE REPACK IS EXACT, NOT AN APPROXIMATION. Both projections read the same input, and the fused
layer's output is their concatenation, so for ranks r_q and r_kv

    A_fused = [ A_q  ]              B_fused = [ B_q   0    ]
              [ A_kv ]  (r_q+r_kv)            [ 0     B_kv ]

gives B_fused @ A_fused = [ B_q A_q ; B_kv A_kv ], row for row the two deltas it replaces. The
config's `r` and `lora_alpha` are left as trained, so vLLM's scaling alpha/r is unchanged for
every module; the fused tensors are rank r_q+r_kv, which `--max-lora-rank` must admit -- written
to `<out_dir>/max_lora_rank` for the serve script. Every other tensor is copied byte for byte.

The TRAINING adapter is never modified: the next epoch resumes from it under verl's names.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

PAIR = ("q_a_proj", "kv_a_proj_with_mqa")
FUSED = "fused_qkv_a_proj"


def pack(tensors: dict) -> tuple[dict, int]:
    """{name: tensor} -> ({name: tensor} in vLLM's layout, the largest rank present)."""
    import torch
    out, done = {}, set()
    for k, v in tensors.items():
        if k in done:
            continue
        if f".{PAIR[0]}.lora_A." in k or f".{PAIR[1]}.lora_A." in k:
            q_a = k.replace(f".{PAIR[1]}.", f".{PAIR[0]}.")
            kv_a = k.replace(f".{PAIR[0]}.", f".{PAIR[1]}.")
            q_b, kv_b = (x.replace(".lora_A.", ".lora_B.") for x in (q_a, kv_a))
            missing = [x for x in (q_a, kv_a, q_b, kv_b) if x not in tensors]
            if missing:
                raise ValueError(f"cannot fuse: {missing} absent (both projections must be "
                                 f"trained together)")
            A_q, A_kv, B_q, B_kv = (tensors[x] for x in (q_a, kv_a, q_b, kv_b))
            r_q, r_kv = A_q.shape[0], A_kv.shape[0]
            A = torch.cat([A_q, A_kv], dim=0)
            B = torch.cat([
                torch.cat([B_q, B_q.new_zeros(B_q.shape[0], r_kv)], dim=1),
                torch.cat([B_kv.new_zeros(B_kv.shape[0], r_q), B_kv], dim=1)], dim=0)
            out[q_a.replace(f".{PAIR[0]}.", f".{FUSED}.")] = A.contiguous()
            out[q_b.replace(f".{PAIR[0]}.", f".{FUSED}.")] = B.contiguous()
            done.update((q_a, kv_a, q_b, kv_b))
        elif f".{PAIR[0]}.lora_B." in k or f".{PAIR[1]}.lora_B." in k:
            continue                        # consumed with its lora_A above
        else:
            out[k] = v
    ranks = [t.shape[0] for n, t in out.items() if ".lora_A." in n]
    return out, max(ranks) if ranks else 0


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    src, dst = Path(argv[0]), Path(argv[1])
    from safetensors.torch import load_file, save_file
    tensors = load_file(str(src / "adapter_model.safetensors"))
    if not any(f".{PAIR[0]}.lora_A." in k for k in tensors):
        print(f"[vllm_adapter] no {PAIR[0]} LoRA in {src}; nothing to fuse, serving it as is")
        return 3
    packed, max_rank = pack(tensors)
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    save_file(packed, str(tmp / "adapter_model.safetensors"), metadata={"format": "pt"})
    cfg = json.loads((src / "adapter_config.json").read_text())
    tm = cfg.get("target_modules")
    if isinstance(tm, str) and FUSED not in tm:
        import re
        tm = re.sub(rf"(?<![\w.]){PAIR[0]}(?!\w)", FUSED, tm)          # q_a_proj -> fused
        tm = re.sub(rf"\|{PAIR[1]}(?!\w)|(?<![\w.]){PAIR[1]}\|", "", tm)  # drop kv_a alternative
        cfg["target_modules"] = tm
    elif isinstance(tm, list):
        cfg["target_modules"] = sorted({FUSED, *(m for m in tm if m not in PAIR)})
    (tmp / "adapter_config.json").write_text(json.dumps(cfg, indent=4))
    (tmp / "max_lora_rank").write_text(f"{max_rank}\n")
    shutil.rmtree(dst, ignore_errors=True)
    tmp.rename(dst)                         # atomic: a half-written variant is never served
    n_f = sum(1 for k in packed if f".{FUSED}.lora_A." in k)
    print(f"[vllm_adapter] {src} -> {dst}: {len(tensors)} -> {len(packed)} tensors, "
          f"{n_f} fused layers, max rank {max_rank}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
