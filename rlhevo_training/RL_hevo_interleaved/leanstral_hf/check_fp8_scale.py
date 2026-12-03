"""Is `w_bf16 = w_fp8 * qscale_weight` the right direction, and did the conversion apply it?

Cheap and decisive: read a handful of tensors from the ORIGINAL fp8 checkpoint and the SAME
tensors from the converted bf16 checkpoint, and compare distributions.

A trained transformer's weights have std of order 1e-2. fp8_e4m3 has a max of 448 and stores
values spread over its whole range, so the scale must bring them DOWN. If `w * s` lands near
1e-2 and `w / s` lands near 1e+2, the direction is settled by inspection -- no GPU, no forward
pass, no guessing.
"""
import sys
import torch
from safetensors import safe_open
import json
from pathlib import Path

ORIG = Path(sys.argv[1])
CONV = Path(sys.argv[2]) if len(sys.argv) > 2 else None

idx = json.loads((ORIG / "consolidated.safetensors.index.json").read_text())["weight_map"]
handles = {}


def get(name):
    f = idx[name]
    if f not in handles:
        handles[f] = safe_open(str(ORIG / f), framework="pt")
    return handles[f].get_tensor(name)


PROBES = ["layers.0.attention.wq_a", "layers.0.attention.wo", "layers.0.experts.0.w1",
          "layers.0.experts.0.w2", "layers.0.shared_experts.w1", "layers.0.attention.wkv_b"]

print(f"{'tensor':38s} {'scale':>10s} {'fp8 absmax':>11s} {'w*s std':>10s} {'w/s std':>11s}")
for base in PROBES:
    w = get(f"{base}.weight")
    s = get(f"{base}.qscale_weight").to(torch.float32).item()
    a = get(f"{base}.qscale_act").to(torch.float32).item()
    wf = w.to(torch.float32)
    print(f"{base:38s} {s:10.5f} {wf.abs().max():11.2f} "
          f"{(wf * s).std():10.5f} {(wf / s).std():11.3f}   (qscale_act={a:.5f})")

if CONV:
    cidx = json.loads((CONV / "model.safetensors.index.json").read_text())["weight_map"]
    chandles = {}

    def cget(name):
        f = cidx[name]
        if f not in chandles:
            chandles[f] = safe_open(str(CONV / f), framework="pt")
        return chandles[f].get_tensor(name)

    print("\n=== does the CONVERTED tensor equal w*s, and is the fusion order right? ===")
    pairs = [("layers.0.attention.wq_a", "model.layers.0.self_attn.q_a_proj.weight"),
             ("layers.0.attention.wo", "model.layers.0.self_attn.o_proj.weight"),
             ("layers.0.shared_experts.w1", "model.layers.0.mlp.shared_experts.gate_proj.weight")]
    for base, dst in pairs:
        want = (get(f"{base}.weight").to(torch.float32)
                * get(f"{base}.qscale_weight").to(torch.float32)).to(torch.bfloat16)
        got = cget(dst)
        same = torch.equal(got, want)
        print(f"  {dst:52s} equals w*s: {same}   std={got.float().std():.5f}")

    # The fused expert: does its first half equal w1 (gate) and second half w3 (up)?
    gu = cget("model.layers.0.mlp.experts.gate_up_proj")
    inter = gu.shape[1] // 2
    w1 = (get("layers.0.experts.0.w1.weight").to(torch.float32)
          * get("layers.0.experts.0.w1.qscale_weight").to(torch.float32)).to(torch.bfloat16)
    w3 = (get("layers.0.experts.0.w3.weight").to(torch.float32)
          * get("layers.0.experts.0.w3.qscale_weight").to(torch.float32)).to(torch.bfloat16)
    print(f"  gate_up_proj[0][:{inter}] == w1 (gate): "
          f"{torch.equal(gu[0][:inter], w1)}")
    print(f"  gate_up_proj[0][{inter}:] == w3 (up)  : "
          f"{torch.equal(gu[0][inter:], w3)}")
    dp = cget("model.layers.0.mlp.experts.down_proj")
    w2 = (get("layers.0.experts.0.w2.weight").to(torch.float32)
          * get("layers.0.experts.0.w2.qscale_weight").to(torch.float32)).to(torch.bfloat16)
    print(f"  down_proj[0] == w2                    : {torch.equal(dp[0], w2)}")
    print(f"  expert 0 vs expert 1 differ          : {not torch.equal(gu[0], gu[1])}")
