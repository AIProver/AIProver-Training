"""Is the per-head layout inside q_b_proj / kv_b_proj the same in both conventions?

THE PROBLEM
    `kv_b_proj` is (6144, 256) = 32 heads x (qk_nope 64 + v_head_dim 128). `q_b_proj` is
    (4096, 1024) = 32 heads x (qk_nope 64 + qk_rope 64). Two layouts are shape-identical:

        PER-HEAD   [h0.nope, h0.v, h1.nope, h1.v, ...]      period 192 (or 128 for q)
        BLOCKED    [all heads' nope ..., all heads' v ...]   split at 32*64 = 2048

    transformers' Mistral4/DeepseekV3 reshapes to (num_heads, qk_head_dim) and THEN splits, so
    it expects PER-HEAD. If the checkpoint is BLOCKED, every shape matches, nothing raises, and
    the attention silently mixes key components with value components.

THE TEST, without a reference implementation
    k and v projections are trained for different jobs and their weight rows have different
    scales. So the row-norm sequence should show structure at whichever period is real:
      * PER-HEAD  -> row norms are periodic with period 192; the mean over rows [0:64) of each
                     block differs systematically from rows [64:192).
      * BLOCKED   -> one step change at row 2048, and no period-192 structure.
    Comparing the between-group variance under each hypothesis tells us which one the data has.
"""
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open

ORIG = Path(sys.argv[1])
idx = json.loads((ORIG / "consolidated.safetensors.index.json").read_text())["weight_map"]
_h: dict = {}


def get(name):
    f = idx[name]
    if f not in _h:
        _h[f] = safe_open(str(ORIG / f), framework="pt")
    return _h[f].get_tensor(name)


def deq(base):
    w = get(f"{base}.weight").to(torch.float32)
    s = f"{base}.qscale_weight"
    return w * get(s).to(torch.float32) if s in idx else w


def analyse(base, n_heads, parts, labels):
    """parts: the per-head sizes, e.g. (64, 128) for kv_b (nope, v)."""
    w = deq(base)
    rows = w.norm(dim=1)                      # one number per output row
    period = sum(parts)
    total = rows.numel()
    print(f"\n=== {base}  shape={tuple(w.shape)}  heads={n_heads} parts={parts} "
          f"period={period}")
    assert total == n_heads * period, f"{total} != {n_heads}*{period}"

    # Hypothesis A: PER-HEAD interleaved. Group rows by which part of a head they fall in.
    per_head = rows.view(n_heads, period)
    off = 0
    a_means = []
    for size, lab in zip(parts, labels):
        seg = per_head[:, off:off + size]
        a_means.append(seg.mean().item())
        print(f"  [PER-HEAD ] {lab:6s} mean row-norm {seg.mean():.5f}  std {seg.std():.5f}")
        off += size

    # Hypothesis B: BLOCKED. Rows split into contiguous blocks of n_heads*size.
    off = 0
    b_means = []
    for size, lab in zip(parts, labels):
        seg = rows[off:off + n_heads * size]
        b_means.append(seg.mean().item())
        print(f"  [BLOCKED  ] {lab:6s} mean row-norm {seg.mean():.5f}  std {seg.std():.5f}")
        off += n_heads * size

    def spread(ms):
        return max(ms) - min(ms)

    sa, sb = spread(a_means), spread(b_means)
    print(f"  separation between parts: PER-HEAD {sa:.5f}   BLOCKED {sb:.5f}")
    print(f"  -> the data is organised {'PER-HEAD' if sa > sb else 'BLOCKED'} "
          f"(bigger separation means the grouping is real)")
    return "PER-HEAD" if sa > sb else "BLOCKED"


p = json.loads((ORIG / "params.json").read_text())
H = p["n_heads"]
# q_b: per head [qk_nope, qk_rope];  kv_b: per head [qk_nope, v_head_dim]
analyse("layers.0.attention.wq_b", H, (p["qk_nope_head_dim"], p["qk_rope_head_dim"]),
        ("nope", "rope"))
analyse("layers.0.attention.wkv_b", H, (p["qk_nope_head_dim"], p["v_head_dim"]),
        ("k_nope", "v"))
print("\nNOTE: transformers reshapes to (heads, qk_head_dim) then splits, i.e. it REQUIRES "
      "PER-HEAD.\n      If either tensor reads BLOCKED, the converter must permute it.")
