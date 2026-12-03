#!/usr/bin/env python3
"""Compare per-position logprobs of recorded RL sequences across servers, BY POSITION.

    python3 parity_compare.py --turns turns.json --ref logprobs_fp8ref.json \
        [--cand logprobs_bf16fixed.json] [--cand logprobs_bf16broken.json]

`--ref` is the model ablation C was served (official fp8, mistral format). Each `--cand` is a dump
from `parity_reference.slurm`. The RL engine's own recorded logprobs (in turns.json, generated
positions only) are always compared too, as the candidate "rl_recorded".

WHY BY POSITION
    The suspected faults have different shapes (see `leanstral_hf/LEANSTRAL_HF.md` section 7):
    `llama_4_scaling` is exactly identity below 8,192 tokens and grows past it; a wrong yarn
    attention factor or router is present everywhere. A single average hides which one it is.

WHAT "AGREES" MEANS
    fp8 vs bf16 of the SAME model differs in the tail (activation quantization), so the headline is
    |delta logprob| on CONFIDENT positions (reference logprob > -5), where real probability mass is.
"""
from __future__ import annotations

import argparse
import json
import statistics

BUCKETS = [(1, 8192), (8192, 16384), (16384, 10 ** 9)]


def _stats(pairs):
    if not pairs:
        return None
    d = sorted(abs(a - b) for a, b in pairs)
    conf = sorted(abs(a - b) for a, b in pairs if b > -5)
    return {
        "n": len(d),
        "median_abs": round(d[len(d) // 2], 4),
        "mean_abs": round(statistics.fmean(d), 4),
        "frac_gt_0.5": round(sum(x > 0.5 for x in d) / len(d), 4),
        "confident_n": len(conf),
        "confident_median_abs": round(conf[len(conf) // 2], 4) if conf else None,
        "confident_frac_gt_0.5": round(sum(x > 0.5 for x in conf) / len(conf), 4) if conf else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--turns", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--cand", action="append", default=[])
    a = ap.parse_args()
    cases = {c["tag"]: c for c in json.load(open(a.turns))}
    ref = json.load(open(a.ref))
    cands = {p.split("logprobs_")[-1].removesuffix(".json"): json.load(open(p)) for p in a.cand}
    for tag, case in cases.items():
        r = ref[tag]
        print(f"\n=== {tag}: {len(case['ids'])} ids, prompt {case['prompt_len']} ===")
        rows = {}
        for name, dump in cands.items():
            c = dump[tag]
            for lo, hi in BUCKETS:
                pairs = [(c[i], r[i]) for i in range(lo, min(hi, len(r)))
                         if c[i] is not None and r[i] is not None]
                rows[(name, f"[{lo},{min(hi, len(r))})")] = _stats(pairs)
        rl = case["rl_logprobs"]
        pairs = [(float(v), r[int(k)]) for k, v in rl.items() if r[int(k)] is not None]
        rows[("rl_recorded", "generated")] = _stats(pairs)
        for (name, where), st in rows.items():
            if st:
                print(f"  {name:14s} {where:16s} n={st['n']:6d}  median|d|={st['median_abs']:.4f}  "
                      f"frac>0.5={st['frac_gt_0.5']:.3f}  | confident n={st['confident_n']:6d} "
                      f"median|d|={st['confident_median_abs']}  frac>0.5={st['confident_frac_gt_0.5']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
