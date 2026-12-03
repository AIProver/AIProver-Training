#!/usr/bin/env python3
"""BEq+ pipeline — STEP 3 of 3: MERGE the shards into headline numbers.

    build_beq_inputs.py  ->  run_beq_plus.py  ->  merge_beq_plus.py
     (schema + shards)       (per-shard eval)        (this file)

  1. BUILD   `build_beq_inputs.py` froze the comparison set into N shards.
  2. RUN     `run_beq_plus.py --shard i` wrote `beqplus_shard{i}.jsonl` per shard.
  3. MERGE   (here) Concatenate every shard file, compute BEqL / BEq+ rates, and
             optionally cross-tab them against our own cascade verdicts.

WHAT THIS STEP DOES
-------------------
Reads:
  <out>/beqplus_shard*.jsonl                 (from run_beq_plus.py; any shard
                                              count - it just globs whatever is
                                              there, so a partial run still
                                              reports, on a smaller n)
  --cascade  merged cascade jsonl (for quality buckets + our `aligned` flag) [opt]
Writes:
  <out>/beqplus_metrics.json
and prints a summary table.

The cross-tab is the point of the `--cascade` arg: BEq+ and our alignment check
are two independent judges of the same pairs, so the 2x2 (both / ours_only /
beqplus_only / neither) says where our (proof-aware) verdict and the published
(statement-only) metric disagree, and `beqplus_rate_by_bucket` says whether BEq+
agreement tracks our own quality buckets. `ours_only` is the interesting cell:
pairs our kernel check certified that a statement-only metric cannot see.

Typical invocation (step 3 of the README recipe):
  python scripts/beq/merge_beq_plus.py --out /scratch/.../beq_out \
      --cascade traces/claude_opus/LoCoLib/train_number_theory_aligned.jsonl
"""
from __future__ import annotations

import argparse
import glob
import json
from collections import Counter
from pathlib import Path


def load_beqplus(out_dir: Path) -> dict[str, dict]:
    """Concatenate every `beqplus_shard*.jsonl` into {full_name: verdict record}.

    Keying by `full_name` de-duplicates for free: a shard that was re-run (e.g.
    after a SLURM timeout) overwrites its earlier lines instead of double-counting.
    """
    recs: dict[str, dict] = {}
    for fp in sorted(glob.glob(str(out_dir / "beqplus_shard*.jsonl"))):
        with open(fp) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                recs[r["full_name"]] = r
    return recs


def load_cascade(path: Path) -> dict[str, dict]:
    """Load our own verdicts, keyed the same way, for the cross-tab.

    The id field has drifted across trace generations, hence the uuid/full_name/id
    fallback. Missing file -> empty dict -> the cross-tab section is just skipped.
    """
    m: dict[str, dict] = {}
    if not path or not path.exists():
        return m
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            fn = r.get("uuid") or r.get("full_name") or r.get("id")
            if fn:
                m[fn] = r
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="dir with beqplus_shard*.jsonl")
    ap.add_argument("--cascade", default=None, help="merged cascade jsonl (optional)")
    args = ap.parse_args()

    # ── 1. headline rates over every shard we can find ─────────────────────────
    out_dir = Path(args.out)
    bp = load_beqplus(out_dir)
    n = len(bp)
    # BEqL ⊂ BEq+ (stage 1 of the cascade sets both), so n_beql <= n_beqp always.
    # fwd/bwd are the per-direction halves; note fwd and bwd counts are NOT
    # independent of n_beqp - a record counts in both halves iff it is BEq+.
    n_beql = sum(1 for r in bp.values() if r.get("beql"))
    n_beqp = sum(1 for r in bp.values() if r.get("beq_plus"))
    n_fwd = sum(1 for r in bp.values() if r.get("beq_plus_fwd"))
    n_bwd = sum(1 for r in bp.values() if r.get("beq_plus_bwd"))
    n_err = sum(1 for r in bp.values() if r.get("error"))
    err_kinds = Counter(r["error"].split(":")[0] for r in bp.values() if r.get("error"))

    def pct(x):
        return f"{x} / {n} = {100*x/n:.1f}%" if n else "0"

    metrics = {
        "n_records": n,
        "beql_bidirectional": n_beql,
        "beq_plus_bidirectional": n_beqp,
        "beq_plus_fwd_gold_to_teacher": n_fwd,
        "beq_plus_bwd_teacher_to_gold": n_bwd,
        "errors": n_err,
        "error_kinds": dict(err_kinds),
    }

    print(f"\nBEq+ merged: {n} records")
    print(f"  BEqL  (bidirectional exact?):       {pct(n_beql)}")
    print(f"  BEq+  (bidirectional symbolic):      {pct(n_beqp)}")
    print(f"    fwd  gold ⊢ teacher:               {pct(n_fwd)}")
    print(f"    bwd  teacher ⊢ gold:               {pct(n_bwd)}")
    print(f"  errors: {n_err}  {dict(err_kinds)}")

    # ── 2. optional: agreement between BEq+ and our own alignment verdict ──────
    casc = load_cascade(Path(args.cascade)) if args.cascade else {}
    if casc:
        # cross-tab BEq+ vs cascade quality bucket + our aligned flag.
        # bucket_* -> BEq+ rate within each cascade quality bucket;
        # both/ours_only/beqplus_only/neither -> the 2x2 agreement table.
        # Records missing from the cascade file are skipped, so these counts can
        # be over a smaller population than `n` above.
        bucket_tot: Counter = Counter()
        bucket_beqp: Counter = Counter()
        both = ours_only = beqp_only = neither = 0
        for fn, r in bp.items():
            c = casc.get(fn)
            if not c:
                continue
            q = (c.get("cascade") or {}).get("quality") or "?"
            aligned = bool((c.get("alignment") or {}).get("aligned"))
            bucket_tot[q] += 1
            if r.get("beq_plus"):
                bucket_beqp[q] += 1
            bp_eq = bool(r.get("beq_plus"))
            if aligned and bp_eq:
                both += 1
            elif aligned and not bp_eq:
                ours_only += 1
            elif not aligned and bp_eq:
                beqp_only += 1
            else:
                neither += 1
        metrics["vs_cascade"] = {
            "both": both, "ours_only": ours_only,
            "beqplus_only": beqp_only, "neither": neither,
            "beqplus_rate_by_bucket": {
                q: {"beq_plus": bucket_beqp[q], "total": bucket_tot[q]}
                for q in sorted(bucket_tot)
            },
        }
        print("\n  BEq+ vs our cascade `aligned`:")
        print(f"    both={both}  ours_only={ours_only}  beqplus_only={beqp_only}  neither={neither}")
        print("  BEq+ rate inside cascade buckets:")
        for q in sorted(bucket_tot):
            print(f"    {q:24s} {bucket_beqp[q]:5d} / {bucket_tot[q]:<5d}")

    # Written next to the shard files so the metrics travel with the raw verdicts.
    (out_dir / "beqplus_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"\nwrote {out_dir / 'beqplus_metrics.json'}")


if __name__ == "__main__":
    main()
