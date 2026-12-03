#!/usr/bin/env python3
"""Fold the v2 Mizar distillation runs into the main corpus, best-of-both per row.

The v2 directories are fresh generations, not re-verifications: across the 528
algebraic rows whose verdict changed, zero share proof text with the existing
run. So the two runs are independent samples of the same teacher on the same
problems, and large-scale generation samples repeatedly rather than once.
Per problem we therefore keep whichever attempt succeeded.

Selection rule, applied per uuid:
  1. prefer a record whose proof compiles over one that does not
  2. among compiling records, prefer one that carries a chain-of-thought
  3. otherwise keep the existing record

This is a best-of-2 corpus and must be described as such -- it is not a
single-attempt compile rate.

Writes a timestamped backup of every file it touches before modifying anything.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

CUR = Path("../data/distilled/mizar_dsv4flash/all_attempts")
V2 = {
    "train_algebraic_structures":
        Path("traces/deepseek_v4_flash_algebraic_v2/filtered/teacher_traces_all.jsonl"),
    "train_number_theory":
        Path("traces/deepseek_v4_flash_number_theory_v2/filtered_logic_numtheory/"
             "train_number_theory_unlabelled_filtered_all.jsonl"),
}


def load(p: Path) -> dict[str, dict]:
    out = {}
    for line in p.read_text().splitlines():
        if line.strip():
            d = json.loads(line)
            out[d["uuid"]] = d
    return out


def valid(d: dict) -> bool:
    return bool((d.get("teacher_typecheck") or {}).get("valid"))


def has_cot(d: dict) -> bool:
    return bool((d.get("teacher_output") or {}).get("chain_of_thought"))


def pick(a: dict | None, b: dict | None) -> dict:
    """Best of the two attempts for one problem."""
    if a is None:
        return b
    if b is None:
        return a
    if valid(a) != valid(b):
        return a if valid(a) else b
    if valid(a) and has_cot(a) != has_cot(b):
        return a if has_cot(a) else b
    return a          # tie: keep the existing record, so the merge is stable


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    stamp = time.strftime("%Y%m%d_%H%M%S")
    print(f"{'domain':<26}{'before':>9}{'ok':>7}{'after':>9}{'ok':>7}{'first':>7}{'rep':>6}")
    tot_n = tot_v = 0

    for dom, v2p in V2.items():
        cur_p = CUR / f"{dom}_all.jsonl"
        cur, v2 = load(cur_p), load(v2p)
        before_n, before_v = len(cur), sum(valid(d) for d in cur.values())

        merged = {}
        for k in set(cur) | set(v2):
            merged[k] = pick(cur.get(k), v2.get(k))

        after_n = len(merged)
        after_v = sum(valid(d) for d in merged.values())
        first = sum(1 for d in merged.values()
                    if valid(d) and not d.get("repair_success"))
        rep = after_v - first
        print(f"  {dom.replace('train_',''):<24}{before_n:>9}{before_v:>7}"
              f"{after_n:>9}{after_v:>7}{first:>7}{rep:>6}")
        tot_n += after_n
        tot_v += after_v

        if not args.dry_run:
            bak = cur_p.with_suffix(f".jsonl.bak_{stamp}")
            shutil.copy2(cur_p, bak)
            with cur_p.open("w") as fh:
                for k in sorted(merged):
                    fh.write(json.dumps(merged[k]) + "\n")

    # domains not touched by v2
    for other in CUR.glob("*_all.jsonl"):
        if other.stem.replace("_all", "") in V2:
            continue
        d = load(other)
        n, v = len(d), sum(valid(x) for x in d.values())
        print(f"  {other.stem.replace('train_','').replace('_all',''):<24}"
              f"{n:>9}{v:>7}{n:>9}{v:>7}{'':>7}{'':>6}  (unchanged)")
        tot_n += n
        tot_v += v

    print(f"\n  TOTAL {tot_n} rows, {tot_v} compiling = {100*tot_v/tot_n:.2f}%")
    if args.dry_run:
        print("  [dry-run: nothing written]")
    else:
        print(f"  backups written with suffix .bak_{stamp}")


if __name__ == "__main__":
    main()
