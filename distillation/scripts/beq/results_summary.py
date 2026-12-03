#!/usr/bin/env python3
"""Assemble `<stem>_results_summary.json` — the headline table for one distilled split.

Folds together the three artefacts a completed split has:
  <stem>_all.jsonl              every attempt (coverage, compile rate, cost)
  <stem>.jsonl                  the high-quality subset that BEq+ scored
  <stem>_beqplus_metrics.json   BEqL / BEq+ counts from merge_beq_plus.py

Rates are reported against three different denominators on purpose:
  _of_scored     BEq+'s own record count (a few HQ records fail to convert)
  _of_compiled   every record whose teacher proof typechecked
  _of_attempted  every record the teacher was actually run on
so a number is never quietly rebased when the split's coverage changes.

Usage:
    python results_summary.py --stem-dir traces/<domain>/LoCoLib \\
        --stem train_number_theory \\
        --source /path/to/datasets_training/LoCoLib/train_number_theory.jsonl \\
        --beqplus-metrics /scratch/.../beqplus_metrics.json
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path


def _usage(rec: dict) -> dict:
    """Per-record token/cost block. Older traces stored it as a repr string."""
    u = rec.get("openrouter_usage") or {}
    if isinstance(u, str):
        try:
            u = json.loads(u.replace("'", '"'))
        except json.JSONDecodeError:
            return {}
    return u if isinstance(u, dict) else {}


def _truthy(v) -> bool:
    """Trace fields round-trip through strings, so "False" must not read as True."""
    if isinstance(v, str):
        return v.strip().lower() == "true"
    return bool(v)


def scan_all(path: Path) -> dict:
    attempted = 0
    cost = 0.0
    completion = 0
    repair_attempted = 0
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        attempted += 1
        u = _usage(rec)
        cost += u.get("cost") or 0.0
        completion += u.get("completion_tokens") or 0
        repair_attempted += _truthy(rec.get("repair_attempted"))
    return {
        "attempted": attempted,
        "cost": cost,
        "completion_tokens_mean": completion // attempted if attempted else 0,
        "repair_attempted_count": repair_attempted,
    }


def count_lines(path: Path) -> int:
    return sum(1 for line in path.read_text().splitlines() if line.strip())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stem-dir", required=True, help="dir holding <stem>.jsonl / <stem>_all.jsonl")
    ap.add_argument("--stem", required=True, help="e.g. train_number_theory")
    ap.add_argument("--source", required=True, help="source dataset jsonl (for coverage denominator)")
    ap.add_argument("--beqplus-metrics", required=True, help="beqplus_metrics.json from merge_beq_plus.py")
    ap.add_argument("--dataset-label", default=None, help="override the `dataset` field")
    ap.add_argument("--teacher", default="claude_cli opus (Claude Opus 5)")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--notes", default="")
    ap.add_argument("--out", default=None, help="default: <stem-dir>/<stem>_results_summary.json")
    args = ap.parse_args()

    stem_dir = Path(args.stem_dir)
    hq_path = stem_dir / f"{args.stem}.jsonl"
    all_path = stem_dir / f"{args.stem}_all.jsonl"

    a = scan_all(all_path)
    compiles = count_lines(hq_path)
    total_rows = count_lines(Path(args.source))
    bp = json.loads(Path(args.beqplus_metrics).read_text())

    scored = bp["n_records"]
    beql = bp["beql_bidirectional"]
    beqp = bp["beq_plus_bidirectional"]

    def rate(num: int, den: int) -> float:
        return round(num / den, 4) if den else 0.0

    summary = {
        "dataset": args.dataset_label or f"LoCoLib/{args.stem}",
        "teacher": args.teacher,
        "effort": args.effort,
        "fewshot_in_system": True,
        "repair": True,
        "dataset_total_rows": total_rows,
        "attempted": a["attempted"],
        "coverage_of_dataset": rate(a["attempted"], total_rows),
        "compiles_pass1": compiles,
        "compile_rate_of_attempted": rate(compiles, a["attempted"]),
        "repair_attempted_count": a["repair_attempted_count"],
        "beq_scored_subset": scored,
        "beql_bidirectional": beql,
        "beql_rate_of_scored": rate(beql, scored),
        "beq_plus_bidirectional": beqp,
        "beq_plus_rate_of_scored": rate(beqp, scored),
        "beq_plus_rate_of_compiled": rate(beqp, compiles),
        "beq_plus_rate_of_attempted": rate(beqp, a["attempted"]),
        "beq_plus_fwd_gold_to_teacher": bp.get("beq_plus_fwd_gold_to_teacher"),
        "beq_plus_bwd_teacher_to_gold": bp.get("beq_plus_bwd_teacher_to_gold"),
        "beq_plus_errors": bp.get("errors", 0),
        "cost_usd_total": round(a["cost"], 2),
        "cost_usd_per_example": round(a["cost"] / a["attempted"], 4) if a["attempted"] else 0.0,
        "completion_tokens_mean": a["completion_tokens_mean"],
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "notes": args.notes,
    }

    out = Path(args.out) if args.out else stem_dir / f"{args.stem}_results_summary.json"
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
