#!/usr/bin/env python3
"""Judge-only yield report for the unlabeled (Mizar) split.

The pipeline this reports on is: teacher generates -> Lean compiles -> an LLM judge
decides whether the Lean statement faithfully formalizes the informalized English.
Rows the judge marks `Aligned` are kept.

What this measures, and what it does not: the judge scores **faithfulness** to the
natural-language statement. It does not score whether a row carries any learning
signal, and the two come apart on this corpus — a statement can faithfully formalize a
claim that is trivially true, and roughly half of such rows are accepted here. The
judge also sees only LLM-informalized English, so an informalization error is invisible
to it and can present as either verdict.

Unlike a compiler check this is a learned heuristic with no certificate, so the numbers
below are estimates, not bounds.

Usage:
    python scripts/judge_report.py --dir <mizar dir> \
        --stems train_number_theory train_foundations_logic train_algebraic_structures
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils.dataset_layout import dataset_root, resolve  # noqa: E402

JUDGES = {"formalrx": ("Aligned", "Misaligned"), "roundtrip": ("same", "different")}


def _load(path: Path | None) -> list[dict]:
    if path is None or not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--stems", nargs="+", required=True,
                    help="domain stems WITHOUT the _all suffix")
    ap.add_argument("--out-prefix", default="mizar_judge")
    args = ap.parse_args()
    # Artifacts may sit flat or under stages/ + all_attempts/; `resolve` finds
    # either, so a report run against a published directory does not silently
    # come back empty just because the files were filed into subdirectories.
    d = dataset_root(Path(args.dir).resolve())

    report = {"timestamp_utc": datetime.now(timezone.utc).isoformat(),
              "stems": args.stems, "judges": {}}
    md = ["| Judge | Domain | Compiled | Judged | Parse fail | Accepted | Accept rate |",
          "|---|---|---:|---:|---:|---:|---:|"]

    for field, (accept, _rej) in JUDGES.items():
        per_domain, tot = {}, Counter()
        for stem in args.stems:
            rows = _load(resolve(d, f"{stem}_{field}.jsonl"))
            if not rows:
                continue
            compiled = len([r for r in _load(resolve(d, f"{stem}_all.jsonl"))
                            if (r.get("teacher_typecheck") or {}).get("valid")])
            verdicts = [(r.get(field) or {}).get("verdict") for r in rows]
            parsed = [v for v in verdicts if v is not None]
            acc = sum(1 for v in parsed if v == accept)
            per_domain[stem] = {
                "compiled": compiled, "judged": len(rows),
                "parse_failures": len(verdicts) - len(parsed),
                "accepted": acc,
                "accept_rate": round(acc / len(parsed), 6) if parsed else None,
                "verdict_counts": dict(Counter(verdicts).most_common()),
            }
            tot["compiled"] += compiled
            tot["judged"] += len(rows)
            tot["parse_failures"] += len(verdicts) - len(parsed)
            tot["accepted"] += acc
            tot["parsed"] += len(parsed)
            md.append(f"| {field} | {stem} | {compiled} | {len(rows)} | "
                      f"{len(verdicts)-len(parsed)} | {acc} | "
                      f"{acc/len(parsed):.1%} |" if parsed else
                      f"| {field} | {stem} | {compiled} | {len(rows)} | "
                      f"{len(verdicts)-len(parsed)} | {acc} | — |")
        if not per_domain:
            report["judges"][field] = {"status": "not run"}
            md.append(f"| {field} | — | — | — | — | — | not run |")
            continue
        report["judges"][field] = {
            "per_domain": per_domain,
            "total": {**dict(tot),
                      "accept_rate": round(tot["accepted"] / max(1, tot["parsed"]), 6)},
            "note": ("Learned heuristic, no certificate. Scores faithfulness to the "
                     "informalized English, not whether the row carries learning "
                     "signal; cannot see informalization error."),
        }
        md.append(f"| **{field}** | **TOTAL** | **{tot['compiled']}** | "
                  f"**{tot['judged']}** | **{tot['parse_failures']}** | "
                  f"**{tot['accepted']}** | "
                  f"**{tot['accepted']/max(1,tot['parsed']):.1%}** |")

    (d / f"{args.out_prefix}_summary.json").write_text(json.dumps(report, indent=2))
    (d / f"{args.out_prefix}_table.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\nwrote {d / (args.out_prefix + '_summary.json')}")
    print(f"wrote {d / (args.out_prefix + '_table.md')}")


if __name__ == "__main__":
    main()
