#!/usr/bin/env python3
"""Audit (and optionally repair) a distilled dataset for usable training pairs.

Applies the same gate the live pipeline uses -- utils.verifier.validate_training_pair
-- to every record in each <stem>_all.jsonl under a directory, so an already
distilled dataset is held to the identical standard as a fresh run.

    # report only
    python3 scripts/audit_training_pairs.py --dir ../data/distilled/mathlib_opus5

    # rewrite <stem>.jsonl to the gated set and annotate <stem>_all.jsonl
    python3 scripts/audit_training_pairs.py --dir <dir> --apply

Records are never deleted: <stem>_all.jsonl keeps every row, annotated with
is_high_quality / hq_reject_reason / cot_present. Only <stem>.jsonl -- the file
meant for training -- is narrowed to rows that pass.
"""
import argparse, json, collections, datetime, os, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "utils"))
from utils.dataset_layout import dataset_root, find_all_attempt_files, out_path
from utils.verifier import validate_training_pair


def audit_file(root: Path, all_path: Path, require_cot: bool, apply: bool) -> dict:
    stem = all_path.name[:-len("_all.jsonl")]
    # `all_path` sits in `all_attempts/`, so its parent is not the dataset root
    # the training file belongs in -- ask the layout, don't assume a sibling.
    hq_path = out_path(root, f"{stem}.jsonl")
    counts = collections.Counter()
    reasons = collections.Counter()
    out_all, out_hq = [], []

    for line in open(all_path):
        line = line.strip()
        if not line:
            continue
        d = json.loads(line)
        counts["records"] += 1
        to = d.get("teacher_output") or {}
        cot = (to.get("chain_of_thought") or "").strip()
        ok, reason = validate_training_pair(
            formal_proof=to.get("formal_proof") or "",
            chain_of_thought=cot,
            informal_theorem=(d.get("informal_theorem") or "") or (d.get("informal_pair") or ""),
            verify=d.get("teacher_typecheck") or {},
            require_cot=require_cot,
        )
        counts["usable"] += ok
        if not ok:
            reasons[reason] += 1
        if bool((d.get("teacher_typecheck") or {}).get("valid")):
            counts["compiles"] += 1
        d["cot_present"] = bool(cot)
        d["is_high_quality"] = ok
        d["hq_reject_reason"] = reason
        d["require_cot"] = require_cot
        out_all.append(d)
        if ok:
            out_hq.append(d)

    prior_hq = sum(1 for _ in open(hq_path)) if hq_path.exists() else None
    if apply:
        for path, rows in ((all_path, out_all), (hq_path, out_hq)):
            tmp = path.with_suffix(".audit_tmp")
            with open(tmp, "w") as f:
                for d in rows:
                    f.write(json.dumps(d) + "\n")
            tmp.replace(path)

    return {"stem": stem, "records": counts["records"], "compiles": counts["compiles"],
            "usable": counts["usable"], "prior_hq_file_rows": prior_hq,
            "removed_from_hq": (prior_hq - counts["usable"]) if prior_hq is not None else None,
            "reject_reasons": dict(reasons.most_common())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--apply", action="store_true", help="rewrite files (default: report only)")
    ap.add_argument("--no-require-cot", action="store_true")
    args = ap.parse_args()

    root = dataset_root(Path(args.dir).resolve())
    files = find_all_attempt_files(root)
    if not files:
        print(f"no *_all.jsonl under {root}")
        return 1

    require_cot = not args.no_require_cot
    results = [audit_file(root, f, require_cot, args.apply) for f in files]
    tot = collections.Counter()
    print(f"{'stem':<32}{'records':>9}{'compiles':>10}{'usable':>9}{'was':>8}{'removed':>9}")
    for r in results:
        print(f"{r['stem']:<32}{r['records']:>9}{r['compiles']:>10}{r['usable']:>9}"
              f"{r['prior_hq_file_rows'] if r['prior_hq_file_rows'] is not None else '-':>8}"
              f"{r['removed_from_hq'] if r['removed_from_hq'] is not None else '-':>9}")
        for k in ("records", "compiles", "usable"):
            tot[k] += r[k]
        for k, v in r["reject_reasons"].items():
            tot[f"reason:{k}"] += v
    print(f"{'TOTAL':<32}{tot['records']:>9}{tot['compiles']:>10}{tot['usable']:>9}")
    print("\nreject reasons:", {k[7:]: v for k, v in tot.items() if k.startswith("reason:")})

    report = {"directory": str(root), "require_cot": require_cot, "applied": args.apply,
              "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "per_file": results,
              "totals": {k: v for k, v in tot.items()}}
    out = root / "training_pair_audit.json"
    json.dump(report, open(out, "w"), indent=2)
    print(f"\nreport -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
