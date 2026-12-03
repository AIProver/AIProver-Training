#!/usr/bin/env python3
"""Convert our cascade records into the exact input schema BEq (beq_basic) expects.

BEq compares two *statements*: a ground-truth `thm_P` and a prediction `thm_Q`,
each `sorry`'d, and asks whether each is provable from the other (bidirectional).
We map:  P = gold theorem,  Q = teacher's STATEMENT (extracted from its proof).
So BEq's QP (prove gold from teacher-stmt) ≈ our forward `aligned`, and BEq
`equiv` (both directions) ≈ our `direction=equivalent`. BEq never sees the
teacher's actual proof — that is exactly the difference under test.

Writes, sharded for a SLURM array:
  <out>/dataset/mome_shard{i}/benchmark.jsonl   ground-truth samples
  <out>/dataset/mome_shard{i}/library.jsonl     premises (empty; unused by basic)
  <out>/work_shard{i}/autoformalization.json    predictions keyed by full_name

Only records whose teacher proof compiled (all of ours) and whose gold+teacher
statements both parse are emitted.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from utils.alignment import parse_gold, _split_imports  # noqa: E402


def gold_header(imports: list[str], context: str) -> str:
    """Imports + open/namespace/variable context — run once to init the REPL env.

    `maxRecDepth` is bumped because our research-level Mathlib statements elaborate
    deeper than BEq's ProofNet headers and otherwise hit a stack limit *during
    elaboration* (a spurious crash, not a real inequivalence). Heartbeats are left
    at the Lean default so `exact?`'s search power is unchanged (faithful to BEq).
    """
    lines = ["import Mathlib", "set_option maxRecDepth 10000"]
    for imp in imports:
        if imp != "import Mathlib" and imp not in lines:
            lines.append(imp)
    hdr = "\n".join(lines)
    if context.strip():
        hdr += "\n" + context.strip()
    return hdr + "\n"


def build(records: list[dict]) -> list[dict]:
    """Return list of {sample, pred} for records that convert cleanly."""
    out = []
    for rec in records:
        gold = rec.get("gold_standard_formal_theorem", "") or ""
        teacher = ((rec.get("teacher_output") or {}).get("formal_proof") or "")
        gp = parse_gold(gold)
        tp = parse_gold(teacher)
        if gp is None or tp is None:
            continue
        # BEq renames `theorem {problem_name}` -> `theorem thm_P`; give it a clean name.
        problem_name = "thm_gold"
        header = gold_header(gp["imports"], gp["context"])
        formal_stmt = f"theorem {problem_name} {gp['binders_type']} :=\nsorry"
        pred_stmt = f"theorem thm_Q {tp['binders_type']} := by sorry"
        sample = {
            "full_name": rec.get("uuid"),
            "source": rec.get("domain", "mome"),
            "problem_name": problem_name,
            "formal_stmt": formal_stmt,
            "header": header,
            "informal_stmt": "",
            "proof_state": "",
            "mathlib_dependencies": [],
            "hard_dependencies": [],
        }
        pred = {"formal_stmt_pred": pred_stmt, "typecheck_result": {"is_success": True}}
        out.append({"sample": sample, "pred": pred})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="all_cascade2.jsonl")
    ap.add_argument("--out", required=True, help="BEq eval root")
    ap.add_argument("--num-shards", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None, help="cap records (pilot)")
    args = ap.parse_args()

    records = [json.loads(l) for l in Path(args.input).read_text().splitlines() if l.strip()]
    if args.limit:
        records = records[: args.limit]
    built = build(records)
    print(f"converted {len(built)}/{len(records)} records")

    out = Path(args.out)
    n = args.num_shards
    shards = [built[i::n] for i in range(n)]
    for i, shard in enumerate(shards):
        ds = out / "dataset" / f"mome_shard{i}"
        wk = out / f"work_shard{i}"
        ds.mkdir(parents=True, exist_ok=True)
        wk.mkdir(parents=True, exist_ok=True)
        with open(ds / "benchmark.jsonl", "w") as f:
            for b in shard:
                f.write(json.dumps(b["sample"]) + "\n")
        (ds / "library.jsonl").write_text("")  # premises unused by basic BEq
        autoform = {b["sample"]["full_name"]: [b["pred"]] for b in shard}
        with open(wk / "autoformalization.json", "w") as f:
            json.dump(autoform, f)
    print(f"wrote {n} shards under {out}")


if __name__ == "__main__":
    main()
