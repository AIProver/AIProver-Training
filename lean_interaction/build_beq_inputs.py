#!/usr/bin/env python3
"""BEq+ pipeline — STEP 1 of 3: BUILD the inputs.

    build_beq_inputs.py  ->  run_beq_plus.py  ->  merge_beq_plus.py
       (this file)            (per-shard eval)     (rates + cross-tab)

  1. BUILD (here)  Convert our cascade/distillation records into the exact on-disk
                   schema the published BEq harness expects, pre-split into N
                   shards so a SLURM array can evaluate them in parallel.
  2. RUN           `run_beq_plus.py --shard i` reads shard i and runs the authors'
                   symbolic tactic cascade in Lean -> `beqplus_shard{i}.jsonl`.
  3. MERGE         `merge_beq_plus.py` concatenates the shard files into headline
                   BEqL / BEq+ rates and cross-tabs them against our own verdicts.

Steps 2 and 3 read only what this step writes, so the *comparison set* is frozen
here: BEq, BEq+ and our cascade all end up scored on the identical pair list.

WHAT THIS STEP DOES
-------------------
BEq compares two *statements*: a ground-truth `thm_P` and a prediction `thm_Q`,
each `sorry`'d, and asks whether each is provable from the other (bidirectional).
We map:  P = gold theorem,  Q = teacher's STATEMENT (extracted from its proof).
So BEq's QP (prove gold from teacher-stmt) ~= our forward `aligned`, and BEq
`equiv` (both directions) ~= our `direction=equivalent`. BEq never sees the
teacher's actual proof - that is exactly the difference under test.

Writes, sharded for a SLURM array:
  <out>/dataset/mome_shard{i}/benchmark.jsonl   ground-truth samples (thm_P side)
  <out>/dataset/mome_shard{i}/library.jsonl     premises (empty; unused by basic)
  <out>/work_shard{i}/autoformalization.json    predictions keyed by full_name

Only records whose teacher proof compiled (all of ours) and whose gold+teacher
statements both parse are emitted; anything else is dropped here rather than
failing later inside Lean.

Typical invocation (step 1 of the README recipe):
  python scripts/beq/build_beq_inputs.py \
      --input traces/claude_opus/LoCoLib/train_number_theory.jsonl \
      --out /scratch/.../beq_root --num-shards 16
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
    """Return list of {sample, pred} for records that convert cleanly.

    One cascade record -> one BEq pair:
      `sample` is the gold side (thm_P) that lands in benchmark.jsonl,
      `pred`   is the teacher side (thm_Q) that lands in autoformalization.json.
    Records we cannot parse on either side are silently skipped, so `len(out)`
    vs `len(records)` is the conversion rate printed by main().
    """
    out = []
    for rec in records:
        gold = rec.get("gold_standard_formal_theorem", "") or ""
        # We take the teacher's *proof* but keep only its statement: `parse_gold`
        # splits imports / context / binders+type, discarding the proof body.
        teacher = ((rec.get("teacher_output") or {}).get("formal_proof") or "")
        gp = parse_gold(gold)
        tp = parse_gold(teacher)
        if gp is None or tp is None:
            continue  # unparseable statement on either side -> not a comparable pair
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
        # `is_success` is hard-coded True: every teacher proof in our traces already
        # compiled under the kernel, so the typecheck stage BEq would run is moot.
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

    # Round-robin (stride) sharding, not contiguous blocks: records arrive grouped
    # by domain/difficulty, so striding keeps every shard's runtime comparable and
    # stops one SLURM array task from inheriting all the hard theorems.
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
        # BEq keys predictions by `full_name` and expects a *list* per key (it
        # supports k samples per problem); we always emit exactly one.
        autoform = {b["sample"]["full_name"]: [b["pred"]] for b in shard}
        with open(wk / "autoformalization.json", "w") as f:
            json.dump(autoform, f)
    print(f"wrote {n} shards under {out}")


if __name__ == "__main__":
    main()
