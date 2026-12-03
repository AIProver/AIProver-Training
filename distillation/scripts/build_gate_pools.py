#!/usr/bin/env python3
"""Build the two size-matched SFT pools for the semantic-gate experiment.

WHY
---
The published 8,389-row training pool was gated on compile + chain-of-thought
presence only -- `validate_training_pair` contains no BEq+ term. So the downstream
experiment never tested the paper's own thesis, that semantic gating produces
better training data. This builds the missing control.

    Arm A (compile-gated) : passes validate_training_pair(require_cot=False)
    Arm B (BEq+-gated)    : Arm A AND the teacher statement is BEq+-equivalent to gold

Arm A is then subsampled to |Arm B| so the two differ ONLY in the gate, not in data
volume -- the matched-size control the review asks for and that the previous
8,389-vs-6,421 comparison lacked.

Targets are Lean output only: the teacher `<think>` block is stripped and its
absence asserted, so nothing downstream trains on reasoning traces.

No GPU. Reads the distilled corpus and the BEq+ sidecars; writes JSONL.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from utils.verifier import validate_training_pair  # noqa: E402

THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)


def strip_think(text: str) -> str:
    """Remove any <think> block. Targets must be Lean only."""
    return THINK_RE.sub("", text or "").strip()


def load_beq(stage_dir: Path) -> dict[str, bool]:
    """uuid -> BEq+ verdict. Errored rows are omitted, not coerced to False:
    an unscored row is not evidence of inequivalence."""
    out: dict[str, bool] = {}
    for f in sorted(stage_dir.glob("*_beqplus.jsonl")):
        for line in f.read_text().splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            if not d.get("error"):
                out[d["full_name"]] = bool(d.get("beq_plus"))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus",
                    default="../data/distilled/mathlib_opus5")
    ap.add_argument("--out-dir", default="../data/distilled/gate_pools")
    ap.add_argument("--seed", type=int, default=20260904)
    ap.add_argument("--require-cot", action="store_true",
                    help="keep the published CoT requirement (default: off, "
                         "because targets are now Lean-only)")
    args = ap.parse_args()

    corpus = Path(args.corpus)
    beq = load_beq(corpus / "stages")
    print(f"BEq+ verdicts loaded: {len(beq)}")

    arm_a: list[dict] = []
    reasons = Counter()
    no_verdict = 0

    for f in sorted((corpus / "all_attempts").glob("*_all.jsonl")):
        domain = f.stem.replace("train_", "").replace("_all", "")
        for line in f.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            to = r.get("teacher_output") or {}
            ok, reason = validate_training_pair(
                formal_proof=to.get("formal_proof", ""),
                chain_of_thought=to.get("chain_of_thought", ""),
                informal_theorem=r.get("informal_theorem", ""),
                verify=r.get("teacher_typecheck") or {},
                require_cot=args.require_cot,
            )
            reasons[reason] += 1
            if not ok:
                continue
            uid = r.get("uuid")
            rec = {
                "uuid": uid,
                "domain": domain,
                "informal_theorem": r.get("informal_theorem", ""),
                "informal_proof": r.get("informal_proof", ""),
                "informal_pair": r.get("informal_pair", ""),
                "gold_standard_formal_theorem": r.get("gold_standard_formal_theorem", ""),
                # Lean only. No reasoning trace reaches the target.
                "target": strip_think(to.get("formal_proof", "")),
                "beq_plus": beq.get(uid),
            }
            arm_a.append(rec)
            if uid not in beq:
                no_verdict += 1

    arm_b = [r for r in arm_a if r["beq_plus"] is True]

    print("\nvalidate_training_pair outcomes:")
    for k, v in reasons.most_common():
        print(f"  {k:<22}{v}")
    print(f"\nArm A (compile-gated) : {len(arm_a)}")
    print(f"Arm B (BEq+-gated)    : {len(arm_b)}"
          f"   retention {100*len(arm_b)/max(len(arm_a),1):.1f}%")
    if no_verdict:
        print(f"  ({no_verdict} Arm A rows have no BEq+ verdict; excluded from Arm B)")

    # ── match on volume ──────────────────────────────────────────────────────
    n = len(arm_b)
    rng = random.Random(args.seed)
    arm_a_matched = arm_a[:]
    rng.shuffle(arm_a_matched)
    arm_a_matched = arm_a_matched[:n]

    # ── assertions: the arms must differ only in the gate ────────────────────
    for name, pool in (("armA", arm_a_matched), ("armB", arm_b)):
        leaked = [r["uuid"] for r in pool if "<think>" in r["target"].lower()]
        assert not leaked, f"{name}: <think> survived in {len(leaked)} targets"
        empty = [r["uuid"] for r in pool if not r["target"].strip()]
        assert not empty, f"{name}: {len(empty)} empty targets"
    assert len(arm_a_matched) == len(arm_b) == n, "arms not size-matched"
    assert all(r["beq_plus"] is True for r in arm_b), "Arm B contains non-BEq+ rows"

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, pool in (("armA_compile_gated", arm_a_matched),
                       ("armB_beq_gated", arm_b)):
        p = out / f"{name}_n{n}.jsonl"
        p.write_text("".join(json.dumps(r) + "\n" for r in pool))
        doms = Counter(r["domain"] for r in pool)
        print(f"\nwrote {p}  ({len(pool)} rows)")
        for d, c in sorted(doms.items()):
            print(f"    {d:<24}{c}")

    # full (unmatched) Arm A too, so the volume effect can be separated from the
    # gate effect if a third arm is ever wanted
    p = out / f"armA_compile_gated_FULL_n{len(arm_a)}.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in arm_a))
    print(f"\nwrote {p}  ({len(arm_a)} rows, unmatched)")

    (out / "manifest.json").write_text(json.dumps({
        "corpus": str(corpus),
        "seed": args.seed,
        "require_cot": args.require_cot,
        "arm_a_full": len(arm_a),
        "arm_b": len(arm_b),
        "matched_n": n,
        "retention_pct": round(100 * len(arm_b) / max(len(arm_a), 1), 2),
        "reject_reasons": dict(reasons),
        "rows_without_beq_verdict": no_verdict,
    }, indent=2))
    print(f"wrote {out/'manifest.json'}")


if __name__ == "__main__":
    main()
