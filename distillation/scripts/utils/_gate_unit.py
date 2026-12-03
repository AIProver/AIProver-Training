#!/usr/bin/env python3
"""Correctness tests for the reference-free statement gate.

Run: .venv/bin/python scripts/utils/_gate_unit.py

The gate is one-sided, so the two error classes are not symmetric:

  * A **false positive** (flagging a substantive statement as degenerate) silently
    deletes good training data and corrupts the headline number. This is a bug.
  * A false negative (missing junk) only weakens the bound, which the metric already
    admits by construction.

So the negative controls below matter more than the positive ones, and the
`aux_lemma_not_trivial` case is the single most important test in the file: it is the
reason `parse_main_statement` drops preceding proof-carrying blocks instead of reusing
`parse_gold`. Without that, an `@[simp]` aux lemma stays in scope and `simp` closes the
main goal, reporting a substantive theorem as trivial.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from utils.statement_gate import StatementGate, grounding, parse_main_statement  # noqa: E402

MATHLIB = ROOT / "repos" / "mathlib4"


def rec(proof: str) -> dict:
    return {"teacher_output": {"formal_proof": proof}}


# (name, proof, expected_verdict_or_None_to_report_only, note)
CASES = [
    # ── positive: must be certified degenerate ──────────────────────────────
    ("true_trivial", """import Mathlib
theorem foo : True := by trivial
""", "trivial_statement", "the literal degenerate case from the pilot (20 rows)"),

    ("simp_closable", """import Mathlib
open Set
theorem image_singleton {a : Type _} (f : a -> a) (A : Set a) (x : a) (hA : A = {x}) :
    f '' A = {f x} := by
  subst hA
  simp
""", "trivial_statement", "verbatim from a real compiled Mizar row; NL was about constructor signatures"),

    ("vacuous_hyp", """import Mathlib
theorem v (n : Nat) (h : n < 0) : n = 5 := by omega
""", "vacuous_statement", "premises contradictory in Nat; holds ex falso"),

    ("false_claim", """import Mathlib
theorem f (n : Nat) : n + 1 = n := by sorry
""", "false_statement", "plausible should produce a counterexample"),

    # ── negative controls: must SURVIVE ─────────────────────────────────────
    ("gauss_sum_survives", """import Mathlib
theorem g (n : Nat) : 2 * (Finset.range (n+1)).sum id = n * (n+1) := by sorry
""", "survives", "true, substantive, not automation-closable"),

    # The aux lemma must do work `rfl` cannot, or the test proves nothing: an earlier
    # draft used `weight n = n * n` over `def weight n := n * n`, which is true by
    # definitional unfolding and so is *correctly* trivial with or without the lemma.
    ("aux_lemma_not_trivial", """import Mathlib
def countUp : Nat -> Nat
  | 0 => 0
  | (n+1) => countUp n + 1

lemma countUp_aux (n : Nat) : countUp n = n := by
  induction n with
  | zero => rfl
  | succ k ih => simp [countUp, ih]

theorem main_result (n : Nat) : countUp n = n := by simp [countUp_aux]
""", "survives", "CRITICAL: needs induction; only the dropped aux lemma makes it closable"),

    # ── grounding descriptor (syntactic, not a certificate) ─────────────────
    ("local_structure", """import Mathlib
structure Loop where
  carrier : Type
  op : carrier -> carrier -> carrier

theorem l (L : Loop) (a : L.carrier) : L.op a a = L.op a a := by rfl
""", None, "invented-structure pattern; expect ungrounded=True"),
]


def main() -> int:
    gate = StatementGate(MATHLIB, timeout=180)
    failures, reported = [], []
    for name, proof, expected, note in CASES:
        parsed = parse_main_statement(proof)
        if parsed is None:
            failures.append(f"{name}: parse_main_statement returned None")
            continue
        res = gate.check(rec(proof))
        got = res["verdict"]
        gr = grounding(parsed)
        tag = "     " if expected is None else ("PASS " if got == expected else "FAIL ")
        if expected is not None and got != expected:
            failures.append(f"{name}: expected {expected}, got {got} — {note}\n"
                            f"       evidence: {res['evidence'][:200]}")
        print(f"[{tag}] {name:22s} verdict={got:18s} target={res['statement_name']} "
              f"ungrounded={gr['ungrounded']} local={gr['local_defs_used']}")
        reported.append((name, got))

    # Grounding assertions (syntactic, no Lean needed).
    ls = parse_main_statement(CASES[-1][1])
    if not grounding(ls)["ungrounded"]:
        failures.append("local_structure: expected ungrounded=True")
    gs = parse_main_statement(CASES[4][1])
    if grounding(gs)["ungrounded"]:
        failures.append("gauss_sum_survives: expected ungrounded=False")

    print()
    if failures:
        print(f"{len(failures)} FAILURE(S):")
        for f in failures:
            print("  - " + f)
        return 1
    print("ALL GATE TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
