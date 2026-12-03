#!/usr/bin/env python3
"""Regression test for the autoformalization training-pair gate.

Run: python3 scripts/utils/_training_pair_unit.py

Guards the invariant that a high-quality record is a real (natural language ->
Lean theorem + proof) pair. Two defects motivated this test, both found
2026-08-31 in the Mizar/DeepSeek-V4-Flash run:
  * 2,932 records (39.4% of the then-"valid" set) compiled clean while
    declaring no theorem at all -- imports, `variable` lines, a bare
    `class`/`def`, or comments only.
  * 698 records reached the high-quality split without a chain-of-thought,
    because the pipeline's CoT verdict was never persisted and the merge step
    silently fell back to "did it compile".
LoCoLib_V2 carried 2 more, both `alias`/`def` re-exports of existing Mathlib
theorems -- they compile, prove nothing new, and the declaration check rejects
them.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.verifier import (
    PantographVerifier as V,
    validate_training_pair,
    _all_declarations_vacuous,
    declared_axioms,
)

OK = {"valid": True}
BAD = {"valid": False}

DECL_CASES = [
    ("import Mathlib\nopen Set", False),
    ("variable (R : Type u) [CommRing R]", False),
    ("class Loop (L : Type u) extends Mul L where\n  d : L", False),
    ("-- theorem foo : True\nimport Mathlib", False),
    ("/- a theorem about x -/\nimport Mathlib", False),
    ("alias stepAux_write_enc := Turing.TM1to1.stepAux_write", False),
    ("def tr' := @Turing.TM2to1.tr_respects_aux2", False),
    ("import Mathlib\ntheorem foo : True := by trivial", True),
    ("@[simp]\nprivate theorem bar : True := by trivial", True),
    ("import Mathlib\nlemma baz : 1 = 1 := rfl", True),
    ("noncomputable def f := 1\nexample : True := trivial", True),
]

# A `... : True` file compiles and declares a theorem but proves nothing about
# the informal input; the teacher emits these verbatim when it judges a Mizar
# row unformalizable (2 of 14 accepted number_theory records on 2026-08-31).
VACUOUS_CASES = [
    ("theorem incomplete_input : True := by trivial", True),
    ("theorem placeholder : True := trivial", True),
    ("theorem foo (x : Nat) : True := by trivial", True),          # binders precede conclusion
    ("import Mathlib\ntheorem p : True := trivial", True),
    ("theorem real : 1 = 1 := rfl", False),
    ("theorem a : True := trivial\ntheorem b : 2 = 2 := rfl", False),  # mixed: keep
    ("import Mathlib\nopen Set", False),                            # no decl at all
]

# A teacher-declared `axiom` postulates the vocabulary the row was asked to
# formalize, and often the claim itself. 74 Mizar rows reached the high-quality
# split this way on 2026-09-03, 58 of them citing one of their own axioms in the
# proof. Comment-only mentions must not trip the check.
AXIOM_CASES = [
    ("axiom Foo : Type", ["Foo"]),
    ("import Mathlib\naxiom Gate : Type\naxiom and2 : Gate", ["Gate", "and2"]),
    ("axiom innerVertices_eq (x : V) : f x = g x", ["innerVertices_eq"]),
    ("-- axiom Foo : Type", []),
    ("/- axiom Foo : Type -/", []),
    ("theorem t : 1 = 1 := rfl", []),
    ("def axiomatic := 1", []),            # `axiom` only as a name prefix
]

GATE_CASES = [
    (dict(formal_proof="import Mathlib\ntheorem t : 1 = 1 := rfl",
          chain_of_thought="reasoning", informal_theorem="NL", verify=OK,
          require_cot=True), (True, "ok")),
    (dict(formal_proof="import Mathlib\nopen Set", chain_of_thought="r",
          informal_theorem="NL", verify=OK, require_cot=True), (False, "no_theorem")),
    (dict(formal_proof="theorem placeholder : True := trivial", chain_of_thought="r",
          informal_theorem="NL", verify=OK, require_cot=True), (False, "vacuous_theorem")),
    (dict(formal_proof="alias foo := Turing.X", chain_of_thought="r",
          informal_theorem="NL", verify=OK, require_cot=True), (False, "no_theorem")),
    (dict(formal_proof="theorem t : 1 = 1 := rfl", chain_of_thought="",
          informal_theorem="NL", verify=OK, require_cot=True), (False, "no_cot")),
    (dict(formal_proof="theorem t : 1 = 1 := rfl", chain_of_thought="",
          informal_theorem="NL", verify=OK, require_cot=False), (True, "ok")),
    (dict(formal_proof="theorem t : 1 = 1 := rfl", chain_of_thought="r",
          informal_theorem="NL", verify=BAD, require_cot=True), (False, "did_not_compile")),
    (dict(formal_proof="", chain_of_thought="r", informal_theorem="NL",
          verify=OK, require_cot=True), (False, "no_formal_proof")),
    (dict(formal_proof="theorem t : 1 = 1 := rfl", chain_of_thought="r",
          informal_theorem="   ", verify=OK, require_cot=True), (False, "no_informal_source")),
    (dict(formal_proof="axiom G : Type\ntheorem t (g : G) : g = g := rfl",
          chain_of_thought="r", informal_theorem="NL", verify=OK,
          require_cot=True), (False, "teacher_axiom")),
    # Rejected on the axiom, not on compilation: the row does compile.
    (dict(formal_proof="import Mathlib\naxiom C : Type\naxiom h : C\ntheorem t : C := h",
          chain_of_thought="r", informal_theorem="NL", verify=OK,
          require_cot=True), (False, "teacher_axiom")),
    # A commented-out axiom is not a declaration.
    (dict(formal_proof="-- axiom G : Type\ntheorem t : 1 = 1 := rfl",
          chain_of_thought="r", informal_theorem="NL", verify=OK,
          require_cot=True), (True, "ok")),
]


# (name, callable, cases, how to label a failing case). One table so a new check
# family cannot be added to the run without also being counted in the total.
CHECKS = [
    ("_has_declaration", V._has_declaration, DECL_CASES, lambda a: repr(a[:50])),
    ("_all_declarations_vacuous", _all_declarations_vacuous, VACUOUS_CASES,
     lambda a: repr(a[:50])),
    ("declared_axioms", declared_axioms, AXIOM_CASES, lambda a: repr(a[:50])),
    ("validate_training_pair", lambda kw: validate_training_pair(**kw), GATE_CASES,
     lambda a: repr(a["formal_proof"][:40])),
]


def main() -> int:
    failures = 0
    for name, fn, cases, label in CHECKS:
        for arg, want in cases:
            got = fn(arg)
            if got != want:
                failures += 1
                print(f"FAIL {name}: {label(arg)} -> {got}, want {want}")

    total = sum(len(cases) for _, _, cases, _ in CHECKS)
    if failures:
        print(f"\n{failures}/{total} FAILED")
        return 1
    print(f"{total}/{total} passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
