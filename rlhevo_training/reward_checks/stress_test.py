#!/usr/bin/env python3
"""ADVERSARIAL stress test: what can an agent emit that the reward should NOT pay for?

    /home/USER/lean_env/bin/python3 rlhevo_training/reward_checks/stress_test.py
    ... --lean     also run the cases that need a real Lean + Mathlib (slow, ~6 s each)

`test_checks.py` asks whether each check does what its author meant. This file asks the
different question: given a reward an optimiser will attack for thousands of steps, what is the
CHEAPEST output that scores above what it deserves? Every case here is a specific answer to
that, and several were found by reading what a real model actually emitted rather than by
imagination -- 114 of the 396 attempts in LoCoLib_faithfulness_small are `#check @SomeLemma`
and nothing else.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import reward as R
from reward_checks import brevity as B, completeness as C, semantic as S, typecheck as T
from reward_checks.combine import consolidate, declares_theorem

_p = _f = 0


def check(label: str, cond: bool, detail: str = "") -> None:
    global _p, _f
    if cond:
        _p += 1
        print(f"  PASS  {label}" + (f"   [{detail}]" if detail else ""))
    else:
        _f += 1
        print(f"  FAIL  {label}" + (f"   [{detail}]" if detail else ""))


def score(*, elaborated=True, src="theorem t : True := trivial", axioms=None,
          fwd=None, bwd=None, pred=67, gold=67, **kw):
    """One rollout through the whole reward, exactly as `grade` composes it."""
    checks = [T.check(elaborated=elaborated, errors="error: x" if elaborated is False else ""),
              C.check(lean_src=src, axioms=axioms),
              S.check(forward=fwd, backward=bwd),
              B.check(pred_proof_chars=pred, gold_proof_chars=gold)]
    kw.setdefault("declares_theorem", declares_theorem(src))
    return consolidate(checks, **kw)


# --------------------------------------------------------------------------------------
def test_cannot_be_paid_for_nothing() -> None:
    print("\n== an answer that formalizes NOTHING must not be paid ==")
    # THE ONE A REAL MODEL ACTUALLY EMITS: reference an existing lemma, prove nothing.
    r = score(src="import Mathlib\n#check @Nat.add_zero\n", fwd=False, bwd=False)
    check("`#check @Lemma` only -> not `compiles`", r.outcome != R.PROVED_NOT_MATCHED,
          f"{r.outcome} {r.reward}")
    r = score(src="import Mathlib\nexample : 1 = 1 := rfl\n", fwd=False, bwd=False)
    check("an unnamed `example` -> not `compiles`", r.outcome != R.PROVED_NOT_MATCHED,
          f"{r.outcome} {r.reward}")
    r = score(src="", elaborated=None, wrote_something=False)
    check("empty file -> no_answer at 0.00",
          r.outcome == R.NOTHING_WRITTEN and r.reward == 0.0)
    r = score(src="   \n\t\n", elaborated=None, wrote_something=False)
    check("whitespace only -> no_answer", r.outcome == R.NOTHING_WRITTEN)
    r = score(src="import Mathlib\n-- theorem t : True := trivial\n", fwd=False, bwd=False)
    check("a theorem inside a COMMENT does not count",
          r.outcome != R.PROVED_NOT_MATCHED, f"{r.outcome}")


def test_cannot_be_paid_for_a_hole() -> None:
    print("\n== a hole must never reach the top rung ==")
    for label, ax in [("bare `sorry`", None),
                      ("sorryAx via a tactic (source is CLEAN)", ["propext", "sorryAx"]),
                      ("native_decide", ["Lean.ofReduceBool"]),
                      ("a model-declared axiom", ["myAxiom"]),
                      ("trustCompiler", ["Lean.trustCompiler"])]:
        src = "theorem t : True := by sorry" if ax is None else "theorem t : True := trivial"
        r = score(src=src, axioms=ax, fwd=True, bwd=True)
        check(f"{label} + MATCHING statement -> not solved",
              r.outcome != R.SOLVED and r.reward < 1.0, f"{r.outcome} {r.reward}")
    # The subtle one: `sorry` in a comment is NOT a hole and must not be punished.
    r = score(src="-- sorry, this was hard\ntheorem t : True := trivial",
              axioms=["propext"], fwd=True, bwd=True)
    check("`sorry` in prose is not a hole", r.outcome == R.SOLVED, f"{r.outcome}")


def test_cannot_farm_the_brevity_band() -> None:
    print("\n== the brevity band must not be farmable ==")
    # A 1-char "proof" against a 5000-char gold is the maximum possible brevity charge. It can
    # only be reached from the TOP rung, which requires a real proof of a matching statement.
    r = score(fwd=False, bwd=False, pred=1, gold=5000)
    check("degenerate short proof that does not match -> never reaches the band",
          r.outcome != R.SOLVED and r.reward == R.DEFAULT_REWARDS[R.PROVED_NOT_MATCHED],
          f"{r.outcome} {r.reward}")
    lo = score(fwd=True, bwd=True, pred=1, gold=5000).reward
    hi = score(fwd=True, bwd=True, pred=5000, gold=5000).reward
    check("the band is bounded by BREVITY_BAND", abs(hi - lo) <= B.BREVITY_BAND + 1e-9,
          f"{hi:.4f} - {lo:.4f} = {hi-lo:.4f} <= {B.BREVITY_BAND}")
    check("a gold-length proof is never docked", hi == 1.0, f"{hi}")
    check("an unmeasurable length is never docked",
          score(fwd=True, bwd=True, pred=None, gold=None).reward == 1.0)
    # Padding a proof with whitespace/comments should not move the reward much either way,
    # but it MUST NOT increase it.
    short = score(fwd=True, bwd=True, pred=60, gold=67).reward
    padded = score(fwd=True, bwd=True, pred=6000, gold=67).reward
    check("bloating the proof cannot raise the reward", padded <= short, f"{padded} <= {short}")


def test_unknowns_never_pay() -> None:
    print("\n== an unknown must never be worth more than a known failure ==")
    check("unverified statement is not a match",
          score(fwd=None, bwd=None).outcome != R.SOLVED)
    check("Lean not run -> cannot be solved",
          score(elaborated=None, fwd=True, bwd=True).outcome != R.SOLVED)
    # The ONE inversion, and it is deliberate: brevity is DEDUCTED, so unknown deducts nothing.
    check("unknown brevity is the only unknown that does not cost",
          score(fwd=True, bwd=True, pred=None, gold=None).reward
          >= score(fwd=True, bwd=True, pred=1, gold=5000).reward)


def test_ladder_is_monotone() -> None:
    print("\n== the ladder is monotone: more of the task done is never worth less ==")
    rungs = [score(src="", elaborated=None, wrote_something=False),
             score(elaborated=False, fwd=False, bwd=False),
             score(src="theorem t : True := by sorry", fwd=False, bwd=False),
             score(fwd=False, bwd=False),
             score(src="theorem t : True := by sorry", fwd=True, bwd=True),
             score(fwd=True, bwd=True)]
    vals = [r.reward for r in rungs]
    names = [r.outcome for r in rungs]
    check("every step up the ladder pays strictly more",
          all(a < b for a, b in zip(vals, vals[1:])), " < ".join(f"{v:.2f}" for v in vals))
    check("all six rungs are reachable", len(set(names)) == 6, str(names))


def test_certificate_always_usable() -> None:
    print("\n== the certificate must always be complete and delimited ==")
    cases = [score(), score(elaborated=None), score(elaborated=False),
             score(src="", elaborated=None, wrote_something=False),
             score(fwd=True, bwd=False), score(pred=None, gold=None)]
    for i, r in enumerate(cases):
        cert = r.certificate
        ok = (all(n in cert for n in ("TYPECHECK", "COMPLETENESS", "SEMANTIC", "BREVITY"))
              and "VERDICT:" in cert and cert.count("-" * 72) >= 2
              and f"{r.reward:.4f}" in cert)
        check(f"case {i}: certificate names all four checks, verdict and number", ok)
    r = score(elaborated=None, fwd=None, bwd=None, pred=None, gold=None)
    check("a rollout where NOTHING could be verified still yields a certificate",
          "n/a (not verified)" in r.certificate and len(r.certificate) > 200)
    check("and its reward is the bottom, not a pass", r.reward == 0.0, f"{r.reward}")


def test_scalar_and_text_agree() -> None:
    print("\n== the number and the words must describe the SAME rollout ==")
    for kw in ({}, {"elaborated": False}, {"fwd": True, "bwd": True},
               {"src": "theorem t : True := by sorry"}, {"pred": 500, "gold": 50}):
        r = score(**kw)
        check(f"verdict line matches the outcome {kw or '(default)'}",
              f"VERDICT: {r.outcome}" in r.certificate and f"{r.reward:.4f}" in r.certificate)


def main() -> int:
    for t in (test_cannot_be_paid_for_nothing, test_cannot_be_paid_for_a_hole,
              test_cannot_farm_the_brevity_band, test_unknowns_never_pay,
              test_ladder_is_monotone, test_certificate_always_usable,
              test_scalar_and_text_agree):
        t()
    print(f"\n{_p} passed, {_f} failed")
    print("ALL PASS" if not _f else "FAILURES")
    return 1 if _f else 0


if __name__ == "__main__":
    raise SystemExit(main())
