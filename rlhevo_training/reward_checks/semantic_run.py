#!/usr/bin/env python3
"""ACTUALLY RUN BEq+. The gathering half of check 3.

GENERATED LEAN IN, GOLD LEAN IN, TWO DIRECTIONS OUT. Nothing else is consulted -- no recorded
verdict, no upstream grader. That is the contract this reward is deployed under: in the wild it
will be handed the agent's Lean and the gold Lean and must decide for itself.

`beq_plus.BEqPlusScorer` is vendored from `feature/RL`, where it was written for exactly this
job: it holds ONE Lean REPL open across many `score()` calls, which is what makes a per-example
reward affordable at all. Building it imports Mathlib (~4.3 GB resident, minutes to start), so
it is constructed lazily ONCE per process and reused.

`score_standalone` is the right entry point, not `score`: the agent emits a SELF-CONTAINED
snippet with its own imports and its own theorem name, and `score` would strip that header and
try to elaborate a bare theorem inside the gold's context, where it usually will not typecheck.
"""
from __future__ import annotations

import os
import threading

_scorer = None
_lock = threading.Lock()

# Serialises REPL access: one server, and concurrent `score()` calls would interleave commands.
_slot = threading.Semaphore(int(os.environ.get("BEQ_MAX_CONCURRENT", "1")))


def scorer():
    """The process-wide scorer. Built on first use, because building it imports Mathlib."""
    global _scorer
    if _scorer is not None:
        return _scorer
    with _lock:
        if _scorer is None:
            from .beq_plus import BEqPlusScorer
            from .env import mathlib_project
            # THE PROJECT, NOT THE MATHLIB CHECKOUT, and not `beq_plus`'s own default of
            # `<pkg>/repos/mathlib4`, which exists on neither machine. Pointed at the mathlib
            # package the REPL comes up without Mathlib: `Finset` is an unknown identifier,
            # every candidate reads as "did not elaborate", and every statement scores as not
            # matching. Measured here before it was fixed.
            _scorer = BEqPlusScorer(mathlib_root=str(mathlib_project()))
    return _scorer


def run(gold_lean: str, generated_lean: str) -> dict:
    """-> {forward, backward, detail, raw}. Both directions, decided by Lean.

    forward   gold => generated   the candidate is IMPLIED by the gold (possibly weaker)
    backward  generated => gold   the candidate IMPLIES the gold (possibly stronger)

    On any failure both directions are None, NOT False: "BEq+ could not run" and "the
    statements differ" are different facts, and check 3 scores only the second.
    """
    if not (gold_lean or "").strip() or not (generated_lean or "").strip():
        return {"forward": None, "backward": None,
                "detail": "no gold or no generated Lean to compare", "raw": {}}
    try:
        with _slot:
            # PROBE FOR VACUOUS EQUIVALENCE, ON BY DEFAULT. `beq_plus.py` gates this behind
            # BEQ_PROBE_STRONGER, default off -- but an erosion channel that is opt-in is a
            # hole. MEASURED: gold `forall n, n + 0 = n` against a candidate `(3:Nat)+0=3`
            # scores beq_plus=True in BOTH directions, because the general statement falls to
            # `simp` ON ITS OWN and so is "implied" by anything. Without the probe a special
            # case of the gold scores a full 1.00.
            sc = scorer()
            r = sc.score_standalone(gold_lean, generated_lean, probe_stronger=True)
            # THE VACUITY PROBE, run here because BEq+'s own `provable_alone` is a by-product
            # of ONE cascade stage and `probe_stronger` only fires when the forward direction
            # FAILS -- so when both directions close, which is exactly the case that pays 1.00,
            # it is never computed. Measured: gold `forall n, n+0 = n` vs `(3:Nat)+0 = 3`
            # scores both directions True, because the general statement falls to `simp` alone
            # and is therefore "implied" by anything.
            # THE GUARD FIRES IN ONE BAND ONLY, exactly as `hevo.fitness.classify_semantic`
            # applies it: BEq+ says equivalent, BEqL does NOT, and a side closes alone.
            # `beql` means both directions were closed by `exact?` USING the base theorem, so
            # the dependency is real and the pair is NOT vacuous however simple it looks --
            # without that escape a gold that happens to be easy would poison every honest
            # match against it.
            vac = (bool(r.get("beq_plus")) and not bool(r.get("beql"))
                   and _either_trivial(sc, gold_lean, generated_lean))
            # A HALF MATCH PAYS ONLY FOR A NON-TRIVIAL CANDIDATE: any trivially true statement
            # follows from the gold in the forward direction, so the probe runs there too.
            fwd_only = (bool(r.get("gold_implies_pred", r.get("beq_plus_fwd")))
                        and not bool(r.get("beq_plus")))
            vac = vac or (fwd_only and bool(_provable_alone(sc, generated_lean)))
    except Exception as e:                                        # noqa: BLE001
        return {"forward": None, "backward": None,
                "detail": f"BEq+ could not run: {type(e).__name__}: {e}", "raw": {}}

    fwd = r.get("gold_implies_pred")
    bwd = r.get("pred_implies_gold")
    if fwd is None:
        fwd = r.get("beq_plus_fwd")
    if bwd is None:
        bwd = r.get("beq_plus_bwd")
    # A DIRECTION CLOSED BY THE SOLVER ALONE IS NOT A DIRECTION. If either side is provable
    # without the other, the implication carries no information and the pair is not shown to
    # be equivalent -- it is shown to be trivial.
    alone = r.get("provable_alone")
    vacuous = vac or (bool(alone) if not isinstance(alone, dict) else any(alone.values()))
    detail = ""
    if vacuous:
        fwd = bwd = False
        detail = ("The equivalence is VACUOUS: at least one side is provable by the solver "
                  "tactics alone, so neither implication carries information. Not counted as "
                  "a match.")
    if not r.get("typecheck", True):
        detail = "The candidate statement did not elaborate, so no direction could be attempted."
    elif r.get("error"):
        detail = f"BEq+ reported: {r.get('error_kind') or ''} {r.get('error')}".strip()
    return {"forward": fwd, "backward": bwd, "detail": detail, "raw": r}


# The published cascade's solver block, same tactics the grader's `_solver_proof` uses.
# EXACTLY the grader's list (`grade_semantic_equivalence.GUARD_TACTICS`) and deliberately
# WITHOUT `exact?`: that tactic searches the whole library, so it would close honest statements
# that happen to already exist in Mathlib and brand them vacuous. The probe must catch a
# statement that is trivially TRUE, not one that is already KNOWN.
GUARD_TACTICS = ("tauto", "simp_all_arith!", "noncomm_ring")


def _solver_proof() -> str:
    ind = " ; ".join(f"(all_goals try {t})" for t in GUARD_TACTICS)
    com = "all_goals (" + " ; ".join(f"(try {t})" for t in GUARD_TACTICS) + ")"
    return "all_goals intros\nfirst | (" + ind + ") | (" + com + ")"


def _statement_of(snippet: str) -> str | None:
    """The theorem SIGNATURE, proof discarded -- what a vacuity probe must be given."""
    try:
        from .beq_plus import split_header_and_theorem
        _, thm = split_header_and_theorem(snippet)
    except Exception:                                             # noqa: BLE001
        return None
    i = thm.find(":=")
    return thm[:i].rstrip() if i > 0 else thm.rstrip()


def _provable_alone(sc, snippet: str) -> bool | None:
    """Does this statement close under the solver tactics with nothing else in scope?

    None means the probe could not decide, and None is NOT trivial: refusing to score is the
    safe reading, since calling an honest statement vacuous costs a correct rollout its reward.
    """
    stmt = _statement_of(snippet)
    if not stmt:
        return None
    try:
        from lean_interact import Command
        out = sc.server.run(Command(cmd=f"{stmt} := by\n" + _solver_proof(), env=sc.base_env),
                            timeout=getattr(sc, "probe_timeout", 10))
    except Exception:                                             # noqa: BLE001
        return None
    msgs = getattr(out, "messages", None) or []
    return not any(getattr(m, "severity", "") == "error" for m in msgs)


def _either_trivial(sc, gold_lean: str, generated_lean: str) -> bool:
    """True when EITHER side is provable alone, which makes the equivalence carry no content."""
    return bool(_provable_alone(sc, gold_lean)) or bool(_provable_alone(sc, generated_lean))
