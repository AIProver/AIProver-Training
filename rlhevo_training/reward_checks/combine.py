#!/usr/bin/env python3
"""THE ONE PLACE measurements become a reward, and check texts become a certificate.

WHY THIS FILE EXISTS SEPARATELY FROM `reward.py`. `reward.py` owns the LADDER -- which rung a
rollout lands on and what that rung is worth. It is shared with harness evolution, its rung names
are cross-asserted by `config.py`, and `interleave.py verify` checks the two packages agree. It
must stay the single definition of a rung's value.

`reward_checks/` owns the MEASUREMENTS -- one module per question, each returning a scalar AND
the verifier's own words. `reward.py` has no concept of either: its `Signals` is a bag of
booleans with no per-check scalar and no text at all.

This module is the seam. It turns CheckResults into `reward.Signals`, asks `reward.py` for the
outcome and its value, applies the brevity deduction, and concatenates the texts. Putting the
ladder here instead would create a SECOND table for what `compiles` is worth -- and `config.py`
only cross-checks rung NAMES, not values, so that drift would be silent.

BOTH OUTPUTS COME FROM THE SAME EVALUATION. The scalar GRPO optimises and the certificate the
harness mutator reads are built from one list of CheckResults, in one pass. They cannot describe
different rollouts, which is the failure this shape is chosen to prevent.
"""
from __future__ import annotations

import re as _re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from .base import CheckResult
from . import brevity as _brevity

# `reward.py` SHARES ONE MODULE OBJECT OR `Signals` GETS TWO CLASS IDENTITIES.
#     `hevo/fitness.py` loads it by absolute path under the private name `_hevo_reward`, so a
#     `reward.py` dropped beside a candidate harness cannot shadow it. A plain `import reward`
#     here would resolve by NAME, miss that module, and execute the file a second time -- and
#     then a `Signals` built on one side fails `isinstance` on the other, which is precisely
#     the failure that loader was written to avoid.
#     So: reuse whatever module already has this file, whatever it was named.
def _load_reward():
    import importlib.util
    path = Path(__file__).resolve().parents[1] / "reward.py"
    for mod in list(sys.modules.values()):
        f = getattr(mod, "__file__", None)
        if f and Path(f).resolve() == path:
            return mod
    spec = importlib.util.spec_from_file_location("_hevo_reward", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod            # BEFORE exec: @dataclass reads sys.modules
    spec.loader.exec_module(mod)
    return mod


_reward = _load_reward()

RULE = "-" * 72


@dataclass(frozen=True)
class Consolidated:
    """One rollout's verdict: the number, the rung, and the words."""
    reward: float
    outcome: str
    certificate: str
    facts: dict = field(default_factory=dict)


def _by_name(checks: Sequence[CheckResult]) -> dict[str, CheckResult]:
    return {c.name: c for c in checks}


def signals_from(checks: Sequence[CheckResult], *, graded: bool = True,
                 wrote_something: bool | None = None, problem_specific: bool = True,
                 declares_theorem: bool = True,
                 statement_is_trivial: bool | None = None) -> "_reward.Signals":
    """CheckResults -> the booleans `reward.outcome_for` branches on.

    `proved` is type-correctness AND completeness, not completeness alone: a file Lean rejected
    has no proof to be complete. Keeping that conjunction here rather than inside
    `completeness.py` lets that check answer its own question -- "is there a hole" -- without
    having to know whether the file elaborated.
    """
    by = _by_name(checks)
    tc = by.get("typecheck")
    comp = by.get("completeness")
    sem = by.get("semantic")

    type_correct = bool(tc and tc.ok)
    proved = type_correct and bool(comp and comp.ok)
    # None (unverified) stays None -- `outcome_for` tests `is True`, so an unknown never matches.
    matches = sem.ok if (sem is not None and sem.ran) else None
    half = (sem.facts.get("directions") == 1) if (sem is not None and sem.ran) else None
    if wrote_something is None:
        wrote_something = bool(tc and tc.ran)      # a check ran at all means there WAS a file

    return _reward.Signals(
        graded=graded, wrote_something=bool(wrote_something),
        problem_specific=problem_specific, type_correct=type_correct, proved=proved,
        declares_theorem=declares_theorem, statement_is_trivial=statement_is_trivial,
        statement_matches_reference=matches, statement_half_matches=half,
    )


def certificate(checks: Sequence[CheckResult], *, outcome: str, reward: float,
                header: str | None = None) -> str:
    """Every check's own words, in one delimited document.

    ORDERED AS THE LADDER READS THEM -- type-correct, complete, statement, length -- so the
    first FAILING section is the first thing that has to be fixed. A mutator reading top to
    bottom is reading the checks in the order they gate each other.
    """
    order = ["typecheck", "completeness", "semantic", "brevity"]
    by = _by_name(checks)
    parts: list[str] = [RULE,
                        f"VERDICT: {outcome}   reward = {reward:.4f}"
                        + (f"   [{header}]" if header else ""),
                        RULE]
    for name in order + [n for n in by if n not in order]:
        c = by.get(name)
        if c is None:
            continue
        score = "n/a (not verified)" if not c.ran else f"{c.scalar:.3f}"
        parts.append(f"--- {name.upper()} : {score} ---")
        parts.append((c.text or "(no detail)").rstrip())
        parts.append("")
    parts.append(RULE)
    return "\n".join(parts)


def consolidate(checks: Sequence[CheckResult], *, rungs: dict | None = None,
                brevity_band: float = _brevity.BREVITY_BAND, header: str | None = None,
                **signal_kwargs) -> Consolidated:
    """The single scalar and the single certificate for one instance.

    The brevity deduction reaches the TOP ROW ONLY, and is subtracted rather than paid, so an
    unmeasurable length returns the row's value EXACTLY. That asymmetry is deliberate: every
    other signal here is paid for, so an unknown must never RAISE a score; this one is
    subtracted, so an unknown must never LOWER one.
    """
    table = dict(rungs or _reward.DEFAULT_REWARDS)
    sig = signals_from(checks, **signal_kwargs)
    outcome = _reward.outcome_for(sig)

    value = float(table[outcome])
    by = _by_name(checks)
    b = by["brevity"].scalar if ("brevity" in by and by["brevity"].ran) else None
    if outcome == _reward.SOLVED:
        value = _brevity.apply(value, b, brevity_band)

    facts = {"outcome": outcome, "reward": round(value, 6),
             "brevity": None if b is None else round(b, 6)}
    for c in checks:
        facts[f"{c.name}_scalar"] = c.scalar
        facts.update({f"{c.name}_{k}": v for k, v in c.facts.items()})

    return Consolidated(reward=value, outcome=outcome,
                        certificate=certificate(checks, outcome=outcome, reward=value,
                                                header=header),
                        facts=facts)


def build_from_evidence(*, type_correct: bool | None, tc_errors: str | None = None,
                        lean_src: str | None = None, axioms: list[str] | None = None,
                        matches: bool | None = None, half: bool | None = None,
                        semantic_detail: str = "",
                        gold_src: str | None = None) -> list[CheckResult]:
    """The four checks, from the evidence the grading path has ALREADY gathered.

    THE POINT IS THAT NOTHING IS RE-MEASURED. Every argument here is a value
    `hevo.fitness.read_signals` already holds: the host type verdict, the answer text, the BEq+
    result, the task's gold. Re-deriving any of them here would create a second opinion, which
    `scoring.py`'s docstring is explicit is a bug rather than a difference of view.

    `half` marks a BEq+ half match, gold => candidate proved and the converse not. The grader
    attempts the converse only after the forward direction succeeds, so the opposite half
    match is not observable and arrives as a miss.
    """
    from . import brevity as _b, completeness as _c, semantic as _s, typecheck as _t

    return [
        _t.check(elaborated=type_correct, errors=tc_errors),
        _c.check(lean_src=lean_src, axioms=axioms),
        _s.check(forward=None if matches is None else bool(matches or half),
                 backward=matches, detail=semantic_detail,
                 gold_src=gold_src, cand_src=lean_src),
        _b.check(pred_proof_chars=_b.proof_body_chars(lean_src),
                 gold_proof_chars=_b.proof_body_chars(gold_src)),
    ]


def brevity_of(checks: Sequence[CheckResult]) -> float | None:
    """The brevity scalar, or None. What `reward.Signals.brevity` wants."""
    c = _by_name(checks).get("brevity")
    return c.scalar if (c is not None and c.ran) else None


# The gold Lean, under whichever key the corpus row carries it. SAME ORDER as
# `RL_hevo_interleaved/rlhevo/rollout.py:GOLD_FIELDS`, so the packages cannot disagree about
# which field is the reference.
GOLD_FIELDS = ("output_lean-thm-proof-pair", "formal_proof")


def checks_from_record(rollout: dict, task: dict | None, *,
                       type_correct: bool | None, matches: bool | None,
                       half: bool | None = None,
                       semantic_detail: str = "") -> list[CheckResult]:
    """A graded rollout record -> the four checks. ALL record-shape knowledge lives here.

    The caller (`hevo.fitness.read_signals`) passes only the three verdicts it has already
    decided -- type-correctness, the BEq+ match, and its reason -- and this reads the rest off
    the record. Keeping the field names in one place is the point: they were guessed once
    (`stderr`/`output`/`error`, none of which exist) and the certificate came out silently
    empty. FIELD NAMES BELOW ARE VERIFIED against a real graded rollout, job 1000674.
    """
    tc = rollout.get("type_correctness") if isinstance(
        rollout.get("type_correctness"), dict) else {}

    # `diagnostics` is the compiler's output; "(no output)" is the grader's placeholder for a
    # clean compile and must not be presented as though Lean had said something.
    diag = (tc.get("diagnostics") or "").strip()
    errors = "\n".join(x for x in (
        (tc.get("rejected_because") or "").strip(),
        "" if diag in ("", "(no output)") else diag,
        (rollout.get("compiler_output") or "").strip(),
    ) if x)

    # `regrade.axiom_check` already ran `#print axioms` on every theorem after a clean compile.
    # None when it did not run or was inconclusive -- check 2 then falls back to the source
    # scan and says so, rather than reporting a clean bill of health it did not earn.
    gate = tc.get("axiom_check") if isinstance(tc.get("axiom_check"), dict) else {}
    axioms = None
    if gate.get("status") == "ok" or gate.get("axioms"):
        seen: list[str] = []
        for decl_axioms in (gate.get("axioms") or {}).values():
            for a in decl_axioms or []:
                if a not in seen:
                    seen.append(a)
        axioms = seen + [a for a in (gate.get("offending") or []) if a not in seen]

    gold = None
    for k in GOLD_FIELDS:
        v = ((task or {}).get(k) or "").strip()
        if v:
            gold = v
            break

    return build_from_evidence(
        type_correct=type_correct, tc_errors=errors,
        lean_src=(rollout.get("solution_lean") or "") or None, axioms=axioms,
        matches=matches, half=half, semantic_detail=semantic_detail, gold_src=gold)


def half_match(rollout: dict) -> bool | None:
    """Whether BEq+ proved exactly one direction (v_SC = 0.5). None without a certificate."""
    cert = rollout.get("semantic_equivalence") if isinstance(
        rollout.get("semantic_equivalence"), dict) else {}
    if cert.get("status") != "ok":
        return None
    return bool(cert.get("beq_plus_fwd")) != bool(cert.get("beq_plus_bwd"))


def beq_directions(rollout: dict) -> str:
    """The BEq+ asymmetry in words, for the certificate. Empty when there is no certificate.

    The scalar cannot carry this: the ladder reads ONE trustworthy tri-state. But the grader
    records the forward implication separately, and "your statement is WEAKER than the
    reference" is a different instruction to a mutator than "did not match".
    """
    cert = rollout.get("semantic_equivalence") if isinstance(
        rollout.get("semantic_equivalence"), dict) else {}
    if not cert:
        return ""
    fwd, both = bool(cert.get("beq_plus_fwd")), bool(cert.get("beq_plus"))
    if both:
        out = "BEq+: both directions proved."
    elif fwd:
        out = ("BEq+: gold => candidate proved, candidate => gold NOT proved. The candidate "
               "statement is WEAKER than the reference.")
    else:
        out = "BEq+: neither direction proved."
    if both and not cert.get("beq_plus_trustworthy"):
        out += (" The triviality guard did NOT clear this equivalence, so it is not counted as "
                "a match: both sides may fall to the solver tactics alone.")
    return out


def grade(generated_lean: str, gold_lean: str, *, rungs: dict | None = None,
          run_lean: bool = True, run_beq: bool = True,
          header: str | None = None) -> "Consolidated":
    """THE SELF-CONTAINED ENTRY POINT. Two Lean snippets in, a reward and a certificate out.

    This is the contract the reward is deployed under: in the wild it is handed the agent's
    Lean and the gold Lean and nothing else -- no recorded verdict, no upstream grader, no
    dataset label. It runs Lean itself (check 1 and, via `#print axioms`, check 2), runs BEq+
    itself (check 3), measures both proof bodies (check 4), and consolidates.

    COST: one Lean compile (~6-11 s against a built Mathlib) plus the BEq+ cascade. The BEq+
    scorer holds its REPL open across calls, so the Mathlib import is paid ONCE per process,
    not once per rollout. `run_lean=False` / `run_beq=False` degrade to "not verified" rather
    than to a pass, so a missing toolchain can never be mistaken for a clean bill of health.
    """
    from . import brevity as _b, completeness as _c, lean as _lean
    from . import semantic as _s, semantic_run as _sr, typecheck as _t

    if run_lean:
        ev = _lean.run(generated_lean)
    else:
        ev = {"elaborated": None, "errors": "Lean was not run", "axioms": None}

    if run_beq:
        beq = _sr.run(gold_lean, generated_lean)
    else:
        beq = {"forward": None, "backward": None, "detail": "BEq+ was not run"}

    checks = [
        _t.check(elaborated=ev["elaborated"], errors=ev["errors"]),
        _c.check(lean_src=generated_lean, axioms=ev["axioms"]),
        _s.check(forward=beq["forward"], backward=beq["backward"], detail=beq["detail"],
                 gold_src=gold_lean, cand_src=generated_lean),
        _b.check(pred_proof_chars=_b.proof_body_chars(generated_lean),
                 gold_proof_chars=_b.proof_body_chars(gold_lean)),
    ]
    # DOES THE FILE DECLARE A THEOREM AT ALL? `reward.outcome_for` has an admission test for
    # row 4 and it is not decoration: a file that formalizes NOTHING still elaborates and
    # still has no `sorry`, so checks 1 and 2 both pass it and it walks to `compiles` (0.30).
    #
    # This is not hypothetical. 114 of the 396 attempts in LoCoLib_faithfulness_small answer
    # with `#check @Some.Existing.Lemma` and nothing else -- referencing a Mathlib lemma
    # rather than stating and proving anything. The agent can do exactly this, so the
    # standalone path has to make the same admission test the hevo path makes.
    return consolidate(checks, rungs=rungs, header=header,
                       declares_theorem=declares_theorem(generated_lean))


_DECL_RE = _re.compile(
    r"^\s*(?:@\[[^\]]*\]\s*)*(?:private\s+|protected\s+|noncomputable\s+)*"
    r"(?:theorem|lemma)\s+([A-Za-z_\u00c0-\uffff][^\s:({\[]*)", _re.M)


def declares_theorem(lean_src: str | None) -> bool:
    """Is there a `theorem` or `lemma` declaration, outside comments?

    `example : ... := ...` deliberately does NOT count: it proves something without naming it,
    so there is nothing for BEq+ to compare against the gold and nothing a later proof can
    cite. `#check` does not count either -- it is the shape the benchmark's 114 non-answers
    take.
    """
    from .completeness import strip_comments
    return bool(_DECL_RE.search(strip_comments(lean_src or "")))
