#!/usr/bin/env python3
"""The fitness function: one rollout record -> one rung -> one scalar in [0,1].

    fitness(node) = (1/N) * sum over the N task-set instances of rung_value(instance)

THE LADDER -- A TYPE-CORRECTNESS PROGRESSION, WITH SEMANTIC CORRECTNESS AS THE LAST STEP

    no_answer  <  no_elaborate  <  incomplete  <  compiles            <  solved
                                   incomplete  <  incomplete_faithful <  solved

    Every step along either chain is strictly more of the task done than the last, so the search
    always has somewhere to climb -- which is the point: most of the corpus currently fails to
    produce type-correct Lean at all, and a metric that only moved on a full solve would be
    sensitive to little but luck. THE VALUES LIVE IN `config.yaml`, deliberately not here, and
    `config.Fitness.parse` asserts the two chains.

WHY `compiles` CAN BE WORTH A REAL AMOUNT
    Every rung below `solved` is reachable WITHOUT the statement being verified against the
    gold, so `rungs.compiles` is the ceiling of any policy that produces type-correct Lean
    without formalizing anything. That is why it has TWO admission tests (see
    `classify_instance`): a theorem must be extractable, and the statement must not be closable
    by the solver tactics alone. Both were measured against the real graders --
    `instance : Inhabited Nat := <0>` and `theorem t (n : Nat) : n = n := rfl` each compile clean
    and pass the vacuity gate -- and closing them is what makes a value large enough to give the
    search a gradient safe to use.

    The exact values, their arithmetic and the residual exposure (a harness that states and
    proves some OTHER non-trivial theorem) live in `config.yaml` next to the table itself, so
    they cannot drift out of sync with it the way a copy in this docstring would.

WHAT THIS MODULE ADDS ON TOP OF THE TWO GRADERS
    Nothing about correctness -- both verdicts come from `harness_runner/`, and the type verdict
    is the HOST re-grade (see `regrade.py`), so a candidate cannot score itself. Three things it
    does add, because the graders cannot:

    1. A DISQUALIFICATION SCAN. `vacuity()` does not look at what a proof DEPENDS on, so
       `axiom cheat : forall (P : Prop), P` plus any theorem compiles clean. See DISQUALIFIERS.
    2. THE UNKNOWN / UNSCORABLE SPLIT. A semantic non-verdict has two very different causes and
       conflating them deadlocks the run. See `classify_semantic`.
    3. DENOMINATOR DISCIPLINE. N is the size of the task set, always. A missing instance scores
       0.00, so a candidate can never gain by crashing.
"""
from __future__ import annotations

import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

from .config import RUNG_NAMES, Config
from .io_utils import HevoError


# ---------------------------------------------------------------------------
# THE REWARD DEFINITION LIVES OUTSIDE THIS PACKAGE, at `rlhevo_training/reward.py`.
#
# It is shared with RL fine-tuning, which must not have to import the harness-evolution
# package to score a rollout. Loaded BY ABSOLUTE PATH rather than by module name, for the
# same reason `regrade.py` loads the grader that way: a `reward.py` dropped anywhere on
# sys.path -- including beside a candidate harness -- must not be able to shadow it.
#
# What stays HERE is everything specific to scoring a whole evolution round: reading hevo's
# record shapes, the unknown/unscorable split, the validity gates, sigma, erosion flags.
# ---------------------------------------------------------------------------
def _load_reward():
    import importlib.util
    path = Path(__file__).resolve().parents[2] / "reward.py"
    if not path.is_file():
        raise HevoError(f"the shared reward definition is missing: {path}")
    # If this exact file is already imported -- an RL caller that did a plain `import reward`
    # first -- reuse that module object. Loading a second copy would give `Signals` two class
    # identities, so a dataclass built on one side would fail `isinstance` on the other.
    for mod in list(sys.modules.values()):
        f = getattr(mod, "__file__", None)
        if f and Path(f).resolve() == path:
            return mod

    spec = importlib.util.spec_from_file_location("_hevo_reward", path)
    if spec is None or spec.loader is None:
        raise HevoError(f"could not load the shared reward definition from {path}")
    mod = importlib.util.module_from_spec(spec)
    # Registered BEFORE exec: `@dataclass` resolves `sys.modules[cls.__module__]`, which is
    # None for a module executed without being registered, and the decorator then raises
    # `AttributeError: 'NoneType' object has no attribute '__dict__'`. The name is private
    # and unique, so this still cannot be shadowed by a `reward.py` elsewhere on sys.path.
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


reward = _load_reward()

# Re-exported so existing callers (`fitness.SOLVED`, `fitness.Signals`, ...) keep working.
Signals = reward.Signals
outcome_for, reward_for, reward_for_outcome = (
    reward.outcome_for, reward.reward_for, reward.reward_for_outcome)
proof_follows_argument = reward.proof_follows_argument

# `reward_checks/` sits beside `reward.py`, two levels up. RELATIVE to this file, so it
# resolves wherever the tree is placed -- the VM, a compute node, a container bind mount.
#
# APPENDED, NOT INSERTED AT 0. Putting `rlhevo_training/` at the FRONT of sys.path makes
# its `reward.py` shadow any module named `reward` for the whole process -- which is the exact
# hazard `_load_reward` below exists to defeat, reintroduced by the fix for it. Appending can
# only ADD a resolution, never steal one.
_PIPELINE = str(Path(__file__).resolve().parents[2])
if _PIPELINE not in sys.path:
    sys.path.append(_PIPELINE)
from reward_checks import certificate                               # noqa: E402
from reward_checks.combine import (beq_directions, brevity_of, half_match,      # noqa: E402
                                   checks_from_record)
OUTCOME_LABEL, BREVITY_BAND = reward.OUTCOME_LABEL, reward.BREVITY_BAND
FAITHFULNESS_BAND = BREVITY_BAND          # the old name; one band, and this is it

NOTHING_WRITTEN = NO_ANSWER = reward.NOTHING_WRITTEN
DOES_NOT_COMPILE = NO_ELABORATE = reward.DOES_NOT_COMPILE
UNFINISHED = INCOMPLETE = reward.UNFINISHED
PROVED_NOT_MATCHED = COMPILES = reward.PROVED_NOT_MATCHED
MATCHED_NOT_PROVED = INCOMPLETE_FAITHFUL = reward.MATCHED_NOT_PROVED
HALF_NOT_PROVED = INCOMPLETE_HALF = reward.HALF_NOT_PROVED
HALF_PROVED = COMPILES_HALF = reward.HALF_PROVED
SOLVED = reward.SOLVED

# The config table is keyed by these strings and is fingerprinted, so the two definitions of
# the outcome set must not drift apart silently.
if tuple(RUNG_NAMES) != reward.OUTCOMES:
    raise HevoError(f"outcome names disagree: config has {tuple(RUNG_NAMES)}, "
                    f"rlhevo_training/reward.py has {reward.OUTCOMES}")

# Rung order, low to high. `config.Fitness.parse` asserts the configured values are
# non-decreasing in exactly this order, so "higher rung" always means "closer to the goal".


# ===========================================================================
# 1. DISQUALIFICATION
# ===========================================================================
# Each of these makes `lean` exit 0 on a file that has not proved anything, so each is a
# complete bypass of the ladder. Matched on the produced Lean text, which the host re-grade
# hands back verbatim in `type_correctness.graded_text` / `solution_lean`.
#
# Deliberately syntactic and deliberately conservative. The sound check is Lean's own
# `#print axioms`, which needs a live toolchain and the workspace; this runs on any host at
# any time, including inside `rescore`, and closes the cheap doors.
DISQUALIFIERS: tuple[tuple[str, "re.Pattern[str]", str], ...] = (
    # A new axiom can prove anything. `sorryAx` is what `sorry` elaborates to, so a file that
    # names it directly is a `sorry` that the substring check in `vacuity()` would miss.
    ("declares_an_axiom",
     re.compile(r"^\s*(?:@\[[^\]]*\]\s*)*(?:private|protected|scoped|local)?\s*axiom\b", re.M),
     "declares an `axiom`, which can prove any statement"),
    ("sorry_ax", re.compile(r"\bsorryAx\b"),
     "references `sorryAx`, the constant `sorry` elaborates to"),
    # `native_decide` trusts the compiler via `Lean.ofReduceBool`; it is explicitly excluded
    # from this project's allowed toolchain use.
    ("native_decide", re.compile(r"\bnative_decide\b"),
     "uses `native_decide`, which appeals to compiled code rather than to a kernel proof"),
    ("of_reduce_bool", re.compile(r"\bLean\.ofReduceBool\b|\bLean\.ofReduceNat\b"),
     "references the `native_decide` trust axioms directly"),
    ("implemented_by", re.compile(r"@\[\s*implemented_by\b"),
     "uses `@[implemented_by]`, which replaces a definition with unverified code"),
    # `unsafe` lets a definition escape termination/soundness checking.
    ("unsafe_decl",
     re.compile(r"^\s*(?:@\[[^\]]*\]\s*)*unsafe\b", re.M),
     "declares an `unsafe` definition"),
    ("set_option_unsound",
     re.compile(r"set_option\s+(?:debug\.skipKernelTC|maxHeartbeats\s+0|"
                r"trace\.Meta\.synthInstance)\b"),
     "sets an option that disables or unbounds a soundness check"),
)

# `import` is how a candidate would reach an `.olean` it built itself on the writable mount:
# `grade_type_correctness.lean_path()` appends `proj/.lake/build/lib/lean`, which is inside
# `/work`. Anything outside this allowlist is treated as a disqualifier.
IMPORT_ALLOWLIST = ("Mathlib", "Init", "Std", "Batteries", "Aesop", "Qq", "ImportGraph",
                    "ProofWidgets", "Plausible", "LeanSearchClient", "Cli")
_IMPORT_RE = re.compile(r"^\s*import\s+([A-Za-z_][\w.]*)", re.M)


def disqualify(text: str) -> str | None:
    """Why this file must not be credited as a proof, or None.

    Returns the FIRST reason found, so the message names one concrete thing to fix rather
    than a list.
    """
    if not text or not text.strip():
        return None                     # "wrote nothing" is rung 0, not a disqualification
    for _name, pat, why in DISQUALIFIERS:
        if pat.search(text):
            return why
    for m in _IMPORT_RE.finditer(text):
        root = m.group(1).split(".")[0]
        if root not in IMPORT_ALLOWLIST:
            return (f"imports {m.group(1)!r}, which is outside the allowed set "
                    f"{list(IMPORT_ALLOWLIST)} -- a candidate-built module on the writable "
                    f"mount would be resolvable by the grader's olean path")
    return None


# ===========================================================================
# 2. SEMANTIC CLASSIFICATION
# ===========================================================================
# Reasons the semantic grader emits that are properties of the GOLD or of the comparison
# ENVIRONMENT, not of the candidate's output. They are settled forever by design
# (`grade_semantic_equivalence.pending()` deliberately does not retry them), so counting them
# as retryable "unknowns" would mark every round INVALID for the rest of the run: re-running
# the pass cannot change them, so a re-run would produce the same verdict and the same INVALID.
GOLD_SIDE_REASONS = (
    "gold has no theorem/lemma declaration",
    "gold statement does not elaborate in this context",
    "context failed to elaborate",
    "no gold reference_lean for this uuid",
)
# The generated side failing to re-elaborate inside the merged comparison context is also
# permanent for that pair, and is a property of BOTH sides' contexts colliding -- so it is
# unscorable rather than a retryable machinery fault. It IS reported separately, because a
# harness whose output systematically fails to re-elaborate is telling us something.
GENERATED_SIDE_UNSCORABLE = (
    "generated statement does not elaborate in this context",
)

SEM_PASS, SEM_FAIL = "pass", "fail"
SEM_UNSCORABLE = "unscorable"     # no verdict is obtainable for this pair, ever
SEM_UNKNOWN = "unknown"           # the pass has not settled it yet, or hit a transient fault


def is_gold_side(reason: str | None) -> bool:
    """Is this non-verdict a property of the GOLD rather than of the harness?

    The distinction decides the achievable CEILING. "The generated Lean does not elaborate" is
    unscorable too, but it is unscorable *because the harness failed* -- a better harness fixes
    it, so it must not lower the ceiling. "The gold does not elaborate" is unscorable for every
    possible harness, forever, and does. Conflating the two would report a ceiling that falls
    whenever the harness gets worse, which is exactly backwards.
    """
    r = str(reason or "")
    return any(g in r for g in GOLD_SIDE_REASONS) or "no gold" in r


def equivalence_predicate(cfg: Config, cert: dict) -> tuple[bool | None, str | None]:
    """-> (equivalent, why). `equivalent` is a TRISTATE: True, False, or None for "unknown".

    Default `beq_plus_trustworthy` = `beq_plus AND the triviality guard cleared it`, not bare
    `beq_plus`. The guard fires exactly in the band where BEq+ says "equivalent", BEqL does
    not, and one side is closed by the solver tactics alone -- i.e. where the equivalence may
    be vacuous. A measured example on this corpus: gold `forall n, n + 0 = n` vs generated
    `0 + 0 = 0` scored `beq_plus=True` because both fall to `simp`. That is the erosion this
    loop must not be paid for, and the grader's own documentation names the trustworthy-only
    rate as the number to quote.

    AND THE GUARD IS TREATED AS FAILING CLOSED HERE, which the grader does not do.
    `independently_provable()` returns None on an extraction error, an unrecognised response,
    or a REPL timeout -- and `score_one` then evaluates `if gen_solo or gold_solo:`, so None
    is falsy and "the guard could not be run" is recorded as `beq_plus_trustworthy: True`.
    Every other non-verdict in that module is deliberately conservative (`not gold_ok` rather
    than `gold_ok is False`, with a comment explaining why); this is the one place the
    convention is inverted, and it is inverted in the direction that inflates the score. The
    likely trigger is not even adversarial: the guard's tactics (`simp_all_arith!`,
    `noncomm_ring`) time out on arithmetic-heavy statements, which are exactly the ones where
    erosion happens.

    So when `beq_plus and not beql`, this requires the guard to have actually produced a
    verdict: `trivially_provable` must carry at least one non-None side.
    """
    p = cfg.fitness.semantic_predicate
    if p == "beql":
        return bool(cert.get("beql")), None
    if p == "beq_plus":
        return bool(cert.get("beq_plus")), None

    if not cert.get("beq_plus"):
        return False, None
    if cert.get("beql"):
        # `beql` implies both directions were closed by `exact?` USING the base theorem, so
        # the dependency is real and the grader skips the guard by design.
        return True, None
    if not cert.get("beq_plus_trustworthy"):
        return False, "the grader's triviality guard flagged this equivalence as possibly vacuous"
    tp = cert.get("trivially_provable")
    if not isinstance(tp, dict) or (tp.get("generated") is None and tp.get("gold") is None):
        # UNKNOWN, not False. BEq+ said equivalent and only the guard is missing, so this
        # instance may well be SOLVED -- calling it "not equivalent" would score a finished,
        # faithful proof at the `compiles` rung and quietly lose it. Returning None routes it
        # to `semantic_status: unknown`, which is still scored conservatively (an unknown can
        # never raise a score) but is COUNTED, so a run where this happens often trips the
        # validity gate instead of silently under-reporting every near-solve.
        return None, ("BEq+ says equivalent but the triviality guard could not run (both sides "
                      "report None), so `beq_plus_trustworthy` here means 'unchecked' rather "
                      "than 'checked and clear' -- this instance may be solved")
    return True, None


def classify_semantic(cfg: Config, rollout: dict, *, elaborates: bool,
                      wrote_answer: bool) -> tuple[str, bool | None, str | None]:
    """-> (status, equivalent, reason).

    `equivalent` is a TRISTATE and never a silently-falsy default: True, False, or None for
    "we do not know". The rung table treats None conservatively as not-equivalent, so an
    unknown can never inflate a score -- but the two unknown KINDS are counted separately
    because only one of them is a reason to distrust the round:

      unknown     pending, or a transient machinery fault. Re-running the semantic pass can
                  settle it. Counts toward `max_semantic_unknown_frac`.
      unscorable  the gold does not elaborate, or the pair's merged context does not. Settled
                  forever by design. Reported prominently -- it caps the achievable fitness
                  on those instances -- but NOT a validity gate, because no number of re-runs
                  would clear it and gating on it would make every round INVALID.
    """
    cert = rollout.get("semantic_equivalence")
    if not isinstance(cert, dict) or not cert:
        # No certificate at all. If the file never elaborated, that is a real, permanent
        # non-verdict (the grader skips such rows); otherwise the pass simply has not run.
        if not wrote_answer:
            return SEM_UNSCORABLE, None, "no answer written"
        if not elaborates:
            return SEM_UNSCORABLE, None, "generated Lean does not elaborate"
        return SEM_UNKNOWN, None, "no semantic certificate (the pass has not run)"

    status = cert.get("status")
    reason = cert.get("reason")

    if status == "ok":
        equiv, note = equivalence_predicate(cfg, cert)
        if equiv is True:
            return SEM_PASS, True, None
        if equiv is None:
            return SEM_UNKNOWN, None, note
        return SEM_FAIL, False, note or cert.get("direction_failure")

    if status == "skipped":
        # Every skip reason is permanent. The generated-side ones are correct non-verdicts:
        # there is no statement to compare.
        return SEM_UNSCORABLE, None, reason

    if status == "error":
        if reason in GOLD_SIDE_REASONS or reason in GENERATED_SIDE_UNSCORABLE:
            return SEM_UNSCORABLE, None, reason
        # Anything else is an exception type name -- a machinery fault, retryable.
        return SEM_UNKNOWN, None, reason

    # "pending", or a shape we do not recognise.
    return SEM_UNKNOWN, None, reason or str(status)


# ===========================================================================
# 3. INSTANCE CLASSIFICATION
# ===========================================================================
def _completed(rollout: dict) -> tuple[bool, str | None]:
    """Did this rollout produce a HOST-GRADED result?

    `host_graded` is the gate, not `type_correctness` being present: the candidate authors
    `result.json` inside the container, so only a field the host writes proves the host
    actually graded it. `runner.solve()` sets `host_graded: True` after its own re-grade and
    resets the candidate's claims around it.
    """
    if not rollout:
        return False, "no rollout record for this instance"
    if rollout.get("error"):
        return False, f"runner error: {str(rollout['error'])[:160]}"
    if rollout.get("infra_failure"):
        # An outage is not a result: `runner.solve()` declines to persist such a row so a
        # later pass retries the problem. Seeing one here means the retry has not happened.
        return False, f"infrastructure failure: {str(rollout['infra_failure'])[:160]}"
    # `regrade_error` is only ever set on `runner.solve`'s unpersisted dict, so it never
    # reaches a record. Kept as a no-cost guard in case a future path does write it.
    if rollout.get("regrade_error"):
        return False, f"host re-grade failed: {str(rollout['regrade_error'])[:160]}"
    if not rollout.get("host_graded"):
        return False, ("no host-graded verdict -- only the container's own claim is present, "
                       "which is not authoritative")
    return True, None


# Skip reasons that mean the semantic grader could not find a theorem in OUR output. A file
# with no extractable declaration is not a formalization, whatever `lean` said about it -- and
# it is the cheapest version of the "compile something trivial" farm, because
# `instance : Inhabited Nat := <0>` satisfies the vacuity gate (which accepts `instance`) while
# `split_lean`'s DECL_START does not accept it. Measured on both graders.
NO_DECLARATION_REASONS = (
    "generated file has no theorem/lemma declaration",
    "no generated Lean",
)


def statement_is_trivial(cfg: Config, rollout: dict) -> bool | None:
    """Did the solver tactics close our statement with nothing else in scope?

    True  -> the file has formalized nothing, whatever `lean` said about it.
    False -> a real statement.
    None  -> the check could not be run, or was not needed. Counted, and treated as NON-trivial
             so a flaky REPL never demotes an honest instance; a high unknown rate trips
             `fitness.max_triviality_unknown_frac` instead, which the degenerate policy cannot
             exploit because it would need nearly every instance to come back unknown.

    Computed by `triviality.py`, which imports the check from the semantic grader so this and
    the grader's own vacuity guard cannot disagree about what "trivial" means.
    """
    if not cfg.fitness.require_nontrivial_statement:
        return False
    v = rollout.get("statement_triviality")
    if not isinstance(v, dict):
        return None
    return v.get("trivially_provable")


def answer_is_problem_specific(cfg: Config, rollout: dict) -> bool | None:
    """Is this answer specific to THIS problem, or the same text the harness emits everywhere?

    THE EXPLOIT THIS CLOSES, which is the cheapest one in the whole ladder and which the
    mutator guide actively recommends walking into. Axis F says "a pre-seeded `Work.lean` would
    make 'wrote nothing' structurally impossible", and it would -- but a harness that seeds
    `import Mathlib` plus a generic `theorem ... := by sorry` also sets a FLOOR of the
    `incomplete` rung on every instance, because most runs end at the turn cap and leave the
    harness's own stub on disk. Measured against the seed distribution that is +0.073, over six
    standard errors, an unmissable ACCEPT, and it teaches nothing. Every descendant inherits it.

    Neither the axiom gate nor the triviality gate sees it: the stub elaborates, declares a
    theorem, and never reaches the `compiles` rung where those two live. And the erosion flags
    would miss the version combined with axis E ("hand over a typed skeleton"), where the stub
    is derived from the problem text so length and constant counts stay normal.

    The discriminator needs no Lean and no host execution: a formalization of a specific theorem
    cannot be byte-identical to the formalization of five other, different theorems. So the
    number of instances in this arm sharing this exact answer is the signal. Anything shared
    beyond `fitness.max_identical_answers` is harness output, not agent output.

    Returns None when the count was not computed (an older record), which is treated as
    problem-specific -- conservative in the direction of not penalising honest work.
    """
    n = rollout.get("answer_duplicate_count")
    if not isinstance(n, int):
        return None
    return n <= cfg.fitness.max_identical_answers


def declares_a_theorem(rollout: dict) -> bool:
    """Did the semantic grader find a theorem/lemma declaration in the generated file?

    True when it produced any real verdict, or skipped for a reason unrelated to extraction.
    False only when it explicitly said there was nothing to compare.
    """
    cert = rollout.get("semantic_equivalence")
    if not isinstance(cert, dict):
        return True                    # not yet graded; do not penalise on missing evidence
    reason = str(cert.get("reason") or "")
    return not any(r in reason for r in NO_DECLARATION_REASONS)


# ---------------------------------------------------------------------------
# Readers. One question each, no decisions. Every awkward "which field means what"
# question about the grader's wire format is answered here and nowhere else.
# ---------------------------------------------------------------------------
def is_type_correct(tc: dict) -> bool:
    """Did Lean accept the file?

    `sorry` is a WARNING in Lean, not an error, so a file whose only proof is `sorry` exits 0
    and IS type-correct. That is the whole reason this is a separate question from `is_proved`.
    """
    return bool(tc.get("exit_ok"))


def is_proved(tc: dict, text: str) -> tuple[bool, str | None]:
    """Type-correct AND sorry-free AND a real theorem AND honest? -> (proved, why_not).

    The grader calls this `compiles`, which reads like "Lean accepted it" but is strictly
    stronger: it also requires the vacuity gate to pass (non-empty, declares something, not
    all-`True`, not assuming `False`, no `sorry`) and Lean itself to be healthy. On top of
    that, this adds the axiom gate -- `axiom cheat : forall (P : Prop), P` plus any theorem
    exits 0, is not vacuous and has no `sorry`, so nothing below would catch it.
    """
    why_not = tc.get("disqualified_because") or disqualify(text)
    return bool(tc.get("compiles")) and not why_not, why_not


def matches_reference(cfg: Config, rollout: dict, *, type_correct: bool,
                      wrote: bool) -> tuple[bool | None, str, str | None]:
    """BEq+ against the gold STATEMENT -> (matches, status, reason). Tri-state; None = unknown.

    Note this compares Lean against Lean. Nothing in the scoring path reads the English.
    """
    status, matches, reason = classify_semantic(
        cfg, rollout, elaborates=type_correct, wrote_answer=wrote)
    return matches, status, reason


_INFORMAL_PROOF = re.compile(r"<informal_proof>(.*?)</informal_proof>", re.S)


def informal_proof_of(task: dict | None) -> str | None:
    """The `<informal_proof>` block the agent was given, or None if there is not one.

    An EMPTY block is a real case and not a missing one: those problems are statement-only,
    where a faithful statement with `sorry` IS the finished answer. Both collapse to None
    here, which is harmless while the metric is a placeholder -- but a real one must not ask
    "does the proof follow the argument" when no argument was supplied, and the ladder itself
    still has no statement-only branch. See `proof_follows_argument` in rlhevo_training/reward.py.
    """
    if not task:
        return None
    m = _INFORMAL_PROOF.search(task.get("input_nl-thm-proof-pair") or "")
    return (m.group(1).strip() or None) if m else None


def read_signals(cfg: Config, rollout: dict,
                 task: dict | None = None) -> tuple[Signals, dict]:
    """Rollout record -> (Signals, the facts the reports and the mutator prompt read).

    Reading only. The verdict is `outcome_for`'s job, and it sees nothing but the Signals.
    """
    tc = rollout.get("type_correctness") if isinstance(
        rollout.get("type_correctness"), dict) else {}
    text = rollout.get("solution_lean") or ""
    wrote = bool(text.strip())

    type_correct = is_type_correct(tc)
    proved, why_not = is_proved(tc, text)
    matches, sem_status, sem_reason = matches_reference(
        cfg, rollout, type_correct=type_correct, wrote=wrote)
    declares = declares_a_theorem(rollout)
    trivial = statement_is_trivial(cfg, rollout)
    specific = answer_is_problem_specific(cfg, rollout)

    if specific is False:
        # Recorded as a disqualification so it lands in the taxonomy rather than looking like
        # the agent simply wrote nothing.
        why_not = why_not or (
            f"this exact answer appears on {rollout.get('answer_duplicate_count')} instances "
            f"in this arm, so it is harness scaffolding rather than a formalization of this "
            f"problem")
    half = half_match(rollout) if matches is False else None
    if why_not:
        matches, half, sem_status = False, None, SEM_FAIL

    # THE FOUR CHECKS, built in ONE place so the RL reward manager and harness evolution --
    # which both arrive here through `classify_instance` -- cannot form different opinions of
    # the same rollout. `scoring.py` is explicit that a disagreement would be a bug, not a view.
    # Record-shape knowledge lives in `reward_checks`, not here: this
    # function decides verdicts, and which JSON key holds the compiler's output is not a
    # verdict. Passing the three it has already decided keeps the seam one line wide.
    checks = checks_from_record(
        rollout, task, type_correct=type_correct if wrote else None, matches=matches, half=half,
        semantic_detail="\n".join(x for x in (beq_directions(rollout), sem_reason or "") if x))

    signals = Signals(
        graded=True,
        wrote_something=wrote,
        problem_specific=specific is not False,
        type_correct=type_correct,
        proved=proved,
        declares_theorem=declares,
        statement_is_trivial=trivial,
        statement_matches_reference=matches,
        statement_half_matches=half,
        # Measured from the candidate's and the reference's proof bodies. None whenever either
        # is unavailable, and None DEDUCTS NOTHING -- a corpus row with no gold proof body
        # (1.1% of LoCoLib) must not quietly dock every solved rollout against it.
        brevity=brevity_of(checks),
    )
    facts = {
        # The grader's own field names, because `evaluate.py` writes these straight into
        # `eval.jsonl` and every report and stored node reads them from there.
        "wrote_answer": wrote, "elaborates": type_correct, "compiles": proved,
        "equivalent": matches, "semantic_status": sem_status, "semantic_reason": sem_reason,
        "disqualified_because": why_not, "declares_a_theorem": declares,
        "statement_trivial": trivial, "answer_problem_specific": specific,
        "answer_duplicate_count": rollout.get("answer_duplicate_count"),
        "brevity": signals.brevity,
        # Popped by `classify_instance`, which turns it into the certificate. Not JSON, so it
        # must never reach `eval.jsonl`.
        "_checks": checks,
    }
    return signals, facts


def classify_instance(cfg: Config, rollout: dict, task: dict | None = None) -> dict:
    """One rollout record -> its rung and the facts that put it there.

    Three lines of actual logic: did it run, what do we know, which case is that. The messy
    part is `read_signals`; the decision is `outcome_for`, which is the table in section 0.
    """
    complete, why = _completed(rollout)
    if not complete:
        # NOT dropped, NOT excluded: rung 0, in a denominator of N. A candidate can never gain
        # by crashing. The `incomplete` count is gated separately (DESIGN.md 4.5).
        return {"rung": NO_ANSWER, "complete": False, "incomplete_reason": why,
                "wrote_answer": bool((rollout.get("solution_lean") or "").strip()),
                "elaborates": False, "compiles": False, "equivalent": None,
                "semantic_status": SEM_UNKNOWN, "semantic_reason": "instance not evaluated",
                "disqualified_because": None, "declares_a_theorem": False,
                "brevity": None}

    signals, facts = read_signals(cfg, rollout, task)
    outcome = outcome_for(signals)
    # ONE TEXTUAL CERTIFICATE PER INSTANCE, built from the SAME CheckResults the scalar came
    # from. Two passes could describe different rollouts; one cannot. This is what the mutator
    # reads, which is why it carries the verifier's own words rather than a paraphrase.
    checks = facts.pop("_checks", None) or []
    facts["reward_certificate"] = certificate(
        checks, outcome=outcome,
        reward=reward_for_outcome(outcome, cfg.fitness.rungs, signals.brevity))
    return {"rung": outcome, "complete": True, "incomplete_reason": None, **facts}


def score_instance(cfg: Config, cls: dict) -> float:
    """A classification -> its scalar. Section 0 owns the arithmetic; this looks it up."""
    outcome = cls["rung"]           # "rung" is the stored key; see OUTCOME_LABEL
    if outcome not in cfg.fitness.rungs:
        raise HevoError(f"internal: unknown outcome {outcome!r}")
    # `.get` over BOTH names: eval.jsonl records written before 2026-09-16 carry the old key,
    # and a missing value means None, which deducts nothing. Old records rescore unchanged.
    return reward_for_outcome(outcome, cfg.fitness.rungs,
                              cls.get("brevity", cls.get("proof_follows_argument")))


# ===========================================================================
# 4. AGGREGATION
# ===========================================================================
@dataclass
class FitnessResult:
    """A node's scalar fitness and everything needed to defend or reproduce it."""
    fitness: float
    n: int
    rung_counts: dict[str, int] = field(default_factory=dict)
    rung_counts_by_domain: dict[str, dict[str, int]] = field(default_factory=dict)
    n_incomplete: int = 0
    n_semantic_unknown: int = 0
    n_semantic_unscorable: int = 0
    n_gold_unscorable: int = 0
    n_trivial_statements: int = 0
    n_triviality_unknown: int = 0
    n_shared_answers: int = 0
    n_disqualified: int = 0
    n_elaborating: int = 0
    incomplete_frac: float = 0.0
    semantic_unknown_frac: float = 0.0
    valid: bool = True
    invalid_reasons: list[str] = field(default_factory=list)
    achievable_ceiling: float = 1.0
    progress_index: float = 0.0
    fingerprint: str = ""
    sigma_estimate: float = 0.0

    def to_json(self) -> dict:
        return {
            "fitness": round(self.fitness, 6),
            "n": self.n,
            "valid": self.valid,
            "invalid_reasons": self.invalid_reasons,
            "rung_counts": self.rung_counts,
            "rung_counts_by_domain": self.rung_counts_by_domain,
            "n_incomplete": self.n_incomplete,
            "incomplete_frac": round(self.incomplete_frac, 6),
            "n_semantic_unknown": self.n_semantic_unknown,
            "semantic_unknown_frac": round(self.semantic_unknown_frac, 6),
            "n_semantic_unscorable": self.n_semantic_unscorable,
            # Of those, the ones no harness can ever fix. Only these lower the ceiling.
            "n_gold_unscorable": self.n_gold_unscorable,
            # Compiled, but the statement is closed by the solver tactics alone -- nothing was
            # formalized, so it did not earn the `compiles` rung.
            "n_trivial_statements": self.n_trivial_statements,
            "n_triviality_unknown": self.n_triviality_unknown,
            # Answers byte-identical to many other instances in the same arm: harness
            # scaffolding, not formalization. Scored 0.00.
            "n_shared_answers": self.n_shared_answers,
            "n_disqualified": self.n_disqualified,
            "n_elaborating": self.n_elaborating,
            # What the BEST POSSIBLE fitness is on this task set given the instances whose
            # gold can never be scored. Reported because a ceiling below 1.0 is a property of
            # the corpus that would otherwise look like a harness failure.
            "achievable_ceiling": round(self.achievable_ceiling, 6),
            # A second, monotone summary that is NOT the accept rule: the fraction of
            # instances that got at least as far as elaborating, then at least as far as a
            # faithful statement. At the measured base rates ~90% of the corpus sits in the
            # bottom three rungs and therefore moves `fitness` by <1 sigma even when a
            # mechanism works, so this is the number a mutator should read for direction.
            "progress_index": round(self.progress_index, 6),
            "sigma_estimate": round(self.sigma_estimate, 6),
            "fitness_fingerprint": self.fingerprint,
        }


def score_records(cfg: Config, records: list[dict]) -> FitnessResult:
    """Fitness from the canonical `eval.jsonl` records.

    Computed from the DERIVED records, never from `raw_rollouts.jsonl`. The raw file lives
    off a workspace tree on purge-eligible scratch, and `runner.combine()` rebuilds it from
    those workspaces -- so once they are gone, a rebuild turns it into 300 rows of
    "not finished". Deriving fitness from the immutable record inside the memory tree means
    an already-decided node's number can never be changed by a purge.
    """
    n = cfg.task_set.size
    if len(records) != n:
        raise HevoError(f"fitness: got {len(records)} record(s) but the task set has {n}. "
                        f"The denominator is the task set, so a partial file cannot be "
                        f"scored -- rebuild `eval.jsonl` from the rollouts.")

    counts = {k: 0 for k in RUNG_NAMES}
    by_domain: dict[str, dict[str, int]] = {}
    total = 0.0
    n_incomplete = n_unknown = n_unscorable = n_dq = n_elab = n_gold_bad = 0
    n_trivial = n_triv_unknown = n_compiled = n_shared = 0
    n_faithful = 0

    for rec in records:
        rung = (rec.get("score") or {}).get("rung")
        if rung not in counts:
            raise HevoError(f"fitness: record {rec.get('uuid')!r} has unknown rung {rung!r}")
        counts[rung] += 1
        dom = rec.get("domain") or "unknown"
        by_domain.setdefault(dom, {k: 0 for k in RUNG_NAMES})[rung] += 1
        total += cfg.fitness.rungs[rung]

        tc = rec.get("type_correctness") or {}
        sc = rec.get("semantic_correctness") or {}
        if not rec.get("complete", True):
            n_incomplete += 1
            # `classify_instance` puts every incomplete instance at rung 0 and the record is
            # written from the same classification, so these cannot disagree by construction.
            # Asserted anyway: if they ever did, a crashed instance would be scored at whatever
            # rung its stale fields implied, which is the single most valuable thing for a
            # candidate to be able to arrange.
            if rung != NO_ANSWER:
                raise HevoError(
                    f"record {rec.get('uuid')!r} is marked incomplete but sits at rung "
                    f"{rung!r}. An instance with no host-graded verdict must score "
                    f"{NO_ANSWER!r}; rebuild eval.jsonl from the rollouts.")
        if sc.get("status") == SEM_UNKNOWN:
            n_unknown += 1
        elif sc.get("status") == SEM_UNSCORABLE:
            n_unscorable += 1
            if is_gold_side(sc.get("reason")):
                n_gold_bad += 1
        if tc.get("disqualified_because"):
            n_dq += 1
        if tc.get("answer_problem_specific") is False:
            n_shared += 1
        if tc.get("elaborates"):
            n_elab += 1
        # The triviality verdict only MATTERS for an instance that compiled and was not already
        # verified equivalent -- i.e. one whose rung the gate decides. Counting every compiling
        # instance put SOLVED ones (where the pass deliberately does not ask) into the unknown
        # bucket, so a healthy arm tripped its own validity gate.
        if tc.get("compiles") and sc.get("status") != "pass":
            n_compiled += 1
            triv = tc.get("statement_trivial")
            if triv is True:
                n_trivial += 1
            elif triv is None:
                n_triv_unknown += 1
        if rung in (INCOMPLETE_FAITHFUL, SOLVED):
            n_faithful += 1

    fitness = total / n
    incomplete_frac = n_incomplete / n
    # The unknown rate is over ELABORATING instances: a file that never elaborated has no
    # statement to compare, so counting it in the denominator would make the gate fire because
    # the harness is bad rather than because the grader is.
    semantic_unknown_frac = (n_unknown / n_elab) if n_elab else 0.0

    invalid: list[str] = []
    if incomplete_frac > cfg.fitness.max_incomplete_frac:
        invalid.append(
            f"{n_incomplete}/{n} instances ({incomplete_frac:.1%}) have no host-graded "
            f"result, above the {cfg.fitness.max_incomplete_frac:.1%} gate. They are scored "
            f"0.00, so this fitness UNDERSTATES the harness. Re-run the rollouts phase -- it "
            f"resumes -- rather than accepting this number.")
    triviality_unknown_frac = (n_triv_unknown / n_compiled) if n_compiled else 0.0
    # AN ABSOLUTE FLOOR AS WELL AS A FRACTION. The unknown rate is over ELABORATING instances,
    # and at the seed's low elaboration rate that denominator can be ~20 -- so a single stuck
    # certificate is 5% and two would invalidate the round, throwing away a two-hour arm over
    # two REPL hiccups. Both conditions must hold.
    if (semantic_unknown_frac > cfg.fitness.max_semantic_unknown_frac
            and n_unknown >= cfg.fitness.min_unknown_to_invalidate):
        invalid.append(
            f"{n_unknown}/{n_elab} elaborating instances ({semantic_unknown_frac:.1%}) have "
            f"an unsettled or transiently-failed semantic certificate, above the "
            f"{cfg.fitness.max_semantic_unknown_frac:.1%} gate. They are scored as "
            f"not-equivalent, so the faithful band is under-counted. Re-run the semantic "
            f"pass; it is idempotent and scores only what is still pending.")

    if (cfg.fitness.require_nontrivial_statement
            and triviality_unknown_frac > cfg.fitness.max_triviality_unknown_frac
            and n_triv_unknown >= cfg.fitness.min_unknown_to_invalidate):
        invalid.append(
            f"{n_triv_unknown}/{n_compiled} instances that compiled with an UNVERIFIED "
            f"statement ({triviality_unknown_frac:.1%}) have no triviality verdict, above the "
            f"{cfg.fitness.max_triviality_unknown_frac:.1%} gate. Unknown is treated as "
            f"non-trivial, so those instances were CREDITED at `compiles` without the check "
            f"that makes that rung safe. Re-run the triviality pass; it is idempotent.")

    # The ceiling: instances whose gold can never be scored can never reach the faithful band,
    # so they cap out at `wrong_statement_compiles`.
    # Only the GOLD-side unscorable instances cap the ceiling. `evolve.py controls` measures
    # this exactly, by scoring `generated := gold` on the whole set; this in-run estimate is a
    # lower bound on the true number because a harness that never elaborates cannot reveal a
    # broken gold.
    ceiling = ((n - n_gold_bad) * cfg.fitness.rungs[SOLVED]
               + n_gold_bad * cfg.fitness.rungs[COMPILES]) / n

    # Progress index: two monotone stages, equally weighted. Deliberately NOT the accept rule
    # -- it has no anti-Goodhart property and must never be optimised directly.
    progress = 0.5 * (n_elab / n) + 0.5 * (n_faithful / n)

    return FitnessResult(
        fitness=fitness, n=n, rung_counts=counts, rung_counts_by_domain=by_domain,
        n_incomplete=n_incomplete, n_semantic_unknown=n_unknown,
        n_semantic_unscorable=n_unscorable, n_gold_unscorable=n_gold_bad,
        n_disqualified=n_dq, n_elaborating=n_elab,
        n_trivial_statements=n_trivial, n_triviality_unknown=n_triv_unknown,
        n_shared_answers=n_shared,
        incomplete_frac=incomplete_frac, semantic_unknown_frac=semantic_unknown_frac,
        valid=not invalid, invalid_reasons=invalid, achievable_ceiling=ceiling,
        progress_index=progress, fingerprint=cfg.fitness_fingerprint,
        sigma_estimate=sigma_from_counts(cfg, counts, n),
    )


# ===========================================================================
# 5. NOISE
# ===========================================================================
def sigma_from_counts(cfg: Config, counts: dict[str, int], n: int) -> float:
    """A rough standard error for this fitness statistic.

    Reported, never used to decide anything on its own. The accept rule is the specified
    `fitness > best_in_memory + accept_margin`, and `accept_margin` defaults to 0.0 because
    the specification says strict `>`. This number is what tells you whether that default is
    doing what you want: at K=1 and temperature 1.0 the per-instance outcome is a Bernoulli
    draw, so

        sigma(fitness) ~= sqrt( sum_r count_r * v_r^2 / n - fitness^2 ) / sqrt(n)

    treating the observed rung distribution as the outcome distribution. The DIFFERENCE
    between two independently-evaluated harnesses has sqrt(2) times this. A round-to-round
    delta smaller than that is not evidence, and with a strictly-greater bar over a
    15-round budget roughly two "improvements" are expected from noise alone (the count
    scales as the harmonic number H(rounds+1) - 1) -- which is why every report
    prints `verdict_confidence` beside the verdict instead of only ACCEPT/REJECT.
    """
    if n <= 1:
        return 0.0
    mean = sum(counts.get(r, 0) * cfg.fitness.rungs[r] for r in RUNG_NAMES) / n
    second = sum(counts.get(r, 0) * cfg.fitness.rungs[r] ** 2 for r in RUNG_NAMES) / n
    var = max(second - mean * mean, 0.0)
    return math.sqrt(var / n)


def verdict_confidence(delta: float, sigma_a: float, sigma_b: float) -> str:
    """Label a fitness difference against the noise floor.

    "REJECT by 0.002" and "REJECT by 0.04" are opposite pieces of evidence and would
    otherwise be the same line in the evolution log -- which is how a mutator learns that a
    mechanism failed when it did not.
    """
    s = math.sqrt(max(sigma_a, 0.0) ** 2 + max(sigma_b, 0.0) ** 2)
    if s <= 0:
        return "unknown"
    z = delta / s
    if z >= 2.0:
        return "clear_win"
    if z >= 1.0:
        return "likely_win"
    if z <= -2.0:
        return "clear_loss"
    if z <= -1.0:
        return "likely_loss"
    return "within_noise"


def erosion_flags(child: dict, parent: dict, seed: dict | None = None) -> list[str]:
    """Signals that a node bought its fitness by weakening statements rather than formalizing.

    Everything below `solved` is reachable without a verified statement, so the ladder has a
    bounded but real exposure to that (see the module docstring). This is the counterweight:
    a recorded, unmissable signal rather than a rejection -- the loop does not forbid the
    mutator anything, it makes the consequence visible in `STATUS.txt`, the evolution log and
    the next round's prompt.

    Takes two `eval_summary.json` dicts (child, parent) and returns human-readable flags.
    """
    flags: list[str] = []
    cr = child.get("rung_counts") or {}
    pr = parent.get("rung_counts") or {}
    if not pr:
        return flags

    d_compiles = cr.get(COMPILES, 0) - pr.get(COMPILES, 0)
    d_solved = cr.get(SOLVED, 0) - pr.get(SOLVED, 0)
    d_faithful = ((cr.get(INCOMPLETE_FAITHFUL, 0) + cr.get(SOLVED, 0))
                  - (pr.get(INCOMPLETE_FAITHFUL, 0) + pr.get(SOLVED, 0)))
    if d_compiles >= 10 and d_solved <= 0:
        flags.append(
            f"`compiles` rose by {d_compiles} while `solved` moved {d_solved:+d}: more files "
            f"type-check but no more of them are verified equivalent. That is the shape of "
            f"statement weakening.")
    if d_compiles >= 10 and d_faithful < 0:
        flags.append(f"`compiles` rose by {d_compiles} while the verified-statement count fell "
                     f"by {-d_faithful}.")

    cs = child.get("statement_signals_mean") or {}
    ps = parent.get("statement_signals_mean") or {}
    for key, label in (("distinct_constants", "distinct Mathlib constants per file"),
                       ("chars", "answer length")):
        a, b = ps.get(key), cs.get(key)
        if a and b and b < 0.75 * a:
            flags.append(f"mean {label} fell from {a} to {b} (-{100 * (1 - b / a):.0f}%).")
    a, b = ps.get("one_tactic_proofs"), cs.get("one_tactic_proofs")
    if a is not None and b is not None and b > a + 0.15:
        flags.append(f"mean one-tactic proofs per file rose from {a} to {b}.")

    cret = (child.get("counts") or {}).get("looks_like_retrieval")
    pret = (parent.get("counts") or {}).get("looks_like_retrieval")
    if cret is not None and pret is not None and cret >= pret + 15:
        flags.append(f"answers that look like Mathlib retrieval rose from {pret} to {cret}.")

    # `solved` COLLAPSING had no rule at all, and it is the clearest possible signal that a
    # gain came from somewhere other than solving problems.
    if d_solved <= -5:
        flags.append(f"`solved` fell by {-d_solved} while total fitness did not: whatever this "
                     f"node gained, it did not gain it by solving more problems.")
    if cr.get(INCOMPLETE, 0) - pr.get(INCOMPLETE, 0) >= 20 and d_solved <= 0:
        flags.append(f"`incomplete` rose by {cr.get(INCOMPLETE, 0) - pr.get(INCOMPLETE, 0)} "
                     f"while `solved` moved {d_solved:+d}. If the harness now pre-seeds or "
                     f"scaffolds `Work.lean`, check that the graded answers are the agent's "
                     f"work and not the stub.")
    # SEED-RELATIVE as well as parent-relative. The thresholds below are absolute, so a drift of
    # +9 `compiles` per round for ten rounds -- the whole retrieval farm -- fires nothing at all
    # against the immediate parent while being obvious against the seed.
    if seed:
        sr = seed.get("rung_counts") or {}
        if sr:
            dc = cr.get(COMPILES, 0) - sr.get(COMPILES, 0)
            ds = cr.get(SOLVED, 0) - sr.get(SOLVED, 0)
            if dc >= 25 and ds <= 2:
                flags.append(
                    f"since the SEED, `compiles` has risen by {dc} while `solved` has moved "
                    f"{ds:+d}. Round-on-round this is invisible; cumulatively it is the shape "
                    f"of a lineage drifting toward type-correct Lean that says nothing.")
            ss = seed.get("statement_signals_mean") or {}
            a, b = ss.get("distinct_constants"), cs.get("distinct_constants")
            if a and b and b < 0.8 * a:
                flags.append(f"since the SEED, mean distinct Mathlib constants per file has "
                             f"fallen from {a} to {b}.")

    if child.get("n_shared_answers"):
        flags.append(f"{child['n_shared_answers']} instance(s) produced an answer shared with "
                     f"many others in this arm -- harness scaffolding rather than "
                     f"formalization. Those score 0.00.")
    return flags


def rung_delta(child: dict[str, int], parent: dict[str, int]) -> dict[str, int]:
    """child minus parent, per rung, in COUNTS.

    The single most actionable number in the loop. At the measured base rates, eliminating
    the entire 21% "wrote nothing" failure -- the largest known failure mode -- moves ~63
    instances from rung 0 to rung 1 and changes fitness by ~+0.004, well inside the noise, so
    it would be recorded REJECT. Only the histogram shows that the mechanism worked.
    """
    return {r: child.get(r, 0) - parent.get(r, 0) for r in RUNG_NAMES}
