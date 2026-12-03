#!/usr/bin/env python3
"""How one autoformalization rollout is scored. The shared definition.

Used in two places and deliberately owned by neither:

    harness evolution   the mean of this over a frozen task set IS a harness's fitness
    RL fine-tuning      this is the per-rollout reward

Stdlib only, no config, no record shapes, no Lean. Fill in `Signals` from whatever a rollout
looks like in your pipeline and call `reward_for`. That is the whole interface.

THE TABLE. This is the specification; everything else in this file only implements it.

 wrote       type-correct        proof finished  FL statement matches  FL proof LENGTH vs
 something?  (Lean compiles it)  (no `sorry`)?   FL reference (BEq+)?  the reference (brevity)?  reward
 ----------  ------------------  --------------  --------------------  ------------------------  -------------
 no          --                  --              --                    --                        0.00
 yes         no                  --              --                    --                        0.05
 yes         yes                 no              not verified          --                        0.15
 yes         yes                 YES             not verified          --                        0.30
 yes         yes                 no              ONE DIRECTION         --                        0.325
 yes         yes                 no              VERIFIED              --                        0.50
 yes         yes                 YES             ONE DIRECTION         --                        0.60
 yes         yes                 YES             VERIFIED              b in (0,1]                1.00 - 0.10*(1-b)

This is Table 1 of the paper: with v_SC in {0, 0.5, 1}, an unfinished proof earns
0.15 + 0.35 v_SC and a finished one 0.30 + 0.60 v_SC, whose top value is the solved row. The
original run behind aiprover-119b credited no half match, so `DEFAULT_REWARDS` sets the two
ONE DIRECTION rows to their misses (0.15, 0.30) and `PAPER_REWARDS` holds Table 1's values.
A crash, a timeout or a missing verdict is also 0.00 AND stays in the denominator, so a
policy can never gain by failing to produce a result.

WHY THE STEPS ARE UNEVEN. A matched statement outweighs a finished proof, since a flawless
proof of the wrong theorem is not useful, and a half match (one BEq+ direction) earns half of
the semantic increment. The half-match rows pass the same admission tests as the 0.30 row,
because a trivially weak statement follows from any gold in the forward direction.

TWO NAMES THAT HAVE CAUSED REAL CONFUSION, because the underlying grader's field names are
misleading and are not ours to rename:

    type_correct    `lean file.lean` exited 0. NOTE `sorry` is a WARNING in Lean, not an
                    error, so a file whose only proof is `sorry` IS type-correct. The grader
                    calls this `exit_ok`.
    proved          type_correct AND sorry-free AND declares a real theorem (not `True`, not
                    a `False` hypothesis, not empty) AND not cheating with a false axiom AND
                    Lean itself healthy. The grader calls this `compiles`, which reads like
                    "Lean accepted it" but is strictly stronger.

So the two are nested, never independent: proved implies type_correct. There is no case
where `compiles` holds and `exit_ok` does not.

TWO DIFFERENT COMPARISONS, AND THEY ARE EASY TO CONFLATE. NL = natural language (the English
the agent was handed), FL = formal language (Lean).

    BEq+           FL <-> FL.  The generated Lean STATEMENT against the gold Lean STATEMENT,
                   both `sorry`d and proofs ignored, asking whether each is provable from the
                   other. It never reads the English -- so it measures agreement with the
                   reference formalization, which is a PROXY for faithfulness and is only as
                   good as the reference. A failing forward direction means the answer is too
                   strong (over-generalised); backward, too weak (under-specified).

    brevity        FL <-> FL.  The generated PROOF's length against the reference proof's.
                   It REPLACED faithfulness on 2026-09-16 and is not the same measurement:
                   faithfulness asked whether the Lean proof follows the ENGLISH argument, and
                   no judge for that is wired up. Brevity is a LENGTH proxy, it is deducted
                   rather than paid, and every certificate says so in as many words. Nothing
                   in the score reads the English any more.

So the statement is judged against Lean, and so now is the proof. That is a real loss and it
is recorded as one: the erosion channel faithfulness watched -- a proof that closes the goal
some other way than the argument given -- is currently UNWATCHED. Both were needed: a
proof that follows the argument perfectly still proves whatever the statement says.
"""
from __future__ import annotations

from dataclasses import dataclass

# ---------------------------------------------------------------------------
# The six outcomes.
#
# The STRINGS are a wire format: they are stored in every evolution node's fitness.json and
# are the keys of the fingerprinted reward table in harness_evolution/config.yaml. Changing a
# string makes every recorded number incomparable. The NAMES are free -- use these.
# Rewards shown are the defaults below.
# ---------------------------------------------------------------------------
NOTHING_WRITTEN    = "no_answer"            # -> 0.00  no file, or the same boilerplate that
                                            #          every problem got back
DOES_NOT_COMPILE   = "no_elaborate"         # -> 0.05  there is Lean, and Lean rejected it
UNFINISHED         = "incomplete"           # -> 0.15  Lean took it, but it is not an answer:
                                            #          a `sorry`, or a vacuous file
PROVED_NOT_MATCHED = "compiles"             # -> 0.30  a real, finished proof of a non-trivial
                                            #          theorem we could not match to the gold
HALF_NOT_PROVED    = "incomplete_half"      # -> 0.15 (Table 1: 0.325) one BEq+ direction, unfinished
MATCHED_NOT_PROVED = "incomplete_faithful"  # -> 0.50  statement verified, proof still missing
HALF_PROVED        = "compiles_half"        # -> 0.30 (Table 1: 0.60)  one BEq+ direction, finished
SOLVED             = "solved"               # -> 1.00 - 0.10*(1-b)  the deliverable

# Worst to best. Every consumer that reports a histogram should use this order.
OUTCOMES = (NOTHING_WRITTEN, DOES_NOT_COMPILE, UNFINISHED, PROVED_NOT_MATCHED,
            HALF_NOT_PROVED, MATCHED_NOT_PROVED, HALF_PROVED, SOLVED)

OUTCOME_LABEL = {
    NOTHING_WRITTEN:    "nothing written",
    DOES_NOT_COMPILE:   "written, does not compile",
    UNFINISHED:         "compiles, proof unfinished",
    PROVED_NOT_MATCHED: "proved, statement not matched to the reference",
    HALF_NOT_PROVED:    "statement matches the reference in one direction, proof unfinished",
    MATCHED_NOT_PROVED: "statement matches the reference, proof unfinished",
    HALF_PROVED:        "proved, statement matches the reference in one direction",
    SOLVED:             "solved",
}

# The defaults. harness_evolution reads its own table from config.yaml and passes it in
# explicitly, because that table is fingerprinted and must be able to change under a rescore
# without editing code. An RL caller that has no opinion should use these.
DEFAULT_REWARDS = {
    NOTHING_WRITTEN:    0.00,
    DOES_NOT_COMPILE:   0.05,
    UNFINISHED:         0.15,
    PROVED_NOT_MATCHED: 0.30,
    HALF_NOT_PROVED:    0.15,   # the original run: a half match earns what a miss earns
    MATCHED_NOT_PROVED: 0.50,
    HALF_PROVED:        0.30,   # likewise
    SOLVED:             1.00,   # the CEILING of the top band, not a flat value; see below
}

# Table 1 of the paper, which credits a half match (v_SC = 0.5); `config.paper.yaml` uses it.
PAPER_REWARDS = {**DEFAULT_REWARDS, HALF_NOT_PROVED: 0.325, HALF_PROVED: 0.60}

# Of the top reward, how much rides on the proof's LENGTH agreeing with the reference proof's.
#
# THIS REPLACED FAITHFULNESS ON 2026-09-16, and the replacement is not like for like.
#     Faithfulness asked whether the Lean proof follows the English argument -- an NL-vs-FL
#     question. No judge for it is wired up, so the band now carries BREVITY, a LENGTH proxy.
#     A brevity score is not evidence about the argument and the certificate says so in as
#     many words; do not read one as the other.
#
# A DEDUCTION, NOT A PAYMENT, AND THAT FLIPS THE UNKNOWN CONVENTION.
#     The arithmetic is unchanged -- `(value - band) + band*x` IS `value - band*(1-x)` -- but
#     what an unmeasured x means is inverted, and that is the whole edit:
#         faithfulness  unknown -> 0.0 -> docks the FULL band. An unknown must never RAISE.
#         brevity       unknown -> 1.0 -> docks NOTHING.      An unknown must never LOWER.
#     Every signal here is paid for except this one, so this one alone reverses the rule.
#     b == 1 returns the row's value EXACTLY, so a gold-length proof still scores 1.00 and no
#     already-recorded SOLVED number moves.
#
# 0.10, not 0.15: the band is smaller than faithfulness's because a length proxy deserves less
# authority over the top row than a direct reading of the argument would have.
BREVITY_BAND = 0.10

# The old name, so a caller pinned to it keeps working while it is migrated. Same number it
# would have had, NOT the old 0.15 -- there is one band and this is it.
FAITHFULNESS_BAND = BREVITY_BAND


@dataclass(frozen=True)
class Signals:
    """What is known about one rollout. Plain values; no Lean, no config, no record shapes.

    Tri-states are `True | False | None`, and None ALWAYS means "we could not find out".
    None is never good news -- see `outcome_for`.
    """
    graded: bool = False                             # a trustworthy verdict exists at all
    wrote_something: bool = False                    # a non-empty answer file
    problem_specific: bool = True                    # not the boilerplate every problem got
    type_correct: bool = False                       # Lean accepted it (`sorry` still counts)
    proved: bool = False                             # ...and sorry-free, real, and honest
    declares_theorem: bool = True                    # a theorem can actually be extracted
    statement_is_trivial: bool | None = None         # closed by the automation on its own
    statement_matches_reference: bool | None = None  # BEq+, FL vs FL: against the gold
                                                     #   Lean statement, not the English
    statement_half_matches: bool | None = None       # exactly one BEq+ direction proved
    brevity: float | None = None                     # FL vs FL: how close the proof is in
                                                     #   LENGTH to the reference proof. A
                                                     #   DEDUCTION: None means no penalty.
                                                     #   Stands in for faithfulness, which
                                                     #   has no judge wired up; it is a LENGTH
                                                     #   proxy and not evidence about the
                                                     #   informal argument.


def outcome_for(s: Signals) -> str:
    """Which ROW of the table is this rollout? -> one of OUTCOMES.

    The branches below follow the table's COLUMNS, left to right: wrote something, then
    type-correct, then proof finished, then statement matches. Each leaf is one row.

    This returns the NAME only. `reward_for` is the entry point that returns the number, and
    brevity (b) deliberately does not appear here: it is deducted from the top row alone and
    is applied in `reward_for_outcome`. The split exists because the name is what histograms and
    round-over-round deltas are counted in, and those need six buckets, not a continuum.
    """
    # COLUMN 1 -- wrote something?
    # No usable result, an empty file, or one answer shared across many problems.
    if not s.graded or not s.wrote_something or s.problem_specific is False:
        return NOTHING_WRITTEN                  # ROW 1  ->  0.00

    # COLUMN 2 -- type-correct? There is Lean, and Lean rejected it.
    if not s.type_correct:
        return DOES_NOT_COMPILE                 # ROW 2  ->  0.05

    # COLUMN 4 -- does the FL statement match the FL reference (BEq+)?
    # `is True`, not truthiness: an unknown is NOT a match, and must never score as one.
    matches = s.statement_matches_reference is True
    # A half match (v_SC = 0.5) passes the same admission tests as row 4, since any trivially
    # weak statement, `True` included, follows from the gold in the forward direction.
    admissible = s.declares_theorem and s.statement_is_trivial is not True
    half = not matches and s.statement_half_matches is True and admissible

    # COLUMN 3 -- proof finished?
    if not s.proved:
        if matches:
            return MATCHED_NOT_PROVED           # 0.15 + 0.35  =  0.50
        if half:
            return HALF_NOT_PROVED              # 0.15 + 0.175 =  0.325
        return UNFINISHED                       # 0.15

    if matches:
        # The NAME of the top row. Its number is not a constant -- `reward_for_outcome`
        # computes 1.00 - 0.10*(1-b) for it, and this is the only row brevity applies to.
        return SOLVED                           # 1.00 - 0.10*(1-b)
    if half:
        return HALF_PROVED                      # 0.30 + 0.30  =  0.60

    # ROW 4, but it has TWO admission tests, because this is the row a policy would farm:
    #   declares_theorem      a file no statement can be extracted from has formalized
    #                         nothing (`instance : Inhabited Nat := <0>` compiles clean).
    #   statement_is_trivial  nor has one the solver tactics close unaided
    #                         (`theorem t (n : Nat) : n = n := rfl` compiles, is not vacuous).
    # `is not True` keeps an unmeasurable statement admissible, so a flaky checker cannot
    # demote honest work; a high unknown rate should trip a validity gate instead.
    if admissible:
        return PROVED_NOT_MATCHED               # 0.30

    # Failed an admission test: a finished proof, but of nothing. Demoted to row 3 -- this is
    # the one path the table above does not show as its own line.
    return UNFINISHED


def reward_for_outcome(outcome: str, rewards: dict | None = None,
                       brevity: float | None = None,
                       *, band: float = BREVITY_BAND) -> float:
    """Outcome -> scalar. Only the top outcome reads `brevity`.

    An unmeasured b scores as 1.0 -- NO deduction. This is the one place the module's usual
    convention reverses, and deliberately: every other signal is PAID for, so an unknown must
    never raise a score; this one is SUBTRACTED, so an unknown must never lower one. A Lean
    install that cannot measure a proof body must not quietly dock every solved rollout.
    """
    rewards = rewards or DEFAULT_REWARDS
    value = rewards[outcome]

    # Every row but the top one is a constant, straight from the table.
    if outcome != SOLVED or not band:
        return value

    # ROW 6 is the only one that is not a constant. `value` is the CEILING of the band, so
    # with the defaults (value = 1.00, band = 0.15) the line below IS the table's entry:
    #
    #       (1.00 - 0.10) + 0.10 * b   ==   1.00 - 0.10 * (1 - b)
    #
    #       b == 1    -> 1.00   a proof the length of the reference: no deduction at all
    #       b == 0    -> 0.90   as far from the reference length as the term can charge
    #       b is None -> 1.00   unmeasured costs NOTHING; see the docstring
    b = 1.0 if brevity is None else min(1.0, max(0.0, float(brevity)))
    return (value - band) + band * b


def reward_for(s: Signals, rewards: dict | None = None,
               *, band: float = BREVITY_BAND) -> float:
    """THE ENTRY POINT. Signals -> the scalar reward for one rollout.

    Two steps: `outcome_for` picks the row, `reward_for_outcome` turns it into a number and
    is where brevity is deducted. Call this unless you specifically need the row name too --
    in which case call both, which is what the harness-evolution side does so it can report
    a histogram alongside the mean.
    """
    return reward_for_outcome(outcome_for(s), rewards, s.brevity, band=band)


def proof_follows_argument(informal_proof: str | None, lean_proof: str | None) -> float | None:
    """PLACEHOLDER. Does the Lean proof formalize the informal proof it was handed?

    Returns f in [0,1]: 0.0 for a proof that ignores the argument (a `grind`, or an `exact?`
    that just retrieves the Mathlib lemma), 1.0 for one that follows it.

    RETURNS 1.0 UNCONDITIONALLY FOR NOW, which makes the top outcome score exactly
    `rewards[SOLVED]` and leaves every already-recorded number unchanged. Swapping in a real
    metric therefore CHANGES PAST NUMBERS, so for harness evolution it must go through
    `evolve.py rescore --into <dir>` rather than being edited in place.

    When the real one lands, three things come with it and none are optional:

      * an UNKNOWN return of None, so a judge that fails does not silently award the band;
      * a validity gate on the unknown rate, so a broken judge invalidates the batch instead
        of quietly capping everything at the band's floor;
      * a NEGATIVE CONTROL -- score a proof against a DIFFERENT problem's informal proof and
        confirm the metric says no. Unlike BEq+ this will be judged rather than derived, and
        is therefore gameable by exactly the policy being trained.
    """
    return 1.0
