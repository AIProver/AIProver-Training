#!/usr/bin/env python3
"""CHECK 4 -- how close is the proof to the reference proof in LENGTH?

Ported from `feature/RL`'s `reward/terms/brevity.py`, whose derivation and measurements stand;
what is added here is the (scalar, text) shape the other checks share.

STANDING IN FOR FAITHFULNESS, AND NOT PRETENDING TO BE IT. The faithfulness term measured
whether the Lean proof follows the English argument. There is no such judge wired up now, so
this measures a proxy -- distance from the reference proof's length -- and the certificate says
so in as many words. A reader must not mistake a brevity score for evidence about the argument.

A DEDUCTION, NOT A PAYMENT, and it applies to the TOP ROW ONLY. That gate is what stops the
obvious exploit: a three-token proof that does not prove lands on `incomplete` and never reaches
this term. Tying the target to the gold's length stops the other direction -- a policy that has
learned to solve cannot farm the band by emitting something degenerately short, because short is
scored against the gold's own length rather than against zero.

MEASURED over 18,550 LoCoLib golds with a real proof body: median 67 chars, p75 170, p90 405,
p99 1452, max ~7.3k. That spread is why the ratio is SOFTENED.
"""
from __future__ import annotations

import math

from .base import CheckResult, unavailable

NAME = "brevity"

BREVITY_BAND = 0.10       # the most this can cost a SOLVED rollout
BREVITY_SOFTEN = 60.0     # chars added to BOTH sides before the ratio
BREVITY_LAMBDA = 1.0      # decay per unit |log ratio|; at 1.0 this is exactly min(r, 1/r)


def proof_body_chars(src: str | None) -> int | None:
    """Chars of the PROOF, i.e. everything after the theorem's first `:=`.

    ONE implementation, used by the production path and by the benchmark test alike, so a
    number measured in a test is the number the reward uses. Splitting on the first `:=` is
    crude but it is the same crudeness on both sides of the ratio, and the ratio is all the
    term reads. None when there is no `:=` to split on -- a file with no theorem body -- and
    None deducts nothing.
    """
    if not src:
        return None
    i = src.find(":=")
    if i < 0:
        return None
    return len(src[i + 2:].strip()) or None


def brevity_for(pred_len: int | None, gold_len: int | None, *,
                soften: float = BREVITY_SOFTEN, lam: float = BREVITY_LAMBDA) -> float | None:
    """b = exp(-lam * |ln((pred+s)/(gold+s))|), in (0,1]. 1.0 == no penalty.

    SOFTENED BY `s` because a raw ratio is degenerate at the short end: the reference body is
    p10 3 / p25 16 / p50 40 chars and 30% are under 20, so against a 5-char `rfl` a perfectly
    good `by simp [foo]` would read as a fourfold overrun. Adding a constant to both sides makes
    the tolerance absolute where the gold is tiny and relative where it is large.

    SYMMETRIC in the log ratio -- 2x and 1/2x are charged equally. That is a statement about
    what the term measures, not a claim the two are equally bad: over the certified population
    55% of proofs are SHORTER than their reference and 26% under half, so the short side carries
    most of the charge (mean 0.025 of the band against 0.013 long).

    None means no reference length, and the caller MUST treat it as 1.0.
    """
    if not gold_len or not pred_len:
        return None
    return math.exp(-lam * abs(math.log((pred_len + soften) / (gold_len + soften))))


def apply(top: float, b: float | None, band: float = BREVITY_BAND) -> float:
    """Subtract the penalty from an already-computed top-row reward.

    Written as `top - band*(1-b)` rather than as a band carved off the ceiling so that b == 1
    -- in tolerance, or unmeasurable -- returns `top` EXACTLY, leaving every already-recorded
    SOLVED number and the table's documented step sizes unchanged for a concise proof.
    """
    bb = 1.0 if b is None else min(1.0, max(0.0, float(b)))
    return top - band * (1.0 - bb)


def check(*, pred_proof_chars: int | None, gold_proof_chars: int | None) -> CheckResult:
    b = brevity_for(pred_proof_chars, gold_proof_chars)
    if b is None:
        return unavailable(
            NAME, "No reference proof body to compare against (or the candidate's proof could "
                  "not be measured), so no length penalty is applied.")
    ratio = (pred_proof_chars or 0) / (gold_proof_chars or 1)
    direction = "shorter than" if ratio < 1 else ("longer than" if ratio > 1 else "the same as")
    return CheckResult(
        NAME, b,
        f"Proof body {pred_proof_chars} chars vs reference {gold_proof_chars} "
        f"({ratio:.2f}x, {direction} the reference). Length agreement {b:.3f}; "
        f"at most {BREVITY_BAND:.2f} is deducted, and only from a solved rollout.\n"
        f"NOTE: this is a LENGTH proxy standing in for faithfulness, not evidence that the "
        f"proof follows the informal argument.",
        None,
        {"pred_proof_chars": pred_proof_chars, "gold_proof_chars": gold_proof_chars,
         "brevity": round(b, 6), "ratio": round(ratio, 4)},
    )
