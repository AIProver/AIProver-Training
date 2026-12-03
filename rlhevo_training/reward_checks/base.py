#!/usr/bin/env python3
"""What every check returns, and the vocabulary they share.

ONE CHECK, TWO OUTPUTS. Each check answers one question about a rollout and returns BOTH a
scalar and the verifier's own words for why. The scalar is what GRPO optimises; the text is what
the harness mutator reads. They must come from the SAME evaluation or they drift: a mutator told
"your proof did not elaborate" while the reward paid for elaboration is being trained against a
fiction.

SCALARS ARE NOT REWARDS. A check's scalar is a measurement in [0,1] (or None for "could not find
out"). `consolidate.py` owns the only place where measurements become a reward, because the
tiering is a property of the LADDER, not of any one check.

NONE IS NEVER GOOD NEWS. Every tri-state here is `True | False | None`, and None means the check
could not run. A consolidator that treats None as passing turns a broken Lean install into a
perfect score -- which is the single most expensive failure this file exists to prevent.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class CheckResult:
    """One check's verdict on one rollout.

    `scalar`    in [0,1], or None when the check could not run. NOT a reward.
    `text`      the verifier's own words -- a compiler error, a judge's reasoning, a measurement.
                Empty string only when there is genuinely nothing to say.
    `facts`     machine-readable detail for the step record. Flat, JSON-safe.
    `ok`        the check's own boolean reading, or None. Convenience for the ladder.
    """
    name: str
    scalar: float | None
    text: str = ""
    ok: bool | None = None
    facts: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.scalar is not None and not (0.0 <= float(self.scalar) <= 1.0):
            raise ValueError(f"{self.name}: scalar {self.scalar} is outside [0,1]")

    @property
    def ran(self) -> bool:
        """Did the check produce a verdict at all?"""
        return self.scalar is not None


def unavailable(name: str, why: str) -> CheckResult:
    """A check that could not run. Scalar None, and the reason is preserved verbatim.

    Used rather than a 0.0 so the consolidator can tell "verified absent" from "not verified".
    Those are different facts and only one of them is the rollout's fault.
    """
    return CheckResult(name=name, scalar=None, text=why, ok=None,
                       facts={"unavailable": True, "reason": why})
