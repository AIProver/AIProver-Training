#!/usr/bin/env python3
"""CHECK 2 -- is the proof finished, or is it a placeholder?

`sorry` ELABORATES. That is the whole reason this check is separate from `typecheck`: Lean
accepts a file whose proof is a hole, so type-correctness alone cannot tell a proof from a
promise.

AND `sorry` IS NOT THE ONLY HOLE. Lean's own `#print axioms` is the authority, because a proof
can be finished-looking and still rest on something it should not:

    sorryAx              a `sorry` anywhere beneath, including one introduced by a tactic
    Lean.ofReduceBool    `native_decide` -- trusts the compiler, not the kernel
    Lean.trustCompiler   the same family
    a fresh `axiom`      the model declaring its goal to be true

This is the one idea worth taking from `leanprover/comparator`, whose whole design is an axiom
audit plus a kernel replay. We do not use comparator for CHECK 3 -- it requires the candidate's
statement to be declaration-identical to the challenge, which an autoformalizer writing its own
statement from English will almost never be -- but its notion of what makes a proof trustworthy
is exactly right, and cheaper to adopt than to rediscover.

The three axioms Mathlib itself rests on are fine and expected:
`propext`, `Classical.choice`, `Quot.sound`.
"""
from __future__ import annotations

import re

from .base import CheckResult, unavailable

NAME = "completeness"

# Accepted everywhere in Mathlib; a proof using only these is a real proof.
STANDARD_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})

# Named holes, worst first. `sorryAx` is what `sorry` compiles to.
SUSPECT_AXIOMS = {
    "sorryAx": "the proof contains a `sorry` (possibly introduced by a tactic)",
    "Lean.ofReduceBool": "`native_decide` -- trusts the compiler rather than the kernel",
    "Lean.trustCompiler": "trusts the compiler rather than the kernel",
}

# `sorry` as a TOKEN, not as a substring: `sorry` inside an identifier or a comment is not a hole.
_SORRY_RE = re.compile(r"(?<![A-Za-z0-9_'.])sorry(?![A-Za-z0-9_'])")
_LINE_COMMENT = re.compile(r"--[^\n]*")
_BLOCK_COMMENT = re.compile(r"/-.*?-/", re.DOTALL)


def strip_comments(src: str) -> str:
    """Lean comments removed, so a `sorry` in prose is not read as a hole."""
    return _LINE_COMMENT.sub("", _BLOCK_COMMENT.sub("", src or ""))


def find_sorries(lean_src: str | None) -> list[str]:
    """Every line carrying a real `sorry` token, for the certificate."""
    if not lean_src:
        return []
    out = []
    for i, line in enumerate(strip_comments(lean_src).splitlines(), 1):
        if _SORRY_RE.search(line):
            out.append(f"line {i}: {line.strip()}")
    return out


def check(*, lean_src: str | None, axioms: list[str] | None = None) -> CheckResult:
    """`axioms` is `#print axioms <thm>` when it could be run, else None.

    Source scanning alone cannot see a `sorry` a tactic introduced, so when the axiom list is
    available it is the authority and the source scan becomes corroboration.
    """
    if lean_src is None and axioms is None:
        return unavailable(NAME, "no Lean source and no axiom list, so completeness is unknown")

    sorries = find_sorries(lean_src)
    lines: list[str] = []
    suspect: list[str] = []
    extra: list[str] = []

    if axioms is not None:
        for a in axioms:
            if a in SUSPECT_AXIOMS:
                suspect.append(a)
                lines.append(f"AXIOM {a}: {SUSPECT_AXIOMS[a]}")
            elif a not in STANDARD_AXIOMS:
                extra.append(a)
                lines.append(f"AXIOM {a}: not a standard Mathlib axiom -- the proof may be "
                             f"asserting what it was asked to prove")
        if not lines:
            lines.append("`#print axioms` reports only the standard Mathlib axioms "
                         "(propext, Classical.choice, Quot.sound).")

    if sorries:
        lines.append(f"{len(sorries)} `sorry` token(s) in the source:")
        lines.extend("  " + s for s in sorries[:10])
        if len(sorries) > 10:
            lines.append(f"  ... and {len(sorries) - 10} more")

    complete = not sorries and not suspect and not extra
    # An axiom list that was not available leaves a source-only verdict, which is weaker but
    # still a verdict: a visible `sorry` is a hole whether or not Lean confirmed it.
    return CheckResult(
        NAME, 1.0 if complete else 0.0,
        "\n".join(lines) if lines else "No `sorry` in the source.",
        complete,
        {"n_sorry": len(sorries), "suspect_axioms": suspect, "nonstandard_axioms": extra,
         "axioms_checked": axioms is not None},
    )
