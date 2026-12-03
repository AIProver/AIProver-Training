#!/usr/bin/env python3
"""CHECK 3 -- does the generated THEOREM say what the gold theorem says?

The statement only. Not the proof. A perfect proof of the wrong theorem is the failure mode
autoformalization actually has, and it is invisible to `typecheck` and `completeness`: both are
perfectly happy with a flawless proof of something nobody asked for.

WHY BEq+ AND NOT `leanprover/comparator`.
    Comparator answers "did this solution prove the SAME theorem as the challenge, without
    cheating" -- it requires the declarations used in the candidate's statement to match the
    challenge's, then audits axioms and replays the kernel. That is the right tool when the
    statement is GIVEN and you are policing the proof.
    Here the statement is the DELIVERABLE: the model reads English and writes its own Lean,
    choosing its own binders, its own spelling of a hypothesis, its own Mathlib lemmas. A
    correct formalization is rarely declaration-identical to the gold, so comparator would
    reject exactly the work we are paying for.
    BEq+ asks the question we actually have -- does `gold -> cand` and does `cand -> gold` --
    and is indifferent to phrasing. Comparator's axiom audit is still worth having, and
    `completeness.py` adopts it.

TWO DIRECTIONS, AND THE ASYMMETRY MATTERS.
    forward   gold => cand : the candidate is implied by the gold. Alone, this means the
                             candidate is WEAKER -- possibly trivial.
    backward  cand => gold : the candidate implies the gold. Alone, the candidate is STRONGER
                             -- it may have added hypotheses, or be unprovable.
    Only both is equivalence. One direction is real partial credit and is scored as such,
    because under GRPO a group where everything fails identically teaches nothing, and a
    half-match is the most common near-miss.
"""
from __future__ import annotations

import re

from .base import CheckResult, unavailable

NAME = "semantic"

# One direction is worth half. Deliberately not 0: see the GRPO note above.
ONE_DIRECTION = 0.5


# SHOWING THE REFERENCE STATEMENT ON A MISMATCH IS DELIBERATE (user decision, 2026-09-17).
# "Neither direction proved" alone tells a mutator THAT the statement is wrong but not HOW; the
# side-by-side tells it what kind of mistranslation the harness produces (a Mathlib notion
# re-invented, a hypothesis dropped, a coercion). The reader may LEARN from it but must never
# ENCODE it: hevo's `validate.check_no_reference_leak` rejects any harness diff that carries
# reference text, and the guide forbids per-problem tables. Statement only -- never the proof.
STATEMENT_CAP = 1200
_COMMENT = re.compile(r"/-.*?-/|--[^\n]*", re.S)
_DECL = re.compile(r"^[ \t]*(?:@\[[^\]]*\]\s*)*(?:(?:private|protected|noncomputable)\s+)*"
                   r"(?:theorem|lemma)\s", re.M)
_CTX = re.compile(r"^[ \t]*(?:open|variable|universe|local\s+(?:notation|infix\w*|prefix|postfix)|"
                  r"notation|infix\w*)\b[^\n]*", re.M)
_OWN_DEF = re.compile(r"^[ \t]*(?:@\[[^\]]*\]\s*)*(?:(?:private|protected|noncomputable|partial)\s+)*"
                      r"(?:def|abbrev|inductive|structure|class|instance)\s+([^\s:({\[]+)", re.M)


def statement_of(lean_src: str | None) -> str | None:
    """The LAST theorem's statement (proof cut off), with the context lines that give it meaning
    (`open`, `variable`, local notation). Text only -- no Lean needed, so it works everywhere."""
    src = _COMMENT.sub("", lean_src or "")
    decls = list(_DECL.finditer(src))
    if not decls:
        return None
    thm = src[decls[-1].start():]
    cut = [i for i in (thm.find(":="), thm.find("\n  |"), thm.find("\n|")) if i > 0]
    thm = thm[:min(cut)] if cut else thm
    ctx = "\n".join(m.group(0).strip() for m in _CTX.finditer(src[:decls[-1].start()]))
    out = (ctx + "\n" if ctx else "") + thm.strip()
    return out if len(out) <= STATEMENT_CAP else out[:STATEMENT_CAP] + " ...[truncated]"


def _comparison(gold_src: str | None, cand_src: str | None) -> str:
    g, c = statement_of(gold_src), statement_of(cand_src)
    if not g and not c:
        return ""
    parts = ["STATEMENTS COMPARED (reference statement shown to diagnose the mistranslation; "
             "never copy it into a harness):",
             "  reference:", *("    " + x for x in (g or "(none found)").splitlines()),
             "  candidate:", *("    " + x for x in (c or "(no theorem declared)").splitlines())]
    own = [m.group(1) for m in _OWN_DEF.finditer(_COMMENT.sub("", cand_src or ""))]
    ref_own = _OWN_DEF.search(_COMMENT.sub("", gold_src or ""))
    if own and not ref_own:
        parts.append(f"NOTE: the candidate introduces its own definitions ({', '.join(own[:6])}); "
                     f"the reference uses only existing Mathlib notions. A statement built on new "
                     f"definitions cannot be proved equivalent to one stated in Mathlib's "
                     f"vocabulary, however faithful it is.")
    return "\n".join(parts)


def check(*, forward: bool | None, backward: bool | None, detail: str = "",
          one_direction: float = ONE_DIRECTION, gold_src: str | None = None,
          cand_src: str | None = None) -> CheckResult:
    """`forward`/`backward` are BEq+'s two implications. None for either means not established.

    None is treated as NOT PROVED, never as proved: an equivalence Lean could not establish is
    not an equivalence. The distinction between "disproved" and "not established" lives in the
    text, where a reader can act on it, not in the scalar, where it would silently pay out.
    """
    if forward is None and backward is None:
        return unavailable(NAME, detail or "BEq+ did not run, so the statement is unverified")

    f, b = bool(forward), bool(backward)
    lines = [
        f"gold => candidate : {'proved' if f else 'NOT proved'}",
        f"candidate => gold : {'proved' if b else 'NOT proved'}",
    ]
    if f and b:
        scalar, verdict = 1.0, "The statement is equivalent to the reference."
    elif f:
        scalar, verdict = one_direction, ("Only gold => candidate. The candidate is WEAKER than "
                                          "the reference -- it may be a trivial consequence.")
    elif b:
        scalar, verdict = one_direction, ("Only candidate => gold. The candidate is STRONGER "
                                          "than the reference -- it may carry extra hypotheses.")
    else:
        scalar, verdict = 0.0, "Neither direction was proved; the statement does not match."
    lines.append(verdict)
    if detail:
        lines.append(detail.strip())
    if not (f and b):
        cmp_ = _comparison(gold_src, cand_src)
        if cmp_:
            lines.append(cmp_)
    return CheckResult(NAME, scalar, "\n".join(lines), f and b,
                       {"forward": f, "backward": b, "directions": int(f) + int(b)})
