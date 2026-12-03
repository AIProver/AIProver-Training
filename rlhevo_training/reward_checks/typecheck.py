#!/usr/bin/env python3
"""CHECK 1 -- does the generated theorem+proof pair type-check?

Lean elaborated the file and raised no error. This is the floor every other check stands on:
a file Lean rejected has no theorem to compare and no proof to measure.

TYPE-CORRECT IS NOT PROVED. `sorry` elaborates. So does a proof of something trivially true.
This check answers only "did Lean accept the file", and `completeness.py` and `semantic.py`
answer the two questions that makes it worth anything.
"""
from __future__ import annotations

import re

from .base import CheckResult, unavailable

NAME = "typecheck"

# TWO SHAPES REACH US AND ONLY ONE IS PROSE.
#     `lake env lean` writes `error: ...` lines. The REPL writes a python-repr dict whose
#     messages live in {'severity': 'error', ..., 'data': '<the actual complaint>'} -- and a
#     single such dump is ~1.2 kB of `usedConstants` and goal state around one useful
#     sentence. Handing that to a mutator is noise, not evidence, so the structured form is
#     mined for its `data` fields first and only then fallen back on.
_ERR_RE = re.compile(r"(?:^|\n)(error:.*?)(?=\n\S|\Z)", re.DOTALL)
_REPL_MSG_RE = re.compile(
    r"'severity':\s*'(error|warning)'.*?'data':\s*'(.*?)'(?=\s*\})", re.DOTALL)
_MAX_TEXT = 4000


def summarise_errors(raw: str | None, limit: int = _MAX_TEXT) -> str:
    """The compiler's own words, trimmed -- never paraphrased.

    A paraphrase is a second place for the truth to live. The mutator is being asked to fix
    Lean's complaint, so it gets Lean's complaint.
    """
    if not raw:
        return ""
    raw = raw.strip()
    # The REPL's structured messages first: they are the only thing in that dump a reader acts on.
    structured = [f"{sev}: {msg}".replace("\\n", "\n")
                  for sev, msg in _REPL_MSG_RE.findall(raw)]
    if structured:
        text = "\n\n".join(structured)
    else:
        hits = [m.group(1).strip() for m in _ERR_RE.finditer(raw)]
        text = "\n\n".join(hits) if hits else raw
    if len(text) > limit:
        text = text[:limit] + f"\n... [{len(text) - limit} more chars]"
    return text


def check(*, elaborated: bool | None, errors: str | None = None) -> CheckResult:
    """`elaborated` None means Lean could not be run at all -- not that it failed."""
    if elaborated is None:
        return unavailable(NAME, errors or "Lean did not run, so type-correctness is unknown")
    if elaborated:
        return CheckResult(NAME, 1.0, "Lean elaborated the file with no errors.", True,
                           {"elaborated": True})
    msg = summarise_errors(errors)
    return CheckResult(NAME, 0.0,
                       msg or "Lean rejected the file but reported no message.", False,
                       {"elaborated": False, "n_errors": msg.count("error:")})
