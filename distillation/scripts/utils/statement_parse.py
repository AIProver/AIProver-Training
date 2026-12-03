"""Parse the main declared theorem out of a teacher's Lean proof.

Extracted from the reference-free statement gate when that was removed. The
judges still need it: FormalRx and the round-trip grader are trained on
*statements*, so a whole proof cannot be fed to them directly.

``alignment.parse_gold`` is not a substitute. It targets the *first*
``theorem``/``lemma`` in a file, and LLM output is routinely
``lemma aux ... theorem main`` --- on the Mizar corpus 508 of 4,507 compiled
rows (11.3%) declare something before the result they actually claim. This
module targets the last declaration and rebuilds the context around it.
"""
from __future__ import annotations

import re

from .alignment import _split_binders_from_type, _split_imports, declared_theorems

# Declaration keywords that open a top-level block. `example` is included so
# anonymous blocks are dropped from context along with named ones.
_DECL_KW = r"(?:theorem|lemma|example|def|abbrev|structure|inductive|class|instance)"
_MODIFIERS = r"(?:private\s+|protected\s+|noncomputable\s+|partial\s+|unsafe\s+|scoped\s+|nonrec\s+)*"
_BLOCK_START_RE = re.compile(rf"^(?:@\[[^\]]*\]\s*)?{_MODIFIERS}({_DECL_KW})\b")
# Declarations that define *terms* the statement may depend on. These stay in
# the rebuilt context; proof-carrying declarations do not.
_DEFINITIONAL = {"def", "abbrev", "structure", "inductive", "class", "instance"}
_PROOF_CARRYING = {"theorem", "lemma", "example"}


def _split_at_proof_assign(sig: str) -> str:
    """Truncate a declaration at the ``:=`` that introduces its *proof*.

    ``alignment._split_at_top_level_assign`` stops at the first ``:=`` outside all
    bracket groups, which its own docstring notes is wrong for a type containing a
    ``let … := …``. That case is not hypothetical on this corpus: a statement such as

        theorem t (f : Nat -> Complex) :
            let g : Nat -> Complex := fun i => f i
            ...

    gets truncated mid-``let``, and the malformed file then fails every gate pass — so
    the row is silently reported as surviving rather than as untested.

    A ``let``/``have`` binder at depth 0 owns the next depth-0 ``:=``, so we consume one
    pending binder per such keyword and truncate only at an unclaimed ``:=``.
    """
    depth = 0
    pending = 0
    openers, closers = "([{\u27e8", ")]}\u27e9"
    i = 0
    while i < len(sig):
        c = sig[i]
        if c in openers:
            depth += 1
        elif c in closers:
            depth = max(0, depth - 1)
        elif depth == 0:
            if sig.startswith(":=", i):
                if pending:
                    pending -= 1
                    i += 2
                    continue
                return sig[:i]
            m = re.match(r"\b(let|have)\b", sig[i:])
            if m and (i == 0 or not (sig[i - 1].isalnum() or sig[i - 1] == "_")):
                pending += 1
                i += m.end()
                continue
        i += 1
    return sig


def _top_level_blocks(body: str) -> list[dict]:
    """Split a declaration body into top-level blocks.

    Returns ``[{kind, lines}]`` in source order. ``kind`` is the declaration keyword,
    or ``None`` for the preamble/interstitial lines (``open``, ``variable``,
    ``namespace``, ``end``, ``set_option``, comments) that belong to no declaration.

    Blocks are delimited by column-0 declaration starts, which is how Lean 4 source is
    laid out in practice; a declaration's body is indented under it. Attribute lines
    (``@[simp]``) begin the block they decorate.
    """
    blocks: list[dict] = []
    cur: dict = {"kind": None, "lines": []}
    for ln in body.splitlines():
        m = _BLOCK_START_RE.match(ln)
        if m:
            if cur["lines"]:
                blocks.append(cur)
            cur = {"kind": m.group(1), "lines": [ln]}
        else:
            cur["lines"].append(ln)
    if cur["lines"]:
        blocks.append(cur)
    return blocks


def parse_main_statement(proof: str) -> dict | None:
    """Parse the *main* declared theorem of a teacher proof into gate-ready parts.

    Returns ``{imports, context, name, binders_type, local_defs}`` or ``None`` when the
    file declares no theorem/lemma or its signature cannot be read.

    The main result is the *last* ``theorem``/``lemma`` in the file (``declared_theorems``
    already returns main-first). ``context`` is everything preceding it with the
    proof-carrying blocks removed, so definitions the statement depends on survive while
    aux lemmas — which could close the goal on their own — do not.
    """
    imports, body = _split_imports(proof or "")
    decls = declared_theorems(proof or "")
    if not decls:
        return None
    blocks = _top_level_blocks(body)
    target_idx = None
    for i in range(len(blocks) - 1, -1, -1):
        if blocks[i]["kind"] in ("theorem", "lemma"):
            target_idx = i
            break
    if target_idx is None:
        return None

    target = "\n".join(blocks[target_idx]["lines"])
    # Strip a leading attribute line so the signature regex sees the keyword first.
    target = re.sub(rf"^(?:@\[[^\]]*\]\s*)?{_MODIFIERS}", "", target, count=1)
    sig = _split_at_proof_assign(target).rstrip()
    m = re.match(r"\s*(?:theorem|lemma)\s+(\S+)\s*(.*)$", sig, re.DOTALL)
    if not m:
        return None

    context_lines: list[str] = []
    local_defs: list[str] = []
    for b in blocks[:target_idx]:
        if b["kind"] in _PROOF_CARRYING:
            continue
        if b["kind"] in _DEFINITIONAL:
            head = re.sub(rf"^(?:@\[[^\]]*\]\s*)?{_MODIFIERS}", "", b["lines"][0], count=1)
            dm = re.match(rf"{_DECL_KW}\s+([A-Za-z_][\w.']*)", head)
            if dm:
                local_defs.append(dm.group(1))
        context_lines.extend(b["lines"])

    return {
        "imports": imports,
        "context": "\n".join(context_lines).strip("\n"),
        "name": m.group(1),
        "binders_type": m.group(2).strip(),
        "local_defs": local_defs,
    }


def main_statement_vacuous(proof: str) -> bool:
    """True when the file's *main* theorem concludes literally ``True``.

    Distinct from ``verifier._all_declarations_vacuous``, which requires *every*
    declaration to conclude ``True`` -- correct for a training-pair gate, where a
    file mixing a real result with a `True` helper still teaches something, but
    wrong for judge calibration: a `: True` main result alongside any helper
    would score False and drop out of the false-accept denominator entirely.
    The judges are shown the main statement, so that is what is scored here.
    """
    parsed = parse_main_statement(proof)
    if not parsed:
        return False
    _binders, conclusion = _split_binders_from_type(parsed["binders_type"])
    return conclusion.strip() == "True"
