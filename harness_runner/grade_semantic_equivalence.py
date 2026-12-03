#!/usr/bin/env python3
"""BEq certificate pass -- statement equivalence, generated vs labeled gold.

    runner.py / round arms   ->  rollouts_*.jsonl  (type_correctness per instance)
    grade_semantic_equivalence.py  (this, post-round)  ->  same file, semantic_equivalence filled in

WHY A SEPARATE PASS, NOT INLINE
    BEq+ needs a Mathlib-loaded Lean REPL (~1 min to import) and then runs a tactic cascade
    per pair. Paying that per rollout would dominate the round; paying it once per round and
    scoring every pair in one process is the same work minus N-1 Mathlib loads.

WHAT IT MEASURES
    Type correctness cannot see unfaithfulness: a statement weakened until it is provable
    compiles exactly as well as a correct one, and the evolution loop optimizes type
    correctness. BEq is the counterweight. It compares the generated theorem STATEMENT against
    the gold theorem STATEMENT -- both `sorry`d, proofs ignored entirely -- and asks whether
    each is provable from the other. Verdicts, per the published metric:

      BEqL   both directions closed by `exact?` alone            (strict)
      BEq+   both directions closed by any stage of the cascade  (headline)
      fwd    gold |- generated: the generated statement follows from the gold. Failing means
             ours does not follow from the gold, i.e. ours is too STRONG -- over-generalised.
      bwd    generated |- gold: the gold follows from ours. Failing means the gold does not
             follow from ours, i.e. ours is too WEAK -- under-specified.

    READ THIS BEFORE TRUSTING THE HALF-VERDICTS. The published cascade `break`s out of its
    direction loop the moment a direction fails, so bwd is only ever ATTEMPTED when fwd
    already succeeded. Consequences, both recorded explicitly below rather than left implied:
      * `beq_plus_bwd` is identical to `beq_plus` -- it carries no extra information.
      * only three states are reachable: (F,F), (T,F), (T,T).
      * so UNDER-specification is observable, as (T,F), but OVER-generalisation is NOT: a
        failed fwd collapses into (F,F) together with "completely unrelated statements".
    `bwd_attempted` distinguishes "tried and failed" from "never tried".

    The metric itself is NOT reimplemented here: `check_theorem_equivalence` is imported from
    lean_interaction/run_beq_plus.py, which vendors the authors' own implementation verbatim
    (Poiroux et al., EMNLP 2025). One copy, so BEq+ here and BEq+ there cannot disagree.

LEAKAGE BOUNDARY -- READ BEFORE ADDING FIELDS
    These records are what the next round's proposer reads. `round_dataset.py` deliberately
    keeps gold Lean out of them, because 2,695/2,695 training references carry a dataset
    artifact a proposer could fit a prior on in four tokens. So this pass reads the gold from
    the problem set by uuid and writes back ONLY verdicts and the cascade stage that closed
    each direction -- never the gold text, and never the proof strings, because a `have` or
    `convert` proof embeds the base theorem's conclusion and would smuggle the gold statement
    into the record it was excluded from.

Usage:
    grade_semantic_equivalence.py --rollouts <rollouts_*.jsonl> --dataset <sets/core.jsonl>
    grade_semantic_equivalence.py --rollouts ... --dataset ... --limit 5      # smoke test
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "lean_interaction"))

ID = "uuid"

# `import Mathlib` once; every record's own context is layered on top of this env.
BASE_IMPORT = "import Mathlib\nset_option maxRecDepth 10000"

# Which cascade stage closed a direction. Reported instead of the proof string: it is the part
# with diagnostic value for the proposer, and unlike the proof it cannot contain gold text.
STAGE_EXACT = "exact?"

# The independence guard's tactic set. The published `apply` stage uses this list PLUS `exact?`,
# and `exact?` is deliberately excluded here.
#
# WHY, MEASURED: every gold statement in this corpus IS a Mathlib lemma in the imported
# environment, so `exact?` finds it by name and the guard answers "yes, provable on its own"
# for almost everything -- True for 23 of 25 randomly sampled real gold statements. That made
# `beq_plus_trustworthy: false` a near-universal stamp rather than a signal, and turned
# `beq_plus_rate_trustworthy_only` -- the number this module tells you to quote -- into
# something close to a BEqL rate computed on a selected subset.
#
# The question the guard is actually for is "did the solver tactics discharge this goal without
# using the theorem they were handed", and a Mathlib library search is not part of that. The
# three remaining tactics are.
GUARD_TACTICS = ["tauto", "simp_all_arith!", "noncomm_ring"]


def _solver_proof() -> str:
    """The cascade's solver block, rebuilt the way the published implementation builds it."""
    independent = " ; ".join(f"(all_goals try {t})" for t in GUARD_TACTICS)
    combined = "all_goals (" + " ; ".join(f"(try {t})" for t in GUARD_TACTICS) + ")"
    return "all_goals intros\nfirst | (" + independent + ") | (" + combined + ")"


def independently_provable(decl: str, server, env: int, timeout: int) -> bool | None:
    """Is this statement closed by the solver tactics ALONE, with no other theorem in scope?

    THE FALSE-POSITIVE GUARD, and the reason it is needed:

    BEq+ declares two statements equivalent when each is provable from the other. But the
    cascade closes each direction with `tauto ; simp_all_arith! ; noncomm_ring ; exact?`, and
    those tactics can discharge a goal WITHOUT ever using the theorem they were handed. When
    that happens "each follows from the other" holds vacuously and says nothing about
    equivalence.

    Measured on this repo: gold `forall n, n + 0 = n` vs generated `0 + 0 = 0` -- a strictly
    weaker statement -- scored beq_plus=True because both goals fall to `simp`. That is
    precisely the statement-erosion the evolution loop would otherwise be rewarded for, so the
    verdict has to carry this caveat.

    AND IT SURVIVES THE UPSTREAM FIX, which is why this guard is not redundant with it. Only
    the published stage 3 (`have`) consults an independence check; stage 4 (`convert`) has
    none. Repairing the stage-3 guard (see the LOCAL PATCH note in run_beq_plus.py) moved that
    pair from `closed_by_bwd: "have"` to `closed_by_bwd: "convert"` and left `beq_plus` True.
    This check is stage-agnostic, so it catches it either way.

    (BEqL does not have the hole: it additionally requires `exact?` to mention the base
    theorem, and it correctly returned False on that pair. The published cascade computes this
    same "provable without help" check for its `have` stage, but concatenates the tactic block
    directly onto `:= by`, yielding `:= byall_goals ...` -- so upstream the guard cannot fire.
    Here the newline is explicit and the result is recorded rather than only branched on.)

    Returns True/False, or None when the check itself could not be run (never a silent False).
    """
    from lean_interact import Command
    from lean_interact.interface import CommandResponse
    from lean_interact.utils import clean_last_theorem_string

    try:
        # normalize_decl first: the helper mis-cuts equation-style theorems. See its docstring.
        stmt = clean_last_theorem_string(normalize_decl(decl), "solo_theorem", add_sorry=False)
    except Exception:                                    # noqa: BLE001
        # `(ValueError, Exception)` here was a redundant tuple -- ValueError IS an Exception,
        # so the first element never selected anything the second did not already catch.
        return None
    try:
        out = server.run(Command(cmd=f"{stmt} := by\n" + _solver_proof(), env=env),
                         timeout=timeout)
    except Exception:                                    # noqa: BLE001
        return None
    if not isinstance(out, CommandResponse):
        return None
    try:
        # A parse error means the probe never asked the question -- report None, not False.
        # Returning False there reads as "the solver could not do it on its own", i.e. "not
        # vacuous", which is a claim the run does not support.
        if [m for m in (getattr(out, "messages", None) or [])
                if getattr(m, "severity", None) == "error"
                and "sorry" not in str(getattr(m, "data", "")).lower()
                and ("unexpected" in str(getattr(m, "data", "")).lower()
                     or "expected" in str(getattr(m, "data", "")).lower())]:
            return None
        return bool(out.lean_code_is_valid(allow_sorry=False))
    except Exception:                                    # noqa: BLE001
        return None


DECL_START = re.compile(
    r"^\s*(?:@\[[^\]]*\]\s*)*"
    r"(?:(?:private|protected|noncomputable|partial|unsafe|scoped|local)\s+)*"
    r"(?:theorem|lemma|example)\b")

_BRACKET_OPEN = "([{⟨"
_BRACKET_CLOSE = ")]}⟩"


# A statement cut mid-expression ends in `:` or a dangling binary operator. Used by
# normalize_decl as a second, independent check on its own output.
_DANGLING_END = re.compile(r"(?:[:=+\-*/<>,|]|≤|≥|≠|∧|∨|→|↔|↦|⁻|·)\s*$")


def _opens_alternative(body: str, i: int) -> bool:
    """Is the `|` at `body[i]` an equation alternative, or an absolute-value bar?

    THIS DISTINCTION IS LOAD-BEARING AND GETTING IT WRONG TRUNCATES STATEMENTS. An earlier
    version treated every line-initial `|` at depth 0 as the start of `| pat => rhs`. In real
    Mathlib a line-initial `|` is far more often an absolute value, because the statement was
    simply wrapped:

        theorem sign_abs (f : Perm alpha) :
            |(Equiv.Perm.sign f : Z)| = 1 := by

    which got cut to `theorem sign_abs (f : Perm alpha) : := sorry` -- Lean: "unexpected token
    ':='; expected term". Measured: 14 of the 18,757 labelled gold rows, every one of which
    elaborated correctly BEFORE the change, and 10 of 14 rewrites over 7,824 real
    model-generated declarations. Mathlib 4.23 itself has 108 such lines across 61 files, so
    this is ordinary formatting rather than an oddity. Worse than losing the pair: on the
    generated side it manufactured a confident `not_equivalent` plus a false
    `direction_failure`, which feeds the erosion warning the loop steers on.

    The discriminator is the arrow. `| pat => rhs` must have a top-level `=>`; `|x| = 1` has
    none. So scan forward from the bar and require a top-level `=>` before any top-level `:=`
    (the `=>` may sit on a later line when the pattern itself wraps). `|` is not a bracket, so
    depth is unaffected by the bars themselves.
    """
    depth = 0
    j = i + 1
    n = len(body)
    while j < n:
        c = body[j]
        if body.startswith("--", j):
            k = body.find("\n", j)
            j = n if k < 0 else k
            continue
        if body.startswith("/-", j):
            k = body.find("-/", j + 2)
            j = n if k < 0 else k + 2
            continue
        if c == '"':
            k = j + 1
            while k < n:
                if body[k] == "\\":
                    k += 2
                    continue
                if body[k] == '"':
                    break
                k += 1
            j = k + 1
            continue
        if depth == 0:
            if body.startswith("=>", j):
                return True
            if body.startswith(":=", j):
                return False       # a proof separator first: this bar was not an alternative
        if c in _BRACKET_OPEN:
            depth += 1
        elif c in _BRACKET_CLOSE:
            depth = max(0, depth - 1)
        j += 1
    return False                   # no arrow anywhere: not an alternative


def _proof_start(body: str) -> int | None:
    """Offset in `body` where the STATEMENT ends and the proof begins, or None.

    That is the first top-level `:=`, or the first top-level `|` starting a line (an equation
    alternative), whichever comes first. Bracket depth is tracked so the `|` in a set-builder
    `{v | P v}` or a `match` inside the statement is not mistaken for one, and comments and
    string literals are skipped so a `:=` inside them cannot end the statement early.
    """
    depth = 0
    i, n = 0, len(body)
    at_line_start = True
    while i < n:
        c = body[i]
        if body.startswith("--", i):                       # line comment
            j = body.find("\n", i)
            i = n if j < 0 else j
            continue
        if body.startswith("/-", i):                        # block comment / docstring
            j = body.find("-/", i + 2)
            i = n if j < 0 else j + 2
            continue
        if c == '"':                                        # string literal
            j = i + 1
            while j < n:
                if body[j] == "\\":
                    j += 2
                    continue
                if body[j] == '"':
                    break
                j += 1
            i = j + 1
            continue
        if c == "\n":
            at_line_start = True
            i += 1
            continue
        if depth == 0:
            if body.startswith(":=", i):
                return i
            if at_line_start and c == "|" and _opens_alternative(body, i):
                return i
        if c in _BRACKET_OPEN:
            depth += 1
        elif c in _BRACKET_CLOSE:
            # Clamped at zero. Generated Lean can carry a stray closer, and letting depth go
            # negative would put the rest of the file at "depth -1", so no subsequent `:=`
            # would ever be seen as top-level.
            depth = max(0, depth - 1)
        if not c.isspace():
            at_line_start = False
        i += 1
    return None


def normalize_decl(decl: str) -> str:
    """Rewrite a declaration so its proof is an explicit top-level `:= sorry`.

    WHY THIS EXISTS -- a real bug, measured, in the helper the published metric depends on.

    `lean_interact.utils.clean_last_theorem_string` strips a proof by cutting at the FIRST
    `:=`. Mathlib theorems are often written in EQUATION form, where there is no top-level
    `:=` at all:

        theorem eval_maximal1 ... : not Reaches1 f b c
          | bc => by
            let <_, b0> := mem_eval.1 h        <-- the first `:=` is in the PROOF BODY

    so the helper cuts there and returns a truncated fragment that Lean rejects with
    "unexpected end of input". The statement was never at fault. Confirmed on
    dataset_mathlib_Computability_005137 and dataset_mathlib_NumberTheory_006199: the whole
    gold file elaborates, our extracted declaration elaborates VERBATIM, and only the
    helper's output fails.

    This matters beyond one probe. run_beq_plus.check_theorem_equivalence calls that same
    helper on BOTH theorems, so an equation-style statement on either side is mangled inside
    the metric too and the pair comes back as a non-verdict -- silently leaving the
    denominator rather than being scored. 284 of the 18,757 labelled LoCoLib rows (1.51%) are
    equation-style.

    The fix is to hand the helper a shape it gets right rather than to patch it: cut the
    proof ourselves at the true statement boundary and append `:= sorry`. Equation-form
    proofs are sugar for a function, so the STATEMENT is unchanged by this -- which is all
    BEq compares. Declarations that already have a top-level `:=` are returned untouched.
    """
    if not decl or not decl.strip():
        return decl
    lines = decl.splitlines()
    ti = next((i for i, ln in enumerate(lines) if DECL_START.match(ln)), None)
    if ti is None:
        return decl
    prefix = "\n".join(lines[:ti])
    body = "\n".join(lines[ti:])

    cut = _proof_start(body)
    if cut is None:
        # NO DISCERNIBLE STATEMENT BOUNDARY -- hand it back untouched.
        #
        # This is the generated-Lean case, and appending anything here would be a guess. It
        # happens when brackets never rebalance (`theorem t ( : P := by simp`), so no `:=` is
        # ever seen at depth 0. An earlier version appended ` := sorry` regardless, which was
        # not idempotent -- a second pass again found no boundary and appended a SECOND one,
        # giving `... := by simp := sorry := sorry`. Returning the input unchanged keeps this a
        # fixed point, and the row is then reported as a non-verdict by elaborates() rather
        # than scored off a statement we invented.
        return decl
    if body.startswith(":=", cut):
        return decl                      # already the shape the helper handles correctly
    stmt = body[:cut].rstrip()
    if not stmt:
        return decl

    # INDEPENDENT SAFETY NET. `_opens_alternative` decides whether the bar was an alternative;
    # this asks a different question afterwards -- does the surviving text even look like a
    # complete statement? A statement cut mid-expression ends in `:` or a dangling binary
    # operator (`theorem sign_abs (f : Perm alpha) :`), and no well-formed Lean statement does.
    # Kept as a second, cheaper check on purpose: it caught every corrupted row in both the
    # 18,757-row gold corpus and the 7,824-declaration generated sample, so if some shape gets
    # past the arrow test, this still declines the rewrite rather than inventing a statement.
    if _DANGLING_END.search(stmt):
        return decl
    head = f"{prefix}\n" if prefix else ""
    return f"{head}{stmt} := sorry"


def _attached_to_decl(line: str) -> bool:
    """Does this context line belong to the declaration that FOLLOWS it?

    Lean has scoped-modifier forms whose scope is the single next declaration:
        variable (r) in            open Finset in            include R in
    and a `@[simp]` attribute or a `/-- ... -/` docstring likewise binds forwards. Cutting the
    file between such a line and its theorem breaks BOTH halves: the context is left ending in
    a dangling `in` (a parse error) and the theorem loses the binder/hypothesis the modifier
    supplied -- `include R in` in particular drops a hypothesis, so the "gold" that gets
    elaborated is not the gold.

    Measured on the 18,757 labelled LoCoLib rows this corpus is sampled from: 1,740 (9.28%)
    end their pre-theorem text in exactly one of these -- `open ... in` 882, `variable ... in`
    678, `include ... in` 162, plus 18 stragglers (`universe ... in`, `@[to_additive]`,
    `unseal ... in`, and 9 `--` comments that happen to end in " in", which travel with the
    declaration harmlessly). At 300 problems per core set that is ~28 rows that would have been
    scored "not equivalent" for a text-splitting reason.

    (Every number here was re-measured after the split/merge fixes; the digests in
    testdata/beq_golden.json pin them.)
    """
    s = line.strip()
    if not s:
        return False
    return s == "in" or s.endswith(" in") or s.startswith("@[") or s.endswith("-/")


def split_lean(src: str) -> tuple[str, str]:
    """Split a Lean file into (non-import context, last declaration block).

    The context is `open` / `variable` / `namespace` / `notation` / `set_option` with imports
    stripped -- every import in this corpus is a Mathlib submodule already covered by the base
    env, so dropping them avoids a full Mathlib re-import per record.

    The declaration is the LAST theorem/lemma/example, together with any forward-binding
    modifier lines immediately above it (see `_attached_to_decl`), which is what
    `clean_last_theorem_string` expects to be handed.
    """
    if not src or not src.strip():
        return "", ""
    lines = src.splitlines()
    starts = [i for i, ln in enumerate(lines) if DECL_START.match(ln)]
    if not starts:
        return "", ""

    cut = starts[-1]
    # Walk BACKWARD over modifier lines that bind to this declaration, so they travel with it.
    # BLANK LINES MUST BE STEPPED OVER, NOT TREATED AS A STOP: the real corpus separates the
    # modifier from its theorem with an empty line ~99% of the time --
    #     open scoped Function in
    #                                  <-- this blank stopped an earlier version of the walk
    #     theorem mul_le_inf : I * J <= I |_| J := ...
    # so a version that halted on the first blank fixed only 15 of 1,740 rows. Lean is
    # whitespace-insensitive here, so pulling the blanks into the decl block is harmless.
    while True:
        probe = cut - 1
        while probe >= 0 and not lines[probe].strip():
            probe -= 1
        if probe < 0 or not _attached_to_decl(lines[probe]):
            break

        # A docstring close pulls its whole block, otherwise the opening `/--` is orphaned.
        #
        # BOUNDED, AND ABANDONED IF THERE IS NO OPENER. `_attached_to_decl` fires on ANY line
        # ending in `-/`, which includes a trailing block comment on an ordinary context line
        # (`variable {n : Nat} /- the index -/`) and a stray `-/`. The earlier version then
        # walked to line 0 and never came back, so the ENTIRE FILE became the "declaration" --
        # including `import Mathlib`, which Lean rejects anywhere but the first line
        # ("invalid 'import' command"), sinking the whole pair. It also swallowed a preceding
        # theorem whose proof happened to end `trivial /- done -/`.
        #
        # 0 of the 18,757 labelled rows hit it, but generated Lean carries trailing
        # `/- ... -/` routinely, and generated Lean is what this is pointed at in production.
        if lines[probe].strip().endswith("-/") \
                and not lines[probe].strip().startswith(("/--", "/-")):
            j = probe
            while j > 0 and not lines[j].strip().startswith(("/--", "/-")):
                j -= 1
            opener_found = lines[j].strip().startswith(("/--", "/-"))
            # Never pull a block that contains another declaration: that would swallow it.
            swallows_decl = any(DECL_START.match(lines[k]) for k in range(j, probe + 1))
            if not opener_found or swallows_decl:
                break                    # not a docstring; leave it in the context
            cut = j
            continue
        cut = probe

    ctx: list[str] = []
    for line in lines[:cut]:
        s = line.strip()
        if s.startswith("import "):
            continue
        if s.startswith("set_option maxRecDepth"):
            continue                     # already in the base env
        ctx.append(line)

    # Imports are stripped from the DECLARATION block too, not just the context. Lean accepts
    # `import` only at the very start of a file ("invalid 'import' command, it must be used in
    # the beginning of the file"), and both blocks here are submitted as commands into an
    # already-loaded environment -- so an import anywhere in them is fatal to the whole pair.
    # Generated Lean puts one after the theorem often enough to matter, and the corpus itself
    # has rows where a pulled docstring block carries one along.
    decl = [ln for ln in lines[cut:] if not ln.strip().startswith("import ")]
    return "\n".join(ctx).strip(), "\n".join(decl).strip()


def load_gold(dataset: Path) -> dict[str, str]:
    """uuid -> gold Lean, from the problem set. Rows without gold are omitted."""
    gold: dict[str, str] = {}
    with dataset.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            ref = (row.get("reference_lean") or "").strip()
            if ref:
                gold[row[ID]] = ref
    return gold


# Exception types that mean "the machinery hiccuped", not "this pair cannot be scored". A row
# that failed with one of these is retried; a row whose gold genuinely does not elaborate is
# not, because retrying it would burn Lean time every round to reach the same answer.
_TRANSIENT = frozenset({
    "TimeoutError", "BrokenPipeError", "ChildProcessError", "MemoryError",
    "ConnectionAbortedError", "ConnectionResetError", "EOFError", "JSONDecodeError",
    "ValidationError", "OSError",
})


def pending(cert: dict | None) -> bool:
    """True if this instance still needs scoring. Idempotent re-runs skip settled rows.

    A TRANSIENT error counts as still-pending, and that matters more than it looks. This used to
    treat every `status: "error"` as settled, which was tolerable while `cached_arm` returned the
    EARLIEST matching arm -- round 0's pristine all-pending file was recopied each round, so a
    REPL that died once got another chance next round. Making `cached_arm` prefer the newest file
    (so the parent's verdicts stop being thrown away) removed that accidental retry and turned a
    one-off `AutoLeanServer` memory-governor kill into a permanent non-verdict. I introduced that
    regression; this is the other half of the fix.
    """
    if not isinstance(cert, dict):
        return True
    status = cert.get("status")
    if status in (None, "pending"):
        return True
    if status == "error":
        # `reason` is the exception TYPE NAME for crashes (the message is deliberately not
        # recorded -- see score_one's leakage note), so this is an exact test, not a substring
        # guess. Deterministic reasons ("gold statement does not elaborate in this context")
        # are not in the set and stay settled.
        return str(cert.get("reason", "")) in _TRANSIENT
    return False


def skip_certificate(reason: str) -> dict:
    """A NON-VERDICT. `status` is never "ok", so no downstream sum can read this as a false."""
    return {"status": "skipped", "reason": reason,
            "beql": None, "beq_plus": None, "beq_plus_fwd": None, "beq_plus_bwd": None}


# Scope structure, for merge_contexts. `^end\b` not `startswith("end")`: the corpus contains
# the continuation line `endTensorEndAlgHom (R := R) ...`, which the loose test treated as a
# scope close and emitted unconditionally, leaving a dangling fragment Lean cannot parse.
_END = re.compile(r"^end\b\s*(\S*)")
_SCOPE_OPEN = re.compile(r"^(namespace|section)\b\s*(\S*)")
_UNIVERSE = re.compile(r"^universe\s+(.+)$")


def _dedupe_universes(lines: list[str], declared: set[str]) -> list[str]:
    """Drop universe NAMES already declared, keeping every other line untouched.

    `declared` is updated in place, so the same set can be threaded across both blocks.
    A line whose names are all already declared is dropped entirely; a partially-fresh line
    (`universe u v` after `universe u`) is rewritten to just its fresh names.
    """
    out: list[str] = []
    for line in lines:
        m = _UNIVERSE.match(line.strip())
        if not m:
            out.append(line)
            continue
        fresh = [u for u in m.group(1).split() if u not in declared]
        declared.update(fresh)
        if fresh:
            out.append(f"universe {' '.join(fresh)}")
    return out


def merge_contexts(gold_ctx: str, gen_ctx: str) -> str:
    """Combine the two sides' contexts WITHOUT re-declaring anything.

    The pair has to be compared under the union of what each side needs, but naive
    concatenation is not that union -- it is a re-declaration, and some declarations are
    single-shot. Verified against Lean 4.23.0:

        universe u v w
        universe u v w        -> error: a universe level named 'u' has already been declared

    which is fatal for the whole context, so the pair comes back as a non-verdict. This is not
    hypothetical: gold and generated both routinely open the same universes (and it happens
    100% of the time when the two sides are identical, which is how it was found).
    Duplicate `namespace Foo` is the other trap -- it nests into `Foo.Foo` and silently changes
    how every name in the theorem resolves.

    DEDUPLICATION IS ACROSS THE TWO BLOCKS ONLY, NEVER WITHIN ONE.

    That distinction is the whole correctness of this function, and getting it wrong was a
    real bug measured on real data. A single `seen` set shared by both blocks also deduplicates
    a context against ITSELF, which is not a re-declaration at all -- it is the author's own
    nesting. On the 18,757 labelled rows the shared-set version rewrote 2,037 contexts (10.9%)
    even when the other side was empty, and destroyed 924 `namespace`/`section` openers across
    918 rows (4.9%). Confirmed on dataset_mathlib_NumberTheory_006199, whose gold opens
    `namespace Dioph` TWICE on purpose: collapsing it to one elaborates the gold a scope level
    shallower than it was written in, so a name can quietly resolve to a different constant --
    a wrong verdict, not merely a missing one.

    So the GOLD block is emitted verbatim, and only the generated block is filtered against
    it. Where the two sides genuinely disagree about nesting depth the gold wins, because the
    gold is the reference the comparison is against.

    `end` LINES FOLLOW THEIR OPENER. An `end` is dropped exactly when the opener it closes was
    dropped, tracked per name. Unconditionally keeping every `end` (the previous rule) is what
    unbalances a block: dedupe the opener, keep its `end`, and Lean says "Invalid 'end': There
    is no current scope to end". Matched with `^end\b` rather than `startswith("end")`, which
    also matched the continuation line `endTensorEndAlgHom (R := R) ...` present in the corpus.

    `universe` IS THE ONE EXCEPTION to "never dedupe within a block", because it is the one
    declaration whose repetition is ALWAYS an error rather than sometimes meaningful -- a
    second `namespace Foo` nests, a second `universe u` is "a universe level named 'u' has
    already been declared" and kills the whole context. Generated Lean emits one often enough
    to matter, so universe names are deduped by NAME (not by line: `universe u v` followed by
    `universe u` overlaps without the lines being equal) across and within both blocks.
    Dropping a guaranteed-fatal duplicate can only turn a non-verdict into a verdict.
    """
    gold_lines = _dedupe_universes((gold_ctx or "").splitlines(), set())
    gen_raw = (gen_ctx or "").splitlines()
    if not any(l.strip() for l in gold_lines):
        return "\n".join(_dedupe_universes(gen_raw, set())).strip()
    if not any(l.strip() for l in gen_raw):
        return "\n".join(gold_lines).strip()

    out: list[str] = list(gold_lines)
    in_gold = {l.strip() for l in gold_lines if l.strip()}
    declared_u: set[str] = set()
    for ln in gold_lines:
        m = _UNIVERSE.match(ln.strip())
        if m:
            declared_u.update(m.group(1).split())

    gen_lines = gen_raw
    # DEDUPE WHOLE ITEMS, NEVER SINGLE LINES.
    #
    # Filtering line by line shreds declarations. A generated context routinely carries a helper
    # lemma whose proof is one short line, and that line collides with an unrelated gold line:
    #
    #     gold ctx: theorem aux (n : N) : n + 0 = n := by  /  "  simp"
    #     gen  ctx: theorem helper (n : N) : n * 1 = n := by  /  "  simp"
    #
    # the generated `  simp` matched, was dropped alone, and the context ended
    # `theorem helper ... := by` with no proof -- Lean: "unexpected end of input". The pair then
    # came back as a non-verdict for a text-splitting reason. Models emit `simp` / `rfl` / `ring`
    # as whole proofs constantly, so this collided often.
    #
    # An ITEM is a top-level line plus every indented line under it, so a declaration is
    # dropped or kept whole. Continuation lines are never considered for deduplication on their
    # own, and never orphaned by their header being dropped.
    items: list[list[str]] = []
    for line in gen_lines:
        if items and (line[:1].isspace() and line.strip()):
            items[-1].append(line)       # continuation of the item above
        else:
            items.append([line])

    pending_end: dict[str, int] = {}
    for item in items:
        line = item[0]
        s = line.strip()
        if not s:
            out.extend(item)
            continue

        m_end = _END.match(s)
        if m_end:
            name = m_end.group(1) or ""
            if pending_end.get(name, 0) > 0:
                pending_end[name] -= 1
                continue                 # its opener was dropped, so drop this too
            out.extend(item)
            continue

        m_u = _UNIVERSE.match(s)
        if m_u:
            fresh = [u for u in m_u.group(1).split() if u not in declared_u]
            declared_u.update(fresh)
            if fresh:
                out.append(f"universe {' '.join(fresh)}")
            continue                     # nothing fresh: drop, it is already declared

        # An item is a duplicate only if EVERY line of it is already in the gold block. A
        # one-line `open Nat` matches on its own; a two-line helper lemma only matches when both
        # its header and its body do.
        if all(l.strip() in in_gold for l in item if l.strip()):
            m_open = _SCOPE_OPEN.match(s)
            if m_open:
                nm = m_open.group(2) or ""
                pending_end[nm] = pending_end.get(nm, 0) + 1
            continue
        out.extend(item)
    return "\n".join(out).strip()


def elaborates(decl: str, server, env: int, timeout: int) -> bool | None:
    """Does this declaration TYPE-CHECK on its own (proof replaced by `sorry`)?

    Needed for the GOLD side specifically. The published cascade probes well-typedness with
    `check_proof_sub("sorry")`, but filters messages to `start_pos = formal_2_start_line` --
    the position of the REFORMULATED theorem -- so errors in the base (gold) theorem are
    invisible to it. A gold that does not elaborate therefore passes the probe, after which
    every cascade stage fails on `unknown identifier base_theorem` and the pair is recorded as
    beq_plus=False, i.e. "not equivalent". That is a non-verdict wearing a verdict's clothes,
    and it is fed to the next round's proposer as if the model had got the mathematics wrong.

    Returns True/False, or None if the check could not be run (never a silent False).
    """
    from lean_interact import Command
    from lean_interact.interface import CommandResponse
    from lean_interact.utils import clean_last_theorem_string

    try:
        code = clean_last_theorem_string(normalize_decl(decl), "elab_probe",
                                         add_sorry=True)
    except Exception:                                    # noqa: BLE001
        return None
    try:
        out = server.run(Command(cmd=code, env=env), timeout=timeout)
    except Exception:                                    # noqa: BLE001
        return None
    if not isinstance(out, CommandResponse):
        return None
    try:
        # allow_sorry: the proof IS `sorry` here by construction; we are asking about the
        # STATEMENT, which is exactly what BEq compares.
        return bool(out.lean_code_is_valid(allow_sorry=True))
    except Exception:                                    # noqa: BLE001
        return None


def score_one(gen: str, gold: str, server, get_env, timeout: int) -> dict:
    """One (generated, gold) statement pair -> a BEq certificate."""
    from run_beq_plus import check_theorem_equivalence

    gen_ctx, gen_decl = split_lean(gen)
    gold_ctx, gold_decl = split_lean(gold)
    if not gen_decl:
        return skip_certificate("generated file has no theorem/lemma declaration")
    if not gold_decl:
        return skip_certificate("gold has no theorem/lemma declaration")

    # Both sides' contexts are layered into one env, so a name that resolves for only one of
    # them is not scored as inequivalence. Merged rather than concatenated -- see
    # merge_contexts(): re-declaring a `universe` is a hard error that would sink the pair.
    context = merge_contexts(gold_ctx, gen_ctx)
    try:
        # INSIDE the try: a dead REPL, a MemoryError from the server's memory governor, or a
        # pydantic validation error here used to escape score_one entirely, and the caller's
        # loop has no handler -- so one bad row killed the pass, deterministically, meaning a
        # re-run died on the same row and the pass could never finish.
        env = get_env(context)
        if env is None:
            return {"status": "error", "reason": "context failed to elaborate",
                    "beql": None, "beq_plus": None,
                    "beq_plus_fwd": None, "beq_plus_bwd": None}

        # Gate on the GOLD elaborating. Without this a broken gold is scored "not equivalent"
        # (see elaborates()). Reported as status="error" so it lands outside the rate rather
        # than inside it as a fake inequivalence.
        # `not gold_ok`, NOT `gold_ok is False`: elaborates() returns None when the check could
        # not be run at all (extraction raised), and that is a non-verdict too -- letting None
        # through produced a confident "not equivalent" for a pair we never actually tested.
        gold_ok = elaborates(gold_decl, server, env, timeout)
        if not gold_ok:
            return {"status": "error",
                    "reason": "gold statement does not elaborate in this context",
                    "beql": None, "beq_plus": None,
                    "beq_plus_fwd": None, "beq_plus_bwd": None}

        # SYMMETRIC GATE ON THE GENERATED SIDE. Without it, anything that stopped
        # check_theorem_equivalence before it could compare statements was recorded as a
        # VERDICT: both its failure paths (`except ValueError: break` on the rename, and the
        # `sorry` well-typedness probe) leave (None, None), which this function reports as
        # `status: "ok", beq_plus: false, direction_failure: "over_generalised_or_unrelated"`.
        # So a quirk in the generated PROOF decided a STATEMENT verdict -- e.g. three `-- /-`
        # comment lines make lean_interact's comment scanner raise "Mismatched open and close
        # comment indices", and a real production row does exactly this by writing Mizar's `/-`
        # operator inside the statement. This module says proofs are ignored entirely; that was
        # only true once this gate existed.
        gen_ok = elaborates(gen_decl, server, env, timeout)
        if not gen_ok:
            return {"status": "error",
                    "reason": "generated statement does not elaborate in this context",
                    "beql": None, "beq_plus": None,
                    "beq_plus_fwd": None, "beq_plus_bwd": None}

        # normalize BOTH sides: check_theorem_equivalence calls
        # clean_last_theorem_string on each theorem, so an equation-style statement on
        # either side is mangled inside the metric, not just in our probes above.
        res = check_theorem_equivalence(normalize_decl(gold_decl),
                                        normalize_decl(gen_decl), server, env, timeout)
    except Exception as e:                       # noqa: BLE001
        # A crash is a harness/Lean failure, NOT evidence of inequivalence. Recorded as an
        # error so it is counted separately rather than silently scored as "not equivalent".
        # THE EXCEPTION MESSAGE IS NOT RECORDED, only its type. This looks like lost
        # diagnostics and is deliberate: the record goes to the next round's proposer, and the
        # LEAKAGE BOUNDARY at the top of this file says gold text must never appear in it.
        # lean_interact interpolates the submitted command into its errors (server.py embeds
        # full stdout/stderr; a JSONDecodeError carries `doc`), and the command being submitted
        # here is the gold statement concatenated with the generated one -- so `str(e)[:200]`
        # was a channel for up to 200 characters of gold. The full message goes to stderr,
        # which lands in the slurm log rather than in the record.
        print(f"[semantic] {type(e).__name__} while scoring a pair: {str(e)[:300]}",
              file=sys.stderr)
        return {"status": "error", "reason": type(e).__name__,
                "beql": None, "beq_plus": None, "beq_plus_fwd": None, "beq_plus_bwd": None}

    # direction 0 = gold |- generated (ours follows from gold: we did not over-generalise)
    # direction 1 = generated |- gold (gold follows from ours: we did not under-specify)
    fwd, bwd = res.beq_plus_unidirections
    lfwd, lbwd = res.beql_unidirections

    def stage(proof: str | None, strict: str | None) -> str | None:
        """Which cascade stage closed this direction. Never the proof text itself."""
        if proof is None:
            return None
        if strict is not None:
            return STAGE_EXACT
        p = proof.lstrip()
        for name in ("apply", "have", "convert"):
            if p.startswith(name):
                return name
        return "cascade"

    cert = {
        "status": "ok",
        "beql": res.beql(),
        "beq_plus": res.beq_plus(),
        "beq_plus_fwd": fwd is not None,
        "beq_plus_bwd": bwd is not None,
        # bwd is only reached when fwd succeeded (the cascade breaks otherwise), so without
        # this a False bwd is ambiguous between "disproved" and "never run".
        "bwd_attempted": fwd is not None,
        # Diagnosis for the proposer, leak-free: HOW each direction closed, not the proof.
        "closed_by_fwd": stage(fwd, lfwd),
        "closed_by_bwd": stage(bwd, lbwd),
        # Which way it failed, in the language of the failure the proposer can act on.
        # Only under-specification is distinguishable; see the module docstring.
        "direction_failure": (None if (fwd is not None and bwd is not None)
                              else "under_specified" if fwd is not None
                              else "over_generalised_or_unrelated"),
        "trivially_provable": None,
        "beq_plus_trustworthy": True,
    }

    # THE GUARD. Run only where a false positive is possible, which keeps it ~free:
    #   beq_plus False -> nothing to over-claim.
    #   beql True      -> `exact?` provably USED the base theorem, so the dependency is real.
    # That leaves "BEq+ says equivalent but BEqL does not", which is exactly the band where
    # the cascade may have closed both goals on its own. Two extra REPL calls, on a small
    # minority of pairs.
    if cert["beq_plus"] and not cert["beql"]:
        gen_solo = independently_provable(gen_decl, server, env, timeout)
        gold_solo = independently_provable(gold_decl, server, env, timeout)
        cert["trivially_provable"] = {"generated": gen_solo, "gold": gold_solo}
        if gen_solo or gold_solo:
            # Not downgraded to False -- that would assert inequivalence we have not shown.
            # The verdict stands but is marked untrustworthy, so a rate computed over
            # trustworthy pairs can exclude it instead of quietly counting it as a win.
            cert["beq_plus_trustworthy"] = False
            cert["untrustworthy_reason"] = (
                "a side is closed by the solver tactics alone, so BEq+ equivalence may be "
                "vacuous; BEqL (which requires the base theorem to be used) says "
                f"{cert['beql']}")
    return cert


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rollouts", type=Path, required=True,
                    help="rollouts_*.jsonl from a round arm; updated in place")
    ap.add_argument("--dataset", type=Path, required=True,
                    help="the problem set carrying reference_lean (sets/core.jsonl, ...)")
    ap.add_argument("--mathlib-root", type=Path,
                    default=Path(os.environ.get(
                        "BEQ_MATHLIB_ROOT",
                        os.environ.get("AGENT_MATHLIB", "/mathlib"))),
                    help="a built Lean project pinning the same toolchain")
    ap.add_argument("--cache-dir", type=Path,
                    default=Path(os.environ.get("BEQ_CACHE_DIR",
                                                str(Path.home() / ".cache/lean_interact"))))
    ap.add_argument("--timeout", type=int, default=60, help="per-proof timeout")
    ap.add_argument("--env-timeout", type=int, default=600,
                    help="timeout for the one-time `import Mathlib` and each context env")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: only first N to score")
    ap.add_argument("--force", action="store_true",
                    help="rescore instances that already carry a settled certificate")
    a = ap.parse_args()

    rows = [json.loads(ln) for ln in a.rollouts.read_text().splitlines() if ln.strip()]
    gold = load_gold(a.dataset)
    print(f"[beq] {len(rows)} instances, {len(gold)} with gold in {a.dataset.name}")

    # Which (row, rollout) pairs actually need a REPL. Counted before starting the server so a
    # fully-scored file costs nothing.
    todo = []
    for i, row in enumerate(rows):
        for j, rl in enumerate(row.get("rollouts") or []):
            if not a.force and not pending(rl.get("semantic_equivalence")):
                continue
            todo.append((i, j))
    if a.limit:
        todo = todo[:a.limit]
    print(f"[beq] {len(todo)} (instance, rollout) pair(s) to score")
    if not todo:
        return 0

    from lean_interact import AutoLeanServer, Command, LeanREPLConfig
    from lean_interact.project import LocalProject

    config = LeanREPLConfig(project=LocalProject(directory=str(a.mathlib_root),
                                                auto_build=False),
                            cache_dir=str(a.cache_dir), verbose=False)
    # Same values run_beq_plus.py passes, and for the same reason. AutoLeanServer defaults to
    # max_total_memory=0.8, i.e. it kills and restarts the REPL whenever SYSTEM-WIDE memory
    # crosses 80% -- which a node also hosting the 20-worker container fleet crosses routinely.
    # Each restart replays the session cache (`import Mathlib` plus every cached context env)
    # with no timeout, so a hung replay blocks the pass forever.
    server = AutoLeanServer(config=config, max_total_memory=1.5, max_process_memory=None)
    print("[beq] importing Mathlib base env (slow, once) ...", flush=True)
    base_out = server.run(Command(cmd=BASE_IMPORT), timeout=a.env_timeout,
                          add_to_session_cache=True)
    base_env = getattr(base_out, "env", None)
    if base_env is None:
        print(f"[beq] FAILED to import Mathlib: {base_out}", file=sys.stderr)
        return 1
    print(f"[beq] base env = {base_env}", flush=True)

    env_cache: dict[str, int] = {"": base_env}

    def get_env(context: str):
        """Elaborate a context on top of the Mathlib env, or None if it did not elaborate.

        A CommandResponse ALWAYS carries `env`, even when every message in it is an error --
        only a REPL-level LeanError lacks one. So `getattr(out, "env", None)` alone accepts a
        broken context and hands back an env that is missing exactly the names the gold needs,
        after which every cascade stage fails and the pair is scored "not equivalent" for an
        environment reason. The errors have to be inspected explicitly.
        """
        if context in env_cache:
            return env_cache[context]
        out = server.run(Command(cmd=context, env=base_env), timeout=a.env_timeout,
                         add_to_session_cache=True)
        env = getattr(out, "env", None)
        if env is None:
            return None
        errs = []
        try:
            errs = [m for m in (getattr(out, "messages", None) or [])
                    if getattr(m, "severity", None) == "error"]
        except Exception:                        # noqa: BLE001
            errs = []
        if errs:
            print(f"[beq] context did not elaborate ({len(errs)} error(s)): "
                  f"{str(getattr(errs[0], 'data', ''))[:120]}", flush=True)
            return None
        env_cache[context] = env
        return env

    # Distinct from runner.combine()'s own "<name>.tmp", which it writes in the same directory:
    # sharing that name lets a concurrent combine and beq pass clobber each other's temp file.
    tmp = a.rollouts.with_suffix(a.rollouts.suffix + ".beq.tmp")

    def flush() -> None:
        with tmp.open("w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        tmp.replace(a.rollouts)                  # rename(2): atomic on the same filesystem

    WRITE_EVERY = 25

    n_ok = n_plus = n_l = n_skip = n_err = n_unfinished = 0
    for k, (i, j) in enumerate(todo, 1):
        row, rl = rows[i], rows[i]["rollouts"][j]
        uid = row.get(ID)
        gen = rl.get("solution_lean") or ""
        ref = gold.get(uid, "")

        # A rollout the RUNNER has not finished yet ("not finished", no certificate, no Lean)
        # is left PENDING on purpose. Writing any certificate for it -- even "skipped" --
        # settles it, and pending() would then skip it forever, so running this pass before an
        # arm completes would permanently shrink the denominator instead of being re-runnable.
        if not (rl.get("type_correctness") or gen.strip()) and rl.get("error"):
            n_unfinished += 1
            continue

        lc = rl.get("type_correctness") or {}
        if not ref:
            # devset771 has no ground truth; that is a property of the corpus, not a failure.
            cert = skip_certificate("no gold reference_lean for this uuid")
        elif not gen.strip():
            cert = skip_certificate("no generated Lean (agent wrote nothing)")
        elif lc.get("exit_ok") is False:
            # A file Lean cannot elaborate has no statement to compare, and BEq's own first
            # step (the `sorry` well-typedness probe) would fail on it anyway -- so this skips
            # work rather than discarding a verdict. Gated on exit_ok, NOT on `compiles`:
            # `sorry` and vacuity fail `compiles` while still elaborating, and a faithful
            # statement with an unfinished proof is the most informative BEq case there is.
            cert = skip_certificate("generated Lean does not elaborate (lean exit != 0)")
        else:
            cert = score_one(gen, ref, server, get_env, a.timeout)

        rl["semantic_equivalence"] = cert
        # `faithful` is the human-readable roll-up of the certificate. Kept a STRING so an
        # absent verdict can never be summed as a negative one.
        if cert["status"] == "ok":
            rl["faithful"] = "equivalent" if cert["beq_plus"] else "not_equivalent"
            n_ok += 1
            n_plus += bool(cert["beq_plus"])
            n_l += bool(cert["beql"])
        elif cert["status"] == "skipped":
            rl["faithful"] = "not_evaluated"
            n_skip += 1
        else:
            rl["faithful"] = "not_evaluated"
            n_err += 1

        # Batched, not per-pair. Each row embeds a whole trajectory, so the file is megabytes
        # and rewriting it 300 times is ~100 GB of writes for a few hundred booleans. Every
        # WRITE_EVERY pairs bounds the loss on a kill to that many verdicts, and pending()
        # makes the next run resume from there.
        if k % WRITE_EVERY == 0 or k == len(todo):
            flush()
            print(f"[beq] {k}/{len(todo)} scored={n_ok} beq+={n_plus} beql={n_l} "
                  f"skipped={n_skip} errors={n_err} unfinished={n_unfinished}", flush=True)
    flush()

    # Recomputed over the WHOLE file, not just this invocation: after a resume the per-run
    # counters describe a fragment, and quoting that as "the BEq+ rate" would understate the
    # denominator by however much a previous run already did.
    tot = ok = plus = l = trust = trust_plus = 0
    for r in rows:
        for rl in (r.get("rollouts") or []):
            c = rl.get("semantic_equivalence") or {}
            if c.get("status") != "ok":
                continue
            tot += 1
            ok += 1
            plus += bool(c.get("beq_plus"))
            l += bool(c.get("beql"))
            if c.get("beq_plus_trustworthy"):
                trust += 1
                trust_plus += bool(c.get("beq_plus"))
    print(f"[beq] DONE this run: scored={n_ok} skipped={n_skip} errors={n_err} "
          f"unfinished={n_unfinished}")
    if ok:
        print(f"[beq] FILE TOTALS over {ok} scored pair(s):")
        print(f"        BEq+ {plus}/{ok} = {plus / ok:.1%}   BEqL {l}/{ok} = {l / ok:.1%}")
        # The headline number to quote. Excluding untrustworthy pairs is the whole point of the
        # triviality guard: a BEq+ rate that counts vacuous equivalences rewards erosion.
        if trust:
            print(f"        BEq+ over TRUSTWORTHY only {trust_plus}/{trust} = "
                  f"{trust_plus / trust:.1%}   ({ok - trust} pair(s) flagged vacuous)")
        else:
            print(f"        no trustworthy pairs ({ok} flagged vacuous)")
    if n_unfinished:
        print(f"[beq] {n_unfinished} rollout(s) not finished by the runner were left pending; "
              f"re-run this pass after the arm completes.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
