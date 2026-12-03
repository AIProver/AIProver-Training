"""Reference-free non-degeneracy gates for teacher statements (unlabeled data).

The labelled LoCoLib split can be scored with BEq+ because every record carries a
``gold_standard_formal_theorem``. The Mizar split cannot: those rows have an empty
gold field, so there is no reference side for bidirectional equivalence and Lean
compilation is currently the only quality signal (see ``scripts/split_mizar.py``).

Compilation is not enough. A teacher can emit ``theorem foo : True := by trivial``,
or invent a local ``structure`` and prove a property of it, and the file compiles
clean while establishing nothing about the intended theorem.

With no reference we cannot certify that a statement *is* faithful. We can certify
that it is **worthless**, and that certificate needs no reference at all:

  * ``trivial_statement``  — the goal closes under Mathlib automation with nothing
    else in scope, so an accepted proof of it carries no mathematical content.
  * ``vacuous_statement``  — ``False`` is derivable from the statement's own
    hypotheses, so it holds ex falso whatever the conclusion says.
  * ``false_statement``    — ``plausible`` produced a concrete counterexample, so
    the statement is not merely uninformative but wrong.

Each verdict is a Lean-kernel certificate (compiles clean, ``#print axioms`` inside
the classical whitelist). The gate is therefore **one-sided**: firing proves the row
is junk; not firing proves nothing. What it yields is a *certified lower bound* on
the junk rate — and, for free, a set of rows whose correct verdict is known, which
is the only ground truth available for scoring an LLM judge on this split.

Everything correctness-critical is inherited from :class:`utils.alignment.AlignmentChecker`
— the tactic menus, the ``#print axioms`` parser, and the gate bodies themselves, which
already take a *parsed statement* rather than a gold/teacher pair and so were already
reference-free. Two things are genuinely new here:

  1. **Main-declaration targeting.** ``parse_gold`` takes the *first* ``theorem``/
     ``lemma`` in a file. LLM output is routinely ``lemma aux … theorem main``, and on
     this corpus 508 of 4,507 compiled rows (11.3%) declare something before the result
     they are actually claiming. We target the last declaration instead, and drop the
     preceding ``theorem``/``lemma`` blocks from the context we rebuild. Dropping them
     is required for *soundness*, not tidiness: ``_TRIVIALITY_TACTICS`` includes
     ``simp``/``simp_all``/``aesop``, which would happily close the goal using a
     preceding ``@[simp]`` aux lemma and report a substantive statement as trivial.

  2. **Scope-aware file construction.** ``_build_goal_source`` assumes a gold-shaped
     context whose ``namespace``/``section`` opens are all still unclosed (the ``end``
     lines sit after the theorem, which the parse discarded). A teacher *file* can
     contain fully balanced ``namespace Foo … end Foo`` blocks, and appending closers
     for those would over-close. The override below tracks a scope stack and closes
     only what is genuinely left open.

A third signal, ``ungrounded``, is reported alongside but is explicitly **not** a
certificate: it is a syntactic check for statements that mention this file's own
invented definitions and nothing external. It reproduces the "most rows invent a local
structure instead of using Mathlib" observation and must be reported as a heuristic
descriptor, never as a gate.
"""
from __future__ import annotations

import re
import time

from utils.alignment import (
    _COUNTEREXAMPLE_RE,
    _FALSIFY_TACTIC,
    _split_binders_from_type,
    _split_imports,
    AlignmentChecker,
    declared_theorems,
    FALSIFY_CHECK,
    PERMITTED_AXIOMS,
    TRIVIAL_CHECK,
    VACUITY_CHECK,
)
from utils.statement_parse import parse_main_statement
# Teacher-declared `axiom` lines. LLM output on this corpus sometimes postulates the
# entire problem vocabulary (`axiom DecoratedTree : Type`, `axiom PTClasses : ...`) and
# then states a theorem over it. Owned by `utils.verifier`, which also rejects such rows
# from the high-quality split -- one definition, so the whitelist here and that reject
# cannot drift apart.
from utils.verifier import declared_axioms

# Probe declaration: does the extracted statement still elaborate on its own?
WF_CHECK = "__mome_wf_check"

# ── closing-only tactic menus ─────────────────────────────────────────────────
# The inherited menus in `alignment.py` list bare alternatives inside `first | …`.
# `first` commits to the first alternative that does not *fail*, and several of these
# tactics succeed while leaving the goal open — so the chain can commit early and the
# later, stronger alternatives never run. Measured: `simp_all` closes
# `f '' A = {f x}` given `hA : A = {x}` standalone, but the bare chain reports the goal
# unsolved and the row escapes the gate.
#
# Wrapping every alternative as `(tac; done)` forces backtracking until one actually
# closes the goal. This is strictly stronger (it catches junk the bare chain misses)
# and costs nothing in soundness: the goal must still be discharged with no teacher
# input in scope. We define these here rather than editing `alignment.py` so the
# labelled cascade's tested behaviour is untouched.
def _closing_only(tactics: list[str]) -> str:
    return "first\n" + "\n".join(f"  | ({t}; done)" for t in tactics)


_GATE_TRIVIALITY_TACTICS = _closing_only(
    ["rfl", "trivial", "decide", "simp", "omega", "norm_num", "tauto",
     "simp_all", "aesop"])
# Strong-degeneracy probe. A statement closed by `rfl`/`trivial` alone is content-free
# in a way that does not depend on how strong Mathlib's automation happens to be: it
# asserts a reflexivity or `True`. The distinction matters for scoring the LLM judges.
# A merely automation-closable statement (`simp`/`omega`/`aesop`) can still be a
# *faithful* formalization of a trivial natural-language claim — this corpus contains
# `(1 : N) % 2 = 1 and (2 : N) % 2 = 0`, which is exactly what its English says — so
# calling that misaligned would itself be an error. A reflexive statement cannot
# faithfully formalize a substantive theorem, so a judge verdict of "Aligned" on one of
# those is an error we can demonstrate rather than assume.
_GATE_REFLEXIVE_TACTICS = _closing_only(["rfl", "trivial"])
_GATE_VACUITY_TACTICS = _closing_only(
    ["simp_all", "omega", "tauto", "norm_num at *", "exact absurd rfl (by simp_all)"])

# Verdicts, in the order the cascade tries them. The three certificate verdicts are
# mutually exclusive by short-circuit, not by nature: a statement can be both trivial
# and vacuous, and we report whichever fired first.
CERTIFIED_DEGENERATE = ("trivial_statement", "vacuous_statement", "false_statement")
# `unstatable` is a limitation of OUR extraction, not a property of the row: the
# statement we rebuilt does not elaborate in isolation, so no gate result is meaningful
# for it. Such rows are excluded from the certified-rate denominator and reported as
# coverage, never silently pooled with genuine survivors.
VERDICTS = CERTIFIED_DEGENERATE + ("survives", "unstatable", "skipped")

# Identifiers that appear in statements but name no constant (binders, sorts, keywords).
_NON_CONSTANT = {
    "Type", "Prop", "Sort", "fun", "forall", "let", "in", "with", "if", "then",
    "else", "match", "do", "by", "from", "have", "show", "at", "using", "_",
}


def _unclosed_scopes(context: str) -> list[str]:
    """Closers for ``namespace``/``section`` blocks the context leaves open.

    Unlike ``alignment._scope_closers`` this tracks ``end`` lines already present, so a
    balanced ``namespace Foo … end Foo`` inside a teacher file contributes no closer.
    """
    stack: list[str] = []
    for ln in context.splitlines():
        s = ln.strip()
        m = re.match(r"^namespace\s+([\w.']+)", s)
        if m:
            stack.append(f"end {m.group(1)}")
            continue
        m = re.match(r"^(?:noncomputable\s+)?section\s+([\w.']+)", s)
        if m:
            stack.append(f"end {m.group(1)}")
            continue
        if re.match(r"^(?:noncomputable\s+)?section\b", s):
            stack.append("end")
            continue
        if re.match(r"^end\b", s) and stack:
            stack.pop()
    return list(reversed(stack))


def grounding(parsed: dict) -> dict:
    """Heuristic: does this statement lean on Mathlib, or only on its own inventions?

    NOT a certificate. Returns ``{local_defs_used, external_names, ungrounded}``.
    ``ungrounded`` means the statement mentions a definition declared in this same file
    and no plausible external constant — the "invented a local ``structure`` and proved a
    property of it" pattern. Reported as a descriptor column, never used to reject.
    """
    binders, concl = _split_binders_from_type(parsed["binders_type"])
    text = parsed["binders_type"]
    # Binder-bound names cannot be external constants; collect them so they don't count.
    bound = set(re.findall(r"[({\[⦃]\s*([^:)}\]⦄]+?)\s*:", binders))
    bound = {w for group in bound for w in group.split()}

    idents = re.findall(r"[A-Za-z_][\w.']*", text)
    local = set(parsed.get("local_defs") or [])
    # Resolve on the identifier ROOT: `L.carrier` is a projection of the bound binder
    # `L`, not a reference to an external constant named `L.carrier`. Matching the whole
    # dotted name treats every such projection as evidence of Mathlib grounding, which
    # is exactly backwards for the invented-structure pattern we are trying to detect.
    local_used = sorted({i for i in idents if i.split(".")[0] in local})
    external = sorted({
        i for i in idents
        if i.split(".")[0] not in bound and i not in _NON_CONSTANT
        and i.split(".")[0] not in local
        and ("." in i or i[:1].isupper())
    })
    return {
        "local_defs_used": local_used,
        "external_names": external,
        "ungrounded": bool(local_used) and not external,
    }


class StatementGate(AlignmentChecker):
    """Reference-free degeneracy cascade over a teacher's own statement.

    Subclasses :class:`AlignmentChecker` to reuse its verifier wiring, tactic menus and
    ``#print axioms`` parser. Only the file builder is overridden (scope-aware) and the
    orchestration is new; no gold is ever consulted.
    """

    def __init__(self, mathlib4_dir, timeout: int = 300, permitted_axioms=None):
        super().__init__(mathlib4_dir, timeout=timeout,
                         permitted_axioms=permitted_axioms, check_equivalence=False)
        self._base_permitted = set(self.permitted)

    def _permit_teacher_axioms(self, proof: str) -> list[str]:
        """Whitelist the teacher's own `axiom` names for this record.

        The inherited axiom check exists to prove a *proof* is sound. This gate asks a
        different question — is the *statement* contentless — and the two come apart
        when the teacher postulates its vocabulary. `theorem foo : True` is contentless
        whether or not its binders mention `axiom DecoratedTree`, but the unmodified
        whitelist sees those names in `#print axioms`, reports a violation, and the row
        escapes the gate as a survivor. Measured: 44 rows declare an axiom and 38 were
        mis-bucketed this way.

        Postulated vocabulary is still a grounding failure, so it is reported through
        `teacher_axioms` rather than being silently forgiven.
        """
        names = sorted(set(declared_axioms(proof)))
        self.permitted = self._base_permitted | set(names)
        return names

    def _build_goal_source(self, parsed: dict, check_name: str,
                           binders_type: str, tactic_block: str) -> str:
        """Scope-aware replacement for the parent's gold-shaped builder."""
        imports = ["import Mathlib"]
        for imp in parsed["imports"]:
            if imp != "import Mathlib" and imp not in imports:
                imports.append(imp)
        # Indent the tactic deeper than any continuation line of the statement. A
        # multi-line signature whose continuations sit at 4 spaces would otherwise
        # swallow a 2-space tactic block ("expected indented tactic sequence").
        stmt_indent = max((len(ln) - len(ln.lstrip())
                           for ln in binders_type.splitlines() if ln.strip()),
                          default=0)
        pad = " " * max(2, stmt_indent + 2)
        tactic_indented = "\n".join(pad + ln for ln in tactic_block.splitlines())
        lines = ["\n".join(imports), ""]
        if parsed["context"].strip():
            lines.append(parsed["context"])
        lines += [
            f"theorem {check_name} {binders_type} := by",
            tactic_indented,
            f"#print axioms {check_name}",
        ]
        lines += _unclosed_scopes(parsed["context"])
        return "\n".join(lines)

    def probe_wellformed(self, parsed: dict) -> dict:
        """Does the rebuilt statement elaborate at all? (``… := sorry``)

        A row is only meaningfully gated if we can restate it. ``lean_error_type ==
        "sorry"`` means the file elaborated and stopped exactly at the placeholder;
        anything else means our reconstruction is broken and the gate verdict for that
        row would be an artifact.
        """
        src = self._build_goal_source(parsed, WF_CHECK, parsed["binders_type"], "sorry")
        src = src.replace(f"theorem {WF_CHECK} ", f"theorem {WF_CHECK} ", 1)
        # `:= by\n  sorry` is fine, but drop the `#print axioms` line: a sorry'd
        # declaration reports sorryAx and that is expected here, not a violation.
        src = "\n".join(ln for ln in src.splitlines()
                         if not ln.startswith(f"#print axioms {WF_CHECK}"))
        verify = self.verifier.verify_formal_proof(
            src, timeout=self.timeout, max_output_chars=100000)
        return {"wellformed": verify.get("lean_error_type") == "sorry",
                "error_type": verify.get("lean_error_type"),
                "output": (verify.get("output") or "")[:400]}

    def gate_vacuity(self, parsed: dict) -> dict:
        """Tier 1a with the closing-only menu (see `_GATE_VACUITY_TACTICS`)."""
        binders, _ = _split_binders_from_type(parsed["binders_type"])
        src = self._build_goal_source(parsed, VACUITY_CHECK,
                                      f"{binders} : False", _GATE_VACUITY_TACTICS)
        verify = self.verifier.verify_formal_proof(
            src, timeout=self.timeout, max_output_chars=200000)
        out = verify.get("output", "") or ""
        status, _ = self._check_axioms_named(out, VACUITY_CHECK)
        return {"vacuous": bool(verify.get("pass1")) and status == "ok",
                "output": out[:400]}

    def gate_triviality(self, parsed: dict, tactics: str | None = None) -> dict:
        """Tier 1b with the closing-only menu (see `_GATE_TRIVIALITY_TACTICS`).

        ``tactics`` overrides the menu; used for the reflexivity sub-probe.
        """
        src = self._build_goal_source(parsed, TRIVIAL_CHECK, parsed["binders_type"],
                                      tactics or _GATE_TRIVIALITY_TACTICS)
        verify = self.verifier.verify_formal_proof(
            src, timeout=self.timeout, max_output_chars=200000)
        out = verify.get("output", "") or ""
        status, _ = self._check_axioms_named(out, TRIVIAL_CHECK)
        return {"trivial": bool(verify.get("pass1")) and status == "ok",
                "output": out[:400]}

    def gate_falsify(self, parsed: dict) -> dict:
        """Tier 2 against an already-parsed statement.

        The parent's ``falsify`` re-parses from source via ``parse_gold`` and would
        therefore target the first declaration; we must falsify the *main* one.
        """
        src = self._build_goal_source(parsed, FALSIFY_CHECK,
                                      parsed["binders_type"], _FALSIFY_TACTIC)
        verify = self.verifier.verify_formal_proof(
            src, timeout=self.timeout, max_output_chars=200000)
        out = verify.get("output", "") or ""
        m = _COUNTEREXAMPLE_RE.search(out)
        return {"falsified": m is not None,
                "counterexample": out[m.start():m.start() + 400] if m else None,
                "output": out[:400]}

    def check(self, record: dict) -> dict:
        """Return a flat gate verdict for one trace record.

        Gates run vacuity → triviality → falsification and short-circuit on the first
        certificate, because ``plausible`` is by far the most expensive and should run
        on the fewest rows.
        """
        t0 = time.perf_counter()
        result = {
            "verdict": "skipped", "certified_degenerate": False, "reason": None,
            "wellformed": False, "trivial_kind": None,
            "teacher_axioms": [],
            "statement_name": None, "n_declarations": 0, "local_defs_used": [],
            "ungrounded": False, "evidence": "", "elapsed_time": 0.0,
        }
        proof = ((record.get("teacher_output") or {}).get("formal_proof") or "")
        if not proof.strip():
            result["reason"] = "no_formal_proof"
            result["elapsed_time"] = time.perf_counter() - t0
            return result

        result["teacher_axioms"] = self._permit_teacher_axioms(proof)
        result["n_declarations"] = len(declared_theorems(proof))
        parsed = parse_main_statement(proof)
        if parsed is None:
            result["reason"] = "no_theorem" if result["n_declarations"] == 0 else "unparseable"
            result["elapsed_time"] = time.perf_counter() - t0
            return result

        result["statement_name"] = parsed["name"]
        gr = grounding(parsed)
        result["local_defs_used"] = gr["local_defs_used"]
        result["ungrounded"] = gr["ungrounded"]

        wf = self.probe_wellformed(parsed)
        if not wf["wellformed"]:
            result.update(verdict="unstatable", reason=f"wf_{wf['error_type']}",
                          evidence=wf["output"][:400])
            result["elapsed_time"] = time.perf_counter() - t0
            return result

        result["wellformed"] = True
        # Vacuity before triviality: a statement with contradictory premises is also
        # trivially closable (ex falso proves anything), so running triviality first
        # would relabel every vacuous row as merely trivial. Both are certified
        # degenerate so the headline bound is unchanged, but the breakdown would be
        # wrong — and "your premises are contradictory" is the more actionable finding.
        vac = self.gate_vacuity(parsed)
        if vac["vacuous"]:
            result.update(verdict="vacuous_statement", certified_degenerate=True,
                          evidence=vac["output"][:400])
            result["elapsed_time"] = time.perf_counter() - t0
            return result

        triv = self.gate_triviality(parsed)
        if triv["trivial"]:
            refl = self.gate_triviality(parsed, tactics=_GATE_REFLEXIVE_TACTICS)
            result.update(verdict="trivial_statement", certified_degenerate=True,
                          trivial_kind="reflexive" if refl["trivial"] else "automation",
                          evidence=triv["output"][:400])
            result["elapsed_time"] = time.perf_counter() - t0
            return result

        fal = self.gate_falsify(parsed)
        if fal["falsified"]:
            result.update(verdict="false_statement", certified_degenerate=True,
                          evidence=(fal["counterexample"] or "")[:400])
            result["elapsed_time"] = time.perf_counter() - t0
            return result

        result["verdict"] = "survives"
        result["elapsed_time"] = time.perf_counter() - t0
        return result
