"""Semantic alignment verification for distilled Lean proofs.

The distillation pipeline only checks that the teacher's ``formal_proof`` *compiles*
(``teacher_typecheck.pass1``). That is not enough: a proof can compile yet establish a
different — or trivial — statement than the intended ``gold_standard_formal_theorem``.
For example a teacher may emit ``def term (f) (s) (n) : ℂ := f n`` which type-checks but
proves nothing about the gold lemma.

This module rigorously certifies, via the Lean kernel, that the teacher's proof actually
entails the gold theorem. For each record it constructs a single Lean file:

    import Mathlib + gold imports
    namespace __MoMETeacher
      <teacher formal_proof, verbatim>     -- isolated so its defs can't shadow Mathlib
    end __MoMETeacher
    section
      <gold open/namespace/variable context>
      theorem __mome_gold_check <gold binders> : <gold type> := by <bridge>
      #print axioms __mome_gold_check
    end

The ``bridge`` discharges the *gold* goal using the teacher's theorem
(``__MoMETeacher.<name>``). Two tiers:

  * ``kernel`` — ``exact``/``apply`` only: succeeds iff the teacher statement is
    definitionally equal to the gold statement (modulo binder explicitness / argument
    order). This is the strict, defeq match.
  * ``bridge`` — light closers where the teacher lemma is still the *sole* proof term
    (``exact T.symm/.mp/.mpr/.le/.ge``, ``intros; exact/apply T``): accepts
    propositionally-equivalent restatements (flipped equalities, iff directions).

A record is ``aligned`` only if the file compiles with no errors/sorry/unsolved goals
**and** ``#print axioms`` shows nothing outside ``permitted_axioms``. Every bridge tactic
is constrained so the teacher lemma must be what *closes* the goal — goal-closing tactics
that don't need it (``simp``, ``simp_all``, ``constructor``, ``decide``, ``trivial``) are
excluded, so a simp-/refl-provable gold can't be certified while the teacher proved
something unrelated. Records whose ``formal_proof`` declares no theorem/lemma (the
``def``-only junk case) are flagged immediately.

Multiple teacher declarations: LLM outputs often emit ``lemma aux … theorem main``. We
bridge against *every* declared theorem/lemma (main-result-first), so the trace is aligned
iff *some* teacher lemma entails the gold — still sound, since each candidate must remain
the sole closer of its attempt.

Soundness note: teacher proofs that internally open nested namespaces, or that shadow a
Mathlib identifier used in the gold *statement*, may fail to resolve and be conservatively
flagged rather than falsely certified. One residual false-positive vector is *global* state:
``instance``/``notation``/``macro``/``attribute``/``axiom``/``set_option`` declarations
register outside ``__MoMETeacher`` and could alter how the gold statement elaborates. We do
not silently trust these — every record carries an ``env_risk`` list (see
``detect_env_pollution``) so an aligned verdict co-occurring with such a construct can be
escalated to an isolated recheck. For untrusted/third-party proofs, replace this checker
with leanprover/comparator (cloned at repos/comparator) which adds sandboxing and
olean-isolation; for our own LLM outputs the kernel guarantee here is sufficient.
"""

from __future__ import annotations

import re
import time
from pathlib import Path

from loguru import logger

from .verifier import PantographVerifier

# Lean's three "standard" classical axioms — the same whitelist comparator/SafeVerify use.
PERMITTED_AXIOMS = {"propext", "Quot.sound", "Classical.choice"}

TEACHER_NS = "__MoMETeacher"
GOLD_CHECK = "__mome_gold_check"
# Reverse direction (gold ⊢ teacher), used only to label equivalence vs strengthening.
GOLD_NS = "__MoMEGold"
EQUIV_CHECK = "__mome_equiv_check"
# Tier 1/2 check declarations.
VACUITY_CHECK = "__mome_vacuity_check"
TRIVIAL_CHECK = "__mome_trivial_check"
FALSIFY_CHECK = "__mome_falsify_check"
# Tier 3: the teacher *statement* as an opaque axiom. `#print axioms` listing it
# is a kernel certificate that the (LLM-proposed) bridge proof actually USED the
# teacher's statement — automation that closes the gold on its own won't depend
# on it, so relevance is machine-checked, not assumed.
TEACHER_AX = "__mome_teacher_ax"

# Tier 0: pure definitional / application closers (strict defeq match).
_KERNEL_TACTICS = ["exact {T}", "apply {T}", "intros; exact {T}", "intros; apply {T}"]
# Tier 1: propositional massaging. SOUNDNESS INVARIANT — {T} (or a term derived from
# it: .symm/.mp/.mpr/.le/.ge, or {T} applied) must be the SOLE closer of the goal.
# The only other tactics permitted are `intro`/`intros`, which introduce binders and
# can never *close* a goal. Goal-closing tactics that don't need {T} — `simp`,
# `simp_all`, `simpa`, `constructor`, `decide`, `trivial`, `norm_num` — are excluded:
# they can discharge a simp-/refl-provable gold on their own and silently ignore {T},
# which would falsely certify a teacher that proved something unrelated (exactly what
# the negative-control smoke test catches). Restatements that genuinely need
# simp-normalisation are conservatively *flagged* for manual review, not certified.
_BRIDGE_TACTICS = [
    "exact {T}.symm", "exact {T}.mp", "exact {T}.mpr", "exact {T}.le", "exact {T}.ge",
    "intros; exact {T}", "intros; apply {T}",
    "intros; exact {T}.symm", "intros; exact {T}.mp", "intros; exact {T}.mpr",
    "intro h; exact {T} h",
    # Parametric forms: teacher lemma applied to an introduced binder, then a
    # projection — covers restatements *under* a binder such as
    # `∀ x, b x = a x` vs `∀ x, a x = b x` (needs `(T x).symm`, not `T.symm`).
    # Still sound: {T} applied to the binder is the sole closer.
    "intro x; exact ({T} x).symm", "intro x; exact ({T} x).mp",
    "intro x; exact ({T} x).mpr",
]

# Teacher constructs that register in *global* environment tables regardless of
# the enclosing `namespace __MoMETeacher` (unlike `def`/`theorem`, which the
# namespace isolates). An `instance` can change how the gold statement itself
# elaborates in the same file — the one path by which a compiling-but-wrong
# teacher could falsely certify. Detected records keep their kernel verdict but
# are tagged `env_risk` so the pipeline can escalate them to an isolated recheck.
_ENV_POLLUTION_RE = {
    "instance": re.compile(r"^\s*(?:noncomputable\s+)?(?:scoped\s+)?instance\b", re.M),
    "notation": re.compile(r"^\s*(?:scoped\s+)?notation\b", re.M),
    "macro": re.compile(r"^\s*(?:macro|macro_rules|elab|syntax)\b", re.M),
    "attribute": re.compile(r"^\s*attribute\s*\[", re.M),
    "axiom": re.compile(r"^\s*axiom\b", re.M),
    "set_option": re.compile(r"^\s*set_option\b", re.M),
}


def detect_env_pollution(teacher_proof: str) -> list[str]:
    """Names of global-state-mutating constructs in the teacher body.

    These leak out of ``namespace __MoMETeacher`` and can, in principle, alter
    how the gold statement elaborates — the sole false-positive vector for the
    kernel check. Empty list ⇒ the namespace isolation is airtight for this proof.
    """
    _, body = _split_imports(teacher_proof)
    return sorted(k for k, rx in _ENV_POLLUTION_RE.items() if rx.search(body))


def _split_imports(code: str) -> tuple[list[str], str]:
    """Split leading ``import`` lines from the rest of a Lean snippet."""
    imports, body, past = [], [], False
    for ln in (code or "").splitlines():
        if not past and re.match(r"^\s*import\s+", ln):
            imports.append(ln.strip())
        else:
            if ln.strip():
                past = True
            body.append(ln)
    return imports, "\n".join(body).strip("\n")


def _split_at_top_level_assign(sig: str) -> str:
    """Return ``sig`` truncated at the first ``:=`` that sits at bracket-depth 0.

    A naïve ``split(':=')`` truncates statements whose *type* contains ``:=`` in a
    binder default (``(n : ℕ := 0)``/``autoParam``) or a ``let … := … in`` — the
    real proof-introducing ``:=`` is the first one outside all ``()``/``{}``/``[]``
    /``⟨⟩`` groups. We drop everything from there on.
    """
    depth = 0
    openers, closers = "([{⟨", ")]}⟩"
    i = 0
    while i < len(sig):
        c = sig[i]
        if c in openers:
            depth += 1
        elif c in closers:
            depth = max(0, depth - 1)
        elif depth == 0 and sig.startswith(":=", i):
            return sig[:i]
        i += 1
    return sig


def parse_gold(gold: str) -> dict | None:
    """Parse a gold theorem (statement, no proof body) into its components.

    Returns ``{imports, context, name, binders_type}`` or ``None`` if no
    theorem/lemma signature can be located.
    """
    imports, body = _split_imports(gold)
    m = re.search(r"\b(theorem|lemma)\b", body)
    if not m:
        return None
    context = body[: m.start()].rstrip()
    sig = _split_at_top_level_assign(body[m.start():]).rstrip()  # drop proof tail
    m2 = re.match(r"\s*(?:theorem|lemma)\s+(\S+)\s*(.*)$", sig, re.DOTALL)
    if not m2:
        return None
    return {
        "imports": imports,
        "context": context,
        "name": m2.group(1),
        "binders_type": m2.group(2).strip(),
    }


def _split_binders_from_type(binders_type: str) -> tuple[str, str]:
    """Split ``"(x y : R) [Foo R] : IsCoprime x y"`` into (binders, result type).

    The separator is the first ``:`` at bracket-depth 0 — colons inside binder
    groups ``( : )``/``[ : ]``/``{ : }``/``⦃ : ⦄`` don't count. A statement with
    no binders starts with ``:`` and yields ``("", type)``.
    """
    depth = 0
    openers, closers = "([{⟨⦃", ")]}⟩⦄"
    for i, c in enumerate(binders_type):
        if c in openers:
            depth += 1
        elif c in closers:
            depth = max(0, depth - 1)
        elif c == ":" and depth == 0:
            # skip `:=` (shouldn't survive parse_gold, but be safe)
            if binders_type[i:i + 2] == ":=":
                continue
            return binders_type[:i].strip(), binders_type[i + 1:].strip()
    return binders_type.strip(), ""


# ── Tier 1/2 tactic sets ──────────────────────────────────────────────────────
# Tier 1a (vacuity): derive False from the gold's own hypotheses. Success is a
# kernel certificate that the premises are contradictory — every "aligned"
# verdict over such a gold is vacuous (ex falso: any teacher entails it).
_VACUITY_TACTICS = "first\n  | simp_all\n  | omega\n  | tauto\n  | (norm_num at *)"
# Tier 1b (triviality): close the gold with NO teacher in scope. Success means
# the gold needs no mathematical input — an aligned teacher carries no signal
# (the mirror image of the tier-0 soundness invariant, which *excludes* these
# closers so the teacher must do the work).
_TRIVIALITY_TACTICS = ("first\n  | rfl\n  | trivial\n  | decide\n  | simp\n"
                       "  | omega\n  | norm_num\n  | tauto\n  | simp_all\n  | aesop")
# Tier 2 (falsification): Plausible property-based counterexample search. A found
# counterexample is a concrete witness that the *statement itself* is false —
# for golds this certifies a corrupted ground-truth record; for (non-compiling)
# teacher statements it certifies the trace is unrecoverable.
_FALSIFY_TACTIC = "plausible"
# Output markers Plausible/slim_check emit when a counterexample is found.
_COUNTEREXAMPLE_RE = re.compile(
    r"found a counter-?example|found problems|counter-?examples?:", re.IGNORECASE)

# Tier 3a (symbolic axiom bridge): a *power menu* usable only inside the opaque-
# axiom harness. Unlike tier 0, rewriting/simp ARE allowed here because relevance
# is enforced downstream by the kernel (`#print axioms` must list the teacher
# axiom); an alternative that closes the goal without the axiom's participation
# is rejected as `teacher_axiom_unused`, so the menu cannot false-certify.
# Every alternative references {T} by construction.
_AXIOM_BRIDGE_TACTICS = [
    # tier-0 style direct closers (cheap retries under the axiom form)
    "exact {T}", "apply {T}", "intros; exact {T}", "intros; apply {T}",
    "exact {T}.symm", "exact {T}.mp", "exact {T}.mpr",
    "intros; exact {T}.symm", "intros; exact {T}.mp", "intros; exact {T}.mpr",
    "intro x; exact ({T} x).symm", "intro h; exact {T} h",
    # rewriting with the axiom (∀-quantified equalities/iffs)
    "intros; rw [{T}]", "intros; rw [← {T}]",
    "intros; simp only [{T}]", "intros; simp only [← {T}]",
    # simp closing WITH the axiom as a rewrite rule
    "intros; simp [{T}]", "intros; simp_all [{T}]",
    # bring the axiom into context, then finish
    "intros; have __h := {T}; simp_all",
    # Argument application: the teacher proved the SAME theorem but with different
    # binder explicitness, so bare `apply {T}` cannot unify — the axiom must be fed
    # the goal's own hypotheses. `assumption`/`solve_by_elim` are safe here (unlike
    # tier 0) precisely because the axiom-usage certificate rejects any proof that
    # closes without {T}. (Both tier-3b LLM recoveries were exactly this pattern.)
    "intros; apply {T} <;> assumption",
    "intros; exact {T} ‹_›",
    "intros; exact {T} ‹_› ‹_›",
    "intros; solve_by_elim [{T}]",
    "solve_by_elim [{T}]",
    "intros; apply {T} <;> simp_all",
]


def axiom_bridge_menu(ax_qualified: str) -> str:
    """The tier-3a `first | …` block over the symbolic power menu."""
    alts = "\n".join("  | (" + t.format(T=ax_qualified) + ")"
                     for t in _AXIOM_BRIDGE_TACTICS)
    return "first\n" + alts


def teacher_ax_qualified(teacher_parsed: dict) -> str:
    """Fully-qualified name of the tier-3 teacher axiom, honouring any
    namespaces the teacher's own context opens inside ``__MoMETeacher``."""
    ns = [m.group(1) for ln in teacher_parsed["context"].splitlines()
          if (m := re.match(r"^\s*namespace\s+([\w.]+)", ln))]
    return ".".join([TEACHER_NS, *ns, TEACHER_AX])


def _scope_closers(context: str) -> list[str]:
    """`end ...` lines (in correct reverse order) for the namespaces/sections a gold
    context opens. ``open``/``variable`` lines are section-scoped and need no closer."""
    closers: list[str] = []
    for ln in context.splitlines():
        s = ln.strip()
        m = re.match(r"^namespace\s+([\w.]+)", s)
        if m:
            closers.append(f"end {m.group(1)}")
            continue
        # `section`, optionally preceded by modifiers like `noncomputable`.
        m = re.match(r"^(?:noncomputable\s+)?section\s+([\w.]+)", s)
        if m:
            closers.append(f"end {m.group(1)}")
            continue
        if re.match(r"^(?:noncomputable\s+)?section\b", s):
            closers.append("end")
    return list(reversed(closers))


def declared_theorems(proof: str) -> list[dict]:
    """Every ``theorem``/``lemma`` in ``proof`` as ``{name, qualified}``, main-first.

    ``qualified`` is the declaration's name path relative to the file, honouring any
    ``namespace`` the proof opens (sections don't contribute to the name). A teacher
    proof of ``namespace Foo … theorem bar`` has ``qualified = "Foo.bar"``; embedded
    under ``__MoMETeacher`` its full path is ``__MoMETeacher.Foo.bar``. For the common
    namespace-free proof ``qualified == name``, so behaviour is unchanged there.

    LLM outputs frequently structure a proof as ``lemma aux_1 … theorem main`` — the
    intended result is usually *last*, so we return the list reversed (main-first) and
    the bridge tries all of them: the trace is aligned iff *some* declared theorem
    entails the gold, still sound because each candidate must remain the sole closer.
    """
    _, body = _split_imports(proof)
    stack: list[str] = []
    out: list[dict] = []
    seen: set[str] = set()
    for ln in body.splitlines():
        s = ln.strip()
        m = re.match(r"^namespace\s+([\w.]+)", s)
        if m:
            stack.append(m.group(1))
            continue
        m = re.match(r"^end\s+([\w.]+)", s)
        if m:
            if stack and stack[-1] == m.group(1):  # namespace close (not a section)
                stack.pop()
            continue
        m = re.match(r"^(?:theorem|lemma)\s+([A-Za-z_][\w.']*)", s)
        if m:
            name = m.group(1)
            qualified = ".".join(stack + [name])
            if qualified not in seen:
                seen.add(qualified)
                out.append({"name": name, "qualified": qualified})
    return list(reversed(out))


def parse_teacher_theorem_names(teacher_proof: str) -> list[str]:
    """Bare ``theorem``/``lemma`` names in the teacher proof, main-first (see
    :func:`declared_theorems`). Empty ⇒ ``def``/``instance``-only, flagged."""
    return [d["name"] for d in declared_theorems(teacher_proof)]


class AlignmentChecker:
    """Certify that a teacher proof entails its record's gold theorem (kernel-backed)."""

    def __init__(self, mathlib4_dir: Path, timeout: int = 300,
                 permitted_axioms: set[str] | None = None,
                 check_equivalence: bool = True):
        self.verifier = PantographVerifier(Path(mathlib4_dir))
        self.timeout = timeout
        self.permitted = permitted_axioms or set(PERMITTED_AXIOMS)
        # When True, aligned records get a reverse (gold ⊢ teacher) pass to label
        # `direction` as "equivalent" vs "strengthening". Doubles compile cost on
        # aligned records only; disable for a pure forward-entailment run.
        self.check_equivalence = check_equivalence

    # ── file construction ────────────────────────────────────────────────────
    def _build_source(self, gold_parsed: dict, teacher_proof: str,
                      teacher_qual_names: list[str], tactics: list[str]) -> str:
        g_imports, _ = gold_parsed["imports"], None
        t_imports, t_body = _split_imports(teacher_proof)

        imports = ["import Mathlib"]
        for imp in g_imports + t_imports:
            if imp != "import Mathlib" and imp not in imports:
                imports.append(imp)

        # Try every candidate teacher lemma × every tactic template inside one
        # `first | …` block (all alternatives are free — the compiler stops at
        # the first that closes the goal). Ordering: for each tactic, main-first
        # candidate names, so the intended result is preferred.
        bridge_alts = "\n".join(
            "  | (" + t.format(T=qual) + ")"
            for t in tactics
            for qual in teacher_qual_names
        )
        # The gold context may open `namespace`/`section` scopes (e.g.
        # `namespace Nat` + `namespace LogicComplexityLib`); each needs a matching
        # `end`, in reverse order, after the theorem — otherwise the file fails to
        # parse and a correctly-proven gold is mis-flagged.
        closers = _scope_closers(gold_parsed["context"])
        lines = [
            "\n".join(imports),
            "",
            f"namespace {TEACHER_NS}",
            t_body,
            f"end {TEACHER_NS}",
            "",
        ]
        if gold_parsed["context"].strip():
            lines.append(gold_parsed["context"])
        lines += [
            f"theorem {GOLD_CHECK} {gold_parsed['binders_type']} := by",
            "  first",
            bridge_alts,
            f"#print axioms {GOLD_CHECK}",
        ]
        lines += closers
        return "\n".join(lines)

    def _build_reverse_source(self, teacher_parsed: dict, gold_proof: str,
                              gold_qual_names: list[str], tactics: list[str]) -> str:
        """Reverse of :meth:`_build_source`: embed the trusted *gold proof* and try to
        discharge the *teacher statement* from it. Certifies gold ⊢ teacher."""
        g_imports, g_body = _split_imports(gold_proof)
        t_imports = teacher_parsed["imports"]

        imports = ["import Mathlib"]
        for imp in g_imports + t_imports:
            if imp != "import Mathlib" and imp not in imports:
                imports.append(imp)

        bridge_alts = "\n".join(
            "  | (" + t.format(T=qual) + ")"
            for t in tactics
            for qual in gold_qual_names
        )
        # The gold proof opens its own namespaces/sections but its text carries no
        # closers; close them *inside* __MoMEGold so the wrapper stays balanced.
        gold_ctx = parse_gold(gold_proof)
        gold_inner_closers = _scope_closers(gold_ctx["context"]) if gold_ctx else []
        teacher_closers = _scope_closers(teacher_parsed["context"])

        lines = [
            "\n".join(imports),
            "",
            f"namespace {GOLD_NS}",
            g_body,
            *gold_inner_closers,
            f"end {GOLD_NS}",
            "",
        ]
        if teacher_parsed["context"].strip():
            lines.append(teacher_parsed["context"])
        lines += [
            f"theorem {EQUIV_CHECK} {teacher_parsed['binders_type']} := by",
            "  first",
            bridge_alts,
            f"#print axioms {EQUIV_CHECK}",
        ]
        lines += teacher_closers
        return "\n".join(lines)

    def _label_direction(self, record: dict) -> str | None:
        """Given forward entailment already holds, probe gold ⊢ teacher.

        Returns ``"equivalent"`` if the reverse also certifies, ``"strengthening"``
        if the teacher is strictly stronger (reverse fails), or ``None`` if the
        reverse could not be attempted (teacher statement unparseable)."""
        gold_proof = record.get("gold_standard_formal_proof", "") or ""
        teacher_proof = ((record.get("teacher_output") or {}).get("formal_proof") or "")
        teacher_parsed = parse_gold(teacher_proof)
        gold_decls = declared_theorems(gold_proof)
        if teacher_parsed is None or not gold_decls or not gold_proof.strip():
            return None
        quals = [f"{GOLD_NS}.{d['qualified']}" for d in gold_decls]
        for _method, tactics in (("kernel", _KERNEL_TACTICS), ("bridge", _BRIDGE_TACTICS)):
            src = self._build_reverse_source(teacher_parsed, gold_proof, quals, tactics)
            verify = self.verifier.verify_formal_proof(
                src, timeout=self.timeout, max_output_chars=200000)
            if not verify.get("pass1"):
                continue
            status, _extra = self._check_axioms_named(verify.get("output", "") or "", EQUIV_CHECK)
            if status == "ok":
                return "equivalent"
        return "strengthening"

    # ── tier 1/2: degeneracy gates & falsification ───────────────────────────
    def _build_goal_source(self, gold_parsed: dict, check_name: str,
                           binders_type: str, tactic_block: str) -> str:
        """A gold-context file that states one check theorem and tries ``tactic_block``.

        No teacher namespace is included — these checks certify properties of the
        *statement alone* (vacuous premises, trivial goal, falsifiable claim).
        """
        imports = ["import Mathlib"]
        for imp in gold_parsed["imports"]:
            if imp != "import Mathlib" and imp not in imports:
                imports.append(imp)
        closers = _scope_closers(gold_parsed["context"])
        tactic_indented = "\n".join("  " + ln for ln in tactic_block.splitlines())
        lines = ["\n".join(imports), ""]
        if gold_parsed["context"].strip():
            lines.append(gold_parsed["context"])
        lines += [
            f"theorem {check_name} {binders_type} := by",
            tactic_indented,
            f"#print axioms {check_name}",
        ]
        lines += closers
        return "\n".join(lines)

    def gate_vacuity(self, gold_parsed: dict) -> dict:
        """Tier 1a: try to derive ``False`` from the gold's hypotheses alone.

        Success (compiles, no sorry) is a kernel certificate the premises are
        contradictory → any alignment over this gold is vacuous (ex falso)."""
        binders, _ = _split_binders_from_type(gold_parsed["binders_type"])
        src = self._build_goal_source(gold_parsed, VACUITY_CHECK,
                                      f"{binders} : False", _VACUITY_TACTICS)
        verify = self.verifier.verify_formal_proof(
            src, timeout=self.timeout, max_output_chars=200000)
        out = verify.get("output", "") or ""
        status, _ = self._check_axioms_named(out, VACUITY_CHECK)
        return {"vacuous": bool(verify.get("pass1")) and status == "ok",
                "output": out[:400]}

    def gate_triviality(self, gold_parsed: dict) -> dict:
        """Tier 1b: try to close the gold with strong automation, teacher absent.

        Success means the goal needs no external mathematical input — an aligned
        teacher over it carries no distillation signal (label, don't reject)."""
        src = self._build_goal_source(gold_parsed, TRIVIAL_CHECK,
                                      gold_parsed["binders_type"], _TRIVIALITY_TACTICS)
        verify = self.verifier.verify_formal_proof(
            src, timeout=self.timeout, max_output_chars=200000)
        out = verify.get("output", "") or ""
        status, _ = self._check_axioms_named(out, TRIVIAL_CHECK)
        return {"trivial": bool(verify.get("pass1")) and status == "ok",
                "output": out[:400]}

    def falsify(self, statement: str) -> dict:
        """Tier 2: Plausible counterexample search against ``statement``.

        ``falsified=True`` (a concrete counterexample was printed) certifies the
        statement is *false*. Anything else — proof found, gave up, or tactic
        unavailable — is ``False``: absence of a counterexample proves nothing."""
        parsed = parse_gold(statement)
        if parsed is None:
            return {"falsified": False, "counterexample": None,
                    "output": "unparseable_statement"}
        src = self._build_goal_source(parsed, FALSIFY_CHECK,
                                      parsed["binders_type"], _FALSIFY_TACTIC)
        verify = self.verifier.verify_formal_proof(
            src, timeout=self.timeout, max_output_chars=200000)
        out = verify.get("output", "") or ""
        m = _COUNTEREXAMPLE_RE.search(out)
        snippet = None
        if m:
            snippet = out[m.start():m.start() + 400]
        return {"falsified": m is not None, "counterexample": snippet,
                "output": out[:400]}

    # ── tier 3: LLM-proposed bridge over an OPAQUE teacher axiom ─────────────
    def build_axiom_bridge_source(self, gold_parsed: dict, teacher_parsed: dict,
                                  tactic_block: str) -> str:
        """Harness for an arbitrary (LLM-proposed) bridge proof.

        The teacher's *statement* is declared as an opaque ``axiom`` inside the
        teacher namespace — its proof is irrelevant and unavailable, so nothing
        can be smuggled in. The proposed tactic block may use ANY tactic
        (including simp/aesop): soundness is enforced afterwards by requiring
        ``#print axioms`` to list the teacher axiom (proof genuinely used the
        teacher's statement) and nothing else beyond the classical whitelist.
        """
        imports = ["import Mathlib"]
        for imp in gold_parsed["imports"] + teacher_parsed["imports"]:
            if imp != "import Mathlib" and imp not in imports:
                imports.append(imp)
        t_closers = _scope_closers(teacher_parsed["context"])
        g_closers = _scope_closers(gold_parsed["context"])
        tactic_indented = "\n".join("  " + ln for ln in tactic_block.splitlines())
        lines = ["\n".join(imports), "", f"namespace {TEACHER_NS}"]
        if teacher_parsed["context"].strip():
            lines.append(teacher_parsed["context"])
        lines.append(f"axiom {TEACHER_AX} {teacher_parsed['binders_type']}")
        lines += t_closers
        lines += [f"end {TEACHER_NS}", ""]
        if gold_parsed["context"].strip():
            lines.append(gold_parsed["context"])
        lines += [
            f"theorem {GOLD_CHECK} {gold_parsed['binders_type']} := by",
            tactic_indented,
            f"#print axioms {GOLD_CHECK}",
        ]
        lines += g_closers
        return "\n".join(lines)

    def symbolic_axiom_bridge(self, record: dict) -> dict:
        """Tier 3a: try the fixed symbolic power menu inside the axiom harness.

        No LLM anywhere — the proposer is `axiom_bridge_menu` and the kernel
        enforces both entailment and teacher-axiom usage."""
        teacher_proof = ((record.get("teacher_output") or {}).get("formal_proof") or "")
        tp = parse_gold(teacher_proof)
        if tp is None:
            return {"bridged": False, "teacher_ax_used": False,
                    "mismatch_reason": "unparseable_statement", "output": ""}
        return self.check_axiom_bridge(record, axiom_bridge_menu(teacher_ax_qualified(tp)))

    def check_axiom_bridge(self, record: dict, tactic_block: str) -> dict:
        """Compile an LLM-proposed bridge and certify entailment + relevance.

        Verdict ``bridged=True`` requires all of:
          1. the file compiles (no errors / sorry / unsolved goals),
          2. ``#print axioms`` lists the teacher axiom  → teacher statement USED,
          3. no axioms beyond the whitelist + the teacher axiom.
        """
        result = {"bridged": False, "teacher_ax_used": False,
                  "mismatch_reason": None, "output": ""}
        gold = record.get("gold_standard_formal_theorem", "") or ""
        teacher_proof = ((record.get("teacher_output") or {}).get("formal_proof") or "")
        gp, tp = parse_gold(gold), parse_gold(teacher_proof)
        if gp is None or tp is None:
            result["mismatch_reason"] = "unparseable_statement"
            return result
        src = self.build_axiom_bridge_source(gp, tp, tactic_block)
        verify = self.verifier.verify_formal_proof(
            src, timeout=self.timeout, max_output_chars=200000)
        out = verify.get("output", "") or ""
        result["output"] = out[:800]
        if not verify.get("pass1"):
            result["mismatch_reason"] = "bridge_failed"
            return result
        # Relevance certificate: proof must depend on the opaque teacher axiom.
        status, extra = self._check_axioms_named(out, GOLD_CHECK)
        if status == "absent":
            result["mismatch_reason"] = "axioms_unverified"
            return result
        used = [a for a in extra if a.endswith(TEACHER_AX)]
        illegal = [a for a in extra if not a.endswith(TEACHER_AX)]
        result["teacher_ax_used"] = bool(used)
        if "sorryAx" in extra:
            result["mismatch_reason"] = "sorry_axiom"
        elif illegal:
            result["mismatch_reason"] = f"extra_axioms:{','.join(illegal)}"
        elif not used:
            # Compiled but never touched the teacher's statement: the goal is
            # closable by automation alone — triviality, not entailment.
            result["mismatch_reason"] = "teacher_axiom_unused"
        else:
            result["bridged"] = True
        return result

    # ── axiom parsing ────────────────────────────────────────────────────────
    def _check_axioms_named(self, output: str, check_name: str) -> tuple[str, list[str]]:
        """Classify the ``#print axioms`` report for declaration ``check_name``
        into ('ok'|'violation'|'absent').

        - ``violation`` + ['sorryAx'] if a sorry leaked.
        - ``violation`` + [names] if any axiom outside the whitelist is used.
        - ``ok`` if the report lists only permitted axioms (or none).
        - ``absent`` if no ``#print axioms`` line is present in the output. This is a
          *tooling* signal (e.g. the verifier backend dropped the info message), not a
          proof of misalignment, and is surfaced distinctly so it can't masquerade as a
          real mismatch.
        """
        if "sorryAx" in output or "declaration uses 'sorry'" in output:
            return "violation", ["sorryAx"]
        # `#print axioms` reports the *fully-qualified* name (e.g.
        # 'Nat.LogicComplexityLib.__mome_gold_check'), so allow an optional prefix.
        m = re.search(rf"'(?:[\w.]*\.)?{re.escape(check_name)}'\s+(?:depends on axioms|does not depend)",
                      output)
        if not m:
            return "absent", []
        if "does not depend on any axioms" in output:
            return "ok", []
        # Lean prints the axioms as a bracketed list: `depends on axioms: [a, b, c]`.
        # Bound the parse to that `[...]` span — parsing to end-of-output would
        # sweep in trailing linter warnings whose capitalised identifiers get
        # mis-read as extra axioms (a spurious violation → false negative).
        tail = output[m.end():]
        bracket = re.search(r"\[([^\]]*)\]", tail)
        span = bracket.group(1) if bracket else tail.split("\n", 1)[0]
        used = re.findall(r"[A-Za-z_][\w.']*", span)
        extra = sorted({a for a in used
                        if a not in self.permitted and ("." in a or a[:1].isupper())})
        return ("ok" if not extra else "violation"), extra

    def _check_axioms(self, output: str) -> tuple[str, list[str]]:
        """Forward-direction axiom check (declaration ``GOLD_CHECK``)."""
        return self._check_axioms_named(output, GOLD_CHECK)

    # ── public API ───────────────────────────────────────────────────────────
    def check(self, record: dict) -> dict:
        """Return an ``alignment`` dict for a single trace record."""
        t0 = time.perf_counter()
        result = {
            "aligned": False, "method": None, "axioms_ok": False, "no_sorry": True,
            "gold_name": None, "teacher_lemma": None, "teacher_lemma_candidates": [],
            "env_risk": [], "direction": None,
            "mismatch_reason": None, "output": "", "elapsed_time": 0.0,
        }

        gold = record.get("gold_standard_formal_theorem", "") or ""
        teacher_proof = ((record.get("teacher_output") or {}).get("formal_proof") or "")

        gp = parse_gold(gold)
        if gp is None:
            result["mismatch_reason"] = "unparseable_gold_statement"
            result["elapsed_time"] = time.perf_counter() - t0
            return result
        result["gold_name"] = gp["name"]

        if not teacher_proof.strip():
            result["mismatch_reason"] = "empty_teacher_proof"
            result["elapsed_time"] = time.perf_counter() - t0
            return result
        t_decls = declared_theorems(teacher_proof)
        if not t_decls:
            # def/instance-only proof: declares no theorem, cannot entail the gold.
            result["mismatch_reason"] = "no_teacher_theorem"
            result["elapsed_time"] = time.perf_counter() - t0
            return result
        result["teacher_lemma"] = t_decls[0]["name"]  # main-first: most likely closer
        result["teacher_lemma_candidates"] = [d["name"] for d in t_decls]
        # Flag (do not reject) global-state-mutating constructs: they leak past the
        # teacher namespace and are the only way a compiling teacher could alter
        # gold elaboration. Recorded so an aligned verdict here can be escalated.
        result["env_risk"] = detect_env_pollution(teacher_proof)
        quals = [f"{TEACHER_NS}.{d['qualified']}" for d in t_decls]

        for method, tactics in (("kernel", _KERNEL_TACTICS), ("bridge", _BRIDGE_TACTICS)):
            src = self._build_source(gp, teacher_proof, quals, tactics)
            # Capture a large window: `#print axioms` is emitted *last*, and a teacher
            # proof using `simp [...]` can precede it with thousands of chars of linter
            # warnings — truncating to a few KB would drop the axioms line and force a
            # spurious `axioms_unverified`. (Only the first 800 chars are persisted.)
            verify = self.verifier.verify_formal_proof(
                src, timeout=self.timeout, max_output_chars=200000)
            out = verify.get("output", "") or ""
            result["output"] = out[:800]
            if not verify.get("pass1"):
                continue  # bridge did not close the gold goal at this tier

            status, extra = self._check_axioms(out)
            if status == "ok":
                result.update(aligned=True, method=method, axioms_ok=True,
                              no_sorry=True, mismatch_reason=None)
                # Forward entailment (teacher ⊢ gold) holds. Now probe the reverse
                # (gold ⊢ teacher) to label the *strength* relationship: an exact
                # restatement is provable both ways ("equivalent"); a teacher that
                # proved something strictly stronger is only forward-provable
                # ("strengthening"). Metadata only — never downgrades `aligned`.
                if self.check_equivalence:
                    result["direction"] = self._label_direction(record)
                result["elapsed_time"] = time.perf_counter() - t0
                return result
            if status == "absent":
                # The proof compiled (no error/sorry/unsolved) but the backend did not
                # surface the #print axioms report. Flag distinctly: a tooling issue to
                # investigate, not a confirmed misalignment. Use the lean subprocess
                # backend (which always prints the report) to resolve these.
                result["mismatch_reason"] = "axioms_unverified"
                result["no_sorry"] = True
            else:  # violation
                result["mismatch_reason"] = (
                    "sorry_axiom" if "sorryAx" in extra else f"extra_axioms:{','.join(extra)}")
                result["no_sorry"] = "sorryAx" not in extra

        if result["mismatch_reason"] is None:
            result["mismatch_reason"] = "not_entailed"
        result["elapsed_time"] = time.perf_counter() - t0
        return result
