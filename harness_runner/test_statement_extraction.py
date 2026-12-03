#!/usr/bin/env python3
"""Adversarial + property tests for split_lean / normalize_decl / merge_contexts.

    python3 test_statement_extraction.py        # no Lean, no corpus, ~1s


The corpus is well-formed Mathlib. Production input is MODEL OUTPUT: unterminated comments,
unbalanced brackets, stray `-/`, multiple theorems, imports in the wrong place. These functions
must never raise, never hang, and never silently change a statement.
"""
import random, signal, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import grade_semantic_equivalence as G

fails = []
def bad(case, msg):
    fails.append((case, msg))
    print(f"  FAIL [{case}] {msg}")


class Timeout(Exception):
    pass


def _alarm(sig, frm):
    raise Timeout()


signal.signal(signal.SIGALRM, _alarm)

T = "theorem t (n : Nat) : n + 0 = n := by simp"

CASES = {
    "empty": "",
    "whitespace": "   \n\n\t\n",
    "no theorem": "import Mathlib\nopen Nat\n#check 1",
    "theorem only": T,
    "unterminated block comment": f"import Mathlib\n/- open forever\nopen Nat\n{T}",
    "stray comment close": f"import Mathlib\nopen Nat\n-/\n{T}",
    "trailing comment on ctx line": f"import Mathlib\nvariable {{n : Nat}} /- the index -/\n{T}",
    "docstring then theorem": f"import Mathlib\n/-- doc -/\n{T}",
    "docstring no opener": f"import Mathlib\nsome text -/\n{T}",
    "unterminated string": f'import Mathlib\nnotation "x => y\n{T}',
    "unbalanced open paren": "import Mathlib\ntheorem t (n : Nat : n = n := by rfl",
    "unbalanced anon ctor": "import Mathlib\ntheorem t : P := ⟨1, 2",
    "assign in string": 'import Mathlib\ntheorem t : f "a := b" = c := by rfl',
    "assign in comment": f"import Mathlib\ntheorem t /- x := y -/ : True := trivial",
    "two theorems": f"import Mathlib\n{T}\ntheorem u : True := trivial",
    "prior proof ends comment": f"import Mathlib\ntheorem a : True := by trivial /- done -/\n{T}",
    "import AFTER theorem": f"import Mathlib\n{T}\nimport Std",
    "equation style": ("import Mathlib\ntheorem t : ¬P n\n  | bc => by\n"
                       "    let ⟨_, b0⟩ := h\n    exact absurd b0 rfl"),
    "setbuilder in stmt": ("import Mathlib\ntheorem t : S = {v | ∃ x, x ∈ v} := by\n"
                           "  let y := 1\n  rfl"),
    "match in stmt": ("import Mathlib\ntheorem t : (match n with | 0 => 1 | _ => 2) = 1 := by\n"
                      "  let z := 0\n  rfl"),
    "scoped modifier + blank": f"import Mathlib\nopen scoped Function in\n\n{T}",
    "sorry": "import Mathlib\ntheorem t : True := by sorry",
    "CRLF": f"import Mathlib\r\nopen Nat\r\n{T}\r\n",
    "no trailing newline": f"import Mathlib\nopen Nat\n{T}",
    "only modifiers": "import Mathlib\nopen Nat in\nvariable (x) in",
    "huge line": "import Mathlib\ntheorem t : " + " ∧ ".join(["True"] * 4000) + " := by simp",
    "nul-ish junk": "import Mathlib\n\x00\x01\x02theorem t : True := trivial",
    "deep nesting": "import Mathlib\ntheorem t : " + "(" * 200 + "True" + ")" * 200 + " := by simp",
    "where clause": ("import Mathlib\ntheorem t : P := by\n  exact h\nwhere\n  h : P := by simp"),
    "attribute": f"import Mathlib\n@[simp]\n{T}",
    "end in context": f"import Mathlib\nnamespace F\nend F\nopen Nat\n{T}",
    "double namespace": f"import Mathlib\nnamespace D\nnamespace D\n{T}",
    "double universe": f"import Mathlib\nuniverse u\nuniverse u\n{T}",
    # A line-initial `|` that is an ABSOLUTE VALUE, not an equation alternative. Real Mathlib
    # (108 lines in 61 files); an earlier version cut here and produced
    # `theorem sign_abs ... : := sorry`. 14 gold rows and 10 of 14 generated rewrites.
    "abs value, wrapped statement":
        "import Mathlib\ntheorem sign_abs (f : Perm α) :\n"
        "    |(Equiv.Perm.sign f : ℤ)| = 1 := by\n  rw [Int.abs_eq_natAbs]",
    "abs value, real model output":
        "import Mathlib\ntheorem abs_div_eq {z₁ z₂ : ℂ} (h₂ : z₂ ≠ 0) :\n"
        "  |z₁| / |z₂| = |z₁ / z₂| := by\n  simpa using Complex.abs_div z₁ z₂",
    "equation style, pattern wraps so => is on a later line":
        "import Mathlib\ntheorem t : ¬P n\n  | ⟨a,\n     b⟩ => by\n"
        "    let ⟨_, c⟩ := h\n    exact c",
}

print("== 1. never raises, never hangs, invariants hold ==")
for name, src in CASES.items():
    try:
        signal.alarm(10)
        ctx, decl = G.split_lean(src)
        nd = G.normalize_decl(decl)
        m1 = G.merge_contexts(ctx, ctx)
        m2 = G.merge_contexts(ctx, "")
        m3 = G.merge_contexts("", ctx)
        signal.alarm(0)
    except Timeout:
        signal.alarm(0); bad(name, "HUNG (>10s)"); continue
    except Exception as e:
        signal.alarm(0); bad(name, f"RAISED {type(e).__name__}: {e}"); continue

    # -- split_lean invariants
    if any(l.strip().startswith("import ") for l in decl.splitlines()):
        bad(name, "decl contains an `import` line (Lean rejects it outside line 1)")
    cl = ctx.splitlines()
    if cl and (cl[-1].strip() == "in" or cl[-1].strip().endswith(" in")):
        bad(name, f"context ends in a dangling `in`: {cl[-1]!r}")
    if decl and sum(1 for l in decl.splitlines() if G.DECL_START.match(l)) > 1:
        bad(name, "decl block holds more than one declaration")

    # -- normalize_decl invariants
    if G.normalize_decl(nd) != nd:
        bad(name, "normalize_decl is not idempotent")
    if nd != decl:
        if not nd.endswith(":= sorry"):
            bad(name, f"rewrote without appending `:= sorry`: {nd[-40:]!r}")
        else:
            kept = nd[: -len(" := sorry")]
            if not decl.startswith(kept.rstrip()):
                bad(name, "normalize_decl ALTERED the statement text (not a prefix of input)")

    # -- merge_contexts invariants
    # merge is the identity on a one-sided input EXCEPT that it drops duplicate universe
    # names, which are always fatal -- so compare against the universe-deduped context.
    canon = "\n".join(G._dedupe_universes(ctx.splitlines(), set())).strip()
    if m2.strip() != canon:
        bad(name, "merge(ctx, '') != universe-deduped ctx")
    if m3.strip() != canon:
        bad(name, "merge('', ctx) != universe-deduped ctx")
    gold_ne = [l for l in canon.splitlines() if l.strip()]
    got_ne = [l for l in m1.splitlines() if l.strip()]
    if got_ne[: len(gold_ne)] != gold_ne:
        bad(name, "merge did not preserve the GOLD block verbatim as a prefix")
    if m1.strip() != canon:
        bad(name, f"merge(ctx, ctx) != ctx  (identity must be a no-op) -> {got_ne}")
    us = [l for l in m1.splitlines() if l.strip().startswith("universe")]
    names = [n for l in us for n in l.strip().split()[1:]]
    if len(names) != len(set(names)):
        bad(name, f"a universe name is declared twice: {names}")
    opens = sum(1 for l in m1.splitlines()
                if G._SCOPE_OPEN.match(l.strip()))
    ends = sum(1 for l in m1.splitlines() if G._END.match(l.strip()))
    if ends > opens:
        bad(name, f"more `end` than openers ({ends} > {opens}): unbalanced")

print(f"   {len(CASES)} adversarial cases, {len(fails)} failure(s)")

print("\n== 2. random fuzz ==")
ALPHA = list("theorm lmaxpb:=|⟨⟩(){}[]/-\n \tλ∀∃→¬∧ℕαβ\"'0123456789.,") + \
        ["theorem ", "lemma ", "import Mathlib\n", "open Nat\n", "variable (x) in\n",
         "namespace F\n", "end F\n", "universe u\n", ":= by\n", "| a => ", "/- ", " -/",
         "sorry", "{v | P v}", "⟨1, 2⟩"]
rng = random.Random(20260820)
n_fuzz, hung, raised = 4000, 0, 0
t0 = time.time()
for i in range(n_fuzz):
    src = "".join(rng.choice(ALPHA) for _ in range(rng.randint(0, 120)))
    try:
        signal.alarm(5)
        ctx, decl = G.split_lean(src)
        nd = G.normalize_decl(decl)
        G.merge_contexts(ctx, ctx)
        G.merge_contexts(ctx, decl)
        if G.normalize_decl(nd) != nd:
            bad(f"fuzz#{i}", f"not idempotent on {src!r}")
        if any(l.strip().startswith("import ") for l in decl.splitlines()):
            bad(f"fuzz#{i}", f"import leaked into decl: {src!r}")
        signal.alarm(0)
    except Timeout:
        signal.alarm(0); hung += 1
        bad(f"fuzz#{i}", f"HUNG on {src!r}")
    except Exception as e:
        signal.alarm(0); raised += 1
        bad(f"fuzz#{i}", f"RAISED {type(e).__name__} on {src!r}")
print(f"   {n_fuzz} random inputs in {time.time() - t0:.1f}s, hung={hung}, raised={raised}")

print("\n== 3. the fixes actually FIRE (effectiveness, not just safety) ==")
# Section 1 asserts nothing breaks. These assert the repairs happen -- without them a fix can
# be reverted and every safety property still holds. Found by mutation-testing this file.
EQ = "import Mathlib\ntheorem t : ¬P n\n  | h => by\n    let ⟨a, b⟩ := h\n    exact a"
EFFECTIVE = {
    # equation-style must be rewritten to an explicit `:= sorry`, or clean_last_theorem_string
    # cuts inside the proof body and hands Lean a truncated fragment.
    "equation style is normalized": (EQ, "rewrite"),
    # same, but with a stray closing bracket first. Without clamping bracket depth at zero the
    # `)` drives depth to -1, the `|` alternative is then never seen as top-level, and the
    # declaration is silently left mangled.
    "stray closer + equation style":
        ("import Mathlib\ntheorem t ) : ¬P n\n  | h => by\n    let ⟨a, b⟩ := h\n    exact a",
         "rewrite"),
    # a normal `:=` theorem must be left EXACTLY alone -- over-eager rewriting would be worse
    # than the bug, since it would touch 98.5% of the corpus.
    "plain := theorem untouched": (f"import Mathlib\n{T}", "untouched"),
    # THE REGRESSION THAT MATTERED. Both of these must be left ALONE: the bar is an absolute
    # value, and rewriting truncates the statement to `... : := sorry`, which then scores a
    # confident false `not_equivalent` and feeds the erosion warning the loop steers on.
    "abs value left alone (wrapped)":
        ("import Mathlib\ntheorem sign_abs (f : Perm α) :\n"
         "    |(Equiv.Perm.sign f : ℤ)| = 1 := by\n  rw [Int.abs_eq_natAbs]", "untouched"),
    "abs value left alone (model output)":
        ("import Mathlib\ntheorem abs_div_eq {z₁ z₂ : ℂ} (h₂ : z₂ ≠ 0) :\n"
         "  |z₁| / |z₂| = |z₁ / z₂| := by\n  simpa using Complex.abs_div z₁ z₂", "untouched"),
    "equation style with a wrapped pattern still fixed":
        ("import Mathlib\ntheorem t : ¬P n\n  | ⟨a,\n     b⟩ => by\n"
         "    let ⟨_, c⟩ := h\n    exact c", "rewrite"),
}
for name, (src, want) in EFFECTIVE.items():
    ctx, decl = G.split_lean(src)
    nd = G.normalize_decl(decl)
    if want == "rewrite":
        if nd == decl:
            bad(name, "normalize_decl did NOT rewrite an equation-style declaration")
        elif not nd.rstrip().endswith(":= sorry"):
            bad(name, f"rewrote but did not end in `:= sorry`: {nd[-40:]!r}")
        elif any(l.strip().startswith("|") for l in nd.splitlines()):
            bad(name, "an equation alternative survived into the statement")
        elif G._DANGLING_END.search(nd[: -len(" := sorry")].rstrip()):
            bad(name, f"rewrote to a TRUNCATED statement: {nd.splitlines()[-1][:60]!r}")
    else:
        if nd != decl:
            bad(name, f"rewrote a declaration that already had a top-level `:=`: {nd!r}")

# universe dedup must fire across AND within blocks
m = G.merge_contexts("universe u\nuniverse u\nopen Nat", "universe u v")
us = [n for l in m.splitlines() if l.strip().startswith("universe") for n in l.split()[1:]]
if sorted(us) != ["u", "v"]:
    bad("universe dedup fires", f"expected exactly u,v declared once each; got {us}")
print(f"   {len(EFFECTIVE) + 1} effectiveness checks")

print("\n" + "=" * 70)
print(f"TOTAL FAILURES: {len(fails)}")
sys.exit(1 if fails else 0)
