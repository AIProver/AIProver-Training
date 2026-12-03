#!/usr/bin/env python3
"""A tiny corpus of TRIVIAL formalization problems, in the LoCoLib row shape.

WHY THESE EXIST
    The optimizer step is the one stage of S5c that has never executed: jobs 998544 and 998903 both
    produced rollouts, reward and a graded step record and then died in `update_actor` with CUDA OOM
    at TP=8, each after ~1.5 h. What makes that step expensive is SEQUENCE LENGTH -- those rollouts
    trained on 6.7k-45k tokens apiece. `1 + 1 = 2` is a handful of turns and a couple of thousand
    tokens, so the backward pass shrinks by an order of magnitude and the whole loop can close inside
    one gh-dev allocation.

    They are NOT a quality measurement. Every rollout should land on `solved`, so within-group
    variance is ~0 and so is the gradient -- which is fine, because what is being tested is that the
    plumbing closes: reward -> advantage -> backward -> optimizer -> checkpoint -> weight sync.

THE ROW SHAPE IS THE CORPUS'S, NOT A FIXTURE'S
    `splits._usable` requires `uuid`, `informal_statement`, `informal_proof`, and a gold
    (`output_lean-thm-proof-pair` or `formal_proof`); `rollout.Task.from_row` builds the agent's
    prompt as `<informal_theorem>...</informal_theorem>` + `<informal_proof>...</informal_proof>`
    from the first two. Rows that satisfy both are indistinguishable from real ones to every stage
    downstream, which is the point: the smoke exercises the shipped path.

    Each gold proof is a `simp`/`norm_num`/`decide` one-liner over `import Mathlib`, so the Lean
    grader's compile step is fast and the semantic (BEq+) comparison is unambiguous.
"""
from __future__ import annotations

import argparse
import json
import pathlib

# (slug, informal statement, informal proof, Lean statement, Lean proof)
FACTS = [
    ("one_add_one", "Show that \\(1 + 1 = 2\\) in the natural numbers.",
     "Both sides evaluate to the same numeral, so the identity holds by computation.",
     "theorem one_add_one : (1 : ℕ) + 1 = 2", "by norm_num"),
    ("two_add_three", "Show that \\(2 + 3 = 5\\) in the natural numbers.",
     "Both sides evaluate to the numeral 5, so the identity holds by computation.",
     "theorem two_add_three : (2 : ℕ) + 3 = 5", "by norm_num"),
    ("add_zero", "Let \\(n\\) be a natural number. Show that \\(n + 0 = n\\).",
     "Zero is the right identity for addition on the naturals, which is the defining equation.",
     "theorem nat_add_zero (n : ℕ) : n + 0 = n", "by simp"),
    ("zero_add", "Let \\(n\\) be a natural number. Show that \\(0 + n = n\\).",
     "Zero is also a left identity for addition, by induction on \\(n\\) or by the library lemma.",
     "theorem nat_zero_add (n : ℕ) : 0 + n = n", "by simp"),
    ("mul_one", "Let \\(n\\) be a natural number. Show that \\(n \\cdot 1 = n\\).",
     "One is the right identity for multiplication on the naturals.",
     "theorem nat_mul_one (n : ℕ) : n * 1 = n", "by simp"),
    ("one_mul", "Let \\(n\\) be a natural number. Show that \\(1 \\cdot n = n\\).",
     "One is also a left identity for multiplication.",
     "theorem nat_one_mul (n : ℕ) : 1 * n = n", "by simp"),
    ("mul_zero", "Let \\(n\\) be a natural number. Show that \\(n \\cdot 0 = 0\\).",
     "Multiplying by zero annihilates, which is the defining equation for multiplication by zero.",
     "theorem nat_mul_zero (n : ℕ) : n * 0 = 0", "by simp"),
    ("add_comm", "Let \\(a\\) and \\(b\\) be natural numbers. Show that \\(a + b = b + a\\).",
     "Addition on the naturals is commutative.",
     "theorem nat_add_comm (a b : ℕ) : a + b = b + a", "by omega"),
    ("add_assoc", "Let \\(a\\), \\(b\\) and \\(c\\) be natural numbers. Show that \\((a + b) + c = a + (b + c)\\).",
     "Addition on the naturals is associative.",
     "theorem nat_add_assoc (a b c : ℕ) : (a + b) + c = a + (b + c)", "by omega"),
    ("mul_comm", "Let \\(a\\) and \\(b\\) be natural numbers. Show that \\(a \\cdot b = b \\cdot a\\).",
     "Multiplication on the naturals is commutative.",
     "theorem nat_mul_comm (a b : ℕ) : a * b = b * a", "by ring"),
    ("two_mul", "Let \\(n\\) be a natural number. Show that \\(2n = n + n\\).",
     "Expand the product by the distributive law and simplify.",
     "theorem nat_two_mul (n : ℕ) : 2 * n = n + n", "by ring"),
    ("square_expand", "Let \\(a\\) and \\(b\\) be integers. Show that \\((a + b)^2 = a^2 + 2ab + b^2\\).",
     "Expand the square and collect like terms; this is a ring identity.",
     "theorem int_square_expand (a b : ℤ) : (a + b) ^ 2 = a ^ 2 + 2 * a * b + b ^ 2", "by ring"),
    ("sub_self", "Let \\(a\\) be an integer. Show that \\(a - a = 0\\).",
     "Every integer is its own additive inverse's negation, so the difference vanishes.",
     "theorem int_sub_self (a : ℤ) : a - a = 0", "by ring"),
    ("neg_neg", "Let \\(a\\) be an integer. Show that \\(-(-a) = a\\).",
     "Negation is an involution on the integers.",
     "theorem int_neg_neg (a : ℤ) : -(-a) = a", "by ring"),
    ("even_four", "Show that \\(4\\) is even.",
     "Exhibit \\(4 = 2 \\cdot 2\\); evenness follows by definition.",
     "theorem four_even : Even (4 : ℕ)", "by decide"),
    ("two_dvd_six", "Show that \\(2\\) divides \\(6\\).",
     "Exhibit the witness \\(3\\), since \\(6 = 2 \\cdot 3\\).",
     "theorem two_dvd_six : (2 : ℕ) ∣ 6", "by decide"),
    ("three_lt_five", "Show that \\(3 < 5\\) in the natural numbers.",
     "Compare the numerals directly.",
     "theorem three_lt_five : (3 : ℕ) < 5", "by norm_num"),
    ("le_refl", "Let \\(n\\) be a natural number. Show that \\(n \\le n\\).",
     "The order on the naturals is reflexive.",
     "theorem nat_le_refl (n : ℕ) : n ≤ n", "by omega"),
    ("succ_ne_zero", "Let \\(n\\) be a natural number. Show that \\(n + 1 \\neq 0\\).",
     "A successor is never zero.",
     "theorem nat_succ_ne_zero (n : ℕ) : n + 1 ≠ 0", "by omega"),
    ("list_length_nil", "Show that the empty list of natural numbers has length \\(0\\).",
     "The length of the empty list is zero by definition.",
     "theorem list_length_nil : ([] : List ℕ).length = 0", "by simp"),
    ("set_union_self", "Let \\(A\\) be a set of natural numbers. Show that \\(A \\cup A = A\\).",
     "Union is idempotent: each side contains the other by definition of membership.",
     "theorem set_union_self (A : Set ℕ) : A ∪ A = A", "by simp"),
    ("and_self", "Let \\(p\\) be a proposition. Show that \\(p \\wedge p\\) is equivalent to \\(p\\).",
     "Conjunction is idempotent, by introducing and eliminating the pair.",
     "theorem prop_and_self (p : Prop) : (p ∧ p) ↔ p", "by tauto"),
    ("or_comm", "Let \\(p\\) and \\(q\\) be propositions. Show that \\(p \\vee q\\) is equivalent to \\(q \\vee p\\).",
     "Disjunction is commutative, by case analysis on the disjunct.",
     "theorem prop_or_comm (p q : Prop) : (p ∨ q) ↔ (q ∨ p)", "by tauto"),
    ("not_not", "Let \\(p\\) be a proposition. Show that \\(\\neg\\neg p\\) is equivalent to \\(p\\).",
     "Double negation elimination holds in classical logic.",
     "theorem prop_not_not (p : Prop) : (¬¬p) ↔ p", "by tauto"),
]


def rows(n: int = 0) -> list[dict]:
    """The corpus rows, in the order defined above. `n` truncates for a smaller smoke."""
    out = []
    for i, (slug, stmt, proof, lean_stmt, lean_proof) in enumerate(FACTS[:n or len(FACTS)], 1):
        full = f"import Mathlib\n\n{lean_stmt} := {lean_proof}\n"
        out.append({
            "uuid": f"dataset_trivial_{slug}_{i:03d}",
            "domain": "trivial",
            "informal_statement": stmt,
            "informal_proof": proof,
            "formal_statement": f"import Mathlib\n\n{lean_stmt} := by sorry\n",
            "formal_proof": full,
            "output_lean-thm-proof-pair": full,
            "input_nl-thm-proof-pair": (f"<informal_statement>\n{stmt}\n</informal_statement>\n\n"
                                        f"<informal_proof>\n{proof}\n</informal_proof>"),
            "source_name": "trivial",
            "source_subset": "Trivial",
            "raw_source_path": "./synthetic/trivial.lean",
        })
    return out


def write(path: pathlib.Path, n: int = 0) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    rs = rows(n)
    path.write_text("".join(json.dumps(r) + "\n" for r in rs))
    return len(rs)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("-n", type=int, default=0, help="how many (default: all)")
    a = ap.parse_args()
    print(f"wrote {write(a.out, a.n)} trivial task(s) -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
