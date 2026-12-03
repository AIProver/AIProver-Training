#!/usr/bin/env python3
"""
Check Lean via write_basic_lean + check_repl (like evaluate.py). Needs an existing TmpProj (no bootstrap).

    cd lean_interaction
    python testSingleLeanCode.py              # uses LEAN_CODE below
    python testSingleLeanCode.py snippet.lean # read source from file

Edit PROJECT_DIR if your lake root differs. Output is always written to LEAN_FILE then REPL-checked.
"""

from __future__ import annotations

import sys
import textwrap
from pathlib import Path
import os

# Add the directory containing checkLEAN.py to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '.')))
from checkLEAN import *

run_dir = Path("../../autoformalization-lean/tmpFolder/8d9a729d-dec6-452d-bb90-d63be139ee52")
assert os.path.exists(run_dir)
project_dir = run_dir / "TmpProjDir"
assert os.path.exists(project_dir)
lean_file_path = project_dir / "TmpProjDir" / f"Basic_000000.lean"

LEAN_CODE = """
import Mathlib

theorem number_theory_54583 (p q r : ℕ) :
    p.Prime ∧ q.Prime ∧ r.Prime ∧ (p + q ^ 2 + r ^ 3 = 200) ↔
    (p = 167 ∧ q = 5 ∧ r = 2) ∨ (p = 71 ∧ q = 11 ∧ r = 2) ∨
    (p = 23 ∧ q = 13 ∧ r = 2) ∨ (p = 71 ∧ q = 2 ∧ r = 5) := by
  constructor
  · intro ⟨pp, qp, rp, h⟩
    have pge2 : 2 ≤ p := Nat.Prime.two_le pp
    have qge2 : 2 ≤ q := Nat.Prime.two_le qp
    have rge2 : 2 ≤ r := Nat.Prime.two_le rp
    have ple200 : p ≤ 200 := by omega
    have qle15 : q ≤ 15 := by
      by_contra qg15
      push_neg at qg15
      have : 15 ^ 2 < q ^ 2 := by nlinarith
      omega
    have rle6 : r ≤ 6 := by
      by_contra rg6
      push_neg at rg6
      have : 6 ^ 3 < r ^ 3 := Nat.pow_lt_pow_left rg6 (by norm_num)
      omega
    have parity : Even p ∨ Even q ∨ Even r := by
      by_contra allodd
      push_neg at allodd
      rcases allodd with ⟨hpne, hqne, hrne⟩
      have op : Odd p := (Nat.not_even_iff_odd.mp hpne)
      have oq : Odd q := (Nat.not_even_iff_odd.mp hqne)
      have or_ : Odd r := (Nat.not_even_iff_odd.mp hrne)
      have t1 : Odd (q ^ 2) := by rw [pow_two]; exact Odd.mul oq oq
      have hr2 : Odd (r ^ 2) := by rw [pow_two]; exact Odd.mul or_ or_
      have t2 : Odd (r ^ 3) := by rw [pow_succ]; exact Odd.mul hr2 or_
      have t3 : Even (p + q ^ 2) := Odd.add_odd op t1
      have t4 : Odd (p + q ^ 2 + r ^ 3) := Even.add_odd t3 t2
      rw [h] at t4
      have ev200 : Even 200 := by decide
      have not_odd_200 : ¬Odd 200 := Nat.not_odd_iff_even.mpr ev200
      exact not_odd_200 t4
    obtain ep | eq | er := parity
    -- p = 2: impossible
    · have pe : p = 2 := (Nat.Prime.even_iff pp).mp ep
      subst pe
      have hqr : q ^ 2 + r ^ 3 = 198 := by omega
      have rle5 : r ≤ 5 := by
        have hq4 : q ^ 2 ≥ 4 := by nlinarith [qge2]
        have hr3 : r ^ 3 ≤ 194 := by linarith [hqr, hq4]
        by_contra hr
        push_neg at hr
        have r6 : 6 ≤ r := hr
        have r216 : r ^ 3 ≥ 216 := by
          have h6 : (6 : ℕ) ^ 3 ≤ r ^ 3 := Nat.pow_le_pow_left r6 3
          simpa [Nat.pow_succ, Nat.pow_zero, mul_one] using h6
        linarith [hr3, r216]
      have r235 : r = 2 ∨ r = 3 ∨ r = 5 := by
        have r4 : r = 2 ∨ r = 3 ∨ r = 4 ∨ r = 5 := by omega
        rcases r4 with rfl | rfl | rfl | rfl
        · exact Or.inl rfl
        · exact Or.inr (Or.inl rfl)
        · norm_num [Nat.Prime] at rp
        · exact Or.inr (Or.inr rfl)
      rcases r235 with rfl | rfl | rfl
      · have q14 : q ≤ 14 := by nlinarith [hqr]
        interval_cases q <;> omega
      · have q14 : q ≤ 14 := by nlinarith [hqr]
        interval_cases q <;> omega
      · have q10 : q ≤ 9 := by nlinarith [hqr]
        interval_cases q <;> omega
    -- q = 2 → (71, 2, 5)
    · have qe : q = 2 := (Nat.Prime.even_iff qp).mp eq
      subst qe
      have hpr : p + r ^ 3 = 196 := by omega
      have rle5 : r ≤ 5 := by
        have hp2 : p ≥ 2 := pge2
        have hr3 : r ^ 3 ≤ 194 := by linarith [hpr, hp2]
        by_contra hr
        push_neg at hr
        have r6 : 6 ≤ r := hr
        have r216 : r ^ 3 ≥ 216 := by
          have h6 : (6 : ℕ) ^ 3 ≤ r ^ 3 := Nat.pow_le_pow_left r6 3
          simpa [Nat.pow_succ, Nat.pow_zero, mul_one] using h6
        linarith [hr3, r216]
      have r235 : r = 2 ∨ r = 3 ∨ r = 5 := by
        have r4 : r = 2 ∨ r = 3 ∨ r = 4 ∨ r = 5 := by omega
        rcases r4 with rfl | rfl | rfl | rfl
        · exact Or.inl rfl
        · exact Or.inr (Or.inl rfl)
        · norm_num [Nat.Prime] at rp
        · exact Or.inr (Or.inr rfl)
      rcases r235 with rfl | rfl | rfl
      · have hp : p = 188 := by omega
        subst hp
        norm_num [Nat.Prime] at pp
      · have hp : p = 169 := by omega
        subst hp
        norm_num [Nat.Prime] at pp
      · have p71 : p = 71 := by omega
        subst p71
        exact Or.inr (Or.inr (Or.inr ⟨rfl, rfl, rfl⟩))
    -- r = 2 → three solutions
    · have re : r = 2 := (Nat.Prime.even_iff rp).mp er
      subst re
      have hpq : p + q ^ 2 = 192 := by omega
      have qcases : q = 2 ∨ q = 3 ∨ q = 5 ∨ q = 7 ∨ q = 11 ∨ q = 13 := by
        have qle13 : q ≤ 13 := by nlinarith [hpq, pge2]
        have q12 : q = 2 ∨ q = 3 ∨ q = 4 ∨ q = 5 ∨ q = 6 ∨ q = 7 ∨ q = 8 ∨ q = 9 ∨ q = 10 ∨ q = 11 ∨ q = 12 ∨ q = 13 := by omega
        rcases q12 with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
        · exact Or.inl rfl
        · exact Or.inr (Or.inl rfl)
        · norm_num [Nat.Prime] at qp
        · exact Or.inr (Or.inr (Or.inl rfl))
        · norm_num [Nat.Prime] at qp
        · exact Or.inr (Or.inr (Or.inr (Or.inl rfl)))
        · norm_num [Nat.Prime] at qp
        · norm_num [Nat.Prime] at qp
        · norm_num [Nat.Prime] at qp
        · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inl rfl))))
        · norm_num [Nat.Prime] at qp
        · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr rfl))))
      rcases qcases with rfl | rfl | rfl | rfl | rfl | rfl
      · have hp : p = 188 := by omega
        subst hp
        norm_num [Nat.Prime] at pp
      · have hp : p = 183 := by omega
        subst hp
        norm_num [Nat.Prime] at pp
      · have hp : p = 167 := by omega
        subst hp
        exact Or.inl ⟨rfl, rfl, rfl⟩
      · have hp : p = 143 := by omega
        subst hp
        norm_num [Nat.Prime] at pp
      · have hp : p = 71 := by omega
        subst hp
        exact Or.inr (Or.inl ⟨rfl, rfl, rfl⟩)
      · have hp : p = 23 := by omega
        subst hp
        exact Or.inr (Or.inr (Or.inl ⟨rfl, rfl, rfl⟩))
  · rintro (⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩)
    all_goals
      refine ⟨?_, ?_, ?_, ?_⟩ <;> norm_num
"""


def main() -> None:
    if len(sys.argv) > 2:
        print("usage: testSingleLeanCode.py [source.lean]", file=sys.stderr)
        sys.exit(2)

    if len(sys.argv) == 2:
        src = Path(sys.argv[1])
        if not src.is_file():
            print(f"not a file: {src}", file=sys.stderr)
            sys.exit(2)
        text = src.read_text(encoding="utf-8")
    else:
        text = LEAN_CODE

    text = textwrap.dedent(text).strip()
    if not text:
        print("empty Lean source", file=sys.stderr)
        sys.exit(2)

    lean_code = write_basic_lean("", text, lean_file_path)
    ok_repl, out_repl = check_repl(lean_file_path, project_dir)

    if ok_repl:
        print("OK")
        sys.exit(0)
    print("FAIL", file=sys.stderr)
    print(out_repl, file=sys.stderr)
    sys.exit(1)


if __name__ == "__main__":
    main()
