#!/usr/bin/env python3
"""Real Lean, through the repo's graders. Needs a built Lean v4.23.0 project and a COMPUTE
node (never a login node: the memory cap kills Mathlib mid-load).

    SAM_LEAN_PROJECT=<project> python tests/test_lean.py

test_all.py uses fake graders; this is the only test that touches Lean, staging, and the
agreement between the gold corpus and the grader.
"""

import os
import random
import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sam import data
from sam.graders import BEqGrader, LeanGrader

PROJECT = os.environ.get("SAM_LEAN_PROJECT", "")


@unittest.skipUnless(PROJECT, "set SAM_LEAN_PROJECT to a built Lean v4.23.0 project")
class TestLean(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        t = time.time()
        cls.g = LeanGrader(PROJECT, workers=4)
        print(f"\nLean grader ready in {time.time() - t:.0f}s ({cls.g.toolchain})", flush=True)

    def _check(self, code):
        t = time.time()
        v = self.g.grade(code)
        print(f"    [{time.time() - t:5.1f}s] compiles={v.compiles} ok={v.ok} vacuous={v.vacuous!r}", flush=True)
        return v

    def test_real_theorems_compile(self):
        for code in ("import Mathlib\ntheorem a (n : Nat) : n + 0 = n := by simp\n",
                     "import Mathlib\ntheorem b (x y : Nat) : x + y = y + x := by omega\n"):
            v = self._check(code)
            self.assertTrue(v.compiles)
            self.assertTrue(v.ok)

    def test_broken_proofs_fail(self):
        for code in ("import Mathlib\ntheorem c : (1 : Nat) = 2 := by rfl\n",
                     "import Mathlib\ntheorem d : Nat.no_such_lemma = 1 := rfl\n"):
            v = self._check(code)
            self.assertFalse(v.compiles)
            self.assertTrue(v.error)

    def test_compiles_but_not_ok(self):
        """The inflation guard: these elaborate but none is an answer."""
        for code in ("import Mathlib\ntheorem e (n : Nat) : n = n := by sorry\n",
                     "import Mathlib\ntheorem f : True := trivial\n",
                     "import Mathlib\n#check 1 + 1\n"):
            v = self._check(code)
            self.assertTrue(v.compiles, code)
            self.assertFalse(v.ok, code)
            self.assertIsNotNone(v.vacuous)

    def test_gold_compiles_and_corruptions_do_not(self):
        val = data.split(data.load_train())["val"]
        random.Random(0).shuffle(val)
        gold = [p.fl for p in val[:20]]
        vs = self.g.grade_many(gold)
        for i, v in enumerate(vs):
            self.assertTrue(v.compiles, f"gold{i} should compile: {v.error}")
        broken = [(c.replace(":= by", ":= by exact?%%BROKEN%%", 1) if ":= by" in c
                   else c + "\ntheorem _x : (1:Nat) = 2 := rfl\n") for c in gold[:8]]
        for i, v in enumerate(self.g.grade_many(broken)):
            self.assertFalse(v.compiles, f"broken{i} should not compile")

    def test_beq_plus_on_gold(self):
        """A statement is equivalent to itself and not to a different one."""
        beq = BEqGrader(PROJECT, timeout=60)
        val = data.split(data.load_train())["val"]
        random.Random(1).shuffle(val)
        g0, g1 = val[0].fl, val[1].fl
        same, cert = beq.equivalent(g0, g0)
        print("    self:", same, str(cert)[:200], flush=True)
        self.assertTrue(same, cert)
        other, cert2 = beq.equivalent(g0, g1)
        print("    other:", other, str(cert2)[:200], flush=True)
        self.assertIsNot(other, True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
