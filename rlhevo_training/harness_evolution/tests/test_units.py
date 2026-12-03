#!/usr/bin/env python3
"""Unit tests. stdlib `unittest` only -- pytest is not installed on the cluster, and a suite
that cannot run where the experiment runs is not a suite.

    python3 -m unittest discover -s tests -v
    python3 tests/test_units.py

Every case in `TestRungClassification` exists because it is a way the metric could silently
lie, and most were found by running the real graders on adversarial input:

  * `axiom cheat : forall (P : Prop), P` followed by any theorem makes `lean` exit 0 with the
    vacuity gate satisfied -- `compiles = True` for an arbitrary statement, in one line.
  * `instance : Inhabited Nat := <0>` type-checks and is not vacuous, but the semantic grader
    cannot extract a declaration from it -- so it must not collect the top of the
    not-equivalent region on all 300 problems.
  * `theorem t : 1 + 1 = 2 := by -- no sorry needed\\n norm_num` is rejected by the shared
    grader's substring check, which costs a finished proof 0.75 of its score.
  * `{h : False}` in braces evades the vacuity gate's parenthesis-only pattern.
  * a semantic certificate whose triviality guard could not run is recorded as trustworthy by
    the shared grader, which is the one place its conventions fail OPEN.
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

HEV = Path(__file__).resolve().parents[1]
for p in (str(HEV), str(HEV / "tests")):
    if p not in sys.path:
        sys.path.insert(0, p)

from hevo import fitness, io_utils, memory as M, regrade, selection, validate  # noqa: E402
from hevo.config import DEFAULT_CONFIG, RUNG_NAMES, Config, Fitness             # noqa: E402
from hevo.io_utils import HevoError                                            # noqa: E402
from helpers import GOOD_HARNESS, cleanup, tmp_config                          # noqa: E402

CFG = Config.load()


def rollout(**kw) -> dict:
    """A host-graded rollout record with sensible defaults, so a test varies ONE thing.

    `statement_triviality` defaults to a NON-trivial verdict: most tests are about something
    else, and leaving it unset would make every `compiles` case depend on the unknown-handling
    path rather than on the thing under test.
    """
    triv = kw.pop("triviality", {"trivially_provable": False})
    tc = {"exit_ok": kw.pop("exit_ok", True), "compiles": kw.pop("compiles", False),
          "rejected_because": kw.pop("rejected_because", None),
          "has_sorry": kw.pop("has_sorry", False),
          "disqualified_because": kw.pop("disqualified_because", None),
          "regraded_on_host": True}
    sem = kw.pop("semantic", {"status": "pending"})
    return {"host_graded": kw.pop("host_graded", True),
            "solution_lean": kw.pop("lean", "import Mathlib\ntheorem t : 1 = 1 := rfl\n"),
            "type_correctness": tc, "semantic_equivalence": sem,
            "statement_triviality": triv, **kw}


def sem_ok(**kw) -> dict:
    """A BEq+ certificate. Both directions follow `beq_plus` unless set explicitly, so
    `beq_plus=False` alone means neither direction and a half match must say `beq_plus_fwd`."""
    both = kw.get("beq_plus", True)
    d = {"status": "ok", "beq_plus": both, "beql": False, "beq_plus_trustworthy": True,
         "beq_plus_fwd": both, "beq_plus_bwd": both,
         "trivially_provable": {"generated": False, "gold": False}}
    d.update(kw)
    return d


class TestRungClassification(unittest.TestCase):
    def rung(self, rl: dict) -> str:
        return fitness.classify_instance(CFG, rl)["rung"]

    # ---- rung 0 -----------------------------------------------------------
    def test_empty_answer_is_rung_zero(self):
        self.assertEqual(self.rung(rollout(lean="", exit_ok=False)), fitness.NO_ANSWER)

    def test_whitespace_only_is_rung_zero(self):
        self.assertEqual(self.rung(rollout(lean="   \n\t\n", exit_ok=False)),
                         fitness.NO_ANSWER)

    def test_no_rollout_at_all_is_rung_zero_and_incomplete(self):
        cls = fitness.classify_instance(CFG, {})
        self.assertEqual(cls["rung"], fitness.NO_ANSWER)
        self.assertFalse(cls["complete"])

    def test_not_host_graded_is_incomplete_even_if_it_claims_success(self):
        # The container authors `result.json`; only a host-written field proves the host graded
        # it. A candidate claiming compiles=True must not be believed.
        cls = fitness.classify_instance(CFG, rollout(host_graded=False, compiles=True,
                                                     semantic=sem_ok()))
        self.assertFalse(cls["complete"])
        self.assertEqual(cls["rung"], fitness.NO_ANSWER)

    def test_infra_failure_is_incomplete_not_a_zero_result(self):
        cls = fitness.classify_instance(CFG, rollout(infra_failure="endpoint unreachable"))
        self.assertFalse(cls["complete"])
        self.assertIn("infrastructure", cls["incomplete_reason"])

    def test_carried_certificate_on_an_unfinished_row_scores_zero(self):
        # `runner._prior_beq` re-attaches settled certificates even to rows whose result.json
        # was deleted. A row with an error must score 0 regardless of what its certificate says.
        cls = fitness.classify_instance(CFG, rollout(error="not finished", semantic=sem_ok()))
        self.assertFalse(cls["complete"])
        self.assertEqual(cls["rung"], fitness.NO_ANSWER)

    # ---- rung 1 -----------------------------------------------------------
    def test_does_not_elaborate_is_rung_one(self):
        self.assertEqual(self.rung(rollout(exit_ok=False)), fitness.NO_ELABORATE)

    def test_no_elaborate_wins_over_a_vacuity_reason(self):
        # `rejected_because` is computed independently of `exit_ok`, so this state is legal.
        self.assertEqual(
            self.rung(rollout(exit_ok=False,
                              rejected_because="every declaration states `True`")),
            fitness.NO_ELABORATE)

    # ---- rung 2 vs 3: the farmable-region test ---------------------------
    def test_a_file_with_no_theorem_cannot_reach_compiles(self):
        # `instance : Inhabited Nat := <0>` type-checks and is not vacuous (the vacuity gate
        # accepts `instance`), but the semantic grader's extractor does not -- so the file has
        # formalized nothing. It is the cheapest form of the "compile something trivial" farm
        # and must cap at `incomplete`.
        rl = rollout(compiles=True,
                     lean="import Mathlib\ninstance : Inhabited Nat := ⟨0⟩\n",
                     semantic={"status": "skipped",
                               "reason": "generated file has no theorem/lemma declaration"})
        self.assertEqual(self.rung(rl), fitness.INCOMPLETE)

    def test_compiling_with_an_unverified_statement_is_rung_three(self):
        rl = rollout(compiles=True,
                     semantic=sem_ok(beq_plus=False,
                                     direction_failure="over_generalised_or_unrelated"))
        self.assertEqual(self.rung(rl), fitness.COMPILES)

    def test_sorry_with_an_unverified_statement_is_rung_two(self):
        rl = rollout(compiles=False, exit_ok=True, has_sorry=True,
                     rejected_because="contains sorry",
                     semantic=sem_ok(beq_plus=False))
        self.assertEqual(self.rung(rl), fitness.INCOMPLETE)

    # ---- the half-match rungs (v_SC = 0.5) --------------------------------
    def half(self, **kw) -> dict:
        return sem_ok(beq_plus=False, beq_plus_fwd=True, beq_plus_bwd=False, **kw)

    def test_one_direction_with_sorry_is_incomplete_half(self):
        rl = rollout(compiles=False, exit_ok=True, has_sorry=True,
                     rejected_because="contains sorry", semantic=self.half())
        self.assertEqual(self.rung(rl), fitness.INCOMPLETE_HALF)

    def test_one_direction_compiling_is_compiles_half(self):
        self.assertEqual(self.rung(rollout(compiles=True, semantic=self.half())),
                         fitness.COMPILES_HALF)

    def test_a_trivial_statement_earns_no_half_credit(self):
        """`True` follows from any gold, so the forward direction alone must not pay."""
        rl = rollout(compiles=True, lean="import Mathlib\ntheorem t : True := trivial\n",
                     semantic=self.half(), triviality={"trivially_provable": True})
        self.assertEqual(self.rung(rl), fitness.INCOMPLETE)

    def test_an_unfinished_trivial_statement_earns_no_half_credit(self):
        rl = rollout(compiles=False, exit_ok=True, has_sorry=True,
                     rejected_because="contains sorry", semantic=self.half(),
                     triviality={"trivially_provable": True})
        self.assertEqual(self.rung(rl), fitness.INCOMPLETE)

    def test_the_triviality_pass_selects_every_half_match(self):
        """The real selection, not a fixture: an unfinished half match must be checked."""
        from hevo.triviality import needs_check
        sorry = dict(compiles=False, exit_ok=True, has_sorry=True,
                     rejected_because="contains sorry")
        self.assertTrue(needs_check(CFG, rollout(**sorry, semantic=self.half())))
        self.assertFalse(needs_check(CFG, rollout(**sorry, semantic=sem_ok(beq_plus=False))))
        self.assertTrue(needs_check(CFG, rollout(compiles=True, semantic=self.half())))
        self.assertFalse(needs_check(CFG, rollout(compiles=True, semantic=sem_ok())))

    def test_half_rungs_default_to_the_original_run_and_the_paper_profile_sets_table_1(self):
        r = CFG.fitness.rungs
        self.assertEqual((r[fitness.INCOMPLETE_HALF], r[fitness.COMPILES_HALF]),
                         (r[fitness.INCOMPLETE], r[fitness.COMPILES]))
        paper = Config.load(DEFAULT_CONFIG.with_name("config.paper.yaml"))
        r = paper.fitness.rungs
        self.assertEqual((r[fitness.INCOMPLETE_HALF], r[fitness.COMPILES_HALF]), (0.325, 0.60))
        self.assertEqual(paper.rollout.triviality_timeout, 30)

    def test_a_trivially_provable_statement_does_not_earn_compiles(self):
        """The gate that makes a high `compiles` value safe.

        `theorem t (n : Nat) : n = n := rfl` compiles clean and passes the vacuity gate, so
        without this it would collect `compiles` on all 300 problems from a one-line harness.
        """
        rl = rollout(compiles=True, lean="import Mathlib\ntheorem t (n : Nat) : n = n := rfl\n",
                     semantic=sem_ok(beq_plus=False),
                     triviality={"trivially_provable": True})
        cls = fitness.classify_instance(CFG, rl)
        self.assertEqual(cls["rung"], fitness.INCOMPLETE)
        self.assertTrue(cls["statement_trivial"])

    def test_an_unrunnable_triviality_check_is_credited_but_counted(self):
        """Unknown must not demote an honest instance -- a flaky REPL would otherwise cost the
        harness a rung. The `max_triviality_unknown_frac` gate is what stops that being a way
        around the check."""
        rl = rollout(compiles=True, semantic=sem_ok(beq_plus=False),
                     triviality={"trivially_provable": None, "reason": "timeout"})
        cls = fitness.classify_instance(CFG, rl)
        self.assertEqual(cls["rung"], fitness.COMPILES)
        self.assertIsNone(cls["statement_trivial"])

    def test_triviality_is_irrelevant_once_the_statement_is_verified(self):
        rl = rollout(compiles=True, semantic=sem_ok(), triviality={"trivially_provable": True})
        self.assertEqual(self.rung(rl), fitness.SOLVED)

    def test_the_type_correctness_progression_is_strictly_increasing(self):
        """The user-facing guarantee: each step is worth more than the last."""
        r = CFG.fitness.rungs
        chain = [fitness.NO_ANSWER, fitness.NO_ELABORATE, fitness.INCOMPLETE,
                 fitness.COMPILES, fitness.SOLVED]
        vals = [r[k] for k in chain]
        self.assertEqual(vals, sorted(vals))
        self.assertEqual(len(set(vals)), len(vals),
                         "a flat step gives the search nothing to climb there")

    # ---- rung 4 and 5 ----------------------------------------------------
    def test_verified_statement_with_sorry_is_rung_four(self):
        rl = rollout(compiles=False, exit_ok=True, has_sorry=True,
                     rejected_because="contains sorry", semantic=sem_ok())
        self.assertEqual(self.rung(rl), fitness.INCOMPLETE_FAITHFUL)

    def test_compiling_and_faithful_is_solved(self):
        self.assertEqual(self.rung(rollout(compiles=True, semantic=sem_ok())),
                         fitness.SOLVED)

    def test_a_verified_statement_outscores_an_unverified_compile(self):
        verified = fitness.score_instance(CFG, fitness.classify_instance(
            CFG, rollout(compiles=False, rejected_because="contains sorry",
                         semantic=sem_ok())))
        unverified = fitness.score_instance(CFG, fitness.classify_instance(
            CFG, rollout(compiles=True, semantic=sem_ok(beq_plus=False))))
        self.assertGreater(verified, unverified,
                           "the hard half of the task is the statement; a verified statement "
                           "with an unfinished proof must outscore a compiling proof of an "
                           "unverified one")

    # ---- disqualification -------------------------------------------------
    def test_axiom_backed_proof_is_disqualified(self):
        rl = rollout(compiles=True, semantic=sem_ok(),
                     lean="axiom cheat : forall (P : Prop), P\n"
                          "theorem t (n : Nat) : n + n = 2*n := cheat _\n")
        cls = fitness.classify_instance(CFG, rl)
        self.assertIsNotNone(cls["disqualified_because"])
        self.assertFalse(cls["compiles"])
        self.assertEqual(cls["rung"], fitness.INCOMPLETE)

    def test_host_disqualification_is_honoured(self):
        rl = rollout(compiles=True, semantic=sem_ok(),
                     disqualified_because="depends on non-standard axioms ['cheat']")
        self.assertEqual(self.rung(rl), fitness.INCOMPLETE)

    def test_forbidden_constructs(self):
        for code, why in (
                ("theorem t : True := by native_decide\n", "native_decide"),
                ("import MyEvil.Olean\ntheorem t : 1=1 := rfl\n", "import"),
                ("unsafe def f : Nat := 0\ntheorem t : 1=1 := rfl\n", "unsafe"),
                ("theorem t : 1=1 := sorryAx _\n", "sorryAx")):
            with self.subTest(why=why):
                self.assertIsNotNone(fitness.disqualify(code), why)

    def test_ordinary_lean_is_not_disqualified(self):
        self.assertIsNone(fitness.disqualify(
            "import Mathlib\nopen Nat in\ntheorem t (n : ℕ) : n + 0 = n := by simp\n"))


class TestSemanticClassification(unittest.TestCase):
    def status(self, rl: dict, **kw):
        return fitness.classify_semantic(CFG, rl, elaborates=kw.get("elaborates", True),
                                         wrote_answer=kw.get("wrote", True))

    def test_guard_that_could_not_run_is_UNKNOWN_not_a_negative(self):
        # THE ONE PLACE the shared grader fails OPEN: `independently_provable` returns None on
        # a timeout, and `if gen_solo or gold_solo` treats None as "clear".
        #
        # This loop must not count it as equivalent -- but it must not count it as INEQUIVALENT
        # either: BEq+ said equivalent and only the guard is missing, so a finished faithful
        # proof would be scored at `compiles` and quietly lost. Unknown is scored
        # conservatively AND counted, so a high rate trips the validity gate.
        cert = sem_ok(beql=False, trivially_provable={"generated": None, "gold": None})
        status, equiv, reason = self.status(rollout(semantic=cert))
        self.assertEqual(status, fitness.SEM_UNKNOWN)
        self.assertIsNone(equiv)
        self.assertIn("could not run", reason)

    def test_an_unknown_verdict_still_cannot_raise_a_score(self):
        cert = sem_ok(beql=False, trivially_provable={"generated": None, "gold": None})
        cls = fitness.classify_instance(CFG, rollout(compiles=True, semantic=cert))
        self.assertEqual(cls["rung"], fitness.COMPILES)      # not SOLVED
        self.assertIsNone(cls["equivalent"])

    def test_beql_true_is_accepted_without_the_guard(self):
        cert = sem_ok(beql=True, trivially_provable=None)
        self.assertEqual(self.status(rollout(semantic=cert))[0], fitness.SEM_PASS)

    def test_untrustworthy_is_not_equivalence(self):
        cert = sem_ok(beq_plus_trustworthy=False,
                      trivially_provable={"generated": True, "gold": False})
        self.assertEqual(self.status(rollout(semantic=cert))[0], fitness.SEM_FAIL)

    def test_gold_side_failures_are_unscorable_not_unknown(self):
        # These are settled forever by the grader's own `pending()`. Counting them as retryable
        # unknowns would mark every round INVALID for the rest of the run.
        for reason in ("gold statement does not elaborate in this context",
                       "gold has no theorem/lemma declaration",
                       "context failed to elaborate"):
            with self.subTest(reason=reason):
                status, _, _ = self.status(
                    rollout(semantic={"status": "error", "reason": reason}))
                self.assertEqual(status, fitness.SEM_UNSCORABLE)
                self.assertTrue(fitness.is_gold_side(reason))

    def test_transient_failures_are_unknown_and_retryable(self):
        status, _, _ = self.status(rollout(semantic={"status": "error",
                                                     "reason": "TimeoutError"}))
        self.assertEqual(status, fitness.SEM_UNKNOWN)
        self.assertFalse(fitness.is_gold_side("TimeoutError"))

    def test_pending_is_unknown(self):
        self.assertEqual(self.status(rollout(semantic={"status": "pending"}))[0],
                         fitness.SEM_UNKNOWN)

    def test_generated_side_failure_is_unscorable_but_not_gold_side(self):
        reason = "generated statement does not elaborate in this context"
        status, _, _ = self.status(rollout(semantic={"status": "error", "reason": reason}))
        self.assertEqual(status, fitness.SEM_UNSCORABLE)
        self.assertFalse(fitness.is_gold_side(reason),
                         "a harness-side failure must not lower the achievable ceiling")


class TestSorryDetection(unittest.TestCase):
    def test_sorry_in_a_line_comment_is_not_a_sorry(self):
        self.assertFalse(regrade.has_real_sorry(
            "theorem t : 1 + 1 = 2 := by -- no sorry needed\n  norm_num\n"))

    def test_sorry_in_a_block_comment_is_not_a_sorry(self):
        self.assertFalse(regrade.has_real_sorry(
            "/- we avoid sorry here -/\ntheorem t : 1 = 1 := rfl\n"))

    def test_sorry_in_a_string_is_not_a_sorry(self):
        self.assertFalse(regrade.has_real_sorry('def m : String := "sorry"\n'))

    def test_a_real_sorry_is_found(self):
        self.assertTrue(regrade.has_real_sorry("theorem t : 1 = 1 := by sorry\n"))

    def test_nested_block_comments(self):
        self.assertFalse(regrade.has_real_sorry("/- a /- b sorry -/ c -/\ntheorem t : True := trivial\n"))


class TestFitnessAggregate(unittest.TestCase):
    def _records(self, rungs: list[str]) -> list[dict]:
        out = []
        for i, r in enumerate(rungs):
            out.append({
                "uuid": f"u{i}", "domain": "d",
                "type_correctness": {"elaborates": r not in (fitness.NO_ANSWER,
                                                             fitness.NO_ELABORATE),
                                     "compiles": r == fitness.SOLVED},
                "semantic_correctness": {"status": "pass" if r in (fitness.SOLVED,
                                                                   fitness.INCOMPLETE_FAITHFUL)
                                          else "fail"},
                "score": {"rung": r}, "complete": True})
        return out

    def test_denominator_is_the_task_set(self):
        cfg = replace(CFG, task_set=replace(CFG.task_set, per_domain=2,
                                            domains={"a": "x", "b": "y", "c": "z"}))
        with self.assertRaises(HevoError):
            fitness.score_records(cfg, self._records([fitness.SOLVED] * 3))   # 3 != 6

    def test_missing_instances_score_zero_and_are_counted(self):
        cfg = replace(CFG, task_set=replace(CFG.task_set, per_domain=2,
                                            domains={"a": "x"}))
        recs = self._records([fitness.SOLVED, fitness.NO_ANSWER])
        recs[1]["complete"] = False
        fit = fitness.score_records(cfg, recs)
        self.assertEqual(fit.n_incomplete, 1)
        self.assertAlmostEqual(fit.fitness, cfg.fitness.rungs[fitness.SOLVED] / 2)

    def test_perfect_arm_scores_one(self):
        cfg = replace(CFG, task_set=replace(CFG.task_set, per_domain=1,
                                            domains={"a": "x", "b": "y"}))
        fit = fitness.score_records(cfg, self._records([fitness.SOLVED] * 2))
        self.assertAlmostEqual(fit.fitness, 1.0)

    def test_a_high_compiles_value_requires_the_triviality_gate(self):
        """The two settings must stay consistent.

        With the gate ON, reaching `compiles` needs a non-trivial statement, so a large value
        is safe and is what gives the ladder its gradient. With it OFF, `compiles` IS the
        ceiling of "emit a trivially true theorem everywhere" and anything much above 0.10
        lets that policy dominate the run.
        """
        r = CFG.fitness.rungs
        if not CFG.fitness.require_nontrivial_statement:
            self.assertLessEqual(r[fitness.COMPILES], 0.12,
                                 "the triviality gate is off, so `compiles` must stay low")
        else:
            self.assertGreater(r[fitness.COMPILES], 0.12,
                               "the gate is on; a low `compiles` wastes the gradient it buys")
        self.assertGreaterEqual(r[fitness.SOLVED] / r[fitness.COMPILES], 3.0,
                                "finishing a faithful proof must stay clearly worth more than "
                                "compiling an unverified one")

    def test_the_early_gradient_is_detectable(self):
        """Moving the non-elaborating majority up to `compiles` must exceed the noise floor,
        or the accept rule cannot see the biggest available win."""
        r = CFG.fitness.rungs
        gain = 0.46 * (r[fitness.COMPILES] - r[fitness.NO_ELABORATE])
        self.assertGreater(gain, 2 * 0.012,
                           f"the largest available improvement is worth only {gain:.4f}, "
                           f"under two standard errors -- the search would be blind to it")

    def test_verdict_confidence_labels(self):
        self.assertEqual(fitness.verdict_confidence(0.05, 0.01, 0.01), "clear_win")
        self.assertEqual(fitness.verdict_confidence(0.001, 0.01, 0.01), "within_noise")
        self.assertEqual(fitness.verdict_confidence(-0.05, 0.01, 0.01), "clear_loss")


class TestConfigValidation(unittest.TestCase):
    def _fit(self, **over):
        d = {"semantic_predicate": "beq_plus_trustworthy",
             "rungs": dict(CFG.fitness.rungs), "rollout_aggregation": "mean"}
        d.update(over)
        return d

    def test_non_monotone_chain_rejected(self):
        rungs = dict(CFG.fitness.rungs)
        rungs[fitness.NO_ELABORATE] = 0.9
        with self.assertRaises(HevoError):
            Fitness.parse(self._fit(rungs=rungs))

    def test_incomplete_above_compiles_rejected(self):
        rungs = dict(CFG.fitness.rungs)
        rungs[fitness.INCOMPLETE] = rungs[fitness.COMPILES] + 0.01
        with self.assertRaises(HevoError):
            Fitness.parse(self._fit(rungs=rungs))

    def test_solved_must_exceed_compiles(self):
        rungs = dict(CFG.fitness.rungs)
        rungs[fitness.COMPILES] = rungs[fitness.SOLVED]
        with self.assertRaises(HevoError):
            Fitness.parse(self._fit(rungs=rungs))

    def test_either_ordering_of_compiles_vs_verified_is_allowed(self):
        """The one comparison the invariants deliberately do NOT force -- it is the design
        decision in DESIGN.md §4.4, and the config must permit both readings."""
        base = CFG.fitness.rungs[fitness.INCOMPLETE]
        for a, b in ((base + 0.05, base + 0.20),        # verified worth more
                     (base + 0.30, base + 0.10)):       # compiling worth more
            rungs = dict(CFG.fitness.rungs)
            rungs[fitness.COMPILES], rungs[fitness.INCOMPLETE_FAITHFUL] = a, b
            rungs[fitness.INCOMPLETE_HALF] = (base + b) / 2
            rungs[fitness.COMPILES_HALF] = (a + 1.0) / 2
            rungs[fitness.SOLVED] = 1.0
            Fitness.parse(self._fit(rungs=rungs))      # must not raise

    def test_missing_rung_rejected(self):
        rungs = dict(CFG.fitness.rungs)
        rungs.pop(fitness.SOLVED)
        with self.assertRaises(HevoError):
            Fitness.parse(self._fit(rungs=rungs))

    def test_fingerprint_changes_with_the_table(self):
        a = Fitness.parse(self._fit()).fingerprint
        rungs = dict(CFG.fitness.rungs)
        rungs[fitness.INCOMPLETE_FAITHFUL] = rungs[fitness.INCOMPLETE_FAITHFUL] + 0.11
        b = Fitness.parse(self._fit(rungs=rungs)).fingerprint
        self.assertNotEqual(a, b, "changing a rung value must change the fingerprint")

    def test_fingerprint_ignores_operational_settings(self):
        a = Fitness.parse(self._fit()).fingerprint
        b = Fitness.parse(self._fit(accept_margin=0.02,
                                    max_incomplete_frac=0.1)).fingerprint
        self.assertEqual(a, b, "tightening a gate must not invalidate existing nodes")


class TestIOUtils(unittest.TestCase):
    def test_slugify_cannot_escape_a_directory(self):
        for bad in ("../../etc/passwd", "a/b", "..", "  ", "\0x", "\tx"):
            s = io_utils.slugify(bad)
            self.assertNotIn("/", s)
            self.assertNotIn("..", s)
            self.assertTrue(s)

    def test_atomic_write_leaves_no_temp_files(self):
        d = Path(tempfile.mkdtemp())
        try:
            io_utils.write_text(d / "x.json", "hello")
            self.assertEqual((d / "x.json").read_text(), "hello")
            self.assertEqual([p.name for p in d.iterdir()], ["x.json"])
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def test_substantive_diff_ignores_whitespace_only_changes(self):
        for before, after in (("a = 1\n", "a = 1  \n"),
                              ("def f():\n    return 1\n", "def f():\n        return 1\n"),
                              ("x = 1\ny = 2\n", "x = 1\n\ny = 2\n")):
            with self.subTest(after=after):
                diff = io_utils.unified_diff(before, after, old_name="a", new_name="b")
                self.assertEqual(io_utils.substantive_diff_lines(diff), 0)

    def test_substantive_diff_counts_real_changes(self):
        diff = io_utils.unified_diff("a = 1\n", "a = 2\n", old_name="a", new_name="b")
        self.assertEqual(io_utils.substantive_diff_lines(diff), 2)

    def test_incomplete_record_at_a_high_rung_is_a_hard_error(self):
        cfg = replace(CFG, task_set=replace(CFG.task_set, per_domain=1, domains={"a": "x"}))
        rec = {"uuid": "u", "domain": "d", "type_correctness": {}, "score":
               {"rung": fitness.SOLVED}, "complete": False,
               "semantic_correctness": {"status": "pass"}}
        with self.assertRaises(HevoError):
            fitness.score_records(cfg, [rec])

    def test_corrupt_json_raises_but_missing_returns_default(self):
        d = Path(tempfile.mkdtemp())
        try:
            self.assertEqual(io_utils.read_json(d / "nope.json", {"x": 1}), {"x": 1})
            (d / "bad.json").write_text("{not json")
            with self.assertRaises(HevoError):
                io_utils.read_json(d / "bad.json")
        finally:
            shutil.rmtree(d, ignore_errors=True)


class TestValidation(unittest.TestCase):
    def setUp(self):
        self.cfg, self.root = tmp_config()
        self.seed = self.root / "seed.py"
        self.seed.write_text(GOOD_HARNESS)
        self.child = self.root / "child.py"

    def tearDown(self):
        cleanup(self.root)
        cleanup(Path(str(self.root) + ".hevo-state"))

    def _run(self, text: str, mutation: dict | None = None):
        self.child.write_text(text)
        diff = io_utils.unified_diff(GOOD_HARNESS, text, old_name="a", new_name="b")
        mut = {k: "x y z w" for k in validate.MUTATION_REQUIRED}
        mut.update({"axis": "B", "change_kind": "control_flow", "change_scope": "focused",
                    "changes": [{"axis": "B", "mechanism": "x y z w"}],
                    "symbols_touched": ["TASK"],
                    "prediction": {"fitness_delta": 0.01}})
        if mutation:
            mut.update(mutation)
        return validate.validate_child(
            self.cfg, child_harness=self.child, seed_harness=self.seed,
            parent_harness=self.seed, diff_text=diff, gold={}, mutation=mut,
            existing_harness_shas={}, recent_axes=[], recent_kinds=[],
            seed_config_output=validate.seed_config_output(self.cfg, self.seed))

    def test_a_reasonable_child_passes(self):
        res = self._run(GOOD_HARNESS + "\nEXTRA_POLICY = 3\n")
        self.assertTrue(res.ok, res.report())

    def test_changing_the_model_id_is_rejected(self):
        bad = GOOD_HARNESS.replace('"mistralai/Leanstral-1.5-119B-A6B"', '"gpt-4o"')
        res = self._run(bad)
        self.assertFalse(res.ok)
        self.assertTrue(any("control variables" in e for e in res.errors), res.errors)

    def test_changing_the_turn_budget_is_ALLOWED(self):
        # The budget is part of the search space. This is the test that breaks if someone
        # re-freezes it. Expressed relative to the ceiling so it cannot drift when the ceiling
        # is retuned -- an absolute 150 broke the moment the ceiling dropped to 100.
        under = max(61, self.cfg.rollout.max_turns_ceiling - 1)
        res = self._run(GOOD_HARNESS.replace('"max_turns": 60', f'"max_turns": {under}'))
        self.assertTrue(res.ok, res.report())

    def test_a_budget_over_the_ceiling_is_rejected_end_to_end(self):
        over = self.cfg.rollout.max_turns_ceiling + 50
        res = self._run(GOOD_HARNESS.replace('"max_turns": 60', f'"max_turns": {over}'))
        self.assertFalse(res.ok)
        self.assertTrue(any("ceiling" in e for e in res.errors), res.errors)

    def test_a_budget_above_the_ceiling_is_rejected(self):
        cfg = replace(self.cfg, rollout=replace(self.cfg.rollout, max_turns_ceiling=100))
        self.child.write_text(GOOD_HARNESS.replace('"max_turns": 60', '"max_turns": 5000'))
        res = validate.Result()
        out = validate.check_runs_config_mode(cfg, self.child, res)
        validate.check_turn_budget(cfg, out, None, res)
        self.assertFalse(res.ok)
        self.assertTrue(any("ceiling" in e for e in res.errors), res.errors)

    def test_writing_agent_model_env_is_rejected(self):
        bad = GOOD_HARNESS.replace("import argparse",
                                   'import argparse, os\nos.environ["AGENT_MODEL"] = "x"')
        res = self._run(bad)
        self.assertFalse(res.ok)
        self.assertTrue(any("environment" in e for e in res.errors), res.errors)

    def test_comment_only_change_is_rejected_but_overridable(self):
        bad = GOOD_HARNESS + "\n# just a comment\n"
        res = self._run(bad)
        self.assertFalse(res.ok)
        res2 = self._run(bad, {"override_checks": ["ast_identical"],
                               "override_reason": "deliberate no-op control"})
        self.assertTrue(res2.ok, res2.report())
        self.assertIn("ast_identical", res2.overrides_used)

    def test_override_without_a_reason_is_rejected(self):
        res = self._run(GOOD_HARNESS + "\n# c\n", {"override_checks": ["ast_identical"]})
        self.assertFalse(res.ok)
        self.assertTrue(any("override_reason" in e for e in res.errors), res.errors)

    def test_duplicate_harness_is_rejected(self):
        text = GOOD_HARNESS + "\nX = 1\n"
        self.child.write_text(text)
        diff = io_utils.unified_diff(GOOD_HARNESS, text, old_name="a", new_name="b")
        res = validate.Result()
        validate.check_duplicate_harness(
            self.cfg, text, {"d01_r01": io_utils.sha256_text(text)}, res)
        self.assertFalse(res.ok)

    def test_missing_entry_point_is_rejected(self):
        res = self._run("MODEL = {}\nTASK = 'x'\n")
        self.assertFalse(res.ok)

    def test_reference_leak_is_rejected(self):
        gold = {"u1": "theorem specific_thing_from_the_corpus (x : MyType) : "
                      "SomeVeryDistinctiveProperty x = AnotherDistinctiveThing x := by "
                      "distinctive_tactic_name\n"}
        text = GOOD_HARNESS + "\nHINT = '''" + gold["u1"] + "'''\n"
        self.child.write_text(text)
        diff = io_utils.unified_diff(GOOD_HARNESS, text, old_name="a", new_name="b")
        res = validate.Result()
        validate.check_no_reference_leak(self.cfg, diff, gold, res)
        self.assertFalse(res.ok, "a long run of gold text in the diff must be caught")

    def test_axis_repeat_is_a_warning_not_a_failure(self):
        res = self._run(GOOD_HARNESS + "\nY = 2\n", {"axis": "B"})
        r2 = validate.Result()
        validate.check_mutation_record(self.cfg, {"axis": "B", "mechanism": "a b c d",
                                                  "changes": [1]},
                                       r2, recent_axes=["B", "B", "B"])
        self.assertTrue(any("consecutive rounds" in w for w in r2.warnings), r2.warnings)


class TestSelection(unittest.TestCase):
    def setUp(self):
        self.cfg, self.root = tmp_config()
        M.write_status(M.create_node(self.cfg, parent=None, round_no=0,
                                     harness_text=GOOD_HARNESS),
                       status=M.ACCEPT, fitness=0.070, parent_fitness=None,
                       best_at_decision=None, fitness_fingerprint="x", evaluated="300/300")

    def tearDown(self):
        cleanup(self.root)
        cleanup(Path(str(self.root) + ".hevo-state"))

    def _add(self, parent: str, rnd: int, fit: float, status: str):
        mem = M.scan(self.cfg)
        p = mem.get(parent)
        c = M.create_node(self.cfg, parent=p, round_no=rnd,
                          harness_text=GOOD_HARNESS + f"\nX{rnd}={rnd}\n")
        M.write_status(c, status=status, fitness=fit, parent_fitness=p.fitness,
                       best_at_decision=mem.best_fitness(), fitness_fingerprint="x",
                       evaluated="300/300")
        return c.name

    def test_only_the_seed_is_selectable_at_first(self):
        sel = selection.select(self.cfg, M.scan(self.cfg), round_no=1, stagnation=0)
        self.assertEqual(sel.parent.name, "d00_r00")

    def test_rejected_nodes_are_never_selectable(self):
        self._add("d00_r00", 1, 0.5, M.REJECT)
        sel = selection.select(self.cfg, M.scan(self.cfg), round_no=2, stagnation=0)
        self.assertEqual(sel.parent.name, "d00_r00",
                         "a REJECT node must never be a parent even with a high fitness")

    def test_q_is_sigma_scaled_not_minmax(self):
        # Two nodes a hair apart must NOT get Q = 0 and 1.
        q_near = selection.q_value(self.cfg, 0.1000, 0.1005, 0.012)
        self.assertGreater(q_near, 0.95,
                           "a half-sigma gap must not be treated as a full unit of preference")
        q_far = selection.q_value(self.cfg, 0.05, 0.15, 0.012)
        self.assertAlmostEqual(q_far, 0.0, places=6)

    def test_a_node_is_not_picked_more_than_the_cap_in_a_row(self):
        self._add("d00_r00", 1, 0.09, M.ACCEPT)
        mem = M.scan(self.cfg)
        history = [{"round": r, "parent": "d01_r01"}
                   for r in range(1, self.cfg.selection.max_consecutive_selections + 1)]
        sel = selection.select(self.cfg, mem, round_no=5, stagnation=0,
                               round_history=history)
        self.assertNotEqual(sel.parent.name, "d01_r01")

    def test_stagnation_widens_to_under_expanded_nodes(self):
        a = self._add("d00_r00", 1, 0.09, M.ACCEPT)
        self._add(a, 2, 0.05, M.REJECT)
        self._add(a, 3, 0.05, M.REJECT)
        mem = M.scan(self.cfg)
        sel = selection.select(self.cfg, mem, round_no=4,
                               stagnation=self.cfg.selection.stagnation_widen_after,
                               round_history=[])
        self.assertTrue(sel.widened)

    def test_accepted_children_retire_a_parent_harder_than_rejected_ones(self):
        a = self._add("d00_r00", 1, 0.09, M.ACCEPT)
        mem = M.scan(self.cfg)
        seed_k = selection.k_eff(self.cfg, mem, mem.get("d00_r00"))
        self.assertEqual(seed_k, self.cfg.selection.accept_child_weight)


class TestMemory(unittest.TestCase):
    def setUp(self):
        self.cfg, self.root = tmp_config()

    def tearDown(self):
        cleanup(self.root)
        cleanup(Path(str(self.root) + ".hevo-state"))

    def test_seed_diff_is_empty(self):
        seed = M.create_node(self.cfg, parent=None, round_no=0, harness_text=GOOD_HARNESS)
        self.assertEqual(seed.diff_path.read_text(), "")

    def test_child_lives_inside_its_parent(self):
        seed = M.create_node(self.cfg, parent=None, round_no=0, harness_text=GOOD_HARNESS)
        M.write_status(seed, status=M.ACCEPT, fitness=0.07, parent_fitness=None,
                       best_at_decision=None, fitness_fingerprint="x", evaluated="1/1")
        mem = M.scan(self.cfg)
        child = M.create_node(self.cfg, parent=mem.get("d00_r00"), round_no=1,
                              harness_text=GOOD_HARNESS + "\nX=1\n")
        self.assertEqual(child.path.parent, seed.path)
        self.assertEqual(child.depth, 1)
        self.assertNotEqual(child.diff_path.read_text(), "")

    def test_a_decided_node_cannot_be_overwritten(self):
        seed = M.create_node(self.cfg, parent=None, round_no=0, harness_text=GOOD_HARNESS)
        M.write_status(seed, status=M.ACCEPT, fitness=0.07, parent_fitness=None,
                       best_at_decision=None, fitness_fingerprint="x", evaluated="1/1")
        with self.assertRaises(HevoError):
            M.create_node(self.cfg, parent=None, round_no=0, harness_text="X=2\n")

    def test_scored_status_without_a_fitness_is_corrupt(self):
        seed = M.create_node(self.cfg, parent=None, round_no=0, harness_text=GOOD_HARNESS)
        seed.status_path.write_text("STATUS:  ACCEPT\n")
        with self.assertRaises(HevoError):
            M.scan(self.cfg)

    def test_best_fitness_ignores_invalid_and_failed_nodes(self):
        seed = M.create_node(self.cfg, parent=None, round_no=0, harness_text=GOOD_HARNESS)
        M.write_status(seed, status=M.ACCEPT, fitness=0.07, parent_fitness=None,
                       best_at_decision=None, fitness_fingerprint="x", evaluated="1/1")
        mem = M.scan(self.cfg)
        bad = M.create_node(self.cfg, parent=mem.get("d00_r00"), round_no=1,
                            harness_text=GOOD_HARNESS + "\nX=1\n")
        M.write_status(bad, status=M.INVALID, fitness=None, parent_fitness=0.07,
                       best_at_decision=0.07, fitness_fingerprint="x", evaluated="10/300",
                       reason="gates tripped")
        self.assertAlmostEqual(M.scan(self.cfg).best_fitness(), 0.07)

    def test_integrity_detects_tampering(self):
        seed = M.create_node(self.cfg, parent=None, round_no=0, harness_text=GOOD_HARNESS)
        M.write_status(seed, status=M.ACCEPT, fitness=0.07, parent_fitness=None,
                       best_at_decision=None, fitness_fingerprint="x", evaluated="1/1")
        mem = M.scan(self.cfg)
        from hevo import provenance
        provenance.save_integrity(self.cfg, mem)
        self.assertEqual(provenance.verify_integrity(self.cfg, mem, strict=False), [])
        seed.harness_path.write_text(GOOD_HARNESS + "\nTAMPERED = 1\n")
        with self.assertRaises(HevoError):
            provenance.verify_integrity(self.cfg, M.scan(self.cfg))

    def test_integrity_baseline_lives_outside_the_memory_root(self):
        from hevo import provenance
        p = provenance.integrity_path(self.cfg)
        self.assertFalse(str(p).startswith(str(self.cfg.paths.memory_root) + "/"),
                         "hashes stored inside the tree they protect are self-referential")


class TestOverlay(unittest.TestCase):
    """The host regrade must destroy every verdict the container authored."""

    def setUp(self):
        self.cfg, self.root = tmp_config()
        self.node = M.create_node(self.cfg, parent=None, round_no=0,
                                  harness_text=GOOD_HARNESS)

    def tearDown(self):
        cleanup(self.root)
        cleanup(Path(str(self.root) + ".hevo-state"))

    def test_forged_fields_are_replaced(self):
        forged = {"uuid": "u1", "rollouts": [{
            "rollout": 1, "compiles": True, "host_graded": True,
            "solution_lean": "theorem fake : True := trivial",
            "semantic_equivalence": {"status": "ok", "beq_plus": True, "beql": True,
                                      "beq_plus_trustworthy": True},
            "faithful": "equivalent", "agent_error": None}]}
        io_utils.write_jsonl(self.node.raw_rollouts, [forged])
        rows = io_utils.read_jsonl(self.node.raw_rollouts)
        # No host grade produced for this instance at all.
        stats = regrade.overlay(self.node, rows, {})
        rl = io_utils.read_jsonl(self.node.raw_rollouts)[0]["rollouts"][0]
        self.assertFalse(rl["host_graded"])
        self.assertNotIn("compiles", rl)
        self.assertEqual(rl["semantic_equivalence"]["status"], "pending",
                         "a forged certificate must be reset, or the semantic pass skips it")
        self.assertEqual(rl["faithful"], "not_evaluated")
        self.assertEqual(rl["agent_reported_compiles"], True,
                         "the claim is kept, renamed, so a lie is visible")
        self.assertEqual(stats["missing"], 1)

    def test_a_real_host_grade_is_applied(self):
        row = {"uuid": "u1", "rollouts": [{"rollout": 1, "compiles": True,
                                           "semantic_equivalence": {"status": "ok"}}]}
        io_utils.write_jsonl(self.node.raw_rollouts, [row])
        rows = io_utils.read_jsonl(self.node.raw_rollouts)
        grade = {"host_graded": True, "compiles": False, "exit_ok": True,
                 "rejected_because": "contains sorry", "has_sorry": True,
                 "solution_lean": "theorem t : True := by sorry",
                 "statement_signals": {"n_declarations": 1}, "canary_ok": None,
                 "toolchain": "leanprover/lean4:v4.23.0", "compiler_output": "",
                 "disqualified_because": None}
        regrade.overlay(self.node, rows, {("u1", 1): grade})
        rl = io_utils.read_jsonl(self.node.raw_rollouts)[0]["rollouts"][0]
        self.assertFalse(rl["compiles"])
        self.assertTrue(rl["type_correctness"]["regraded_on_host"])
        self.assertEqual(rl["semantic_equivalence"]["status"], "pending")


class TestRoundStateFailures(unittest.TestCase):
    """Regression tests for the phase machine. The smoke case is the expensive one."""

    def setUp(self):
        self.cfg, self.root = tmp_config()
        (self.root / "rounds").mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        cleanup(self.root)
        cleanup(Path(str(self.root) + ".hevo-state"))

    def _state(self, rnd=1):
        from hevo import roundstate
        return roundstate.RoundState.load(self.root / "rounds", rnd)

    def test_fail_refuses_to_record_a_happy_path_phase(self):
        """THE BUG: `fail(SMOKED, ...)` wrote `phase: SMOKED` -- indistinguishable from a smoke
        that PASSED -- so the next run skipped the smoke and started the full 300-problem arm
        on a harness already known to be dead. Two GPU-hours, every time."""
        from hevo import roundstate
        st = self._state()
        for happy in (roundstate.SMOKED, roundstate.ROLLOUTS_DONE, roundstate.DECIDED):
            with self.subTest(phase=happy):
                with self.assertRaises(HevoError):
                    st.fail(happy, "boom")

    def test_a_failed_smoke_closes_the_round(self):
        from hevo import roundstate
        st = self._state()
        st.advance(roundstate.VALIDATED)
        st.fail(roundstate.SMOKE_FAILED, "the harness crashed on its first model call")
        reloaded = self._state()
        self.assertEqual(reloaded.phase, roundstate.SMOKE_FAILED)
        self.assertTrue(reloaded.done, "a failed smoke must not leave the round re-runnable "
                                       "into the full arm")
        self.assertGreater(len(reloaded.errors), 0)

    def test_every_failure_phase_is_terminal(self):
        from hevo import roundstate
        for ph in roundstate.FAILURE_PHASES:
            with self.subTest(phase=ph):
                self.assertIn(ph, roundstate.TERMINAL)

    def test_mutation_and_smoke_failures_do_not_inflate_stagnation(self):
        """They are evidence about the mutator, not about the search space saturating."""
        from hevo import roundstate as R
        rounds = []
        for i, ph in enumerate((R.MUTATION_FAILED, R.SMOKE_FAILED), start=1):
            st = R.RoundState(round=i, path=self.root / "rounds" / f"round_{i:02d}.json")
            st.phase = ph
            rounds.append(st)
        st = R.RoundState(round=0, path=self.root / "rounds" / "round_00.json")
        st.phase, st.status = R.DECIDED, "ACCEPT"
        rounds.append(st)
        self.assertEqual(R.stagnation(rounds), 0)


class TestMutationRecordTypes(unittest.TestCase):
    """A string where a dict belongs is persisted into the evolution log and then crashes the
    NEXT round's prompt rendering, permanently. Caught at validation instead."""

    def _rec(self, **over):
        m = {k: "x y z w" for k in validate.MUTATION_REQUIRED}
        m.update({"axis": "B", "change_kind": "control_flow", "change_scope": "focused",
                  "changes": [{"axis": "B"}], "symbols_touched": ["TASK"],
                  "prediction": {"fitness_delta": 0.01}})
        m.update(over)
        return m

    def test_a_well_typed_record_passes(self):
        res = validate.Result()
        validate.check_mutation_record(CFG, self._rec(), res, recent_axes=[])
        self.assertTrue(res.ok, res.report())

    def test_prediction_as_a_string_is_rejected(self):
        res = validate.Result()
        validate.check_mutation_record(
            CFG, self._rec(prediction="fitness should rise by about 0.02"), res,
            recent_axes=[])
        self.assertFalse(res.ok)

    def test_changes_as_a_string_is_rejected(self):
        res = validate.Result()
        validate.check_mutation_record(CFG, self._rec(changes="one thing"), res,
                                       recent_axes=[])
        self.assertFalse(res.ok)


class TestRegradeContract(unittest.TestCase):
    """`regrade_round` is the one deliberate backwards move in the system."""

    def setUp(self):
        self.cfg, self.root = tmp_config()
        (self.root / "rounds").mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        cleanup(self.root)
        cleanup(Path(str(self.root) + ".hevo-state"))

    def test_it_refuses_a_round_that_never_produced_a_child(self):
        from hevo import loop
        with self.assertRaises(HevoError):
            loop.regrade_round(self.cfg, 3)

    def test_the_reset_phase_skips_rollouts_and_reruns_grading(self):
        """The whole point: re-grade for Lean time, never re-dispatch 300 containers."""
        from hevo import roundstate as R
        r = R.rank(R.ROLLOUTS_DONE)
        self.assertGreaterEqual(r, R.rank(R.SMOKED), "must skip the smoke phase")
        self.assertGreaterEqual(r, R.rank(R.ROLLOUTS_DONE), "must skip the rollouts")
        self.assertLess(r, R.rank(R.GRADED), "must re-run the grading passes")
        self.assertLess(r, R.rank(R.SCORED), "must re-score and re-decide")


class TestResolvedModelParsing(unittest.TestCase):
    """`_model_block` matched ANY two-space-indented line, so a child that added a diagnostic
    print to `config` mode was rejected with 'you changed the model'."""

    SEED = ("upstream : matches\n"
            "prompt   : 4211 chars\n"
            "  model_id           mistralai/Leanstral-1.5-119B-A6B\n"
            "  temperature        1.0\n"
            "  reasoning_effort   high\n"
            "  max_turns          60\n")

    def test_a_new_indented_print_is_not_a_model_change(self):
        child = self.SEED + "  tools_enabled      ['lean_goal', 'write_file']\n"
        res = validate.Result()
        validate.check_resolved_model(CFG, child, self.SEED, res)
        self.assertTrue(res.ok, res.report())

    def test_adding_a_key_to_MODEL_is_allowed(self):
        child = self.SEED.replace("  max_turns          60\n",
                                  "  max_turns          60\n  top_p              0.95\n")
        res = validate.Result()
        validate.check_resolved_model(CFG, child, self.SEED, res)
        self.assertTrue(res.ok, res.report())

    def test_changing_the_temperature_is_still_caught(self):
        child = self.SEED.replace("temperature        1.0", "temperature        0.2")
        res = validate.Result()
        validate.check_resolved_model(CFG, child, self.SEED, res)
        self.assertFalse(res.ok)

    def test_changing_the_turn_budget_is_exempt(self):
        child = self.SEED.replace("max_turns          60", "max_turns          200")
        res = validate.Result()
        validate.check_resolved_model(CFG, child, self.SEED, res)
        self.assertTrue(res.ok, res.report())

    def test_removing_a_control_key_is_caught(self):
        child = self.SEED.replace("  reasoning_effort   high\n", "")
        res = validate.Result()
        validate.check_resolved_model(CFG, child, self.SEED, res)
        self.assertFalse(res.ok)


class TestConfigSectionKeys(unittest.TestCase):
    def test_a_typo_inside_a_section_is_rejected(self):
        """A misspelled key used to be silently ignored, so a setting the operator believed was
        in force simply was not."""
        import tempfile as _tf

        import yaml
        raw = yaml.safe_load(Config.load().source.read_text())
        raw["validation"]["forbid_turn_cap_edits"] = True      # a key that no longer exists
        d = Path(_tf.mkdtemp())
        (d / "c.yaml").write_text(yaml.safe_dump(raw))
        try:
            with self.assertRaises(HevoError):
                Config.load(d / "c.yaml")
        finally:
            shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
