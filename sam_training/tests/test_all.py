#!/usr/bin/env python3
"""Fast checks: no GPU, no Lean, no 119B checkpoint. ~1 min.

    python -m pytest tests/test_all.py -q

The tiny fused Leanstral (scripts/make_tiny_leanstral.py, SAM_TINY_LEANSTRAL) exercises the real
tokenizer, chat template, and module tree of the canonical checkpoint, and any small causal LM
named by SAM_TINY exercises another model's path: an added [PRED] token, attention targets for
its architecture, and the merge into the RL starting policy.
"""

import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from sam import REPO, collate, data, evaluate, graders, losses, report, testset, trainer
from sam.config import CONFIG
from sam.evaluate import Generation

TINY = os.environ.get("SAM_TINY", "")
TINY_LEANSTRAL = os.environ.get("SAM_TINY_LEANSTRAL",
                                str(Path.home() / "scratch" / "leanstral_tiny_fused"))


class FakeTok:
    """Char-level stand-in; no chat template."""
    eos_token_id, pad_token_id, unk_token_id, bos_token_id = 2, 0, 3, None
    chat_template = None

    def __call__(self, text, **kw):
        ids = [ord(c) % 900 + 10 for c in text]
        return {"input_ids": ids[: kw["max_length"]] if kw.get("max_length") else ids}


class FakeChatTok(FakeTok):
    """A chat template that wraps the user turn, so the frame is non-empty."""
    chat_template = "fake"

    def apply_chat_template(self, msgs, add_generation_prompt=True, tokenize=False, **kw):
        return "<s>[INST]" + msgs[0]["content"] + "[/INST]"


def _pairs(n=4, dom="number_theory"):
    return [data.Pair(f"u{i}", dom, f"informal statement {i}", f"import Mathlib\ntheorem t{i} : True := trivial")
            for i in range(n)]


# ---------------------------------------------------------------------------
class TestData(unittest.TestCase):
    def test_split_is_a_pure_function_of_the_uuid(self):
        self.assertEqual(data.split_of("Mizar_X_1"), data.split_of("Mizar_X_1"))
        self.assertLess(abs(sum(data.uuid_fraction(f"u{i}") for i in range(2000)) / 2000 - 0.5), 0.05)

    def test_val_fraction_and_stratification(self):
        pairs = data.load_train()
        sp = data.split(pairs)
        self.assertEqual(len(sp["train"]) + len(sp["val"]), len(pairs))
        self.assertAlmostEqual(len(sp["val"]) / len(pairs), CONFIG.val_frac, delta=0.01)
        sub = data.subsample(sp["val"], 30, seed=1)
        self.assertEqual(len(sub), 30)
        self.assertEqual(sub, data.subsample(sp["val"], 30, seed=1))       # deterministic
        self.assertEqual(len({p.domain for p in sub}), 3)                    # every domain

    def test_nl_wrapper_is_the_test_files_own_text(self):
        """Train and test files disagree on tags; the wrapper reproduces the TEST text."""
        for d in CONFIG.domains:
            for r in data.test_rows(d):
                self.assertEqual(data.render_nl(r["informal_statement"], r["informal_proof"]),
                                 r["input_nl-thm-proof-pair"].strip(), r["uuid"])

    def test_test_set_is_771_and_disjoint_from_train(self):
        test = data.load_test()
        self.assertEqual(len(test), 771)
        self.assertFalse({p.uuid for p in test} & {p.uuid for p in data.load_train()})
        self.assertTrue(all(not p.labelled for p in test))

    def test_lfs_pointer_is_named(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.jsonl"
            p.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:abc\n")
            with self.assertRaises(data.DataError) as cm:
                data.rows(p)
            self.assertIn("LFS", str(cm.exception))


# ---------------------------------------------------------------------------
class TestPrompt(unittest.TestCase):
    def test_render_without_template(self):
        self.assertEqual(collate.render_prompt(FakeTok(), "NL", "DO"), "DO\n\nNL")
        self.assertEqual(collate.render_prompt(FakeTok(), "NL", ""), "NL")

    def test_untruncated_prompt_is_tokenized_as_one_string(self):
        tok = FakeChatTok()
        ids, tr = collate.prompt_ids(tok, "hello world", "DO", 1000)
        self.assertEqual(ids, tok(collate.render_prompt(tok, "hello world", "DO"))["input_ids"])
        self.assertFalse(tr)

    def test_truncation_keeps_head_and_tail(self):
        tok = FakeChatTok()
        nl = "x" * 500
        ids, tr = collate.prompt_ids(tok, nl, "DO", 60)
        self.assertTrue(tr)
        self.assertEqual(len(ids), 60)
        head = tok("<s>[INST]DO\n\n")["input_ids"]
        tail = tok("[/INST]")["input_ids"]
        self.assertEqual(ids[:len(head)], head)
        self.assertEqual(ids[-len(tail):], tail)

    def test_truncation_drops_nl_from_the_left(self):
        tok = FakeChatTok()
        nl = "A" * 100 + "Z" * 100
        ids, _ = collate.prompt_ids(tok, nl, "", 40)
        tail = tok("[/INST]")["input_ids"]
        body = ids[len(tok("<s>[INST]")["input_ids"]):-len(tail)]
        self.assertTrue(all(i == ord("Z") % 900 + 10 for i in body))     # the END of the proof survives

    def test_frame_too_big_falls_back_to_plain_left_truncation(self):
        tok = FakeChatTok()
        ids, tr = collate.prompt_ids(tok, "abc", "D" * 50, 10)
        self.assertEqual(len(ids), 10)
        self.assertTrue(tr)


# ---------------------------------------------------------------------------
class TestEncode(unittest.TestCase):
    def _enc(self, max_len=256, tok=None, n=6):
        tok = tok or FakeTok()
        pairs = [data.Pair(f"u{i}", "d", "informal statement number %d here, with more words" % i,
                           "theorem t%d : True := trivial" % i) for i in range(n)]
        return collate.encode(pairs, tok, max_len, pred_id=7, instruction="DO"), tok

    def test_invariants(self):
        enc, _ = self._enc()
        for e in enc:
            self.assertEqual(len(e.ids), len(e.labels))
            self.assertEqual(e.ids[e.pred_at], 7)
            self.assertTrue(all(l == -100 for l in e.labels[:e.pred_at + 1]))    # prompt masked
            self.assertTrue(all(i == l for i, l in zip(e.ids[e.pred_at + 1:], e.labels[e.pred_at + 1:])))
            self.assertEqual(e.fl, e.ids[e.pred_at + 1:-1])                       # FL pass == CE target
            self.assertEqual(e.ids[-1], 2)                                        # EOS supervised
            self.assertFalse(e.nl_truncated or e.fl_truncated)

    def test_truncation_is_recorded_and_frame_kept(self):
        enc, tok = self._enc(max_len=80, tok=FakeChatTok())      # FL (29) fits in half the room
        st = collate.stats(enc)
        self.assertEqual(st["nl_truncated"], len(enc))
        self.assertEqual(st["fl_truncated"], 0)
        self.assertEqual(st["len_max"], 80)
        tail = tok("[/INST]")["input_ids"]
        for e in enc:
            self.assertLessEqual(len(e.ids), 80)
            self.assertEqual(e.ids[e.pred_at - len(tail):e.pred_at], tail)       # [/INST] survives
            self.assertEqual(e.fl, e.ids[e.pred_at + 1:-1])

    def test_degenerate_max_len(self):
        for ml in (1, 2, 3, 8):
            enc, tok = self._enc(max_len=ml)
            self.assertLessEqual(max(len(e.ids) for e in enc), max(ml, 2))


class TestBatches(unittest.TestCase):
    def _enc(self, lengths):
        return [collate.Encoded(data.Pair(f"u{i}", "d", "", ""), [1] * n, [-100] * n, 0, [1], False, False)
                for i, n in enumerate(lengths)]

    def test_budget_and_pairs_preserved(self):
        enc = self._enc([10, 50, 100, 400, 800, 1000] * 6)      # 2 x longest <= budget
        bs = collate.make_batches(enc, 8, max_tokens=2048)
        for b in bs:
            self.assertLessEqual(max(e.n_ce for e in b) * len(b), 2048)
            self.assertGreaterEqual(len(b), 2)
        self.assertEqual(sorted(e.pair.uuid for b in bs for e in b), sorted(e.pair.uuid for e in enc))

    def test_singleton_is_merged_or_dropped(self):
        bs = collate.make_batches(self._enc([10] * 9), 2, max_tokens=0)
        self.assertTrue(all(len(b) >= 2 for b in bs))
        self.assertEqual(sum(len(b) for b in bs), 9)

    def test_seed_determinism(self):
        enc = self._enc([10, 20, 30, 40, 50, 60])
        a = [[e.pair.uuid for e in b] for b in collate.make_batches(enc, 2, seed=3)]
        b = [[e.pair.uuid for e in b] for b in collate.make_batches(enc, 2, seed=3)]
        self.assertEqual(a, b)

    def test_epoch_order_is_a_seeded_permutation_that_differs_per_epoch(self):
        o0, o1 = collate.epoch_order(50, 42, 0), collate.epoch_order(50, 42, 1)
        self.assertEqual(sorted(o0), list(range(50)))
        self.assertEqual(sorted(o1), list(range(50)))
        self.assertNotEqual(o0, o1)                                   # per-epoch reshuffle
        self.assertEqual(o0, collate.epoch_order(50, 42, 0))         # pure function of (seed, epoch)
        self.assertNotEqual(o0, collate.epoch_order(50, 43, 0))      # the seed matters
        enc = self._enc([10, 20, 30, 40, 50, 60])
        groups = collate.make_batches(enc, 2, seed=3)
        d1 = collate.order_digest(groups, 42, 2)
        d2 = collate.order_digest(collate.make_batches(enc, 2, seed=3), 42, 2)
        self.assertEqual(d1, d2)                                      # identical data, identical digest
        self.assertNotEqual(d1["0"], d1["1"])


class TestCollate(unittest.TestCase):
    def test_tensors(self):
        tok = FakeTok()
        b = collate.collate(collate.encode(_pairs(), tok, 256, 5, "DO"), tok)
        for r in range(4):
            self.assertEqual(int(b["input_ids"][r, int(b["pred_idx"][r])]), 5)
            self.assertEqual(int(b["fl_mask"][r, int(b["fl_last_idx"][r])]), 1)
        self.assertTrue((b["labels"][b["attention_mask"] == 0] == -100).all())
        padded = b["input_ids"][b["attention_mask"] == 0]
        if padded.numel():
            self.assertTrue((padded == 0).all())            # pad id 0 is not treated as falsy


# ---------------------------------------------------------------------------
class TestLosses(unittest.TestCase):
    def test_batch_of_one_is_refused(self):
        with self.assertRaises(ValueError):
            losses.infonce(torch.randn(1, 8), torch.randn(1, 8))

    def test_bounds_and_symmetry(self):
        torch.manual_seed(0)
        a = torch.randn(16, 32)
        self.assertLess(float(losses.infonce(a, a * 3.0, 0.07)), 0.05)          # perfect alignment -> ~0
        b = torch.randn(16, 32)
        chance = float(losses.infonce(a, b, 1e6))                                 # flat softmax -> ln B
        self.assertAlmostEqual(chance, math.log(16), places=3)
        self.assertAlmostEqual(float(losses.infonce(a, b)), float(losses.infonce(b, a)), places=5)

    def test_collapse_is_visible(self):
        self.assertLess(losses.effective_rank(torch.ones(8, 4)), 1.01)
        self.assertGreater(losses.effective_rank(torch.eye(8)), 7.9)
        d = losses.diagnostics(torch.eye(8), torch.eye(8))
        self.assertAlmostEqual(d["gap"], 1.0, places=5)


# ---------------------------------------------------------------------------
class TestSpecialIds(unittest.TestCase):
    class Tok:
        bos_token_id = eos_token_id = pad_token_id = None
        bos_token = eos_token = pad_token = None
        vocab = {"<s>": 1, "</s>": 2, "<pad>": 11}

        def convert_tokens_to_ids(self, t):
            return self.vocab.get(t, -1)

        def convert_ids_to_tokens(self, i):
            return {v: k for k, v in self.vocab.items()}[i]

    def test_resolved_from_config_then_names(self):
        from sam.model import resolve_special_ids

        class Cfg:
            eos_token_id, bos_token_id, pad_token_id = [2], 1, 11
        t = self.Tok()
        self.assertEqual(resolve_special_ids(t, Cfg()), (2, 11, 1))
        self.assertEqual((t.bos_token, t.eos_token, t.pad_token), ("<s>", "</s>", "<pad>"))
        t2 = self.Tok()
        self.assertEqual(resolve_special_ids(t2, None), (2, 11, 1))               # by name


# ---------------------------------------------------------------------------
class TestExtract(unittest.TestCase):
    def test_statuses(self):
        self.assertEqual(graders.extract_lean("```lean4\nimport Mathlib\ntheorem t : True := trivial\n```"),
                         ("import Mathlib\ntheorem t : True := trivial", "fenced"))
        self.assertEqual(graders.extract_lean("```lean\ntheorem t : True := trivial\n```")[1], "fenced")
        self.assertEqual(graders.extract_lean("import Mathlib\ntheorem t : True := trivial")[1], "bare")
        self.assertEqual(graders.extract_lean("```lean4\ntheorem t : True :="), ("", "truncated"))
        self.assertEqual(graders.extract_lean("Let me think about this."), ("", "none"))
        self.assertEqual(graders.extract_lean(""), ("", "empty"))

    def test_last_block_wins_and_prose_is_dropped(self):
        t = "```lean4\nFIRST\n```\nprose\n```lean4\ntheorem t : True := trivial\n```"
        code, _ = graders.extract_lean(t)
        self.assertIn("theorem t", code)
        self.assertNotIn("FIRST", code)

    def test_for_scorer(self):
        self.assertEqual(graders.for_scorer("theorem t : True := trivial"), "```lean4\ntheorem t : True := trivial\n```")
        self.assertEqual(graders.for_scorer("```lean\nX\n```"), "```lean4\nX\n```")
        self.assertEqual(graders.for_scorer("```lean4\ntheorem t"), "```lean4\ntheorem t")   # verbatim: fails downstream


# ---------------------------------------------------------------------------
class FakeLean:
    """compiles unless BAD; vacuous when SORRY; ok = compiles and not vacuous."""
    def grade(self, code):
        c = bool(code) and "BAD" not in code
        vac = "contains sorry" if "SORRY" in (code or "") else None
        return graders.Verdict(compiles=c, ok=c and vac is None, vacuous=vac,
                               error="" if c else "boom", canary_ok=True)

    def grade_many(self, codes):
        return [self.grade(c) for c in codes]


class FakeBEq:
    def equivalent(self, gen, gold):
        return ("EQUIV" in gen), {"status": "ok", "beq_plus": "EQUIV" in gen}


def G(text, hit_max=False, trunc=False):
    return Generation(text=text, hit_max=hit_max, prompt_truncated=trunc)


class TestScore(unittest.TestCase):
    def test_every_category_reachable(self):
        pairs = _pairs(7)
        gens = [[G("")],                                              # empty
                [G("```lean4\ntheorem t : True :=", hit_max=True)],   # truncated
                [G("theorem BAD")],                                   # no_compile
                [G("theorem SORRY")],                                 # compile_only
                [G("theorem SORRY EQUIV")],                           # sorry+faithful
                [G("theorem fine")],                                  # ok
                [G("theorem fine EQUIV")]]                            # ok+faithful
        recs, agg = evaluate.score(gens, pairs, FakeLean(), FakeBEq(), ks=[1])
        self.assertEqual([r["category"] for r in recs], list(evaluate.CATEGORIES))
        self.assertAlmostEqual(agg["compile_rate"], 4 / 7)
        self.assertAlmostEqual(agg["ok_rate"], 2 / 7)
        self.assertAlmostEqual(agg["faithful_rate"], 2 / 7)
        self.assertAlmostEqual(agg["output_truncated_rate"], 1 / 7)
        self.assertEqual(agg["cat/truncated"], 1)
        self.assertIn("ok_rate/number_theory", agg)

    def test_pass_at_k_is_unbiased_and_named_per_predicate(self):
        cands = [[G("BAD"), G("theorem SORRY"), G("theorem a"), G("theorem b")]]
        recs, agg = evaluate.score(cands, _pairs(1), FakeLean(), None, ks=[1, 4])
        self.assertEqual(recs[0]["counts"], {"compile": 3, "ok": 2, "faithful": 0})
        self.assertAlmostEqual(agg["compile@1"], 0.75)
        self.assertAlmostEqual(agg["ok@1"], 0.5)
        self.assertAlmostEqual(agg["ok@4"], 1.0)
        self.assertNotIn("faithful@1", agg)                     # BEq+ never ran: absent, not 0
        self.assertNotIn("faithful_rate", agg)

    def test_capped_beq_reports_a_lower_bound(self):
        gens = [[G("theorem EQUIV")] for _ in range(4)]
        _, agg = evaluate.score(gens, _pairs(4), FakeLean(), FakeBEq(), ks=[1], beq_max=2)
        self.assertNotIn("faithful_rate", agg)
        self.assertAlmostEqual(agg["faithful_rate_lower_bound"], 0.5)
        self.assertEqual(agg["faithful_undetermined"], 2)

    def test_dead_lean_is_refused(self):
        class Dead(FakeLean):
            def grade(self, code):
                v = super().grade(code)
                v.canary_ok = False
                return v
        with self.assertRaises(RuntimeError):
            evaluate.score([[G("theorem x")]], _pairs(1), Dead(), None)

    def test_pass_at_k_formula(self):
        self.assertAlmostEqual(evaluate.pass_at_k(4, 1, 1), 0.25)
        self.assertAlmostEqual(evaluate.pass_at_k(4, 1, 4), 1.0)
        self.assertAlmostEqual(evaluate.pass_at_k(4, 2, 2), 1 - (2 / 4) * (1 / 3))
        self.assertTrue(math.isnan(evaluate.pass_at_k(2, 1, 4)))


class FakeEmbModel:
    def __init__(self, a, b):
        self._a, self._b = a, b

    def embed_nl(self, texts, max_len, device, instruction=""):
        return self._a

    def embed_fl(self, texts, max_len, device):
        return self._b


class TestRetrieval(unittest.TestCase):
    def test_perfect_and_collapsed(self):
        z = torch.eye(8)
        m, rows = evaluate.retrieval(FakeEmbModel(z, z.clone()), _pairs(8), device="cpu")
        self.assertEqual(m["R@1"], 1.0)
        self.assertEqual(m["R@1_fl2nl"], 1.0)
        self.assertTrue(all(r["margin"] > 0 for r in rows))
        m2, _ = evaluate.retrieval(FakeEmbModel(torch.ones(8, 4), torch.ones(8, 4)), _pairs(8), device="cpu")
        self.assertAlmostEqual(m2["gap"], 0.0, places=5)
        self.assertLess(m2["erank_nl"], 1.01)


# ---------------------------------------------------------------------------
class TestReport(unittest.TestCase):
    def test_files_and_worked_example(self):
        pairs = _pairs(2)
        recs, agg = evaluate.score([[G("theorem fine")], [G("BAD")]], pairs, FakeLean(), None)
        with tempfile.TemporaryDirectory() as d:
            p = report.write(recs, agg, Path(d), "val_epoch1", pairs, FakeTok(), "DO THIS")
            text = p.read_text()
            self.assertIn("worked example", text)
            self.assertIn("**prompt**", text)
            rows = [json.loads(l) for l in (Path(d) / "val_epoch1_records.jsonl").open()]
            self.assertTrue(rows[0]["prompt"].startswith("DO THIS"))       # the instruction is in the record
            self.assertEqual(rows[0]["gold_fl"], pairs[0].fl)
            self.assertTrue((Path(d) / "val_epoch1_summary.json").is_file())


class TestTestset(unittest.TestCase):
    def _baseline_keys(self):
        f = sorted((REPO / "results").glob("*-zeroShot-val_number_theory_unlabelled_output.jsonl"))
        if not f:
            self.skipTest("no baseline output file to compare against")
        return set(json.loads(f[0].open().readline()).keys())

    def test_rows_match_the_baseline_schema(self):
        rows = data.test_rows("number_theory")
        gens = {rows[0]["uuid"]: [G("theorem a"), G("```lean\nb\n```")], rows[1]["uuid"]: [G("only one")]}
        with tempfile.TemporaryDirectory() as d:
            paths, missing = testset.write_outputs(gens, d, "SAM-test", "sam", k=2, domains=["number_theory"])
            out = [json.loads(l) for l in paths["number_theory"].open()]
        self.assertEqual(len(out), 100)
        # 98 rows have NO generations. The row with 1 of 2 samples is "partial" -- the baselines'
        # convention -- and IS graded by step 2a; only rows with nothing are missing.
        self.assertEqual(missing, 98)
        by = {r["uuid"]: r for r in out}
        self.assertEqual(by[rows[0]["uuid"]]["INFERENCE_DONE"], "yes")
        self.assertEqual(by[rows[1]["uuid"]]["INFERENCE_DONE"], "partial")
        self.assertEqual(by[rows[2]["uuid"]]["INFERENCE_DONE"], "no")
        r0 = out[0]
        base_keys = {k for k in self._baseline_keys() if not k.startswith("LLM_") or k.endswith(("#1", "#2", "#3", "#4"))}
        ours = {k for k in r0 if not k.startswith("SAM_")}
        expected = {k for k in base_keys if not (k.startswith("LLM_") and k.endswith(("#3", "#4")))}
        self.assertEqual(ours - {"INFERENCE_SAMPLES"}, expected - {"INFERENCE_SAMPLES"})   # older baselines lack it
        self.assertEqual(r0["INFERENCE_DONE"], "yes")
        self.assertEqual(r0["LLM_Output#1"], "```lean4\ntheorem a\n```")     # bare Lean gets the fence
        self.assertEqual(r0["LLM_Output#2"], "```lean4\nb\n```")             # ```lean normalised
        self.assertEqual(r0["SAM_RawOutput#1"], "theorem a")
        self.assertEqual(out[1]["INFERENCE_DONE"], "partial")                # 1 of 2 samples: graded, not dropped
        self.assertEqual(out[2]["INFERENCE_DONE"], "no")
        self.assertEqual(paths["number_theory"].name, "SAM-test-sam-val_number_theory_unlabelled_output.jsonl")

    def test_headline_parses_the_latex_row(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x_metrics.txt"
            p.write_text("noise\n  LaTeX row (TC SC SCfull per domain; alg | found | num | overall):\n"
                         "  SAM & 10.0 & 5.0 & 2.5 & 20.0 & 10.0 & 5.0 & -- & -- & -- & 15.0 & 7.5 & 3.0 \\\\\n")
            h = testset.headline(p)
        self.assertAlmostEqual(h["tc/algebraic_structures"], 0.10)
        self.assertAlmostEqual(h["sc_full/foundations_logic"], 0.05)
        self.assertIsNone(h["tc/number_theory"])
        self.assertAlmostEqual(h["sc/overall"], 0.075)


# ---------------------------------------------------------------------------
class TestTrainer(unittest.TestCase):
    def test_cosine(self):
        self.assertEqual(trainer.cosine_lr(0, 100, 10, 1.0), 0.0)
        self.assertAlmostEqual(trainer.cosine_lr(10, 100, 10, 1.0), 1.0)
        self.assertAlmostEqual(trainer.cosine_lr(100, 100, 10, 1.0), 0.0, places=6)
        self.assertGreater(trainer.cosine_lr(50, 100, 10, 1.0), trainer.cosine_lr(80, 100, 10, 1.0))

    def test_state_roundtrip_and_schedule_guard(self):
        m = torch.nn.Linear(4, 2)
        opt = torch.optim.AdamW([p for p in m.parameters()], lr=1e-3)
        m(torch.randn(3, 4)).sum().backward()
        opt.step()
        sched = {"total": 10, "warmup": 1, "lr": 1e-3, "epochs": 2, "grad_accum": 1, "n_batches": 5}
        with tempfile.TemporaryDirectory() as d:
            trainer._save_state(Path(d), m, opt, 7, 1, 3, sched)
            m2 = torch.nn.Linear(4, 2)
            opt2 = torch.optim.AdamW([p for p in m2.parameters()], lr=1e-3)
            self.assertEqual(trainer._load_state(Path(d), m2, opt2, sched), (7, 1, 3))
            self.assertTrue(torch.equal(m.weight, m2.weight))
            self.assertTrue(torch.equal(opt.state_dict()["state"][0]["exp_avg"], opt2.state_dict()["state"][0]["exp_avg"]))
            with self.assertRaises(SystemExit):
                trainer._load_state(Path(d), m2, opt2, {**sched, "epochs": 3})

    def test_resume_continues_where_the_interruption_left_off(self):
        """Kill after epoch 1 (state saved), resume, and the run finishes with exactly the
        steps an uninterrupted run takes; a changed --epochs is refused."""
        import types

        class Fake(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.lin = torch.nn.Linear(4, 4)
                self.proj = torch.nn.Linear(4, 2)
                self.base = types.SimpleNamespace(device=torch.device("cpu"))
                self.seen = []

            def forward(self, batch, need_fl=True):
                h = self.lin(batch["x"])
                self.seen.append(int(batch["idx"]))
                return h.pow(2).mean(), self.proj(h), self.proj(h.flip(0))

            def materialize_pred(self):        # the trainer calls it at every checkpoint
                pass

        def batches(n):
            return [{"x": torch.randn(3, 4), "idx": torch.tensor(i), "input_ids": torch.ones(3, 5, dtype=torch.long),
                     "attention_mask": torch.ones(3, 5), "fl_mask": torch.ones(3, 2)} for i in range(n)]

        class Log:
            def __init__(self):
                self.steps = []

            def log(self, m, step):
                self.steps.append(step)

        def args(epochs, resume):
            return types.SimpleNamespace(lam=1.0, temperature=0.07, lr=1e-3, weight_decay=0.0, warmup_ratio=0.1,
                                         clip=1.0, epochs=epochs, grad_accum=2, log_every=1, save_every=0,
                                         resume=resume, peak_tflops=1.0, seed=0)

        torch.manual_seed(0)
        bs = batches(6)
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            ref = Fake()
            ref_log = Log()
            trainer.train(ref, bs, args(2, False), ref_log, active_params=1, n_gpus=1, out=out / "ref")
            full_steps = ref_log.steps[-1]

            m = Fake()
            log = Log()

            def die_after_epoch_1(epoch, step):
                if epoch == 1:
                    raise KeyboardInterrupt

            with self.assertRaises(KeyboardInterrupt):
                trainer.train(m, bs, args(2, False), log, active_params=1, n_gpus=1, out=out / "run",
                              on_epoch_end=die_after_epoch_1)
            self.assertTrue((out / "run" / "state" / "progress.json").is_file())    # saved at epoch 1
            seen_before = list(m.seen)

            m2 = Fake()
            log2 = Log()
            trainer.train(m2, bs, args(2, True), log2, active_params=1, n_gpus=1, out=out / "run")
            # Each epoch visits the batches in its own seed-derived order (collate.epoch_order),
            # and a resume reproduces exactly the order the interrupted run would have used.
            self.assertEqual(m2.seen, collate.epoch_order(6, 0, 1))        # epoch 2 only, from batch 0
            self.assertEqual(log2.steps[-1], full_steps)                  # same total optimizer steps
            self.assertEqual(seen_before, collate.epoch_order(6, 0, 0))
            self.assertEqual(ref.seen, collate.epoch_order(6, 0, 0) + collate.epoch_order(6, 0, 1))
            self.assertNotEqual(collate.epoch_order(6, 0, 0), collate.epoch_order(6, 0, 1))
            with self.assertRaises(SystemExit):
                trainer.train(Fake(), bs, args(3, True), Log(), active_params=1, n_gpus=1, out=out / "run")

    def test_mid_epoch_kill_and_resume_replays_exactly(self):
        """Die in the MIDDLE of an epoch (save_every=1), resume, and the concatenated batch
        sequence equals an uninterrupted run's -- with per-epoch reshuffle in play."""
        import types

        class Fake(torch.nn.Module):
            def __init__(self, die_at=None):
                super().__init__()
                self.lin = torch.nn.Linear(4, 4)
                self.proj = torch.nn.Linear(4, 2)
                self.pred_embed = torch.nn.Parameter(torch.zeros(4))
                # save_every=1 reaches the real save_trainable (atomic adapter dir + heads.pt), so
                # the stub base must be able to "save" an adapter: it just creates the directory.
                self.base = types.SimpleNamespace(device=torch.device("cpu"),
                                                  save_pretrained=lambda d: os.makedirs(d, exist_ok=True))
                self.seen, self.die_at = [], die_at

            def forward(self, batch, need_fl=True):
                if self.die_at is not None and len(self.seen) == self.die_at:
                    raise KeyboardInterrupt
                h = self.lin(batch["x"])
                self.seen.append(int(batch["idx"]))
                return h.pow(2).mean(), self.proj(h), self.proj(h.flip(0))

            def materialize_pred(self):
                pass

        bs = [{"x": torch.randn(3, 4), "idx": torch.tensor(i), "input_ids": torch.ones(3, 5, dtype=torch.long),
               "attention_mask": torch.ones(3, 5), "fl_mask": torch.ones(3, 2)} for i in range(6)]

        class Log:
            def log(self, m, step):
                pass

        def args(resume):
            return types.SimpleNamespace(lam=1.0, temperature=0.07, lr=1e-3, weight_decay=0.0, warmup_ratio=0.1,
                                         clip=1.0, epochs=2, grad_accum=1, log_every=100, save_every=1,
                                         resume=resume, peak_tflops=1.0, seed=7)

        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            ref = Fake()
            trainer.train(ref, bs, args(False), Log(), active_params=1, n_gpus=1, out=out / "ref")
            m = Fake(die_at=9)                                        # 6 batches in epoch 1, 3 into epoch 2
            with self.assertRaises(KeyboardInterrupt):
                trainer.train(m, bs, args(False), Log(), active_params=1, n_gpus=1, out=out / "run")
            self.assertFalse(list((out / "run" / "state").glob("*.tmp")))   # atomic writes leave no temp
            m2 = Fake()
            trainer.train(m2, bs, args(True), Log(), active_params=1, n_gpus=1, out=out / "run")
            self.assertEqual(m.seen + m2.seen, ref.seen)
            self.assertEqual(ref.seen, collate.epoch_order(6, 7, 0) + collate.epoch_order(6, 7, 1))

    def test_mfu_counts_every_gpu(self):
        naive = trainer.flops_per_step(6.69e9, 1_000_000) / 1e12 / 989
        self.assertLess(naive / 4, naive)


# ---------------------------------------------------------------------------
@unittest.skipUnless(Path(TINY, "config.json").is_file(), f"tiny checkpoint absent at {TINY}")
class TestTinyModel(unittest.TestCase):
    """Any small causal LM (SAM_TINY): build -> save -> load -> merge, on CPU."""

    @classmethod
    def setUpClass(cls):
        from sam import model as M
        cls.M = M
        cls.sam, cls.n_lora = M.build(TINY, "[PRED]", lora_r=4, lora_alpha=8,
                                      targets=M.ANY_ATTN_PATTERN, proj_dim=16,
                                      dtype=torch.float32, grad_checkpoint=False)

    def test_pred_token_exists_after_build(self):
        tok = self.sam.tok
        self.assertEqual(tok.convert_tokens_to_ids("[PRED]"), self.sam.pred_id)
        self.assertLess(self.sam.pred_id, self.sam.base.get_input_embeddings().weight.shape[0])

    def test_bos_is_a_control_token_or_none(self):
        tok = self.sam.tok
        if tok.bos_token_id is not None:
            self.assertIn(tok.bos_token, set(tok.all_special_tokens) | set(tok.get_added_vocab()))

    def test_lora_sits_on_attention_only(self):
        names = [n for n, p in self.sam.named_parameters() if p.requires_grad and "lora_A" in n]
        self.assertTrue(names)
        self.assertTrue(all(any(f".{t}." in n for t in self.M.ANY_ATTN_TARGETS) for n in names))

    def test_save_load_merge_round_trip(self):
        from merge import merge
        with tempfile.TemporaryDirectory() as d:
            run, out = Path(d, "run"), Path(d, "merged")
            with torch.no_grad():
                self.sam.pred_embed.add_(1.0)
            self.M.save_trainable(self.sam, run)
            (run / "config.json").write_text(json.dumps({"args": {
                "model": TINY, "pred_token": "[PRED]", "proj_dim": 16, "proj_depth": 2}}))
            merge(run, out, dtype=torch.float32, require_trained=False)
            from transformers import AutoModelForCausalLM, AutoTokenizer
            tok = AutoTokenizer.from_pretrained(out)
            pid = tok.convert_tokens_to_ids("[PRED]")
            self.assertEqual(pid, self.sam.pred_id)
            row = AutoModelForCausalLM.from_pretrained(out).get_input_embeddings().weight[pid]
            self.assertTrue(torch.allclose(row, self.sam.pred_embed.detach(), atol=1e-6))


@unittest.skipUnless(Path(TINY_LEANSTRAL, "config.json").is_file(), f"tiny checkpoint absent at {TINY_LEANSTRAL}")
class TestTinyLeanstral(unittest.TestCase):
    """The exact architecture of the canonical RL checkpoint, real tokenizer, real
    template: build -> forward/backward -> save -> load -> generate, on CPU."""

    @classmethod
    def setUpClass(cls):
        from sam import model as M
        cls.M = M
        cls.sam, cls.n_lora = M.build(TINY_LEANSTRAL, CONFIG.pred_token, lora_r=4, lora_alpha=8, proj_dim=16,
                                      dtype=torch.float32, experts_impl="eager")

    def test_contract_with_rl(self):
        names = [n for n, p in self.sam.named_parameters() if p.requires_grad and "lora_" in n]
        self.assertEqual(len([n for n in names if "lora_A" in n]), 2 * 5)      # 2 layers x 5 MLA projections
        self.assertFalse(any("vision" in n for n in names))                    # build() default: no vision o_proj
        self.assertTrue(all("language_model" in n for n in names))
        self.assertEqual(self.sam.pred_id, 999)

    def test_lm_head_is_not_tied_to_the_embeddings(self):
        """The fused config says tie_word_embeddings=true at the top level and false in the
        text config; transformers warns and must keep the checkpoint's own lm_head, or
        materialize_pred() would also rewrite the [PRED] unembedding row."""
        emb = self.sam.base.get_input_embeddings().weight
        head = self.sam.base.get_output_embeddings().weight
        self.assertNotEqual(emb.data_ptr(), head.data_ptr())
        self.assertFalse(torch.equal(emb, head))

    def test_bos_is_present_exactly_once(self):
        tok = self.sam.tok
        self.assertEqual((tok.bos_token_id, tok.eos_token_id), (1, 2))
        ids, _ = collate.prompt_ids(tok, "NL text", CONFIG.instruction, 0)
        self.assertEqual(ids[0], 1)
        self.assertEqual(ids.count(1), 1)
        self.assertNotIn(2, ids)
        s = collate.render_prompt(tok, "NL text", CONFIG.instruction)
        self.assertTrue(s.startswith("<s>"))
        self.assertTrue(s.endswith("[/INST]"))

    def test_truncated_prompt_keeps_the_template(self):
        tok = self.sam.tok
        long_nl = data.render_nl("A theorem. " * 400, "A proof. " * 400)
        full, _ = collate.prompt_ids(tok, long_nl, CONFIG.instruction, 0)
        ids, tr = collate.prompt_ids(tok, long_nl, CONFIG.instruction, 200)
        self.assertTrue(tr)
        self.assertEqual(len(ids), 200)
        self.assertEqual(ids[:6], full[:6])
        self.assertEqual(ids[-4:], full[-4:])

    def test_batched_embeddings_match_single(self):
        """Retrieval embeds in batches (an offloaded base streams the whole model per
        forward); padded rows must give the same vectors as one-at-a-time."""
        pairs = data.load_train()[:5]
        sam = self.sam
        nl, fl = [p.nl for p in pairs], [p.fl for p in pairs]
        a = sam.embed_nl(nl, 512, "cpu", CONFIG.instruction, batch_size=5)
        a1 = torch.cat([sam.embed_nl([t], 512, "cpu", CONFIG.instruction, batch_size=1) for t in nl])
        b = sam.embed_fl(fl, 512, "cpu", batch_size=5)
        b1 = torch.cat([sam.embed_fl([t], 512, "cpu", batch_size=1) for t in fl])
        self.assertTrue(torch.allclose(a, a1, atol=1e-3, rtol=1e-3), float((a - a1).abs().max()))
        self.assertTrue(torch.allclose(b, b1, atol=1e-3, rtol=1e-3), float((b - b1).abs().max()))

    def test_forward_backward_save_load_generate(self):
        sam, M = self.sam, self.M
        pairs = data.load_train()[:2]
        b = collate.collate(collate.encode(pairs, sam.tok, 256, sam.pred_id, CONFIG.instruction), sam.tok)
        ce, z_nl, z_fl = sam(b, need_fl=True)
        loss = ce + losses.infonce(z_nl, z_fl)
        loss.backward()
        got = [n for n, p in sam.named_parameters() if p.requires_grad and p.grad is not None and p.grad.abs().sum() > 0]
        self.assertTrue(any("lora_B" in n for n in got))
        self.assertTrue(any(n == "pred_embed" for n in got))
        self.assertTrue(any(n.startswith("proj.") for n in got))
        with tempfile.TemporaryDirectory() as d:
            M.save_trainable(sam, d)
            self.assertTrue((Path(d) / "adapter" / "adapter_config.json").is_file())
            heads = torch.load(Path(d) / "heads.pt")
            self.assertEqual(set(heads), {"proj", "pred_embed"})
            from safetensors import safe_open
            with safe_open(str(Path(d) / "adapter" / "adapter_model.safetensors"), "pt") as f:
                keys = list(f.keys())
            self.assertEqual(len([k for k in keys if "lora_A" in k]), 10)       # 2 layers x 5, language model only
            self.assertFalse(any("vision" in k for k in keys))
            # No optimizer step happened, so every lora_B is still zero: an UNTRAINED round trip.
            # load() refuses that by default (at eval it would silently be the base model).
            with self.assertRaises(RuntimeError):
                M.load(d, TINY, CONFIG.pred_token, proj_dim=16, dtype=torch.float32, experts_impl="eager")
            loaded = M.load(d, TINY, CONFIG.pred_token, proj_dim=16, dtype=torch.float32, experts_impl="eager",
                            require_trained=False)
            self.assertTrue(torch.equal(loaded.pred_embed.detach(), sam.pred_embed.detach()))
            gens = evaluate.generate(loaded, pairs, CONFIG.instruction, max_new=4, prompt_max=256, batch_size=2)
            self.assertEqual(len(gens), 2)
            self.assertTrue(all(isinstance(g.text, str) for g in gens))
            base_gens = evaluate.generate(loaded, pairs, CONFIG.instruction, max_new=4, prompt_max=256,
                                          batch_size=2, append_pred=False)       # the untrained-base mode
            self.assertEqual(len(base_gens), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)


class TestMizarSource(unittest.TestCase):
    """Corpus B: the distilled Mizar set, opt-in through --train-source."""

    def test_counts_fields_and_no_test_leak(self):
        pairs = data.load_mizar()
        # 6,799 curated rows minus the one whose uuid is in the test set.
        self.assertEqual(len(pairs), 6798)
        test = {p.uuid for p in data.load_test()}
        self.assertFalse({p.uuid for p in pairs} & test)
        self.assertNotIn("Mizar_NumberTheory_057729", {p.uuid for p in pairs})
        for p in pairs[:50]:
            self.assertTrue(p.nl.startswith("<informal_theorem>"))
            self.assertIn("<informal_proof>", p.nl)
            self.assertTrue(p.fl)
            self.assertNotIn("<think>", p.fl)
            self.assertNotIn("<formal_statement>", p.fl)

    def test_judged_is_the_typechecked_judge_verified_set(self):
        # judged_only reads the _judged files and keeps judged==True: compiled + FormalRx
        # Aligned. 4,750 across the three domains. NOT a subset of the curated files -- the
        # curated gate also requires a chain-of-thought, which is not trained on, so judge
        # verification admits rows curated drops (and vice versa).
        jud = data.load_mizar(judged_only=True)
        self.assertEqual(len(jud), 4750)
        self.assertTrue(all(p.fl and p.labelled for p in jud))
        test = {p.uuid for p in data.load_test()}
        self.assertFalse({p.uuid for p in jud} & test)
        cur = {p.uuid for p in data.load_mizar(judged_only=False)}
        self.assertTrue({p.uuid for p in jud} - cur)

    def test_load_source_both_is_disjoint_union(self):
        a = data.load_source("mathlib")
        b = data.load_source("mizar")
        both = data.load_source("both")
        self.assertEqual(len(both), len(a) + len(b))
        self.assertFalse({p.uuid for p in a} & {p.uuid for p in b})
        with self.assertRaises(data.DataError):
            data.load_source("nope")
