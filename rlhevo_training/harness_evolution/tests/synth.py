#!/usr/bin/env python3
"""Fabricate a realistic evaluation so the whole pipeline can be exercised without a cluster.

The rung distribution and the trajectory shapes come from the measured 220-run devset batch
(21% wrote nothing, 90% truncated at the cap, 28% `sorry`, ~7% type-correct), so the reports
and the mutator prompt that come out of this look like the ones a real round produces. That
matters: the point of these fixtures is to make the PROMPT readable and the taxonomies
non-empty, which cannot be checked against an empty tree.
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

HEV = Path(__file__).resolve().parents[1]
if str(HEV) not in sys.path:
    sys.path.insert(0, str(HEV))

from hevo import dataset                                        # noqa: E402
from hevo.io_utils import write_jsonl                           # noqa: E402

ERRORS = [
    "unknown identifier 'Nat.foo_bar'",
    "type mismatch\n  h : ℕ\nbut is expected to have type\n  ℤ",
    "function expected at\n  hx\nterm has type\n  x ∈ S",
    "unexpected token ':='; expected command",
    "failed to synthesize\n  Decidable (p ∣ n)",
]
STOPS = [None, "turn limit reached", "turn limit reached", "turn limit reached",
         "price limit reached"]
TOOLS = ["m_lean_goal", "m_lean_diagnostic_messages", "bash", "write_file", "edit",
         "m_lean_local_search", "read_file"]


def _conversation(rng: random.Random, n_turns: int, wrote: bool) -> list[dict]:
    turns = []
    for i in range(1, n_turns + 1):
        calls = []
        for _ in range(rng.randint(0, 3)):
            name = rng.choice(TOOLS)
            calls.append({"name": name, "state": "done",
                          "input": {"file_path": "/work/proj/Work.lean"} if "write" in name
                          else {"query": "add_comm"},
                          "output": ("already exists" if name == "write_file" and not wrote
                                     else "⊢ ∀ n : ℕ, n + 0 = n"),
                          "error": None, "detail_other": None})
        turns.append({"turn": i, "role": "assistant",
                      "text": f"Let me inspect the goal (turn {i}).",
                      "reasoning": "I need to decide the numeric type before stating this.",
                      "tool_calls": calls, "notices": []})
    return turns


def _record(cfg, task: dict, rung: str, rng: random.Random) -> dict:
    wrote = rung != "no_answer"
    elaborates = rung not in ("no_answer", "no_elaborate")
    compiles = rung == "solved"
    equivalent = rung in ("incomplete_faithful", "solved")
    n_turns = rng.randint(28, 60)
    stop = rng.choice(STOPS)
    err = None if elaborates else rng.choice(ERRORS)
    lean = ("" if not wrote else
            "import Mathlib\n\ntheorem foo (n : ℕ) : n + 0 = n := by\n  "
            + ("simp" if compiles else "sorry"))
    sem_status = ("pass" if equivalent else
                  "unscorable" if not elaborates else
                  ("unknown" if rng.random() < 0.02 else "fail"))
    return {
        "uuid": task[dataset.ID],
        "domain": task.get("domain"),
        "source_file": task.get("source_file"),
        "input": {"nl_theorem_proof_pair": task[dataset.COLUMN],
                  "chars": len(task[dataset.COLUMN])},
        "output": {"lean": lean, "chars": len(lean), "written": wrote},
        "type_correctness": {
            "status": "pass" if compiles else "fail",
            "elaborates": elaborates, "compiles": compiles,
            "has_sorry": elaborates and not compiles,
            "rejected_because": None if compiles else
                                ("contains sorry" if elaborates else None),
            "disqualified_because": None,
            "axiom_check": {"status": "ok", "offending": []} if compiles else None,
            "graded_on_host": True, "timed_out": False,
            "toolchain": "leanprover/lean4:v4.23.0", "lean_environment_ok": None,
            "compiler_output": f"Work.lean:3:12: error: {err}" if err else "",
            "certificate": {"regraded_on_host": True},
            "agent_reported_compiles": compiles,
        },
        "semantic_correctness": {
            "status": sem_status, "equivalent": equivalent if elaborates else None,
            "declares_a_theorem": rung != "no_answer",
            # Every instance that compiles gets a verdict, as the real pass produces: the
            # `compiles` rung is gated on it, and `solved` instances are never asked (they are
            # already verified equivalent, so triviality is irrelevant).
            "statement_trivial": False if compiles else None,
            "predicate": cfg.fitness.semantic_predicate,
            "beq_plus": equivalent, "beql": equivalent and rng.random() < 0.4,
            "trustworthy": True,
            "direction_failure": None if equivalent else "over_generalised_or_unrelated",
            "reason": None if elaborates else "generated Lean does not elaborate",
            "certificate": {"status": sem_status},
        },
        "score": {"rung": rung, "value": cfg.fitness.rungs[rung],
                  "fitness_fingerprint": cfg.fitness_fingerprint},
        "conversation": _conversation(rng, min(n_turns, 6), wrote),
        "trajectory": {"n_entries": n_turns, "n_assistant_messages": n_turns // 3,
                       "n_tool_calls": n_turns, "stop_reason": stop,
                       "tool_calls": {t: rng.randint(1, 12) for t in
                                      rng.sample(TOOLS, rng.randint(3, 6))},
                       "entry_types": {"message": n_turns // 3, "effect": n_turns},
                       "elapsed_sec": rng.uniform(200, 900),
                       "wrote_a_file": wrote or rng.random() < 0.1},
        "statement_signals": {"n_declarations": 1 if wrote else 0,
                              "distinct_constants": rng.randint(4, 22) if wrote else 0,
                              "one_tactic_proofs": 1 if compiles else 0,
                              "chars": len(lean)},
        "diagnosis": {
            "primary_failure": ("solved" if compiles else
                                "wrote_nothing" if not wrote else
                                "does_not_elaborate" if not elaborates else
                                "faithful_but_unproven" if equivalent else
                                "statement_wrong_or_unrelated"),
            "first_compiler_error": err,
            "stop_reason": stop,
            "notes": [f"stop_reason: {stop}"] if stop else [],
        },
        "complete": True, "incomplete_reason": None, "n_rollouts": 1,
    }


# Measured-ish shares. Deliberately not uniform: a uniform fixture would make every taxonomy
# in the report look equally important, which is the opposite of what a real arm looks like.
# The measured seed shape: mostly failing to produce type-correct Lean at all.
DEFAULT_MIX = {
    "no_answer": 0.18,
    "no_elaborate": 0.46,
    "incomplete": 0.24,
    "compiles": 0.03,
    "incomplete_faithful": 0.05,
    "solved": 0.04,
}


def synth_eval(cfg, node, *, seed: int = 7, mix: dict | None = None) -> dict[str, int]:
    """Write a synthetic `eval/eval.jsonl` for `node`. Returns the rung counts."""
    mix = mix or DEFAULT_MIX
    tasks = dataset.load(cfg)
    rng = random.Random(seed)
    rungs: list[str] = []
    for r, share in mix.items():
        rungs += [r] * round(share * len(tasks))
    while len(rungs) < len(tasks):
        rungs.append("no_elaborate")
    rungs = rungs[:len(tasks)]
    rng.shuffle(rungs)
    records = [_record(cfg, t, rungs[i], rng) for i, t in enumerate(tasks)]
    node.eval_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(node.eval_jsonl, records)
    counts: dict[str, int] = {}
    for r in rungs:
        counts[r] = counts.get(r, 0) + 1
    return counts
