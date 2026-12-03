#!/usr/bin/env python3
"""Graded rollouts -> outcomes and scalars. The ONLY place this package produces a number.

    grade(...)   raw rollouts  ->  authoritative verdicts   (regrade, then semantics)
    score(...)   a verdict     ->  (outcome, reward)        via rlhevo_training/reward.py
    fitness(...) many scores   ->  one scalar               the mean, over N, never over "the
                                                            ones that ran"

NOTHING HERE IS A SECOND OPINION. Every verdict comes from the modules harness evolution
uses, called with the same arguments in the same order:

    hevo.regrade.regrade_arm          the authoritative HOST type verdict, overlaid onto the
                                      record, with the container's claim kept but renamed
    grade_semantic_equivalence.py     BEq+/BEqL, run to a fixpoint by hevo.evaluate
    hevo.fitness.classify_instance    signals -> outcome, which is rlhevo_training/reward.py
    hevo.fitness.score_instance       outcome -> scalar, from the SAME rung table

If a number here ever disagrees with harness evolution's number for the same rollout, that is
a bug in this file, not a difference of opinion.

WHY GRADING IS A BATCH AND NOT PER-ROLLOUT
    The semantic half needs a Lean REPL with Mathlib loaded. Starting one per rollout would
    OOM the node (`AutoLeanServer` is started with its memory governor disabled), and the
    grader is written as one pass over a rollouts file for exactly that reason. So an RL step
    grades like an evolution arm does: all of its rollouts at once, after they have all
    finished. This is why the RL reward arrives through verl's *reward manager* (which sees a
    whole batch) rather than from `AgentLoop.run()` (which sees one trajectory) -- see
    `reward_manager.py`.

TWO WORKSPACE LAYOUTS, ONE GRADING DEFINITION
    An EVOLUTION arm is one `runner.py` invocation fanning out over the whole task set under a
    single `--tag`, so `hevo.regrade.regrade_arm` finds every workspace from that tag.

    An RL step is not: verl's `AgentLoop` is invoked once per (problem, rollout), so each
    rollout is its own `runner.py` invocation under its own tag. That is not a cosmetic
    difference -- `runner._write_manifest` binds a tag to (harness, dataset, n_rows) and
    refuses to resume onto a mismatch, so N single-row invocations CANNOT share one tag.

    So there are two functions that locate workspaces (`grade_arm`, `grade_scattered`) and
    exactly one that decides verdicts: both call `regrade.regrade_one`, `regrade.overlay` and
    `evaluate.run_semantic`, which are hevo's. The layout differs; the definition does not.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import hevo_link
from .config import Config

# The synthetic node name RL steps are graded under. It never enters an evolution memory tree;
# it exists because hevo's arm functions take a `Node` and put its name in their log lines.
RL_NODE = "rl_step"


@dataclass(frozen=True)
class Score:
    """One rollout's verdict. `outcome` is the ROW of reward.py's table; `value` is its number.

    Both are kept because they answer different questions and only one of them is readable:
    the histogram of `outcome` over a batch is what says whether a mechanism worked, and the
    mean of `value` is what the search and the optimiser consume. Every report here leads with
    the histogram, for the reason harness evolution's DESIGN.md §4.6 gives -- at the measured
    base rates (hevo_memory2, 300 problems) `solved` is 62-70% of the corpus and ~91% of the
    scalar, so a mechanism can eliminate the largest failure mode and move the mean by +0.004.
    """

    uuid: str
    rollout: int
    outcome: str
    value: float
    complete: bool
    facts: dict[str, Any]

    @property
    def solved(self) -> bool:
        return self.outcome == "solved"


# ===========================================================================
# 1. GRADE  --  raw rollouts -> authoritative verdicts
# ===========================================================================
def node_for(directory: Path, *, name: str = RL_NODE) -> Any:
    """Wrap a directory as a hevo `Node` so hevo's arm-level graders can be called on it.

    `Node` is a plain dataclass over a directory layout, so this is an adaptor and not a
    subversion: the fields hevo's graders touch are `name`, `path`, `eval_dir` and
    `raw_rollouts`, all of which are exactly what an RL step directory has.
    """
    memory = hevo_link.memory()
    return memory.Node(name=name, path=Path(directory), root=Path(directory).parent,
                       depth=0, round=0, parent_name=None, status="PENDING", fitness=None)


def grade_arm(hevo_cfg: Any, directory: Path, *, tag: str, workers: int | None = None,
              semantic: bool = True, max_semantic_passes: int = 3) -> dict:
    """A fan-out arm: every workspace lives under one `--tag`. Evolution and the gate.

    THE ORDER IS NOT NEGOTIABLE and is the same constraint hevo/DESIGN.md §8 states:
    regrade MUST precede the semantic pass. `grade_semantic_equivalence` skips any row whose
    certificate is already settled, and the regrade is what RESETS a container-authored
    certificate to `pending`. Run the other way round, a candidate that wrote
    `{"beq_plus": true}` into its own result would be believed.
    """
    node = node_for(directory)
    _require_rollouts(node)
    stats = {"regrade": hevo_link.regrade().regrade_arm(hevo_cfg, node, tag=tag,
                                                        workers=workers)}
    return _semantic(hevo_cfg, node, stats, semantic, max_semantic_passes)


def grade_scattered(hevo_cfg: Any, directory: Path, *,
                    workspace_of: dict[tuple[str, int], Path],
                    workers: int | None = None, semantic: bool = True,
                    max_semantic_passes: int = 3) -> dict:
    """Rollouts whose workspaces are NOT under one tag. The RL step.

    Same three steps as `regrade.regrade_arm`, in the same order, calling the same functions --
    the canary once up front, `regrade_one` per rollout in a pool, then `overlay`. The only
    thing replaced is how a (uuid, rollout) is turned into a workspace path, which is the one
    thing that genuinely differs. Reimplementing the verdict here instead would be a second
    definition of "correct" in a project whose whole grading discipline is that there is one.
    """
    import concurrent.futures as cf

    regrade = hevo_link.regrade()
    node = node_for(directory)
    _require_rollouts(node)
    rows = hevo_link.io_utils().read_jsonl(node.raw_rollouts)

    grader = regrade.load_grader(hevo_cfg)
    # ONCE, up front. A broken host Lean otherwise yields a full batch of `no_elaborate` and a
    # plausible-looking mean, discovered 300 compiles later instead of in seconds.
    ok, out = regrade.check_host_lean(hevo_cfg, grader, work=node.eval_dir)
    if not ok:
        raise RuntimeError(f"the Lean canary does not compile on this host, so nothing can be "
                           f"graded:\n{out[:1200]}\nNo verdict is being recorded.")

    jobs = []
    for row in rows:
        uid = str(row.get("uuid") or "")
        for j, rl in enumerate(row.get("rollouts") or [], 1):
            k = int(rl.get("rollout") or j)
            ws = workspace_of.get((uid, k))
            if ws is None:
                # Not silently skipped: a rollout with no workspace has no verdict, and
                # `classify_instance` must see it as incomplete (rung 0, still in N) rather
                # than not see it at all.
                continue
            jobs.append((uid, k, ws, rl))

    def work(job):
        uid, k, ws, rl = job
        return (uid, k), regrade.regrade_one(hevo_cfg, grader, ws, uuid=uid, rollout=k,
                                             container_result=rl)

    results: dict[tuple[str, int], dict] = {}
    with cf.ThreadPoolExecutor(max_workers=workers or 8) as ex:
        for key, res in ex.map(work, jobs):
            results[key] = res

    hevo_link.io_utils().write_jsonl(node.eval_dir / "host_grades.jsonl", list(results.values()))
    stats = {"regrade": regrade.overlay(node, rows, results)}
    return _semantic(hevo_cfg, node, stats, semantic, max_semantic_passes)


def _require_rollouts(node: Any) -> None:
    if not node.raw_rollouts.is_file():
        raise FileNotFoundError(
            f"{node.raw_rollouts} does not exist; nothing to grade. The rollouts phase writes "
            f"it, and for an RL step `combine_results` builds it from the per-rollout files.")


def _semantic(hevo_cfg: Any, node: Any, stats: dict, run: bool, max_passes: int) -> dict:
    if not run:
        return stats
    evaluate = hevo_link.evaluate()
    ok, detail = evaluate.run_semantic(hevo_cfg, node, max_passes=max_passes)
    stats["semantic_ok"] = ok
    stats["semantic"] = detail
    stats["semantic_counts"] = evaluate.semantic_status_counts(node)
    # The triviality pass, after the semantic verdicts it selects on, exactly as harness
    # evolution runs it. Without it every statement's triviality is unknown, and unknown is
    # admissible, so a trivially weak statement would collect the `compiles` and half-match
    # rungs in the RL reward.
    stats["triviality"] = hevo_link.triviality().run_pass(hevo_cfg, node)
    return stats


def combine_results(files: list[Path], out: Path) -> tuple[list[dict], dict[str, tuple[str, int]]]:
    """Per-rollout `--results` files -> one arm-shaped `raw_rollouts.jsonl`, plus the mapping.

    An RL step runs `runner.py` once per (problem, rollout), so it produces K single-row files
    per problem where an evolution arm produces one N-row file. This merges them into the shape
    everything downstream expects: one row per PROBLEM carrying a `rollouts` list.

    THE ROLLOUT INDEX IS ASSIGNED HERE, AND THAT IS THE POINT.
        Each of those invocations ran with `--rollouts 1`, so every one of them wrote
        `rollout: 1`. Merged naively, the K rollouts of a problem would all claim index 1 and
        `regrade.overlay` -- which keys grades by `(uuid, rollout)` -- would collapse them onto
        one another, silently grading K trajectories as if they were one.

        So the index is (re)assigned here, deterministically by SOURCE FILE PATH rather than by
        completion order, so that re-running this on the same files reproduces the same
        assignment and a re-grade lines up with the first one.

    Returns `(rows, assignment)` where `assignment[str(results_file)] = (uuid, rollout)`. The
    caller needs it: the workspace a grade must be read from belongs to the INVOCATION, and
    only this function knows which index that invocation ended up with.
    """
    import json

    per_file: list[tuple[str, dict]] = []
    for p in sorted(str(f) for f in files):
        path = Path(p)
        if not path.is_file():
            continue
        for line in path.read_text().splitlines():
            line = line.strip()
            if line:
                per_file.append((p, json.loads(line)))

    by_uuid: dict[str, dict] = {}
    counter: dict[str, int] = {}
    assignment: dict[str, tuple[str, int]] = {}
    for p, row in per_file:
        uid = str(row.get("uuid") or "")
        base = by_uuid.setdefault(uid, {k: v for k, v in row.items() if k != "rollouts"})
        base.setdefault("rollouts", [])
        for rl in (row.get("rollouts") or []):
            counter[uid] = counter.get(uid, 0) + 1
            k = counter[uid]
            base["rollouts"].append({**rl, "rollout": k})
            assignment[p] = (uid, k)

    rows = [by_uuid[u] for u in sorted(by_uuid)]
    hevo_link.io_utils().write_jsonl(out, rows)
    return rows, assignment


# ===========================================================================
# 2. SCORE  --  a graded record -> (outcome, scalar)
# ===========================================================================
class Scorer:
    """`record -> Score`, using harness evolution's classifier and rung table verbatim.

    Constructed from an EPOCH's hevo config, which is why every epoch generates that config
    before its RL phase rather than at the start of its evolution phase: the RL reward and the
    harness fitness must come from one config object, or the two levers are optimising two
    different things and the interleaving measures their difference.
    """

    def __init__(self, hevo_cfg: Any):
        self.cfg = hevo_cfg
        self.fitness = hevo_link.fitness()

    def score(self, record: dict, task: dict | None = None, *, rollout: int = 1) -> Score:
        """One rollout record -> its Score.

        `task` carries the GOLD Lean as well as the informal proof. Since 2026-09-16 it is
        read for real: `fitness.read_signals` measures BREVITY from the gold's proof body
        against the candidate's, so `task` is no longer threaded through for a placeholder.
        `facts` carries `reward_certificate` -- the four checks' own words, one delimited
        document per instance -- which is what the harness mutator reads.
        """
        cls = self.fitness.classify_instance(self.cfg, record, task)
        return Score(
            uuid=str(record.get("uuid") or ""),
            rollout=int(record.get("rollout") or rollout),
            outcome=cls["rung"],
            value=self.fitness.score_instance(self.cfg, cls),
            complete=bool(cls.get("complete")),
            facts=cls,
        )

    def score_arm(self, rows: list[dict], tasks: dict[str, dict] | None = None) -> list[Score]:
        """Every (problem, rollout) of an arm, in `raw_rollouts.jsonl` order.

        A problem row with NO rollouts still yields one Score, at the bottom rung. That is the
        denominator discipline reward.py's docstring insists on: a crash, a timeout or a
        missing verdict is 0.00 AND stays in the denominator, so a policy can never gain by
        failing to produce a result.
        """
        tasks = tasks or {}
        out: list[Score] = []
        for row in rows:
            uid = str(row.get("uuid") or "")
            task = tasks.get(uid)
            rollouts = row.get("rollouts") or []
            if not rollouts:
                out.append(Score(uuid=uid, rollout=1, outcome=self.fitness.NO_ANSWER,
                                 value=self.cfg.fitness.rungs[self.fitness.NO_ANSWER],
                                 complete=False,
                                 facts={"incomplete_reason": "no rollout recorded"}))
                continue
            for j, rl in enumerate(rollouts, 1):
                merged = {**row, **rl}
                merged.setdefault("uuid", uid)
                out.append(self.score(merged, task, rollout=rl.get("rollout") or j))
        return out


# ===========================================================================
# 3. AGGREGATE
# ===========================================================================
def fitness(scores: list[Score], *, n: int | None = None,
            aggregate: str = "mean") -> float:
    """The mean over N. `n` is the TASK SET SIZE, never "the number that ran".

    With K rollouts per problem the per-problem score is aggregated first (`mean` = expected
    quality, `max` = pass@K, which is a different and noisier question), and the fitness is
    the mean of those over N. A problem with no score at all contributes 0.0 and still counts
    in N -- which is the whole point of passing `n` explicitly.
    """
    if n is None:
        n = len({s.uuid for s in scores}) or 1
    by_uuid: dict[str, list[float]] = {}
    for s in scores:
        by_uuid.setdefault(s.uuid, []).append(s.value)
    if aggregate == "max":
        per = [max(v) for v in by_uuid.values()]
    elif aggregate == "mean":
        per = [sum(v) / len(v) for v in by_uuid.values()]
    else:
        raise ValueError(f"unknown aggregation {aggregate!r}; use mean or max")
    return sum(per) / n if n else 0.0


def histogram(scores: list[Score]) -> dict[str, int]:
    """Outcome counts, worst to best. The primary reading of any batch -- see `Score`."""
    reward = hevo_link.fitness().reward
    counts = {name: 0 for name in reward.OUTCOMES}
    for s in scores:
        counts[s.outcome] = counts.get(s.outcome, 0) + 1
    return counts


def group_stats(scores: list[Score]) -> dict[str, Any]:
    """What a GRPO step needs to know about its own batch before it trusts the update.

    `groups_with_gradient` is the number that matters and the one that is easy not to look at:
    GRPO normalises the advantage within the K rollouts of one problem, so a group whose K
    rollouts all landed on the same rung has advantage 0 for every one of its tokens and
    contributes nothing. At the seed harness's measured rung distribution that is most groups,
    which means the EFFECTIVE batch size can be a small fraction of the nominal one -- and
    every learning-rate and batch-size decision made against the nominal number is then made
    against a number that is wrong by an unknown factor.
    """
    by_uuid: dict[str, list[float]] = {}
    for s in scores:
        by_uuid.setdefault(s.uuid, []).append(s.value)
    with_grad = [u for u, v in by_uuid.items() if len(set(v)) > 1]
    values = [x for v in by_uuid.values() for x in v]
    return {
        "groups": len(by_uuid),
        "groups_with_gradient": len(with_grad),
        "gradient_fraction": (len(with_grad) / len(by_uuid)) if by_uuid else 0.0,
        "rollouts": len(values),
        "mean_reward": (sum(values) / len(values)) if values else 0.0,
        "solved": sum(1 for s in scores if s.solved),
    }
