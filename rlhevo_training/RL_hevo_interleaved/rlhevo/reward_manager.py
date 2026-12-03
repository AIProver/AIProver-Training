#!/usr/bin/env python3
"""verl's reward hook: a whole batch of rollouts -> one scalar each, from `reward.py`.

This is the RL half of the sentence "one primitive, two consumers". The other half is the
evolution phase's fitness, and both arrive here through the same three calls:

    regrade    the authoritative HOST type verdict, replacing the container's claim
    semantic   BEq+/BEqL, run to a fixpoint
    reward.py  Signals -> outcome -> scalar, from the epoch's rung table

WHY THE REWARD IS COMPUTED HERE AND NOT IN THE AGENT LOOP
    The semantic verdict needs a Lean REPL with Mathlib loaded. `AutoLeanServer` is started
    with its memory governor disabled, so one per rollout would OOM the node, and
    `grade_semantic_equivalence.py` is written as a single pass over a rollouts file precisely
    to avoid that.

    verl's reward manager is the one hook that sees a whole batch after generation, which is
    exactly the granularity the grader wants.

    BOTH CONTRACTS ARE IMPLEMENTED, BECAUSE verl 0.9's v1 TRAINER USES THE PER-SAMPLE ONE.
        `__call__(data, return_dict)` is the classic batch hook, still used by the tests and by
        `interleave.py regrade`.

        `run_single(data)` is what actually runs under `TaskRunnerV1`. An earlier version of
        this docstring asserted the opposite -- that the per-sample path was "OFF unless
        `reward_loop_source` is set" -- and that was WRONG. `reward_loop_source` selects which
        CLASS the reward loop loads; it does not gate the loop. `agent_loop.py:1020` scores
        each rollout as it finishes, unconditionally, via `random.choice` over the reward
        actors, and `reward_loop.py:198` asserts the slice is one row. Job 954876 found it:

            AttributeError: 'LeanRewardManager' object has no attribute 'run_single'

        THE BARRIER IS THE WHOLE POINT OF `run_single` HERE, and the reason is the one the old
        docstring correctly predicted: the per-sample path would start a Mathlib REPL per
        rollout and OOM the node. So `run_single` does not grade its own row. It parks the
        caller until the step's rollouts have all arrived, grades them in ONE pass through the
        same `_grade` the batch hook uses, and hands each caller back its own scalar. One Lean
        REPL per step, not one per rollout, and the numbers are identical either way.

        This requires every rollout of a step to reach the SAME actor, so `rl.py` sets
        `reward.num_workers: 1`. With verl's default of 8 the barrier would never close.

    The cost is one round trip: the agent loop records WHERE its workspace is, and this reads
    the verdict out of it. That indirection is why `extra_fields` carries `rollout_dir` and
    `results_file` rather than a score.

THE REWARD IS ON THE LAST TOKEN, NOT SPREAD
    verl's convention: the returned tensor is `[batch, response_length]` and the score sits at
    the final valid response position. GRPO then normalises within the group and broadcasts the
    advantage across the masked tokens. Spreading the reward per token here would double-count
    it against long trajectories -- a policy would learn that a longer proof scores higher for
    the same outcome, which is the classic length-hacking failure and is entirely avoidable by
    not introducing it.

WHAT IS NOT DONE HERE
    No shaping, no length bonus, no per-turn credit. `rlhevo_training/reward.py` is the whole
    specification of what a rollout is worth, and it is shared with harness evolution: a term
    added here would silently make the two levers optimise different things, and the
    interleaving would then be measuring their disagreement.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

# ---------------------------------------------------------------------------
# THIS MODULE IS LOADED BY PATH, NOT IMPORTED AS PART OF ITS PACKAGE.
#
# `reward.reward_manager.source=importlib` sends verl to `load_extern_object(module_path=...)`,
# which builds a spec from the FILE. The resulting module has no `__package__`, so every
# `from .config import ...` in it raises
#
#     ImportError: attempted relative import with no known parent package
#
# -- which is what job 954946 hit, on every rollout, once `run_single` finally reached the
# config. The tests never saw it because they `import rlhevo.reward_manager` properly.
#
# So the package root goes on `sys.path` and the imports are absolute. Done once at module
# level rather than inside each function: the three call sites are on the hot path, and a
# `sys.path` mutation per rollout is a race waiting to happen.
_PKG_ROOT = Path(__file__).resolve().parent.parent
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))
from typing import Any

logger = logging.getLogger(__name__)

# Written beside the step so a human can read what the batch scored without a GPU.
STEP_SCORES = "scores.jsonl"
STEP_SUMMARY = "summary.json"


class LeanRewardManager:
    """Grade a batch of Lean rollouts. Registered into verl via `reward_manager.source=importlib`.

    verl constructs this with `(tokenizer, num_examine, compute_score, reward_fn_key, **kw)`.
    `compute_score` is ignored on purpose: the score is not a function of the response TEXT,
    it is a function of what Lean said about the file the agent wrote, which is on disk.
    """

    def __init__(self, tokenizer: Any, num_examine: int = 0, compute_score: Any = None,
                 reward_fn_key: str = "data_source", **kwargs: Any) -> None:
        self.tokenizer = tokenizer
        self.num_examine = num_examine
        self.reward_fn_key = reward_fn_key
        self.kwargs = kwargs
        self._cfg = None
        self._hevo_cfg = None
        # A fallback ordinal for the per-step directory, used only when verl's batch carries
        # no `global_steps`. This object lives for the whole phase in one Ray worker, so the
        # count is the number of times THIS manager has graded -- which is what we want.
        self._graded = 0
        # -- the per-sample barrier (see the module docstring) -----------------------
        # Rollouts arrive one at a time from `agent_loop`; grading is a step-level operation.
        # These hold the arrivals until the step is complete. All of it is touched only from
        # the single reward actor's event loop, so no lock is needed -- but `_flush` awaits,
        # so `_grading` guards against a second flush starting while the first is in Lean.
        self._waiting: list[dict] = []
        self._flush_task = None
        self._grading = False

    # -- lazily, because a Ray worker constructs this before the epoch env is read ----
    @property
    def cfg(self):
        if self._cfg is None:
            from rlhevo.config import Config
            self._cfg = Config.load(os.environ["RLHEVO_CONFIG"])
        return self._cfg

    @property
    def hevo_cfg(self):
        """The EPOCH's harness-evolution config: the same rung table the harness is scored on.

        Loaded from the epoch directory rather than constructed here, so there is exactly one
        config object behind both levers in an epoch. If this ever fell back to a default, the
        RL reward and the harness fitness would be two different functions with the same name.
        """
        if self._hevo_cfg is None:
            from rlhevo import hevo_link
            self._hevo_cfg = hevo_link.config().Config.load(os.environ["RLHEVO_HEVO_CONFIG"])
        return self._hevo_cfg

    def _step_dir(self, data) -> Path:
        """THIS step's directory, under the phase's step root.

        `RLHEVO_STEP_DIR` names the ROOT. It used to name one fixed directory, so every step
        wrote `summary.json` over the previous step's and the phase kept exactly one -- the
        last. `collect()` counts steps by globbing `steps/*/summary.json`, so it reported
        `steps=1` no matter how many ran, and the aggregate metrics described the final step
        alone. Nothing raised; the numbers were simply of a smaller thing than their name.

        verl puts its own step counter in `meta_info["global_steps"]`, which is the right key
        because it is the SAME number that names the checkpoint directories -- so a step's
        rewards and the adapter trained on them can be lined up afterwards. The counter is
        only a fallback for a verl that does not set it, and it deliberately counts THIS
        manager's calls rather than trying to infer the trainer's state.
        """
        root = Path(os.environ["RLHEVO_STEP_DIR"])
        gs = (getattr(data, "meta_info", None) or {}).get("global_steps")
        if gs is None:
            self._graded += 1
            gs = self._graded
        d = root / f"step_{int(gs):04d}"
        d.mkdir(parents=True, exist_ok=True)
        return d

    # -- the per-sample hook (verl 0.9 v1) -----------------------------------
    @property
    def _expected(self) -> int:
        """How many rollouts make up one step -- i.e. when the barrier may close.

        `problems_per_step * rollouts_per_problem` is exactly the number of sequences verl
        generates per step, and every one of them is scored. Read from THIS loop's config
        rather than verl's, because they are the same two numbers and this file already owns
        the config object.
        """
        return int(self.cfg.rl.problems_per_step) * int(self.cfg.rl.rollouts_per_problem)

    @property
    def _idle_flush_seconds(self) -> float:
        """How long to wait after the last arrival before grading an INCOMPLETE step.

        A rollout that dies inside the agent loop never reaches this manager, so a barrier
        that only ever closes on a full count would hang the run on a single crashed
        container -- trading the old missing-method failure for a worse, silent one. The
        window is generous on purpose: rollouts legitimately arrive minutes apart, so it must
        exceed the spread between two real arrivals, not the duration of one rollout.

        DERIVED FROM THE ROLLOUT CAP rather than a constant, because the two are coupled and a
        constant goes stale the moment the cap moves. It was a flat 600 s while the cap was
        2700; at a 7200 s cap two real arrivals can legitimately be 7200 s apart, so 600 s
        would fire the barrier EARLY, with rollouts still running -- and `_grade` writes
        `gold.jsonl` (`_write_gold`), so the answer key would land on disk beside live agent
        containers that run uncontained, as this user, with `bash`. A policy that reads it is
        REWARDED for reading it, and the reward is then indistinguishable from a real solve.
        Firing early also re-opens `scores.jsonl` in mode "w" for the same step, so the second
        flush silently overwrites the first and the on-disk record describes a fraction of the
        batch.
        """
        explicit = self.kwargs.get("idle_flush_seconds")
        if explicit:
            return float(explicit)
        # `cfg` is read only if no explicit window was given, and defensively: this property is
        # evaluated inside an `ensure_future` task, where an AttributeError does not surface as
        # a failure -- it kills the task, the flush never fires, and the barrier waits forever.
        # A hang is strictly worse than a wrong number, so this cannot depend on an attribute
        # being present.
        cap = 0
        cfg = getattr(self, "cfg", None)
        if cfg is not None:
            try:
                cap = int((cfg.evolution.overrides.get("rollout", {}) or {}).get("timeout") or 0)
            except Exception:                                  # noqa: BLE001
                cap = 0
        return float(cap + 1800 if cap else 9000.0)

    async def run_single(self, data) -> dict:
        """One rollout in, one `{reward_score, reward_extra_info}` out -- graded as a batch.

        verl calls this concurrently, once per rollout, on one-row slices. Returning a score
        requires the step's grading pass, so the caller is parked on its own `asyncio.Event`
        until whichever call closes the barrier has run `_grade` for everybody.
        """
        rows = _extra(data)
        if len(rows) != 1:                       # reward_loop.py:198 asserts this upstream
            raise RuntimeError(f"run_single expects a one-row slice, got {len(rows)}")

        slot = {"row": rows[0], "data": data, "event": asyncio.Event(), "result": None}
        self._waiting.append(slot)

        if len(self._waiting) >= self._expected and not self._grading:
            await self._flush("complete")
        else:
            self._arm_idle_flush()
            await slot["event"].wait()

        if isinstance(slot["result"], BaseException):
            raise slot["result"]
        return slot["result"]

    def _arm_idle_flush(self) -> None:
        """(Re)start the countdown that grades a step whose rollouts never all arrived."""
        if self._flush_task is not None:
            self._flush_task.cancel()
        self._flush_task = asyncio.ensure_future(self._idle_flush())

    async def _idle_flush(self) -> None:
        try:
            await asyncio.sleep(self._idle_flush_seconds)
        except asyncio.CancelledError:
            return
        if self._waiting and not self._grading:
            logger.warning("rlhevo reward: grading %d of an expected %d rollouts after %.0fs "
                           "with no new arrival -- some rollout never reached the reward loop",
                           len(self._waiting), self._expected, self._idle_flush_seconds)
            await self._flush("idle")

    async def _flush(self, why: str) -> None:
        """Grade everything parked at the barrier, then release every caller.

        Runs `_grade` in a thread: it shells out to Lean and would otherwise block the actor's
        event loop, which is the same loop the still-parked callers are waiting on.
        """
        if self._grading:
            return
        self._grading = True
        # NOT `self._flush_task.cancel()` UNCONDITIONALLY: on the idle path this coroutine IS
        # that task, so cancelling it here raises CancelledError out of the `run_in_executor`
        # below -- the flush dies half-done and every parked caller is handed the cancellation
        # instead of a score. Only the countdown belonging to someone else may be stopped.
        if self._flush_task is not None and self._flush_task is not asyncio.current_task():
            self._flush_task.cancel()
        self._flush_task = None
        batch, self._waiting = self._waiting, []
        rows = [s["row"] for s in batch]
        try:
            step_dir = self._step_dir(batch[0]["data"])
            logger.info("rlhevo reward: grading %d rollouts (%s) -> %s", len(rows), why, step_dir)
            scores = await asyncio.get_running_loop().run_in_executor(
                None, lambda: self._grade(rows, step_dir))
            await asyncio.get_running_loop().run_in_executor(
                None, lambda: self._write_step_record(step_dir, rows, scores))
            for slot, s, row in zip(batch, scores, rows):
                slot["result"] = {"reward_score": float(s["value"]),
                                  "reward_extra_info": _extra_info(row, s)}
        except BaseException as e:                              # noqa: BLE001
            # THE WHOLE BARRIER FAILS TOGETHER, and that is correct: `_grade` raises only for
            # step-level faults (a dead Lean, a semantic pass that could not run), which are
            # not attributable to one rollout. Handing the others a zero would train on a
            # fabricated batch of total failures; see the `except` in `_grade`.
            for slot in batch:
                slot["result"] = e
        finally:
            self._grading = False
            for slot in batch:
                slot["event"].set()
            # A rollout that arrived WHILE Lean was running belongs to the next pass.
            if self._waiting:
                self._arm_idle_flush()

    # -- the batch hook ------------------------------------------------------
    def __call__(self, data, return_dict: bool = False):
        import torch

        rows = _extra(data)
        step_dir = self._step_dir(data)
        scores = self._grade(rows, step_dir)

        reward = torch.zeros_like(data.batch["responses"], dtype=torch.float32)
        prompt_len = data.batch["prompts"].shape[-1]
        extra_info: dict[str, list] = defaultdict(list)

        for i in range(len(data)):
            valid = int(data.batch["attention_mask"][i][prompt_len:].sum().item())
            s = scores[i]
            if valid > 0:
                # The last VALID response token. `valid - 1`, not `-1`: the tail is padding,
                # and a reward parked on a pad token is masked out of the loss and silently
                # lost -- the run would look like every reward was zero.
                reward[i, valid - 1] = float(s["value"])
            for k, v in _extra_info(rows[i], s).items():
                extra_info[k].append(v)

        self._write_step_record(step_dir, rows, scores)
        if not return_dict:
            return reward
        return {"reward_tensor": reward, "reward_extra_info": dict(extra_info)}


    # -- grading -------------------------------------------------------------
    @staticmethod
    def _write_gold(rows: list[dict], out: Path) -> None:
        """Materialise the gold file the semantic grader needs, from the BATCH.

        Mode 0400 and owner-only, but the real protection is that it exists for seconds
        between the last rollout and the grader, not for the hours a step takes.
        """
        import json as _json
        out.parent.mkdir(parents=True, exist_ok=True)
        seen, lines = set(), []
        for r in rows:
            uid, gold = r.get("uuid"), r.get("gold")
            if not uid or uid in seen or not gold:
                continue
            seen.add(uid)
            lines.append(_json.dumps({"uuid": uid, "reference_lean": gold}))
        out.write_text("\n".join(lines) + ("\n" if lines else ""))
        out.chmod(0o400)

    @staticmethod
    def _remove_gold(out: Path) -> None:
        """Take it off disk again. Best-effort: a failure here must not lose the batch."""
        try:
            if out.exists():
                out.chmod(0o600)
                out.unlink()
        except OSError:
            pass

    def _grade(self, rows: list[dict], step_dir: Path) -> list[dict]:
        """The batch -> one `{outcome, value}` per sample, in batch order.

        Every sample gets an entry, including the ones with no workspace at all. A rollout
        whose container never started is not dropped: it scores the bottom outcome and stays in
        the batch, because `rlhevo_training/reward.py` says a crash is 0.00 AND stays in the
        denominator. Dropping it would teach the policy that failing to produce a result is
        free.
        """
        from rlhevo import scoring

        results = [Path(r["results_file"]) for r in rows if r.get("results_file")]
        combined = step_dir / "eval" / "raw_rollouts.jsonl"
        combined.parent.mkdir(parents=True, exist_ok=True)
        # `assignment` is what ties a batch sample to a graded record. The rollout INDEX is
        # assigned here, not by the agent loop (every per-rollout `runner.py` invocation wrote
        # `rollout: 1`), so this mapping is the only place that knows which of a problem's K
        # attempts became index k.
        _, assignment = scoring.combine_results(results, combined)

        workspace_of = {}
        for r in rows:
            key = assignment.get(str(r.get("results_file")))
            if key and r.get("workspace"):
                workspace_of[key] = Path(r["workspace"])

        # GOLD IS ON DISK ONLY WHILE GRADING, AND NEVER WHILE AN AGENT IS ALIVE.
        #
        # Rollouts on the compute node run WITHOUT container isolation (there is no harness
        # .sif; `tools/apptainer-local` has none, by its own docstring). The agent therefore
        # runs as this user on this node and could read any file it goes looking for. Under RL
        # that is not a theoretical worry the way it is under evolution: a policy that finds
        # the reference formalisation is REWARDED for reading it, and the reward looks real.
        #
        # `gold` already travels in the batch, so it does not need to exist as a file for the
        # rollouts -- only `grade_semantic_equivalence.py`, a subprocess, needs a path. So it
        # is written here, after every rollout in the step has finished, and removed in the
        # `finally`. The exposure window contains no agent process.
        gold_path = Path(self.hevo_cfg.paths.gold_root) / "gold.jsonl"
        try:
            self._write_gold(rows, gold_path)
            stats = scoring.grade_scattered(
                self.hevo_cfg, step_dir, workspace_of=workspace_of,
                workers=int(self.kwargs.get("grading_workers") or 8))
        except Exception as e:                                  # noqa: BLE001
            # A grading failure is a failure of the STEP, not of the policy. Scoring every
            # rollout 0.0 here would look like a batch of total failures and would train on
            # that, so the exception is re-raised with the batch identified -- verl's step
            # fails, the rollouts stay on disk, and `interleave.py` can re-grade without
            # re-running them.
            raise RuntimeError(f"grading the batch in {step_dir} failed; the rollouts are on "
                               f"disk and can be re-graded without re-running them: {e}") from e
        finally:
            # Unconditional: a grading crash must not leave the reference formalisations
            # sitting on the node for the next step's rollouts to find.
            self._remove_gold(gold_path)

        # A SEMANTIC PASS THAT DID NOT RUN IS NOT A BATCH OF NEGATIVE VERDICTS.
        #
        # `run_semantic` returns `ok = (rc == 0)` of the grader subprocess, which it launches
        # with `sys.executable` -- inside the container that is the TRAINER's interpreter, and
        # it has `lean_interact` only if the overlay happens to carry it. When it does not,
        # every BEq+ certificate comes back `pending`, `classify` reads that as "compiled but
        # not equivalent", and the reward tops out at the `compiles` rung for the whole run.
        # Nothing raises, the mean looks plausible, and the band GRPO needs steep is flat.
        #
        # Individually ungradeable rollouts are NOT this: those settle as counts with rc == 0.
        # This fires only when the pass itself could not run, and it fails the step for the
        # same reason the `except` above does -- the rollouts are on disk and cost hours.
        if stats.get("semantic_ok") is False:
            raise RuntimeError(
                f"the semantic pass did not run for the batch in {step_dir} "
                f"({stats.get('semantic')}); every rollout would score as if it had compiled "
                f"and no more. The rollouts are on disk and can be re-graded without "
                f"re-running them. Check that {sys.executable} can import lean_interact.")

        scorer = scoring.Scorer(self.hevo_cfg)
        tasks = _task_index(step_dir)
        # (uuid, rollout) -> Score, keyed exactly as `assignment` keys a results file.
        by_key = {}
        for row in _read_jsonl(combined):
            uid = str(row.get("uuid") or "")
            for j, rl in enumerate(row.get("rollouts") or [], 1):
                merged = {**row, **rl}
                merged.setdefault("uuid", uid)
                k = int(rl.get("rollout") or j)
                by_key[(uid, k)] = scorer.score(merged, tasks.get(uid), rollout=k)

        out = []
        bottom = scorer.fitness.NO_ANSWER
        for r in rows:
            s = by_key.get(assignment.get(str(r.get("results_file"))))
            if s is None:
                out.append({"outcome": bottom,
                            "value": self.hevo_cfg.fitness.rungs[bottom],
                            "complete": False,
                            "why": "no graded record for this rollout",
                            "certificate": ""})
            else:
                # THE CERTIFICATE TRAVELS WITH THE NUMBER. `classify_instance` builds both from
                # ONE list of CheckResults; dropping the text here would leave the mutator with
                # a reward it cannot account for, which is the whole thing this rebuild exists
                # to fix. It goes to the step record ON DISK only -- see `_extra_info`.
                out.append({"outcome": s.outcome, "value": s.value, "complete": s.complete,
                            "why": s.facts.get("incomplete_reason"),
                            "certificate": s.facts.get("reward_certificate") or ""})
        self._last_grading = stats
        return out

    # -- the record ----------------------------------------------------------
    def _write_step_record(self, step_dir: Path, rows: list[dict], scores: list[dict]) -> None:
        """One line per rollout and one summary. Read this, not the loss curve.

        `groups_with_gradient` is the number that decides whether the step did anything: GRPO
        normalises within the K rollouts of a problem, so a group whose rollouts all landed on
        the same outcome contributes exactly zero gradient. At this corpus's measured outcome
        distribution that is most groups, which means the EFFECTIVE batch can be a small
        fraction of the nominal one -- and a learning rate chosen against the nominal number is
        chosen against a number that is wrong by an unknown factor.
        """
        step_dir.mkdir(parents=True, exist_ok=True)
        with (step_dir / STEP_SCORES).open("w") as fh:
            for r, s in zip(rows, scores):
                fh.write(json.dumps({**{k: r.get(k) for k in
                                        ("uuid", "attempt", "domain", "n_generations",
                                         "n_trained_tokens", "truncated", "runner_seconds",
                                         "shim_errors")},
                                     **s}) + "\n")

        by_uuid: dict[str, list[float]] = defaultdict(list)
        hist: dict[str, int] = defaultdict(int)
        for r, s in zip(rows, scores):
            by_uuid[str(r.get("uuid"))].append(float(s["value"]))
            hist[s["outcome"]] += 1
        with_grad = sum(1 for v in by_uuid.values() if len(set(v)) > 1)
        # A GROUP THAT SHRINKS TO ONE TRAJECTORY GETS NO GRPO BASELINE AT ALL.
        #     `core_algos.py:314-316`: `if len(id2score[idx]) == 1: mean=0.0, std=1.0`. The
        #     advantage is then the RAW UNCENTERED REWARD -- a genuinely biased gradient, and a
        #     silent one, because the step still reports a plausible mean.
        #
        #     It cannot happen while every rollout comes back representable, which is what
        #     `agent_loop._empty_output` now guarantees: a failed rollout is one masked token,
        #     not nothing, so it keeps its place in the group. This counter exists to prove
        #     that assumption is still true, since the failure mode it guards is invisible.
        degenerate = sum(1 for v in by_uuid.values() if len(v) < 2)
        values = [x for v in by_uuid.values() for x in v]
        summary = {
            "rollouts": len(rows),
            "groups": len(by_uuid),
            "groups_with_gradient": with_grad,
            "groups_degenerate": degenerate,
            "gradient_fraction": with_grad / len(by_uuid) if by_uuid else 0.0,
            "mean_reward": sum(values) / len(values) if values else 0.0,
            "histogram": dict(hist),
            "truncated": sum(1 for r in rows if r.get("truncated")),
            "no_model_call": sum(1 for r in rows if not r.get("n_generations")),
            "mean_trained_tokens": (sum(int(r.get("n_trained_tokens") or 0) for r in rows)
                                    / len(rows)) if rows else 0.0,
            "grading": getattr(self, "_last_grading", None),
            # THE HARNESS'S PROMPT SIZE, so a budget about to be outgrown is visible an epoch
            # before it starts failing arms. `prompt_length` bounds it, and the harness is what
            # evolution MUTATES -- a child that adds a tool grows this.
            "prompt_tokens_max": max((int(r.get("prompt_tokens") or 0) for r in rows), default=0),
            "prompt_over_budget": sum(1 for r in rows if r.get("prompt_over_budget")),
        }
        # A HARNESS THAT DOES NOT FIT IS NOT A HARNESS THAT FAILED.
        #     Every over-budget rollout scores the bottom rung, so an arm whose prompt outgrew
        #     `rl.prompt_length` would be recorded as a BAD HARNESS at full confidence, and
        #     evolution would select against a candidate for a reason that has nothing to do
        #     with its quality. That is a corrupted fitness, not a lost step, so it fails
        #     loudly and names the budget to raise.
        if summary["prompt_over_budget"]:
            raise RuntimeError(
                f"{summary['prompt_over_budget']} of {len(rows)} rollouts had a prompt over "
                f"`rl.prompt_length`; the largest was {summary['prompt_tokens_max']} tokens. "
                f"This is the HARNESS's system prompt and tool schema, which harness evolution "
                f"mutates, so it is a property of this epoch's candidate and not of the run. "
                f"Raise `rl.prompt_length` (and `rl.max_model_len` with it) rather than letting "
                f"these rollouts score the bottom rung -- a harness that does not FIT would "
                f"otherwise be recorded as a harness that does not WORK.")
        # A ROLLOUT ENGINE ON RANDOM WEIGHTS LOOKS EXACTLY LIKE A BAD POLICY.
        #     `rollout.load_format: dummy` is verl's default and the right setting under
        #     colocation -- the engine starts on noise and receives real weights from the actor
        #     through `update_weights`. But if that sync silently does nothing, every rollout is
        #     generated from NOISE, every one fails to compile, and the step reports a
        #     perfectly ordinary `mean_reward` near zero. Nothing errors, and the run would
        #     conclude that the policy cannot formalise.
        #
        #     An untrained 119B model still writes SOMETHING Lean-shaped; noise does not. So
        #     the first step is required to show a minimum of life -- any answer file at all,
        #     from any rollout. `no_answer` on literally every rollout of the first step is far
        #     more likely to be a dead engine than a policy that emitted nothing anywhere.
        if int(self._graded) <= 1 and rows:
            called = sum(1 for r in rows if r.get("n_generations"))
            # FROM THE GRADED OUTCOME, because `rows` has no Lean text on it. This read
            # `r["solution_lean"]` until 2026-09-16, and NOTHING IN THE CODEBASE EVER SET THAT
            # KEY -- grep found exactly one reference, this line. So `wrote` was always 0 and
            # the warning fired on every first step in which anything called the model. Job
            # 1000674 printed it while the grader was recording 4 `solved` and 4 `compiles`
            # with `semantic_ok`, i.e. while the sync it invites you to suspect was provably
            # fine. A check that cannot pass is worse than no check: this one points at the
            # most expensive thing in the system to re-verify.
            # `no_answer` is precisely "no answer file was written"; every other rung implies
            # one, which is the "minimum of life" this guard is for.
            wrote = sum(1 for sc in scores if (sc.get("outcome") or "no_answer") != "no_answer")
            # WARN, DO NOT RAISE, and the change of mind is the point.
            #
            #     This used to fail the step on "called the model and wrote no Lean", read as
            #     the signature of a dead FSDP->vLLM weight sync. It is not a reliable test, and
            #     it threw away a run where the sync had plainly worked: 16 rollouts, 115 turns,
            #     `{'read_file': 26, 'bash': 75}`, and the assistant saying "I'll start by
            #     reading the problem file and understanding the current state of the file"
            #     (job 956352). No model on random weights produces that.
            #
            #     Nothing in a step's own record separates a dead sync from a policy that simply
            #     did not solve anything -- both look like a batch of `no_answer`. So the cost
            #     asymmetry decides it: a false positive discards a step that cost hours of
            #     rollouts, and at 20 steps per epoch a systematic one discards the run. A
            #     missed dead sync is caught instead by the rollout-vs-actor log-prob
            #     correlation verl already computes, which measures the sync DIRECTLY rather
            #     than inferring it from rewards.
            if called and not wrote:
                logger.warning(
                    "step 1: %d rollouts called the model and none wrote a Lean file. That is "
                    "usually a policy that explored and ran out of turns -- the reward scores "
                    "it -- but it is ALSO what a failed FSDP->vLLM weight sync would look like. "
                    "Read a trajectory before trusting this step's reward: coherent tool use "
                    "means the sync worked.", called)

        (step_dir / STEP_SUMMARY).write_text(json.dumps(summary, indent=2) + "\n")
        _append_progress(step_dir, summary)
        if degenerate:
            logger.warning("rlhevo step: %d group(s) have fewer than 2 trajectories; verl gives "
                           "those mean=0 std=1, so their advantage is the raw reward with no "
                           "baseline. Rollouts are being lost before the reward manager sees "
                           "them.", degenerate)
        logger.info("rlhevo step: mean_reward=%.4f groups_with_gradient=%d/%d degenerate=%d "
                    "hist=%s", summary["mean_reward"], with_grad, len(by_uuid), degenerate,
                    dict(hist))


def _append_progress(step_dir: Path, summary: dict) -> None:
    """Append this step's numbers to `<run>/progress.jsonl`, AS THE STEP IS GRADED.

    WHY NOT WAIT FOR `collect()`. The driver projects the per-step summaries into
    `STEPS.jsonl` when a reservation ends, which is the durable record -- but a phase is 20
    steps across up to four 48-hour reservations, so that file is stale for hours at a time and
    useless for watching a run. This one is written the moment a step is scored, on the same
    filesystem the checkpoints go to, so `tail -f` works and the driver's periodic pull brings
    it back to the VM without waiting for the job to end.

    THIS IS NOT WHAT RESUME USES, and conflating the two would be a mistake worth avoiding:
    resume is verl's, from `checkpoints/global_step_N` plus
    `latest_checkpointed_iteration.txt`, written every step because `save_freq: 1`. A run that
    dies at step 13 resumes at 13 whether or not this file exists. This is for reading, not for
    recovering.

    APPEND, and never rewrite. A step is graded exactly once per attempt, and a line written
    twice because a reservation resumed is information -- it says the step was re-run -- where
    a silently overwritten one is not. `STEPS.jsonl` is where duplicates get collapsed, keyed
    by (epoch, step); here the raw sequence is the point.
    """
    try:
        step = int(step_dir.name.split("_")[-1])
    except ValueError:
        step = -1
    row = {"at": time.strftime("%Y-%m-%dT%H:%M:%S"), "step": step,
           **{k: summary.get(k) for k in
              ("rollouts", "groups", "groups_with_gradient", "gradient_fraction",
               "mean_reward", "histogram", "truncated", "no_model_call",
               "mean_trained_tokens", "prompt_tokens_max", "groups_degenerate")}}
    try:
        # `steps/step_NNNN` -> the phase's run dir, beside `checkpoints/`.
        out = step_dir.parent.parent / "progress.jsonl"
        with out.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
    except OSError as e:
        # A step that trained must not be lost to a logging failure.
        logger.warning("could not append to progress.jsonl: %s", e)


# ===========================================================================
# READING THE BATCH
# ===========================================================================
def _extra_info(row: dict, score: dict) -> dict:
    """What a graded rollout reports alongside its scalar, for ONE sample.

    Shared by both hooks so the per-sample and batch paths cannot drift into reporting
    different fields for the same rollout. `__call__` appends these into per-key lists
    because verl's batch contract wants columns; `run_single` returns the dict as-is.

    AN OUTAGE IS NOT A ZERO, and under GRPO the difference is not cosmetic.

    A container that never started, an OOM-killed rollout, a shim that lost its port and a
    model that genuinely wrote nothing all land on the bottom rung. This corpus is TOP-heavy
    -- measured 62% `solved` at the seed harness and 70% at the best -- so the common flat
    group is all-K-CORRECT, and a group of eight 1.0s contributes exactly zero gradient. A
    spurious zero dropped into one MANUFACTURES the variance that makes that group trainable,
    and because the group was otherwise saturated the fabricated advantage is close to
    maximal. Flakiness would not merely leak into the update, it would be selectively
    amplified into the largest gradients in the batch.

    `infrastructure_failure` is what the step summary needs to tell the two apart. It is
    recorded rather than acted on: dropping a sample changes the batch shape verl allocated,
    and the honest place to decide is the step record a human reads.
    """
    # NO CERTIFICATE HERE, DELIBERATELY. This dict becomes verl's `reward_extra_info`, which
    # rides in the in-memory batch and is flattened into metric logging for EVERY sample. The
    # certificate is multi-kB of prose per rollout; it belongs in the step record on disk,
    # where `_write_step_record` puts it and where a mutator (or a human) reads it.
    return {
        "outcome": score["outcome"],
        "reward": float(score["value"]),
        "n_trained_tokens": int(row.get("n_trained_tokens") or 0),
        "truncated": bool(row.get("truncated")),
        "infrastructure_failure": (bool(row.get("runner_returncode") not in (0, None))
                                   or bool(row.get("shim_errors"))),
        "runner_returncode": row.get("runner_returncode"),
    }


def _extra(data) -> list[dict]:
    """The `extra_fields` the agent loop attached, one dict per sample, in batch order.

    verl flattens `AgentLoopOutput.extra_fields` into `non_tensor_batch` as one object array
    per key, so the per-sample dict has to be reassembled. Done here, once, rather than at
    three call sites.
    """
    n = len(data)
    # `gold` IS LOAD-BEARING AND WAS MISSING FROM THIS TUPLE.
    #     `write_dataset` puts it in the parquet (`rl.py`), `_write_gold` reads
    #     `r.get("gold")` -- but a column absent from this tuple is never reassembled, so it
    #     read None for every row and wrote a ZERO-BYTE gold file. `load_gold` then returned
    #     {}, every BEq+ certificate came back `skipped`, and `classify` read that as
    #     "compiled but not equivalent": every genuinely SOLVED rollout scored 0.30 instead
    #     of 1.00, flattening the top of the ladder across the whole run.
    #
    #     It defeated the `semantic_ok` guard too: `skipped` is not in `run_semantic`'s
    #     retryable set, so the pass exits 0 and reports success. A missing gold file raises;
    #     an EMPTY one does not.
    keys = ("uuid", "attempt", "domain", "gold", "results_file", "workspace", "rollout_dir",
            "workspace_tag", "runner_returncode", "runner_seconds", "truncated",
            "n_generations", "n_trained_tokens", "shim_errors",
            # The harness's own prompt size. See `agent_loop._to_output`: it is a property of
            # the candidate harness, not of the run, so the step report tracks it.
            "prompt_tokens", "prompt_over_budget")
    out = [{} for _ in range(n)]

    # TWO LAYOUTS, BECAUSE THE TWO HOOKS ARE HANDED DIFFERENT BATCHES.
    #
    # The batch hook gets `extra_fields` FLATTENED into one object column per key, which is
    # what the loop below reads. The per-sample hook does NOT: `agent_loop.py:1010` builds its
    # one-row slice with
    #
    #     "tool_extra_fields": np.array([o.extra_fields for o in outputs], dtype=object)
    #
    # i.e. the whole dict NESTED under a single column. Reading only the flat layout returned
    # a row of Nones for every field -- no `results_file`, so no graded record, so every
    # rollout scored `no_answer` and the step reported mean_reward 0.0 with
    # `groups_with_gradient: 0`. NOTHING RAISED. `uuid` survived only because verl also passes
    # it through `kwargs`, which is exactly what made the failure look like a dead model
    # rather than a lost column (job 955098).
    nested = data.non_tensor_batch.get("tool_extra_fields")
    if nested is not None:
        for i in range(n):
            row = nested[i]
            if isinstance(row, dict):
                out[i].update({k: v for k, v in row.items() if k in keys})

    # The flat layout wins where it exists: on the batch path it IS the source, and on the
    # per-sample path verl only ever puts real values there.
    for key in keys:
        col = data.non_tensor_batch.get(key)
        if col is None:
            continue
        for i in range(n):
            if col[i] is not None:
                out[i][key] = col[i]
    missing = [i for i, r in enumerate(out) if not r.get("uuid")]
    if missing:
        raise RuntimeError(
            f"{len(missing)} sample(s) carry no `uuid` in extra_fields, so their rollouts "
            f"cannot be matched to a graded record. The agent loop must be "
            f"`rlhevo.agent_loop.LeanHarnessAgentLoop`; check `agent_name` in the dataset.")
    return out


def _task_index(step_dir: Path) -> dict[str, dict]:
    """uuid -> the ENGLISH, for faithfulness. Written by the step, read here."""
    # The step dir first, then the step ROOT. `rl.prepare` writes one index per PHASE, and
    # the reward manager runs in a per-STEP directory beneath it. Looking only in the step dir
    # found nothing and returned {} -- which is not an error, just a reward ceiling.
    for p in (step_dir / "tasks.jsonl", step_dir.parent / "tasks.jsonl"):
        if p.is_file():
            return {str(r["uuid"]): r for r in _read_jsonl(p)}
    return {}


def _read_jsonl(p: Path) -> list[dict]:
    if not Path(p).is_file():
        return []
    return [json.loads(ln) for ln in Path(p).read_text().splitlines() if ln.strip()]
