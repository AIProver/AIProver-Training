#!/usr/bin/env python3
"""The verl `AgentLoop` for one Lean autoformalization rollout.

verl calls `run()` once per (problem, rollout). This does three things and no more:

    1. run the harness on that one problem, against a shim URL that names the rollout
    2. hand back the EXACT token stream the shim recorded
    3. say where the workspace is, so the reward manager can grade a whole batch at once

It does NOT compute a reward. That is deliberate and it is the single structural decision in
this file: the semantic half of the reward needs a Lean REPL with Mathlib loaded, one per
node rather than one per rollout, and `grade_semantic_equivalence.py` is written as one pass
over a batch for exactly that reason. So the reward arrives through verl's *reward manager*,
which sees the whole batch after generation -- see `reward_manager.py`. An `AgentLoop` that
graded its own rollout would start 32 Mathlib REPLs and OOM the node.

WHAT verl HANDS US, AND WHAT WE HAND BACK

    in    a dataset row: uuid, domain, the informal theorem+proof, agent_name
    out   AgentLoopOutput(prompt_ids, response_ids, response_mask, num_turns, extra_fields)

    `response_mask` is 1 on model-generated tokens and 0 on everything the environment
    supplied. It is not derived here -- `tokens.Trace` maintained it as the rollout happened,
    which is the only time the distinction is knowable.

THE SHIM IS PER PROCESS, NOT PER ROLLOUT
    One `AgentLoopWorker` runs many `run()` coroutines concurrently in one process. They share
    one shim on one port and are told apart by the URL path. Starting a server per rollout
    would burn a port and a uvicorn task per problem for no benefit.
"""
from __future__ import annotations

import hashlib
import asyncio
import json
import logging
import contextvars
import os
from pathlib import Path
from typing import Any

from . import rollout as rollout_mod
from . import shim as shim_mod
from .config import Config
from .tokens import Trace

logger = logging.getLogger(__name__)

# The name a dataset row's `agent_name` column must carry for verl to route here.
AGENT_NAME = "lean_harness"

# Set by `rl.py` when it renders the verl job, read here. An env var rather than a verl config
# key because this package's config is not part of verl's schema and adding it there would
# make our config a fork of theirs.
ENV_CONFIG = "RLHEVO_CONFIG"
ENV_HARNESS = "RLHEVO_HARNESS"
ENV_EPOCH = "RLHEVO_EPOCH"
ENV_STEP_DIR = "RLHEVO_STEP_DIR"


# ===========================================================================
# THE PROCESS-WIDE SHIM
# ===========================================================================
class _ShimHost:
    """One shim + one uvicorn task per worker process. Started once, lazily, under a lock."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self.shim: shim_mod.Shim | None = None
        self.port: int | None = None
        self._server = None
        self._task = None

    async def ensure(self, *, agent_loop: Any, cfg: Config) -> shim_mod.Shim:
        async with self._lock:
            if self.shim is not None:
                return self.shim
            self.shim = _build_shim(agent_loop, cfg)
            self.port = _free_port()
            self._task = asyncio.create_task(self._serve(self.shim.app(), self.port))
            await _wait_until_listening(self.port)
            logger.info("rlhevo shim listening on 127.0.0.1:%d", self.port)
            return self.shim

    async def _serve(self, app, port: int) -> None:
        import uvicorn
        config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning",
                                # The agent holds a connection open for the whole generation,
                                # which for a 120k-token response is minutes. The default
                                # keep-alive would close it underneath a live rollout.
                                timeout_keep_alive=3600)
        self._server = uvicorn.Server(config)
        await self._server.serve()


_HOST = _ShimHost()


def _continuous_token_builder(agent_loop: Any) -> Any:
    """The builder `Trace` encodes with -- OURS, not the one verl resolved for this model.

    verl sets `AgentLoopBase.continuous_token_builder` in its `__init__`, and for Leanstral
    that value is wrong in two different ways:

      * it is None unless `data.continuous_token.enable` is set (`rl.render_config` now sets
        it, but a config written by hand may not);
      * even enabled, `mistral4` matches no registered family, so verl logs "falling back to
        the default ContinuousTokenBuilder" and hands back one that raises
        `suffix diff failed for roles: ['user']` on the first user turn -- which is the whole
        reason `mistral_token_builder` exists.

    Taking verl's builder here would also mean training on an encoding nothing has checked:
    `verify --parity` measures `MistralContinuousTokenBuilder`, so this is what makes the
    parity result a statement about the run. Anything that is NOT the generic base class is
    returned untouched, so a future verl that registers a Mistral family wins over us.
    """
    from verl.utils.tokenizer.continuous_token import ContinuousTokenBuilder

    from . import mistral_token_builder

    have = getattr(agent_loop, "continuous_token_builder", None)
    if have is not None and type(have) is not ContinuousTokenBuilder:
        return have
    print(f"[agent-loop] verl gave {type(have).__name__}; encoding with "
          f"MistralContinuousTokenBuilder", flush=True)
    return mistral_token_builder.build(
        agent_loop.tokenizer,
        chat_template_kwargs=getattr(agent_loop, "apply_chat_template_kwargs", None) or {})


def _build_shim(agent_loop: Any, cfg: Config) -> shim_mod.Shim:
    """Wire the shim to verl's token-in/token-out server and to the model's own tokenizer."""
    from . import mistral_tools

    tokenizer = agent_loop.tokenizer
    builder = _continuous_token_builder(agent_loop)

    async def generate(prompt_ids, params, request_id):
        out = await agent_loop.server_manager.generate(
            request_id=request_id, prompt_ids=prompt_ids, sampling_params=dict(params))
        _note_weights_version(getattr(out, "extra_fields", None))
        # verl returns a TokenOutput; `log_probs` is present only when the rollout config asks
        # for it. Absent is fine -- `Trace.emit` records 0.0 and the trainer recomputes -- but
        # present is better, because the behaviour policy's own logprobs are what an
        # importance ratio actually needs.
        return list(out.token_ids), (list(out.log_probs) if getattr(out, "log_probs", None)
                                     else None)

    return shim_mod.Shim(
        generate=generate,
        make_trace=lambda tools: Trace(builder=builder, tools=tools),
        decode=lambda ids: tokenizer.decode(ids, skip_special_tokens=False),
        model_id=cfg.policy.model_id,
        sampling={"temperature": cfg.policy.temperature},
        vllm_parser=mistral_tools.load_vllm_parser(tokenizer),
        max_response_tokens=cfg.rl.response_length,
        # The engine's total window, so a request can be bounded by what is LEFT of it. The
        # prompt grows every turn, so `response_length` alone is not a bound: on a late turn
        # the shim would ask for the full response budget on top of a prompt that already
        # fills most of the context, and vLLM rejects or clamps it.
        max_model_len=cfg.rl.max_model_len,
    )


def _free_port() -> int:
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


async def _wait_until_listening(port: int, *, timeout: float = 30.0) -> None:
    """Do not dispatch a rollout at a socket that is not open yet.

    Without this the first agent of the first step gets a connection refused, writes a
    well-formed `result.json` with nothing in it, and `runner.py`'s resume skips it forever --
    a false negative that is far worse than a crash because it never asks to be looked at.
    """
    import socket
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        with socket.socket() as s:
            s.settimeout(0.5)
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return
        await asyncio.sleep(0.2)
    raise RuntimeError(f"the shim did not start listening on 127.0.0.1:{port} within "
                       f"{timeout}s; no rollout can be dispatched")


# ===========================================================================
# THE CONCURRENCY CAP
# ===========================================================================
# verl has no knob for how many harness runs may be in flight. `rollout.agent.num_workers`
# counts Ray ACTORS, and each actor runs its whole shard of the batch as concurrent asyncio
# tasks -- so the real number is problems_per_step * rollouts_per_problem, 256 by default, not
# the 16 the yaml's comment implied. Each run holds a container with a Lean LSP at a measured
# 1.33 GB (harness_runner/keeper.sh) plus a core to make progress on.
#
# One semaphore per PROCESS, sized from config on first use. Per-process rather than global is
# the honest scope: Ray actors do not share memory, so a cross-actor limit would need a
# coordinator we do not have. With `agent.num_workers: 16` the effective cap is 16x this, which
# is why `rl.max_concurrent_rollouts` is set well below what the node's RAM allows and why the
# high-water mark is reported per step.
_ROLLOUT_SLOTS: "asyncio.Semaphore | None" = None
_ROLLOUT_INFLIGHT = 0
_ROLLOUT_HIGH_WATER = 0


def _slots(cfg: Config) -> "asyncio.Semaphore | None":
    global _ROLLOUT_SLOTS
    if _ROLLOUT_SLOTS is None:
        # `RLHEVO_ROLLOUT_SLOTS` is the PER-WORKER share that `rl.render_config` derived from
        # the config's TOTAL and verl's `agent.num_workers`. Preferring it is what makes
        # `rl.max_concurrent_rollouts` a total rather than a per-process value multiplied by a
        # worker count nobody chose -- see the note where it is written. The config value is the
        # fallback for a run whose env.sh predates this.
        env_slots = os.environ.get("RLHEVO_ROLLOUT_SLOTS")
        n = int(env_slots) if (env_slots or "").strip().isdigit() else int(
            getattr(cfg.rl, "max_concurrent_rollouts", 0) or 0)
        if n <= 0:
            return None
        _ROLLOUT_SLOTS = asyncio.Semaphore(n)
        logger.info("rollout concurrency capped at %d per worker process", n)
    return _ROLLOUT_SLOTS


class _Slot:
    """Hold one rollout slot, and record the high-water mark.

    The high-water mark is the point: a cap that is never reached costs nothing and a cap that
    is always saturated is the thing throttling the step. Without the number, raising or
    lowering it is guesswork.
    """

    def __init__(self, cfg: Config) -> None:
        self._sem = _slots(cfg)

    async def __aenter__(self) -> "None":
        global _ROLLOUT_INFLIGHT, _ROLLOUT_HIGH_WATER
        if self._sem is not None:
            await self._sem.acquire()
        _ROLLOUT_INFLIGHT += 1
        _ROLLOUT_HIGH_WATER = max(_ROLLOUT_HIGH_WATER, _ROLLOUT_INFLIGHT)

    async def __aexit__(self, *exc) -> None:
        global _ROLLOUT_INFLIGHT
        _ROLLOUT_INFLIGHT -= 1
        if self._sem is not None:
            self._sem.release()


def rollout_high_water() -> int:
    """The most concurrent rollouts this process has held. Reported in the step summary."""
    return _ROLLOUT_HIGH_WATER


# ===========================================================================
# THE AGENT LOOP
# ===========================================================================
def _load_agent_loop_base():
    """Imported lazily so this module is importable (and testable) without verl."""
    from verl.experimental.agent_loop.agent_loop import (AgentLoopBase, AgentLoopMetrics,
                                                         AgentLoopOutput, register)
    return AgentLoopBase, AgentLoopOutput, AgentLoopMetrics, register


class _StubMetrics:
    """Stand-in for verl's AgentLoopMetrics when verl is absent, so this module imports and the
    unit suite can construct an output object off-cluster."""

    def __init__(self, **kw) -> None:
        self.__dict__.update({"generate_sequences": 0.0, "tool_calls": 0.0,
                              "compute_score": 0.0, "num_preempted": -1, **kw})


try:                                                            # pragma: no cover - needs verl
    _Base, _Output, _Metrics, _register = _load_agent_loop_base()
except Exception:                                               # noqa: BLE001
    _Base, _Output, _register = object, None, (lambda name: (lambda cls: cls))
    _Metrics = _StubMetrics


@_register(AGENT_NAME)
class LeanHarnessAgentLoop(_Base):                              # type: ignore[misc]
    """One problem, one harness run, one exactly-tokenized trajectory."""

    async def run(self, sampling_params: dict[str, Any], **kwargs) -> Any:
        cfg = _config()
        uid = str(kwargs.get("uuid") or "")
        if not uid:
            raise RuntimeError("the dataset row has no `uuid`; a rollout that cannot be "
                               "attributed to a problem cannot be graded")

        # A unique token per ATTEMPT, not the rollout index. verl repeats each prompt
        # `rollout.n` times and does not tell the agent loop which repetition this is, and the
        # index is not needed here anyway: it is assigned once, deterministically, by
        # `scoring.combine_results`, which is the only place that can see all K of a problem's
        # attempts at once. What IS needed here is uniqueness -- of the shim route, of the
        # workspace tag and of the output directory -- and that is what this provides.
        attempt = _uuid4()
        _WEIGHTS_VERSION.set({"min_global_steps": None, "max_global_steps": None})

        shim = await _HOST.ensure(agent_loop=self, cfg=cfg)
        # verl's own sampling settings, which this loop used to accept and discard. Config's
        # control variables still win; see `Shim.adopt_trainer_sampling`.
        shim.adopt_trainer_sampling(sampling_params)
        key = shim_mod.session_key(uid, attempt)
        task = rollout_mod.Task(
            uuid=uid, domain=str(kwargs.get("domain") or ""),
            nl=str(kwargs.get("nl") or kwargs.get("problem") or ""),
            gold=str(kwargs.get("gold") or ""),
            source_file=str(kwargs.get("source_file") or ""))

        step_dir = Path(os.environ[ENV_STEP_DIR])
        epoch = int(os.environ.get(ENV_EPOCH, "0"))
        harness = Path(os.environ[ENV_HARNESS])
        # `step_dir` is the phase's step ROOT; rollout artifacts are named by attempt uuid,
        # so they are unique across steps and do not need the step number to disambiguate.
        directory = step_dir / "rollouts" / f"{uid}__{attempt}"
        api_base = f"http://127.0.0.1:{_HOST.port}/t/{uid}/{attempt}/v1"

        # The harness is a container with a Lean LSP; it blocks for minutes. Run it off the
        # event loop so the other rollouts on this worker keep making progress -- without
        # this, one worker would serialise its whole batch and the "concurrent" agent loop
        # would be a queue.
        # try/finally around the whole run: without it a failed or cancelled rollout leaks its
        # session, which holds up to ~123k token ids plus the mask and logprobs. Over an epoch
        # (20 steps x 256 rollouts) that is an unbounded leak in a long-lived Ray actor, and
        # nothing evicts it -- `first_seen`/`last_seen` are recorded and never read.
        try:
            async with _Slot(cfg):
                r = await asyncio.to_thread(
                    rollout_mod.run, cfg, tasks=[task], harness=harness, api_base=api_base,
                    directory=directory, run_id=_run_id(), epoch=epoch,
                    purpose=f"rl_{_short(uid)}", nonce=attempt,
                    rollouts_per_problem=1, workers=1,
                    timeout=int(kwargs.get("timeout") or cfg.evolution.overrides
                                .get("rollout", {}).get("timeout", 2700)),
                    extra_args=cfg.harness_extra_args)
        finally:
            session = shim.take(key)
        return self._to_output(session, task=task, rollouts=r, workspace_tag=r.tag,
                               directory=directory, cfg=cfg, attempt=attempt, kwargs=kwargs)

    # -- assembling the output ----------------------------------------------
    def _to_output(self, session, *, task, rollouts, workspace_tag, directory, cfg,
                   attempt, kwargs=None):
        if session is None:
            # The agent never reached the model: a container that died on startup, an MCP
            # handshake failure, an out-of-memory kill. There is no trajectory. It is still a
            # real, gradeable outcome (rung 0), so it must go BACK to verl rather than raise --
            # dropping it would take it out of the denominator, which is precisely the way a
            # policy learns that crashing is free.
            logger.warning("no shim session for %s/%s: the agent made no model call",
                           task.uuid, attempt)
            out = _empty_output()
            prompt_tokens, over_budget = 0, False
        else:
            out = session.trace.to_output().truncate_to(cfg.rl.response_length)
            # Both halves of the budget, not just the one verl truncates for us.
            #
            # THE PROMPT IS THE HARNESS, AND THE HARNESS IS WHAT EVOLUTION MUTATES.
            #     A child harness may add a tool or rewrite its system prompt, so this size is
            #     a property of the CANDIDATE, not a constant of the run. Measured at 15,774 -
            #     15,793 tokens for the seed harness (job 955706) against a budget that was
            #     8192 -- every rollout would have failed, and scored the bottom rung, which
            #     evolution would have read as "this harness is bad" rather than "this harness
            #     did not fit". That is a false fitness, which is the one output this design
            #     may not produce.
            #
            #     So the size is RECORDED for every rollout, fitting or not, and the step
            #     report carries the maximum. A budget that is about to be outgrown is then
            #     visible an epoch BEFORE it starts failing arms.
            prompt_tokens = len(out.prompt_ids)
            over_budget = prompt_tokens > cfg.rl.prompt_length
            out.check_prompt_fits(cfg.rl.prompt_length)

        extra = {
            "uuid": task.uuid,
            "attempt": attempt,
            "domain": task.domain,
            "workspace_tag": workspace_tag,
            "results_file": str(rollouts.raw),
            # Recorded, not derived. The reward manager must read the host verdict out of this
            # exact directory, and reconstructing the path from the tag would be a second copy
            # of `runner.prepare`'s layout that could drift from it. `--rollouts 1` means the
            # rollout component is always 1.
            "workspace": str(_workspace(cfg, workspace_tag, task.uuid)),
            "rollout_dir": str(directory),
            "runner_returncode": rollouts.returncode,
            "runner_seconds": rollouts.seconds,
            "truncated": out.truncated,
            "n_generations": out.n_generations,
            "n_trained_tokens": out.n_trained_tokens,
            "shim_errors": list(session.errors) if session else ["no model call was made"],
            # THE POLICY VERSION, WHICH verl READS BACK WITH NO DEFAULT.
            #     `trainer_base.py:1742` does `np.array([tag["min_global_steps"] ...], dtype=int)`,
            #     so a None here is a TypeError that kills the step -- and it does so in
            #     `_compute_metrics`, AFTER the optimizer has stepped and the checkpoint has been
            #     written, which is the most wasteful possible place to fail (job 955682).
            #
            #     A rollout that never called the model has no version of its own; it is
            #     attributed to the step that scheduled it, which is what `global_steps` in the
            #     batch's meta_info says. Under synchronous training every turn of a rollout is
            #     generated by the same weights, so min and max coincide.
            **_weights_version_tags(kwargs or {}),
            "prompt_tokens": prompt_tokens,
            "prompt_over_budget": over_budget,
        }
        # The tokens, on disk, beside the workspace they came from. This is what makes a step
        # auditable after the fact: the reward, the trajectory and the exact tokens are three
        # files in one directory rather than three systems that have to be joined.
        (directory / "trace.json").write_text(
            json.dumps(shim_mod.dump_session(session) if session else {"empty": True}))

        # `metrics` is a REQUIRED field of verl's AgentLoopOutput -- it has no default, in
        # every release from v0.6.0 to main. Omitting it raises
        # `pydantic.ValidationError: metrics Field required` on EVERY rollout of every step,
        # and no off-cluster test can catch it because nothing here constructs the real class.
        # All four of its fields default, so the only reason to pass values is that they are
        # genuinely useful: `generate_sequences` is the wall time verl reports per step.
        #
        # `response_logprobs` matters for a different reason. `Trace` records the BEHAVIOUR
        # policy's own logprobs with some care, and dropping them here made
        # `actor.use_rollout_log_probs: true` describe something the code did not do: the
        # importance ratio would be computed against logprobs recomputed AFTER an update, which
        # is a different distribution than the one that sampled.
        # THE BATCH HAS TO BE UNIFORM, because `use_rollout_log_probs` makes verl read
        # `rollout_log_probs` for EVERY sample:
        #
        #     KeyError: 'key "rollout_log_probs" not found in TensorDict with keys
        #               ['entropy', 'old_log_probs', 'response_mask', 'responses']'
        #
        # measured in job 955028, where 3 of 8 rollouts made no model call and returned None
        # while the other 5 carried real logprobs. A mixed batch is not representable.
        #
        # `or None` was WRONG for the opposite reason: the zero-fill is a non-empty list of
        # floats, so it is truthy, and verl received a full-length vector of zeros as though
        # the behaviour policy had really scored every token at p=1.
        # ALWAYS SENT. Withholding them is not the way to turn rollout correction off: verl
        # reads `rollout_log_probs` out of the batch elsewhere too, so a batch without the key
        # fails with `KeyError: 'rollout_log_probs'` (job 955391) rather than skipping the
        # feature. What gates the correction is `algorithm.rollout_correction`, which
        # `render_config` nulls when `rl.use_rollout_log_probs` is false.
        logprobs = out.response_logprobs if out.logprobs_are_real else None
        if logprobs is None and out.n_generations == 0:
            # A ROLLOUT THAT NEVER CALLED THE MODEL, and only that. Its response is the single
            # masked filler token from `_empty_output`, so this number is definitionally never
            # read: `response_mask` is 0 there, which zeroes it out of the loss and out of the
            # importance ratio alike. Supplying it keeps the sample in the batch -- the whole
            # point of not dropping a crashed rollout -- without inventing a behaviour-policy
            # score for a token any policy actually emitted.
            #
            # Deliberately NOT a general fallback: a rollout that DID call the model and still
            # came back without logprobs is a real fault (the server was asked for them via
            # `calculate_log_probs`), and it must keep failing loudly rather than train against
            # a zero vector.
            logprobs = [0.0] * len(out.response_mask)

        return _Output(prompt_ids=out.prompt_ids, response_ids=out.response_ids,
                       response_mask=out.response_mask,
                       response_logprobs=logprobs,
                       num_turns=out.n_generations,
                       metrics=_Metrics(generate_sequences=float(rollouts.seconds or 0.0)),
                       extra_fields=extra)


def _short(uid: str) -> str:
    """Eight hex characters standing for a problem uuid, for use inside a workspace tag.

    NEVER a truncation of the uuid itself. `uid[:24]` cut
        dataset_mathlib_Computability_005677
    to
        dataset_mathlib_Computab
    -- a real identifier chopped mid-word. With a container the agent never sees the tag, but
    under `local_execution` there is no `/work` mount, so AGENT_WORK is the raw host path and
    the harness (correctly refusing to state a path that does not exist) shows the agent the
    whole thing. Measured, job 956725: the model read the truncated component as a typo and
    "corrected" it back to `...Computability...`, spent all 90 turns hunting for problem.txt,
    created a phantom workspace directory with `bash` while guessing, and wrote no answer at
    all -- 10 of 10 finished rollouts `rejected_because: "no answer written"`, 0 compiles.

    A hash cannot be mistaken for something to fix, and the uuid is still present in full as
    the workspace's own subdirectory, which is what `runner.py` and the grader key on.
    """
    return hashlib.sha1(uid.encode("utf-8", "replace")).hexdigest()[:8]

def _workspace(cfg, tag: str, uid: str) -> Path:
    """Where `runner.prepare` put this rollout: `$AGENT_WS_ROOT/<tag>/rollout1/<uuid>`.

    The directory component is `rollout1`, NOT `1`. `runner.prepare` writes
    `WS_ROOT/<tag>/f"rollout{rollout}"` (runner.py:98, and the same spelling at runner.py:575
    and hevo/regrade.py:252's `workspace_path`); this was the one divergent copy, and it
    dropped the prefix.

    That single token zeroed the ENTIRE reward signal, silently. Measured, step_0001 of the
    ClusterA run: 16 of 16 rollouts came back `host_graded: false` with "workspace does not exist
    -- the problem was never run, or the workspace tree was purged", every score `no_answer`,
    every reward exactly 0.0 -- while `raw_rollouts.jsonl` held 3.2 MB of real trajectories
    that had run for 1014-1570 s and used all 90 turns. Because every group scored the same,
    GRPO's within-group std was 0, so every advantage was 0 and the adapter trained on
    nothing, checkpointing normally and reporting a plausible "mean reward 0.0" that reads as
    "the model is bad" rather than "the grader looked in the wrong directory".

    `rollout1` is fixed rather than parameterised because the RL path runs exactly one agent
    per tag (`rollouts_per_problem=1` at the `rollout.run` call above); the group's other
    samples are separate tags, not separate rollout indices.
    """
    root = Path(os.environ.get("AGENT_WS_ROOT") or cfg.paths.workspace_root)
    return root / tag / "rollout1" / uid


def _uuid4() -> str:
    import uuid as _u
    return _u.uuid4().hex[:10]


# WHICH POLICY VERSION GENERATED THIS ROLLOUT.
#
# verl stamps it on every generation (`workers/rollout/llm_server.py:284`):
#     output.extra_fields.setdefault("min_global_steps", global_steps)
# and then REQUIRES it back, with no default, when it computes staleness metrics
# (`trainer/ppo/v1/trainer_base.py:1742`):
#     np.array([tag["min_global_steps"] for tag in batch.tags], dtype=int)
#
# This loop built its own `extra_fields` from scratch and never carried the value over, so the
# tag was None and the whole step died AFTER training and checkpointing had already succeeded:
#     TypeError: int() argument must be ... not 'NoneType'      (job 955682)
#
# A ContextVar rather than an attribute: one shim serves every concurrent rollout in the
# worker, so `generate` cannot know which rollout it is running for -- but it IS awaited inside
# that rollout's own task, and a task sees the context its coroutine set. Per-rollout by
# construction, with no plumbing through the shim's API.
_WEIGHTS_VERSION: contextvars.ContextVar[dict] = contextvars.ContextVar("rlhevo_weights_version")


def _note_weights_version(extra_fields) -> None:
    """Record the min/max policy version seen by one generation of the current rollout."""
    try:
        box = _WEIGHTS_VERSION.get()
    except LookupError:
        return
    if not isinstance(extra_fields, dict):
        return
    for key, agg in (("min_global_steps", min), ("max_global_steps", max)):
        v = extra_fields.get(key, extra_fields.get("global_steps"))
        if v is None:
            continue
        cur = box.get(key)
        box[key] = int(v) if cur is None else agg(cur, int(v))


def _weights_version_tags(kwargs: dict) -> dict:
    """`{min_global_steps, max_global_steps}` for this rollout, never None.

    Filled from what the rollout engine actually stamped on each generation; falls back to the
    step that scheduled the rollout, which is the right attribution for one that never reached
    the model at all.
    """
    try:
        box = dict(_WEIGHTS_VERSION.get())
    except LookupError:
        box = {}
    fallback = kwargs.get("global_steps")
    if fallback is None:
        fallback = 0
    return {"min_global_steps": int(box.get("min_global_steps") or fallback),
            "max_global_steps": int(box.get("max_global_steps") or fallback)}


def _empty_output(prompt_ids: list[int] | None = None):
    """A rollout that produced nothing, in a shape verl can still put a reward on.

    ONE MASKED TOKEN, NOT ZERO TOKENS. A genuinely empty response is not representable:
    `agent_loop.py:146` does

        rm_scores = torch.zeros_like(output["response_mask"]); rm_scores[-1] = reward_score

    so a zero-length mask makes that an `IndexError: index -1 is out of bounds for dimension
    0 with size 0` -- which does not fail one rollout, it kills the whole STEP, and then
    `Sync replay buffer selected terminal groups with no materializable trajectories`. Job
    955003 died this way on the tiny fixture, and in production ANY rollout whose container
    dies would do the same.

    The token carries `response_mask = 0`, so it contributes NO gradient: the loss is masked
    over it and the policy is never trained on a token it did not emit. What the sample does
    keep is its place in the batch, which is the whole point -- see the caller. A crashed
    rollout scores the bottom rung and STAYS IN THE GRPO GROUP, shifting the group baseline
    exactly as a real failure should. Dropping it is how a policy learns that crashing is free.
    """
    from .tokens import TraceOutput
    # WHICH token id is irrelevant -- it is masked out of the loss, out of the logprob gather
    # and out of `n_trained_tokens`. 0 is used rather than EOS deliberately: EOS is a token
    # the policy can actually emit, so an EOS that appeared only on failed rollouts would be
    # a feature the reward correlates with. This one is never sampled.
    # THE PROMPT MUST BE NON-EMPTY TOO, for the same reason the response is.
    #     `engine_workers.py:706` asserts it while computing sequence offsets:
    #         AssertionError: seq_offset - resp_len - 1 assumes prompt_len > 0. Got tensor([0])
    #     which fails the whole `update_actor` call, not just this sample (job 955402). The
    #     first version of this fix gave the response a token and left the prompt at [], so it
    #     traded a crash in `as_dict` for a crash one stage later.
    #
    #     The CONTENT is irrelevant and is deliberately not reconstructed: the response mask is
    #     0, so no loss, no advantage and no logprob is computed over this sequence, and
    #     nothing attends to the prompt on a sample that trains on nothing. Rebuilding the real
    #     prompt would need a tokenizer and a builder that only exist inside a shim session --
    #     which, by definition, this rollout never opened.
    return TraceOutput(prompt_ids=list(prompt_ids or [0]), response_ids=[0],
                       response_mask=[0], response_logprobs=[0.0],
                       n_generations=0, truncated="the agent made no model call")


_CFG: Config | None = None


def _config() -> Config:
    """This package's config, loaded once per worker process from `$RLHEVO_CONFIG`."""
    global _CFG
    if _CFG is None:
        _CFG = Config.load(os.environ[ENV_CONFIG])
    return _CFG


def _run_id() -> str:
    return os.environ.get("RLHEVO_RUN_ID", "rl")
