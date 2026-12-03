#!/usr/bin/env python3
"""Stubs that reach verl's actor step without paying for rollouts or grading.

WHY THIS FILE EXISTS
    `update_actor` is the LAST thing in a training step and the most expensive thing to
    reach. Jobs 958394 and 958695 each spent ~4 h generating and grading 256 real rollouts
    and then died in the actor step -- once in an FSDP all-gather, once in a CUDA OOM inside
    the MoE backward. Every retry pays the full 4 h before it can even ask the question.

    And the question is SHAPE- AND MEMORY-DEPENDENT, NOT CONTENT-DEPENDENT. The allocation
    that failed was a 2.07 GiB `grouped_mm` activation; it does not care whether the tokens
    are Lean or noise. So random ids at the real lengths test exactly the same thing.

WHAT IS STUBBED AND WHAT IS NOT
    stubbed   the harness, the shim, the Lean LSP, the MCP server, `lean_interact`, BEq+,
              and the outcome->scalar map: this file invents token ids and reward scalars.
    REAL      the epoch's own `verl.yaml`, the model, FSDP2 sharding and offload, the vLLM
              engine and its KV cache reservation, the FSDP->vLLM weight sync, the
              wake_up/sleep cycle, `_step_once`, `update_actor`, and the checkpoint write.

    That split is deliberate: everything on the REAL side is what has never completed once,
    and everything on the stubbed side is what costs four hours.

SHAPES ARE THE WHOLE POINT
    A probe that shrinks the sequence length passes for the wrong reason. The lengths here
    default to the ones MEASURED in job 958695's own rollouts (`prompt_tokens_max` 15,303,
    median context 30,556, `mean_trained_tokens` 4,228) and can be pushed to the config's
    worst case with `RLHEVO_PROBE_WORST_CASE=1`, which is what actually stresses the
    backward.
"""
from __future__ import annotations

import logging
import os
import random
from typing import Any

logger = logging.getLogger(__name__)

# The name a dataset row's `agent_name` column must carry for verl to route here. Distinct
# from `agent_loop.AGENT_NAME` so a probe agent.yaml and a production one cannot be confused:
# routing is by name, and a silent fallback to the real loop would spend four hours proving
# nothing.
AGENT_NAME = "lean_harness_probe"

# Measured on job 958695. Env vars rather than config keys because this is a probe and its
# knobs must not become part of the production schema.
ENV_PROMPT_LEN = "RLHEVO_PROBE_PROMPT_LEN"
ENV_RESPONSE_LEN = "RLHEVO_PROBE_RESPONSE_LEN"
ENV_TURNS = "RLHEVO_PROBE_TURNS"
ENV_TRAINED_FRAC = "RLHEVO_PROBE_TRAINED_FRAC"
ENV_WORST_CASE = "RLHEVO_PROBE_WORST_CASE"
ENV_SEED = "RLHEVO_PROBE_SEED"
ENV_VOCAB = "RLHEVO_PROBE_VOCAB"

# `RESPONSE_LEN` IS THE WHOLE RESPONSE, NOT THE TRAINED PART. verl's sequence is
# prompt_ids + response_ids, and response_ids carries every tool result too -- those are the
# mask-0 tokens. The forward and the backward see all of them, so the memory question is
# about this number, while `mean_trained_tokens` (4,228 in job 958695) is about the masked-in
# quarter of it. Conflating the two shrinks the probe's sequence 4x and it passes for the
# wrong reason.
_DEFAULT_PROMPT = 15303          # 958695 prompt_tokens_max
_DEFAULT_RESPONSE = 16856        # -> 32,159 total, vs 958695's 30,556 median context
_DEFAULT_TURNS = 43              # 958695 median session steps
_DEFAULT_TRAINED_FRAC = 0.25     # 4,214 of 16,856; 958695 measured mean_trained 4,228
_WORST_PROMPT = 32768            # data.max_prompt_length
_WORST_RESPONSE = 114688         # data.max_response_length -- their sum is the config cap


def _int_env(name: str, default: int) -> int:
    raw = (os.environ.get(name) or "").strip()
    return int(raw) if raw.isdigit() and int(raw) > 0 else default


def _float_env(name: str, default: float) -> float:
    try:
        v = float((os.environ.get(name) or "").strip())
    except ValueError:
        return default
    return v if 0.0 < v <= 1.0 else default


def shapes() -> tuple[int, int, int]:
    """(prompt_len, response_len, turns) for this probe run.

    Worst case is opt-in rather than the default: at 32,768 + 114,688 a single sequence is
    over 20x the measured median, so a run that OOMs there has not shown that the REAL
    workload OOMs. Both numbers are worth having, which is why this is a switch and not a
    choice baked into the file.
    """
    worst = (os.environ.get(ENV_WORST_CASE) or "").strip() in ("1", "true", "yes")
    p = _int_env(ENV_PROMPT_LEN, _WORST_PROMPT if worst else _DEFAULT_PROMPT)
    r = _int_env(ENV_RESPONSE_LEN, _WORST_RESPONSE if worst else _DEFAULT_RESPONSE)
    t = _int_env(ENV_TURNS, _DEFAULT_TURNS)
    return p, r, t


# ===========================================================================
# THE STUB AGENT LOOP
# ===========================================================================
def _load_agent_loop_base():
    """Imported lazily so this module is importable (and testable) without verl."""
    from verl.experimental.agent_loop.agent_loop import (AgentLoopBase, AgentLoopMetrics,
                                                         AgentLoopOutput, register)
    return AgentLoopBase, AgentLoopOutput, AgentLoopMetrics, register


class _StubMetrics:
    """Stand-in for verl's AgentLoopMetrics when verl is absent."""

    def __init__(self, **kw) -> None:
        self.__dict__.update({"generate_sequences": 0.0, "tool_calls": 0.0,
                              "compute_score": 0.0, "num_preempted": -1, **kw})


try:                                                            # pragma: no cover - needs verl
    _Base, _Output, _Metrics, _register = _load_agent_loop_base()
except Exception:                                               # noqa: BLE001
    _Base, _Output, _register = object, None, (lambda name: (lambda cls: cls))
    _Metrics = _StubMetrics


def synthetic_rollout(uid: str, vocab: int) -> dict[str, Any]:
    """Random ids at the measured shapes, with an HONEST response mask.

    The mask matters as much as the length. `response_mask` is 1 on model-generated tokens
    and 0 on everything the environment supplied, and it is what zeroes environment tokens
    out of the loss and out of the importance ratio. A probe that masked everything in would
    put ~7x more tokens through the backward than a real step does and would OOM where the
    real thing fits; a probe that masked everything out would compute no gradient at all and
    would pass having tested nothing. So the turn structure is reproduced: `turns` blocks,
    each an environment observation (mask 0) followed by a model reply (mask 1).
    """
    prompt_len, response_len, turns = shapes()
    frac = _float_env(ENV_TRAINED_FRAC, _DEFAULT_TRAINED_FRAC)
    rng = random.Random(f"{os.environ.get(ENV_SEED, '0')}:{uid}")
    lo, hi = 3, max(4, vocab - 1)

    prompt_ids = [rng.randint(lo, hi) for _ in range(prompt_len)]

    # `turns` (observation, reply) pairs summing to EXACTLY response_len, so the total
    # sequence is prompt_len + response_len and the worst case lands on verl's cap rather
    # than sailing past it. The per-turn split is integer arithmetic with the remainder given
    # to the last turn: dropping it would leave the sequence short of the length being tested.
    turns = max(turns, 1)
    per_turn = max(2, response_len // turns)
    reply_per_turn = max(1, int(round(per_turn * frac)))
    obs_per_turn = max(1, per_turn - reply_per_turn)

    response_ids: list[int] = []
    response_mask: list[int] = []
    for i in range(turns):
        room = response_len - len(response_mask)
        if room <= 0:
            break
        obs, reply = obs_per_turn, reply_per_turn
        if i == turns - 1:                    # the remainder rides on the final turn
            obs = max(0, room - reply)
            reply = room - obs
        obs, reply = min(obs, room), min(reply, max(0, room - min(obs, room)))
        response_ids.extend(rng.randint(lo, hi) for _ in range(obs))
        response_mask.extend([0] * obs)
        response_ids.extend(rng.randint(lo, hi) for _ in range(reply))
        response_mask.extend([1] * reply)

    return {"prompt_ids": prompt_ids, "response_ids": response_ids,
            "response_mask": response_mask, "num_turns": turns}


@_register(AGENT_NAME)
class ProbeAgentLoop(_Base):                                    # type: ignore[misc]
    """Random ids at the measured shapes. Touches no harness, no shim, no Lean, no vLLM."""

    async def run(self, sampling_params: dict[str, Any], **kwargs) -> Any:
        uid = str(kwargs.get("uuid") or kwargs.get("index") or "probe")
        vocab = _int_env(ENV_VOCAB, 0) or getattr(
            getattr(self, "tokenizer", None), "vocab_size", 0) or 131072
        r = synthetic_rollout(uid, vocab)

        # `rollout_log_probs` is NOT optional. verl reads it out of the batch in places other
        # than the loss, so omitting the key raises `KeyError: 'rollout_log_probs'` (job
        # 955391) rather than skipping the feature -- the same trap `agent_loop.py` documents.
        # Zeros are honest here in a way they would not be in production: no policy generated
        # these ids, and `algorithm.rollout_correction` is nulled for the probe.
        logprobs = [0.0] * len(r["response_mask"])

        # `min_global_steps`/`max_global_steps` ARE NOT OPTIONAL, and omitting them fails in
        # the worst possible place. `trainer_base.py:1742` does
        # `np.array([tag["min_global_steps"] for tag in batch.tags], dtype=int)` with NO
        # default, so a missing key is a TypeError inside `_compute_metrics` -- which runs
        # AFTER the optimizer has stepped and the checkpoint has been written (job 955682).
        # A probe that skipped these would have reached `update_actor`, done the one thing it
        # exists to test, and then thrown the verdict away. Synthetic rollouts never reached
        # the engine, so both are the step that scheduled them, exactly as production
        # attributes a rollout that never called the model.
        gstep = int(kwargs.get("global_steps") or 0)

        return _Output(prompt_ids=r["prompt_ids"], response_ids=r["response_ids"],
                       response_mask=r["response_mask"], response_logprobs=logprobs,
                       num_turns=r["num_turns"],
                       metrics=_Metrics(generate_sequences=0.0),
                       extra_fields={"uuid": uid, "probe": True,
                                     "min_global_steps": gstep,
                                     "max_global_steps": gstep})


# ===========================================================================
# THE STUB REWARD MANAGER
# ===========================================================================
class ProbeRewardManager:
    """Random scalars. No Lean, no BEq+, no `lean_interact`.

    TWO ENTRY POINTS, AND THE ONE THAT ACTUALLY FIRES IS `run_single`.
        verl's documented `AbstractRewardManager` contract is `__call__(data, return_dict)`,
        and that is what `cluster/check_verl_api.py` confirms. It is NOT the live path here.
        `trainer.use_v1` is true, and the v1 trainer drives rewards through
        `verl.experimental.reward_loop.reward_loop.RewardLoopWorker.compute_score`, which
        calls **`await manager.run_single(one_row_slice)`**. A manager with only `__call__`
        raises `AttributeError: object has no attribute 'run_single'` once per rollout --
        measured, jobs 959799/959800, after the 222 GB checkpoint had already loaded.
        `rlhevo/reward_manager.py` implements both for exactly this reason; so does this stub.

    RANDOM, NOT CONSTANT. A constant reward gives every GRPO group zero advantage, verl's
    `norm_adv_by_std_in_grpo`/`filter_zero_variance_groups` path then has nothing to
    normalise, and the backward can be skipped or degenerate -- a probe that "passes" without
    ever computing a gradient. Uniform noise guarantees non-zero within-group variance, which
    is the condition the real step needs and the one worth testing.
    """

    def __init__(self, tokenizer: Any = None, num_examine: int = 0,
                 compute_score: Any = None, **kwargs: Any) -> None:
        self.tokenizer = tokenizer
        self.num_examine = num_examine
        self._rng = random.Random(_int_env(ENV_SEED, 0))
        self._n_single = 0

    async def run_single(self, data) -> dict:
        """THE LIVE PATH under `trainer.use_v1`. One rollout in, one scalar out.

        No barrier and no batching, unlike the real manager: that machinery exists because
        the semantic grade needs one Mathlib REPL per node over a whole step, and there is no
        grading here to batch. Returning immediately is also what makes the probe cheap --
        the real manager would park this caller until all 256 rollouts arrived.
        """
        r = self._rng.uniform(0.0, 1.0)
        self._n_single += 1
        if self._n_single % 64 == 0:
            print(f"[probe-reward] run_single x{self._n_single}, latest {r:.4f}", flush=True)
        return {"reward_score": float(r), "reward_extra_info": {"probe": True}}

    def __call__(self, data, return_dict: bool = False):
        import torch

        resp_len = data.batch["responses"].shape[-1]
        scores = torch.zeros_like(data.batch["responses"], dtype=torch.float32)

        # The scalar goes on the LAST VALID token of each response, which is where verl's own
        # managers put it: `attention_mask` past the prompt is the response's validity, and a
        # reward parked at a padded index is silently dropped from the advantage.
        prompt_len = data.batch["prompts"].shape[-1]
        valid = data.batch["attention_mask"][:, prompt_len:].sum(dim=-1)
        rewards = []
        for i in range(len(data)):
            r = self._rng.uniform(0.0, 1.0)
            rewards.append(r)
            idx = int(valid[i].item()) - 1
            if idx >= 0:
                scores[i, min(idx, resp_len - 1)] = r

        mean = sum(rewards) / max(len(rewards), 1)
        logger.info("probe reward: n=%d mean=%.4f min=%.4f max=%.4f",
                    len(rewards), mean, min(rewards, default=0.0), max(rewards, default=0.0))
        print(f"[probe-reward] n={len(rewards)} mean={mean:.4f} "
              f"min={min(rewards, default=0.0):.4f} max={max(rewards, default=0.0):.4f}",
              flush=True)

        if return_dict:
            return {"reward_tensor": scores, "reward_extra_info": {}}
        return scores
