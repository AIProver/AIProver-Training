#!/usr/bin/env python3
"""The RL phase: phi frozen, theta moves. One verl run per epoch.

    harness  the epoch's incumbent, frozen for the whole phase
    tasks    sampled from `rl_train`, disjoint from what the harness is scored on
    out      a LoRA adapter, and a per-step record of what the batch actually scored

WHAT THIS MODULE OWNS
    Writing the dataset, rendering verl's config, launching the job, and reading the result.
    It owns no RL: the loss, the advantage, the weight sync, the rollout servers and the
    checkpointing are verl's, which is the entire reason for using verl.

WHAT verl IS TOLD, AND WHY EACH OF THE UNOBVIOUS ONES

    rollout.mode=async                  agent loops require it; it is also what runs the
                                        rollout servers as real vLLM OpenAI servers
    agent.agent_loop_config_path        registers `lean_harness` (our AgentLoop)
    data.return_raw_chat=True           required by the agent loop path
    actor.use_rollout_log_probs=True    train against the BEHAVIOUR policy's own logprobs.
                                        Recomputing them after an update measures a different
                                        distribution than the one that sampled.
    model.lora_rank / lora_alpha        LoRA, since a full fine-tune of a model this size does
                                        not fit the allocation
    rollout.layered_summon=True         gather FSDP shards per LAYER when syncing the adapter
                                        to vLLM. At this size the all-at-once path peaks over
                                        device memory.
    reward.reward_manager.source=importlib   our `LeanRewardManager`, which grades the batch
                                        with Lean (see `reward_manager.py`)
    algorithm.adv_estimator=grpo        no critic. At this model size a critic is a second
                                        119B model, which is not affordable and not needed.

THE ENVIRONMENT THE AGENT LOOP READS
    verl's config schema is verl's. Rather than fork it to carry this package's settings, the
    four things the agent loop needs are passed as environment variables and named in one
    place (`agent_loop.ENV_*`): the config path, the harness, the epoch, and the step
    directory.
"""
from __future__ import annotations

import json
import os
import random
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from . import agent_loop as al
from . import rollout as rollout_mod
from .config import Config, resolved_yaml
from .rollout import Task, load_tasks

PKG = Path(__file__).resolve().parents[1]
VERL_CONFIG = PKG / "verl_config"


class RLError(RuntimeError):
    pass


@dataclass(frozen=True)
class RLResult:
    """What an RL phase produced. `adapter` is what the next phase serves."""

    adapter: Path | None
    steps: int
    policy_id: str
    run_dir: Path
    metrics: dict

    @property
    def moved(self) -> bool:
        """Did the policy actually change? A phase that trained zero steps did not."""
        return self.adapter is not None and self.steps > 0


# ===========================================================================
# THE DATASET
# ===========================================================================
def sample_problems(cfg: Config, uuids: list[str], *, epoch: int, n: int) -> list[str]:
    """`n` problems from `rl_train`, EQUALLY many per domain, seeded by epoch.

    Seeded rather than random: a resumed phase that redrew its problems would train on a
    different sample than the one its already-finished steps used, and the epoch's record
    would describe neither.

    EQUAL PER DOMAIN, NOT UNIFORM.
        The corpus is 10,151 / 5,911 / 2,695, and `splits.cut` stratifies PROPORTIONALLY, so
        a uniform draw from `rl_train` is ~54/32/14 in expectation -- and only in
        expectation. At this batch size that is a few number-theory problems per step and a
        mix that moves every step, so what the gradient is averaged over changes with it.
        Harness evolution has always drawn its 300 as `per_domain: 100` from each of the
        three, and matching that here is what makes a fitness change and a reward change
        comparable: both levers now see the same domain balance.

        Seeded PER DOMAIN, the convention `splits.cut` and `hevo/dataset.py` both use, so
        adding or reordering a domain does not reshuffle the ones that did not change.

    A domain short of its quota does not silently shrink the batch: the shortfall is
    redistributed over the domains that can still supply problems, so the step keeps its
    size and the substitution is reported rather than inferred.
    """
    pool = sorted(uuids)
    if n >= len(pool):
        return pool

    by_domain = _by_domain(cfg, pool)
    if not by_domain:
        # No domain map -- a hand-written pool, or a corpus without labels. Uniform is the
        # honest fallback, and it says so rather than pretending the batch is balanced.
        print("[rl] no domain map for the RL pool; sampling uniformly", flush=True)
        return sorted(random.Random(f"{cfg.splits.seed}:rl:{epoch}").sample(pool, n))

    quota = _allocate_equally(n, {d: len(v) for d, v in by_domain.items()})
    picked: list[str] = []
    for domain in sorted(by_domain):
        ids = sorted(by_domain[domain])
        k = min(quota.get(domain, 0), len(ids))
        rng = random.Random(f"{cfg.splits.seed}:rl:{epoch}:{domain}")
        picked.extend(rng.sample(ids, k))
    return sorted(picked)


def _by_domain(cfg: Config, pool: list[str]) -> dict[str, list[str]]:
    """`domain -> uuids`, for the pool actually being sampled."""
    try:
        from . import splits as splits_mod
        domain_of = splits_mod.load(cfg).domain_of
    except Exception:                                           # noqa: BLE001
        return {}
    out: dict[str, list[str]] = {}
    for u in pool:
        d = domain_of.get(u)
        if d:
            out.setdefault(d, []).append(u)
    return out


def _allocate_equally(n: int, sizes: dict[str, int]) -> dict[str, int]:
    """Split `n` as evenly as possible, giving the remainder to the LARGEST pools.

    Even division rarely divides: 32 over three domains is 11/11/10, and which domain is
    short has to be decided somehow. The largest pool absorbs it, because that is the one
    where one problem more or less changes the sample least.
    """
    names = sorted(sizes, key=lambda d: (-sizes[d], d))
    if not names:
        return {}
    out = {d: 0 for d in names}
    remaining = n
    # Round-robin rather than n // k, so a domain that runs out hands its share back instead
    # of shrinking the batch.
    while remaining > 0:
        progressed = False
        for d in names:
            if remaining == 0:
                break
            if out[d] < sizes[d]:
                out[d] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            break
    return out


def write_dataset(cfg: Config, tasks: list[Task], out: Path) -> Path:
    """The parquet verl reads. One row per PROBLEM; verl repeats each `rollout.n` times.

    `prompt` is required by `RLHFDataset` and is deliberately a stub: the real prompt is built
    inside the container by the harness, from `problem.txt`, using whatever system prompt the
    current harness decides on. Putting a prompt here would be a SECOND prompt definition
    competing with the one being evolved -- and the evolved one is the experiment.

    Every other column is passed through to `AgentLoop.run(**kwargs)` verbatim, which is how
    the loop learns which problem it is running.
    """
    try:
        import pandas as pd
    except ImportError as e:                                    # pragma: no cover
        raise RLError("pandas is required to write verl's dataset parquet") from e

    rows = [{
        "uuid": t.uuid,
        "domain": t.domain,
        "nl": t.nl,
        "gold": t.gold,
        "source_file": t.source_file,
        "agent_name": al.AGENT_NAME,
        "data_source": "locolib",
        # Present because RLHFDataset requires the column, and unused: see above.
        "prompt": [{"role": "user", "content": t.uuid}],
        # verl's reward managers read `reward_model.ground_truth`. Ours does not -- the ground
        # truth is Lean, held in the gold file the semantic grader reads -- but the key must
        # exist or the default managers raise on a batch they were never meant to see.
        "reward_model": {"style": "rule", "ground_truth": ""},
        "extra_info": {"uuid": t.uuid, "domain": t.domain},
    } for t in tasks]
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(out)
    return out


def write_task_index(tasks: list[Task], out: Path) -> Path:
    """uuid -> the ENGLISH, for the faithfulness term. Read by the reward manager."""
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(
        {"uuid": t.uuid, "input_nl-thm-proof-pair": t.nl, "domain": t.domain}) + "\n"
        for t in tasks))
    return out


def write_gold(tasks: list[Task], out: Path) -> Path:
    """The gold the semantic grader reads, OUTSIDE anything the agent can see."""
    # 0400 and RE-ENTRANT. A resumed phase must be able to rewrite its own gold file; the
    # previous version chmod'ed after writing and then could not reopen it, so the first resume
    # of any interrupted epoch died with PermissionError before doing any work.
    return rollout_mod.write_readonly(
        out, lambda f: f.write_text("".join(json.dumps(t.gold_row()) + "\n" for t in tasks)),
        mode=0o400)


# ===========================================================================
# THE VERL CONFIG
# ===========================================================================
def _assert_adapter_matches(cfg: Config, adapter: Path) -> None:
    """An adopted adapter must target the SAME modules this config asks for.

    PEFT reads `target_modules`, `r` and `lora_alpha` from the adapter's OWN
    `adapter_config.json`, not from ours. So handing `lora_adapter_path` an adapter that was
    trained with a different target set does not merge the two ideas -- the ADAPTER WINS, and
    `config.yaml` quietly describes something that is not happening.

    That is not hypothetical here. Semantic-alignment SFT (`train_sam`) trains
        q_a_proj, q_b_proj, kv_a_proj_with_mqa, kv_b_proj, o_proj
    while this loop's RL adapter is a strict SUPERSET, adding
        shared_experts.{gate,up,down}_proj
    Continuing an SFT adapter would therefore have silently dropped the shared experts from
    the trainable set for the whole run, with no error and a config that says otherwise.

    THE RIGHT WAY TO BUILD ON SFT IS TO MERGE IT INTO THE BASE, not to continue its adapter:
    then RL starts from the improved weights with its own target set, and the two runs
    ("off-the-shelf" vs "SAM-tuned") differ in `policy.path` and nothing else, which is what
    makes them comparable.
    """
    import json as _json

    meta = adapter / "adapter_config.json"
    if not meta.is_file():
        return                      # verl will fail loudly on its own; nothing to compare
    try:
        got = _json.loads(meta.read_text()).get("target_modules")
    except Exception:               # noqa: BLE001 -- a malformed file is verl's to report
        return
    if got is None:
        return
    want = cfg.policy.lora_target_modules
    same = (got == want) or (isinstance(got, list) and isinstance(want, list)
                             and sorted(got) == sorted(want))
    if not same:
        raise RLError(
            f"the adapter at {adapter} targets {got!r}, but this config asks for {want!r}.\n"
            f"PEFT takes the target set from the ADAPTER, so continuing this one would train "
            f"a different parameter set than config.yaml describes -- silently.\n"
            f"If this is an SFT adapter you want to build on, MERGE it into the base and "
            f"point `policy.path` at the merged checkpoint instead.")


def render_config(cfg: Config, *, epoch: int, run_dir: Path, dataset: Path,
                  hevo_config: Path, adapter_in: Path | None) -> Path:
    """This epoch's verl overlay, on top of `verl_config/grpo.yaml`.

    Overlaid rather than constructed, for the same reason the harness-evolution config is:
    that file is the documented, reviewable statement of how RL is configured here, and
    building one from scratch in Python would freeze today's key set into this function.
    """
    base = VERL_CONFIG / "grpo.yaml"
    if not base.is_file():
        raise RLError(f"no base verl config at {base}")
    doc = yaml.safe_load(base.read_text()) or {}

    total_steps = cfg.rl.steps_per_epoch
    arr = doc.setdefault("actor_rollout_ref", {})
    arr.setdefault("model", {}).update({
        # OFF unless a cluster says otherwise. `use_shm` copies the whole checkpoint into
        # /dev/shm to make repeated loads cheap -- but the policy is 222 GB and /dev/shm is
        # 119 GB on a ClusterA GH200 node, so the copy cannot succeed. It was measured failing
        # on a real compute node. A slower load from Lustre, once per reservation, beats a
        # guaranteed crash.
        "use_shm": bool(cfg.rl.cluster.get("use_shm", False)),
        "path": str(cfg.policy.path),
        "lora_rank": cfg.policy.lora_rank,
        "lora_alpha": cfg.policy.lora_alpha,
        "target_modules": cfg.policy.lora_target_modules,
    })
    if adapter_in is not None:
        # Multi-stage training: epoch e starts from epoch e-1's adapter rather than from a
        # fresh one. Without this every epoch would restart the policy from the base model and
        # the interleaving would measure nothing cumulative.
        _assert_adapter_matches(cfg, adapter_in)
        arr["model"]["lora_adapter_path"] = str(adapter_in)
    # THE DTYPE THE WEIGHTS ARE HELD IN, and it decides whether this fits in RAM at all.
    #     verl's `engine/fsdp.yaml` defaults `model_dtype: fp32` and
    #     `transformer_impl.py:239` honours it -- the "force fp32 for training" branch only
    #     runs when it is None. With `use_kl_loss: true`, `need_reference_policy` is true, so
    #     verl loads TWO full copies, the actor and a frozen reference:
    #
    #         fp32   222 GB / 4 ranks, doubled for fp32   = 111 GB each
    #                actor + ref                          = 222 GB per node
    #         A ClusterA gh node has 213 GB, and Ray OOM-killed the workers at 202 GB.
    #         Measured, job 952516.
    #
    #     bf16 halves that, and is the RIGHT dtype rather than merely the affordable one:
    #     LoRA freezes the base weights and the reference policy is frozen by definition, so
    #     fp32 master copies of parameters that never receive a gradient buy nothing. Only
    #     the LoRA parameters train, and they are tiny.
    # WHAT ACTUALLY BOUNDS THE ACTOR'S PEAK MEMORY: the logits, not the micro-batch.
    #     `ppo_micro_batch_size_per_gpu: 1` bounds SEQUENCES per forward, and the comment
    #     below says that is what keeps us off an OOM. At this vocabulary it is not.
    #     `fsdp/transformer_impl.py` materialises the full logits for the micro-batch --
    #     `logits.full_tensor()`, gathering the vocab-sharded DTensor -- and then
    #     `logprobs_from_logits` takes a log_softmax over it:
    #
    #         one 122,880-token response x 131,072 vocab, bf16   = 30.0 GiB
    #         ...and log_softmax's fp32 intermediate              = 60.0 GiB
    #
    #     against roughly 70 GiB free once the 15 GiB weight shard is resident. One long
    #     rollout is enough. `entropy_coeff: 0.0` spares us the entropy copy (verl only
    #     computes it when the coefficient is non-zero), which is why this has not fired
    #     yet -- the margin is one tensor wide, and it is luck rather than design.
    #
    #     `use_fused_kernels` is verl's OWN answer: it fuses the lm_head matmul with the
    #     logprob gather so the [seq, vocab] tensor is never materialised, computing it in
    #     512-token chunks instead. It is generic over model class (`dense_common.py`'s
    #     `forward_with_torch_backend` needs only `self.model` and `self.lm_head`), and LoRA
    #     does not target `lm_head`, so `vocab_weights.requires_grad` is False and no
    #     `dvocab_weights` is allocated at all. verl's own MoE LoRA example enables it.
    #
    #     AND IT IS NOT AN OPTIMISATION -- IT IS WHAT MAKES A STEP POSSIBLE. The note above
    #     credited `entropy_coeff: 0.0` with sparing the entropy copy. That is wrong:
    #     `_compute_old_log_prob` passes `calculate_entropy=True` UNCONDITIONALLY
    #     (`ray_trainer.py:1275`), every step, before any training happens. Unfused, that runs
    #     `entropy_from_logits` over the full fp32 [seq, vocab] tensor on the forward pass --
    #     the 60 GiB blowup -- regardless of the coefficient. The margin was never one tensor
    #     wide; without this flag there is no margin.
    arr.setdefault("model", {}).update({
        "use_fused_kernels": True,
        "fused_kernel_options": {"impl_backend": "torch"},
    })
    # TWO MEMORY LEVERS verl SHIPS DISABLED, plus one that it does not.  (Both act on the
    # ACTOR UPDATE; the third is set only to pin a default.)
    #
    # Measured, job 958212: the step generated 16 rollouts, 10 of them wrote Lean, the reward
    # spread was real (mean 0.06875, half the groups with gradient) -- and then `update_actor`
    # raised `CUDA out of memory, tried to allocate 3.21 GiB`, with 77.02 GiB held by the
    # trainer and 14.67 GiB by the colocated vLLM engine on a 95 GiB GPU. Every cheap lever was
    # already on: gradient checkpointing, param and optimizer offload, micro-batch 1, and the
    # fused kernels that keep `entropy_from_logits` off the full fp32 [seq, vocab] tensor.
    #
    # `max_model_len` is NOT one of these levers and lowering it does not help: it is a ceiling,
    # and the sequences are nowhere near it (prompts measured at 15863, 15848 and 15304 tokens
    # against a 114688 ceiling). Memory follows the ACTUAL sequence length. Likewise vLLM sizes
    # its KV cache from `gpu_memory_utilization`, not from `max_model_len`, and its share cannot
    # fall below ~0.30 because the TP8 weights alone are 27.8 GiB per GPU.
    #
    #   entropy_checkpointing   recompute entropy in backward rather than holding it.
    #                           `workers/config/actor.py:316` defaults it False -- a real lever.
    #   tiled_mlp               evaluate the MLP in shards, cutting its activation peak.
    #                           `model/hf_model.yaml:71` defaults `enabled: False` -- a real
    #                           lever, and the one that acts on the allocation that fails.
    #
    #   reshard_after_forward   NOT A LEVER HERE, AND THE COMMENT THAT SAID IT WAS THE LARGEST
    #                           SINGLE TERM WAS WRONG. `FSDPEngineConfig.reshard_after_forward`
    #                           is `bool = True` (`workers/config/engine.py:286`) and
    #                           `engine/fsdp.yaml:23` sets `true`, so verl ALREADY frees
    #                           gathered parameters after forward and setting it changes
    #                           nothing. It is written anyway to pin the value against a future
    #                           default change -- but it saved no memory, and the OOMs it was
    #                           credited with reducing must be explained by something else.
    #                           Checked against the installed verl, not assumed.
    arr.setdefault("actor", {})["entropy_checkpointing"] = True
    # 16 SHARDS. THE LEVER HAS TO BE ACTIVATIONS, BECAUSE PARALLELISM IS NOT ONE.
    #     Going 8 -> 16 nodes halved the WEIGHTS on both sides (27.8 -> 13.9 GiB/GPU) and the
    #     backward still OOM'd: job 961535 showed the trainer at 71.48 GiB, barely under the
    #     71-75 seen at TP=8. FSDP shards PARAMETERS across ranks; each rank still materialises
    #     the FULL activations for its own micro-batch, and `ppo_micro_batch_size_per_gpu` is
    #     already 1. So activation memory tracks SEQUENCE LENGTH, which `reasoning_effort:
    #     high` has been driving up -- mean trained tokens 4,227 -> 9,737 -> 15,483 as thinking
    #     deepened. The weight saving was eaten by longer sequences.
    #
    #     `tiled_mlp` is the one knob that acts directly on the allocation that fails: the MoE
    #     `grouped_mm` recompute buffer, 3.97 GiB in 961535 against 3.46 GiB free. Doubling the
    #     shard count halves it. Probe H already ran 16 shards at TP=8 without incident.
    arr.setdefault("model", {})["tiled_mlp"] = {"enabled": True, "num_shards": 16}
    for _role in ("actor", "ref"):
        arr.setdefault(_role, {}).setdefault("fsdp_config", {})["reshard_after_forward"] = True

    dtype = cfg.rl.model_dtype
    arr.setdefault("actor", {}).setdefault("fsdp_config", {})["model_dtype"] = dtype
    arr.setdefault("ref", {}).setdefault("fsdp_config", {})["model_dtype"] = dtype
    # `setdefault(...)["lr"] = ...`, NOT `update({"optim": {...}})`. dict.update REPLACES the
    # value it is given, so passing a one-key `optim` mapping silently deleted every other key
    # `grpo.yaml` sets under it (`warmup_style`, the warmup ratio) from the artifact that
    # actually runs. Harmless today only because verl 0.9.0 deprecated `warmup_style` and its
    # default is already what we want -- but this file exists to validate the RENDERED config,
    # and a renderer that quietly drops the file's own settings is the bug it guards against.
    # SAVE THE LORA PARAMETERS, NOT THE WHOLE MODEL. verl's FSDP checkpoint manager defaults
    # `save_contents` to ["model", "optimizer", "extra"] and writes the FULL sharded state --
    # measured on job 999719: 29.7 GB per rank x 8 ranks = 238 GB for ONE step, and this loop
    # saves every step and keeps 3. (The comment under `max_actor_ckpt_to_keep` said "roughly
    # a gigabyte each". It is off by 238x.) The base is FROZEN -- only the adapter trains --
    # so everything but the `lora_`/`.adapter_` keys is a byte-identical copy of the base.
    # `save_lora_only` filters exactly those keys (`fsdp_checkpoint_manager.py:322-326`), and
    # RESUME STILL WORKS: the load path detects a LoRA-only state dict and loads it with
    # `strict=False` (`fsdp_checkpoint_manager.py:216-217`). Without this, a 9-epoch run writes
    # ~43 TB of duplicated frozen weights to a purge-eligible filesystem.
    arr.setdefault("actor", {}).setdefault("checkpoint", {})["save_lora_only"] = True
    arr.setdefault("actor", {}).setdefault("optim", {})["lr"] = cfg.rl.learning_rate
    arr.setdefault("actor", {}).update({
        "ppo_mini_batch_size": cfg.rl.ppo_mini_batch_size,
        "ppo_epochs": cfg.rl.ppo_epochs,
        # ALL THREE, because `clip_ratio` on its own reaches nothing: verl's `actor.yaml`
        # defaults `clip_ratio_low`/`clip_ratio_high` to the NUMBER 0.2, so
        # `core_algos.py:1321-1322`'s `... is not None else clip_ratio` fallback never fires.
        # `clip_ratio_high` is the clip-higher bound; see config.yaml for why it is raised.
        "clip_ratio": cfg.rl.clip_ratio,
        "clip_ratio_low": cfg.rl.clip_ratio,
        "clip_ratio_high": cfg.rl.clip_ratio_high,
        "entropy_coeff": cfg.rl.entropy_coef,
        "use_kl_loss": cfg.rl.kl_coef > 0,
        "kl_loss_coef": cfg.rl.kl_coef,
        "kl_loss_type": cfg.rl.kl_penalty,
        # TRUE IN PRODUCTION. It makes verl correct the importance ratio against the
        # BEHAVIOUR policy's own logprobs rather than the actor's recomputation, which matters
        # more than usual for an MoE: vLLM and FSDP can route a token to different experts on
        # identical input, and the ratio absorbs that.
        #
        # Configurable only because it gates a check the TINY FIXTURE cannot satisfy.
        # `rollout_corr_helper.py:838` refuses a batch with no unmasked response token, and a
        # random-weight model never produces a parseable tool call, so all 8 smoke rollouts come
        # back empty and the step dies BEFORE `update_actor` -- leaving backprop and the
        # FSDP -> vLLM weight sync untestable. The check is over the WHOLE batch
        # (`response_mask.any()`), so one real rollout satisfies it; this can only ever fire on
        # a fixture. Turning it off there reaches the stages that matter and changes nothing
        # about the production path, which leaves it True.
        "use_rollout_log_probs": cfg.rl.use_rollout_log_probs,
        # verl ASSERTS on these. All three default to null, and
        # `FSDPActorConfig.__post_init__` refuses to build without one of
        # `ppo_micro_batch_size` / `ppo_micro_batch_size_per_gpu` unless `use_dynamic_bsz`
        # is on; `ref` and `rollout` have the same requirement for their log-prob passes.
        # The assertion fires when hydra INSTANTIATES the structured config, which
        # `--cfg job` does not do -- so the config composed cleanly, was reported green, and
        # the run died a minute into a 4-node reservation.
        #
        # 1 per GPU because a response is up to `rl.response_length` tokens (122,880 here);
        # anything larger is an OOM rather than a throughput win.
        "ppo_micro_batch_size_per_gpu": 1,
    })
    arr.setdefault("ref", {})["log_prob_micro_batch_size_per_gpu"] = 1
    # THE SHARDING IS verl's OWN, taken from the cluster block rather than left at
    # `grpo.yaml`'s ClusterB value. `tensor_model_parallel_size` x
    # `pipeline_model_parallel_size` must equal `nnodes * n_gpus_per_node`, which is what
    # verl's resource pool allocates -- see `config._cluster_for`.
    # ONE SOURCE OF TRUTH FOR THE TOKEN BUDGET, TOO.
    #     `data.max_prompt_length` / `data.max_response_length` are a SECOND copy of the two
    #     numbers set on `rollout` below. verl's `rollout.yaml` defaults the rollout values
    #     FROM the data ones by interpolation, so writing only the rollout pair left the two
    #     agreeing by hand rather than by construction: editing `rl.response_length` would
    #     appear to work while `data.max_response_length` kept the old number, in the file an
    #     operator reads. This is the same defect as `rl.max_model_len`, one layer up.
    cl = cfg.rl.cluster
    arr.setdefault("rollout", {}).update({
        "mode": "async",
        "tensor_model_parallel_size": int(cl.get("tensor_model_parallel_size", 1)),
        "pipeline_model_parallel_size": int(cl.get("pipeline_model_parallel_size", 1)),
        "n": cfg.rl.rollouts_per_problem,
        "temperature": cfg.policy.temperature,
        "prompt_length": cfg.rl.prompt_length,
        "response_length": cfg.rl.response_length,
        # ONE SOURCE OF TRUTH FOR THE ENGINE WINDOW.
        #     `agent_loop` already bounds every request by `cfg.rl.max_model_len` -- but this
        #     was never written into verl's config, so vLLM took `grpo.yaml`'s value instead.
        #     Two numbers, one name: the agent could size a request against a window the
        #     engine did not have. Editing `rl.max_model_len` also appeared to do nothing,
        #     which is how the smoke kept asking for 1M context from a 32k model.
        "max_model_len": cfg.rl.max_model_len,
        # HOW MUCH OF EACH GPU vLLM MAY CLAIM, and it has to be a knob because
        # `hybrid_engine: true` colocates the actor with the rollout. vLLM reserving 75% of a
        # 96 GB GH200 (72 GB) alongside ~46 GB of Mixtral weights per rank is a CUDA OOM in
        # `cumem_allocator` -- measured, job 952656. The right value depends on the ratio of
        # model-shard to GPU, which differs per cluster and per model, so it cannot live as a
        # constant in `grpo.yaml`.
        # PER CLUSTER, because the right value is a function of the TP shard, and TP differs
        # per machine. vLLM must fit its own shard plus KV inside this fraction of the card,
        # and whatever is left has to hold the colocated FSDP actor:
        #
        #     ClusterB  TP=16 on 94 GB   vLLM 223/16 = 13.9 + KV -> 0.26 (24.4 GB) fits
        #     ClusterA      TP=8  on 96 GB   vLLM 223/8  = 27.9 + KV -> 0.26 (25.0 GB) DOES NOT
        #                                 even cover the weights; 0.40 (38.4 GB) does
        #
        # A single value silently under-provisions one of them, and the failure is a
        # `cumem_allocator` OOM at `wake_up` -- which already cost three jobs (3450637, 3451062,
        # 3451261) before the cause was understood as arithmetic rather than tuning.
        "gpu_memory_utilization": float(
            cl.get("gpu_memory_utilization", cfg.rl.gpu_memory_utilization)),
        # THE NATIVE PATH, NOT THE TRANSFORMERS BACKEND. This used to set
        # `engine_kwargs.vllm.model_impl: transformers`, on the reasoning that vLLM has no
        # `Mistral4ForCausalLM`. True, and irrelevant once the checkpoint stopped being a
        # `mistral4` one: `leanstral_hf_unpacked` declares `Mistral3ForConditionalGeneration`
        # over a `deepseek_v3` backbone, BOTH of which vLLM implements natively.
        #
        # The distinction is not cosmetic, and it was measured on 4 GH200s:
        #
        #   transformers backend   attention backends offered: [FLASH_ATTN, TRITON_ATTN,
        #     (job 952944)         FLEX_ATTENTION] -- NO MLA ENTRY. It loaded all 13 shards
        #                          and then died in `profile_run`, because vLLM sizes
        #                          Attention from the MLA latent (kv_lora_rank 256 +
        #                          qk_rope_head_dim 64 = 320) while transformers'
        #                          `deepseek_v3` code calls `expand_kv()` and hands it
        #                          DECOMPRESSED q/k/v:
        #                            shape '[-1, 8, 320]' is invalid for input of size 67108864
        #
        #   native path            [FLASH_ATTN_MLA, FLASHMLA, TRITON_MLA] -> `use_mla=True`,
        #     (job 953603)         weights 55.99 GiB/GPU, and
        #                            GPU KV cache size: 1,170,032 tokens
        #                          on FOUR GH200s -- above the full 1,048,576 context. Then it
        #                          generated correct Lean (`n + 0 = n := by simp`).
        #
        # So the 1M window this loop is configured for exists ONLY here. Leaving `model_impl`
        # unset lets vLLM pick the native implementation from `architectures`; it is not left
        # to chance, because the alternative no longer loads at all.
        # NO IMAGES, EVER -- AND `limit_images: 0` DOES NOT DO IT.
        #     The checkpoint is `Mistral3ForConditionalGeneration`, a multimodal wrapper, so
        #     vLLM runs a dummy `[IMG]` probe while profiling and dies before the first step:
        #         ValueError: Failed to apply PixtralProcessor on data={'text': '[IMG]'}
        #         ValueError: Mismatch in `image` token count between text and `input_ids`.
        #                     Got ids=[0] and text=[1]
        #     Measured end-to-end in the tiny-model smoke (job 953847); the standalone vLLM
        #     probes never saw it because they pass `limit_mm_per_prompt` by hand.
        #
        #     THE OBVIOUS FIX IS A TRAP. verl exposes `rollout.limit_images`, but reads it as
        #         if self.config.get("limit_images", None):
        #             engine_kwargs["limit_mm_per_prompt"] = {"image": ...}
        #     -- a TRUTHY test. `limit_images: 0` is falsy, so setting it to zero is
        #     indistinguishable from not setting it at all, and the run dies exactly as
        #     before while the config says images are disabled.
        #
        #     So it goes through `engine_kwargs`, which verl forwards verbatim (it only drops
        #     None values) and which `limit_images` would merely overwrite if it were set.
        #     This loop sends Lean problems; it never sends pixels.
        "engine_kwargs": {"vllm": {"limit_mm_per_prompt": {"image": 0}}},
        "calculate_log_probs": True,
        # FALSE. It is a memory optimisation whose PRECONDITION we cannot meet.
        #     `fsdp_utils.collect_lora_params` raises outright:
        #         ValueError: To use layered_summon, you must make sure base-model is
        #                     preloaded in vllm, e.g. let rollout.load_format=safetensors
        #     With `merge: false` the actor sends only the LoRA deltas, so vLLM must already
        #     hold the base weights -- and under `load_format: dummy` it holds noise.
        #
        #     Requiring `safetensors` instead would mean vLLM reads the checkpoint from disk,
        #     which forces the per-expert layout, which forces transformers to re-pack 232 GB
        #     per rank. That is the loop that cost the whole afternoon. Turning the
        #     optimisation OFF sends the full state dict, needs no preloaded base, and still
        #     runs `unfuse_moe_params` -- which is the conversion the sync actually depends on.
        #
        #     The cost is gathering parameters whole rather than per layer, and at TP=8 there
        #     is ~24 GiB of headroom per card for it. verl's own note: "for huge model,
        #     layered summon can save memory (prevent OOM) but make it slower".
        "layered_summon": cfg.rl.layered_summon,
        # DUMMY -- verl's OWN DEFAULT for the rollout, and the whole reason the checkpoint
        # layout ever mattered.
        #     Under `hybrid_engine` the engine starts on random weights and receives the real
        #     ones from the actor through `update_weights`, which already runs at init. It
        #     never reads the checkpoint. `vllm_async_server.py:159` overrides `dummy` only
        #     when the mode is NOT hybrid, so this is the supported path, not a trick.
        #
        #     This was `safetensors`, on a comment claiming it was "required with LoRA". That
        #     is false -- nothing in verl couples the two -- and verl's own note reads
        #     "safetensors (for huge model, and set use_shm=True)", while `use_shm` is off here
        #     because /dev/shm is far too small for 223 GB. So the setting bought nothing and
        #     cost everything downstream: it forced the on-disk layout to satisfy vLLM's
        #     loader, which forced the per-expert unpack, which forced transformers to re-pack
        #     232 GB per rank, which is why four topologies were tried in one afternoon.
        #
        #     THE FAILURE MODE IS DIFFERENT NOW AND WORSE IF UNGUARDED: a sync that silently
        #     does nothing leaves the engine on NOISE rather than on stale-but-valid weights,
        #     and every rollout then fails to compile and scores like a bad policy.
        #     `reward_manager` refuses the first step if no rollout produced an answer at all.
        "load_format": cfg.rl.rollout_load_format,
        "log_prob_micro_batch_size_per_gpu": 1,
    })
    arr.setdefault("model", {})["lora"] = {"merge": cfg.policy.lora_merge_on_sync}

    # ATTENTION BACKEND, THROUGH verl's OWN KNOB.
    #     `verl/workers/config/model.py:185` reads
    #     `self.override_config.get("attn_implementation", "flash_attention_2")`, so verl
    #     asks transformers for FlashAttention2 unless told otherwise -- and neither
    #     container ships `flash_attn`, so the actor died with
    #     "FlashAttention2 has been toggled on, but ... doesn't seem to be installed"
    #     AFTER Ray was up, the config had validated and the dataloader was built.
    #
    #     `sdpa` is torch's own scaled-dot-product attention: always present, and its
    #     memory-efficient backend handles the 122,880-token responses here. Installing
    #     flash-attn would be faster and is the follow-up -- on aarch64 it is a source build,
    #     so it is not on the path to a first working step.
    arr["model"]["override_config"] = {
        "attn_implementation": cfg.rl.attn_implementation,
        # `tie_word_embeddings: False`, AND THIS ONE KEY DECIDES WHETHER THE MODEL LOADS.
        #
        #     verl picks its weight-init strategy from exactly this flag:
        #         transformer_impl.py:247   use_meta_tensor=not hf_config.tie_word_embeddings
        #         fsdp_utils.py:64-74       meta -> only rank 0 builds real weights on CPU;
        #                                   otherwise EVERY rank runs `cpu_init_weights`
        #
        #     The checkpoint's TOP-LEVEL config.json says `true` while its `text_config` says
        #     `false`, and verl reads the top level. So every rank materialised the whole
        #     222 GiB model in host RAM before FSDP could shard it -- which is what actually
        #     killed job 953626 on ClusterA (202.90 GB / 212.75 GB, one WorkerDict at 194.11 GB,
        #     eight separate ranks each logging `Loading weights`). Sharding cannot divide a
        #     peak that happens before sharding, which is why 4 nodes and 8 nodes OOM'd at the
        #     same number.
        #
        #     The flag is simply WRONG, not a trade-off: `lm_head.weight` and
        #     `model.language_model.embed_tokens.weight` are both present in the index as
        #     separate tensors with different contents. A tied model has one.
        #
        #     Overriding it here rather than editing config.json on disk is deliberate: this
        #     touches only the `hf_config` verl builds, so vLLM's rollout path -- which reads
        #     the file itself and does not care -- is untouched.
        "tie_word_embeddings": False,
        # STRIP THE VISION TOWER FROM THE ACTOR. It never runs -- every prompt is text and the
        # rollout engine is started with `limit_mm_per_prompt: {"image": 0}` -- but FSDP2
        # wraps it anyway, and FSDP2 creates a parameter's `_unsharded_param` lazily, when its
        # group is all-gathered in the FORWARD. A group that never runs never gets one, and
        # the backward callback walks every group unconditionally:
        #
        #     _fsdp_param.py:807 in to_accumulated_grad_if_needed
        #         or self._unsharded_param.grad is None
        #     AttributeError: 'FSDPParam' object has no attribute '_unsharded_param'
        #
        # which fails the whole `update_actor`. Measured in job 955413, the first run ever to
        # reach backprop.
        #
        # `_verl_strip_modules` is verl's OWN mechanism for this (`transformer_impl.py:266`,
        # "e.g. talker / code2wav for Qwen3-Omni Thinker-only training"); upstream reads it
        # only off the model object, which nothing outside verl can set, so
        # `cluster/patch_verl_strip_modules.py` teaches it to read the config too.
        #
        # ONLY THE ACTOR loses these modules. vLLM builds its own model from the checkpoint,
        # so the rollout engine is unaffected and the two do not have to agree here.
        # DOTTED, because that is where they live: the index has `model.vision_tower.*`
        # and `model.multi_modal_projector.*`. verl's own loop does a flat
        # `hasattr(module, attr)` and silently skips a nested name, which is why the
        # first attempt stripped nothing at all (job 955427).
        "_verl_strip_modules": ["model.vision_tower", "model.multi_modal_projector"],
        **_quantization_override(cfg),
    }

    # THE MoE EXPERT KERNEL, AND WHY IT IS SET AT ALL.
    #     transformers dispatches the experts forward on `config._experts_implementation`
    #     (`modeling_utils.py:1360`), defaulting to `grouped_mm`. That kernel permutes the
    #     batch to tokens x top_k rows, runs the grouped matmul, then multiplies by the
    #     routing weights -- `weighted_out = proj_out * sample_weights_g.unsqueeze(-1)`,
    #     `integrations/moe.py:465` -- and keeps `proj_out`, `weighted_out` and the
    #     inverse-permutation copy alive at once. On job 1002843 that single line asked for
    #     4.26 GiB with 1.32 GiB free and took the whole step down inside `update_actor`,
    #     AFTER all 256 rollouts had been generated and graded.
    #
    #     `eager` runs the experts one at a time, so the peak is one expert's share of the
    #     tokens rather than every expert's at once. It is slower per step; a step that
    #     completes is worth more than a faster one that OOMs.
    #
    #     NOT sleep level 2, which is the other obvious lever and is WRONG here: verl forces
    #     level 1 whenever the rollout is a LoRA adapter (`vllm_async_server.py:1089`,
    #     "lora only update adapter weights") because a level-2 sleep discards base weights
    #     that an adapter-only weight sync will never restore.
    if cfg.rl.experts_implementation:
        arr["model"]["override_config"]["_experts_implementation"] = cfg.rl.experts_implementation

    # `use_remove_padding` IS THE flash-attn VARLEN PATH ("only pass input_ids and
    # position_ids to enable flash_attn_varlen", transformer_impl.py:1225), so it moves with
    # the backend rather than being left on by itself. At
    # `ppo_micro_batch_size_per_gpu: 1` there is one sequence per forward anyway, so packing
    # buys nothing and padding costs nothing.
    arr["model"]["use_remove_padding"] = cfg.rl.attn_implementation.startswith("flash")

    # SO THE NEXT RUN CAN SEE ITS OWN CACHE BEHAVIOUR.
    #     verl defaults `disable_log_stats: True` and pins `VLLM_LOGGING_LEVEL=WARN`
    #     (`trainer/constants_ppo.py:77`), and between them they suppress vLLM's periodic
    #     stats line -- which carries **prefix cache hit rate**. That is the single number
    #     that makes a 36x prefill blow-up self-evident, and its absence is why job 958695
    #     looked merely slow instead of obviously thrashing. run_rl_phase.sh exports the
    #     matching INFO level; verl honours it because `get_ppo_ray_runtime_env` pops any
    #     key already set in os.environ.
    arr.setdefault("rollout", {})["disable_log_stats"] = False

    doc.setdefault("data", {}).update({
        "train_files": str(dataset),
        "val_files": str(dataset),
        "train_batch_size": cfg.rl.problems_per_step,
        # THINKING. WITHOUT THIS THE RL PATH RUNS A REASONING MODEL WITH REASONING OFF.
        #
        #     Leanstral's `chat_template.jinja` emits
        #         [MODEL_SETTINGS]{"reasoning_effort": "<v>"}[/MODEL_SETTINGS]
        #     and DEFAULTS `<v>` to `'none'`. The harness asks for `high` -- it writes
        #     `thinking = "high"` into vibe's config, and vibe sends `reasoning_effort` at the
        #     TOP LEVEL of the request body. A real vLLM server in mistral tokenizer mode
        #     forwards that into `apply_chat_template`, which is why the eval arm renders
        #     `"high"`. Our shim reads only `messages` and `tools`, so the value was dropped,
        #     and `PrefixContinuousTokenBuilder` takes template kwargs from exactly one place
        #     -- `data.apply_chat_template_kwargs` -- which nothing ever set. Job 960143's own
        #     hydra config records the result: `apply_chat_template_kwargs: {}`.
        #
        #     Measured consequence, 1,023 RL sessions against the direct-path control:
        #     84.4 completion tokens per turn vs 282.5 (3.3x shorter), and 24.7% of assistant
        #     turns emitting prose where a tool call belongs vs 1.3%. That is the signature of
        #     deliberation that never happens -- and it is why a rollout burned a median 130
        #     turns here against 29 on the arm that scores 55.6% type-correct.
        #
        #     Set from `policy.reasoning_effort`, which is already a FROZEN control variable
        #     (`config.py` folds it into the run fingerprint), so the trainer and the shim
        #     cannot disagree about it.
        "apply_chat_template_kwargs": {"reasoning_effort": cfg.policy.reasoning_effort},
        # THE SAME TWO NUMBERS AS `rollout.{prompt,response}_length`, WRITTEN ONCE.
        #     verl's `rollout.yaml` defaults the rollout pair FROM these by interpolation, so
        #     setting only the rollout pair left the two agreeing by hand rather than by
        #     construction: editing `rl.response_length` would appear to work while
        #     `data.max_response_length` kept `grpo.yaml`'s old number, in the file an
        #     operator reads to find out what the run did. Same defect as `rl.max_model_len`,
        #     one layer up, and fixed the same way.
        "max_prompt_length": cfg.rl.prompt_length,
        "max_response_length": cfg.rl.response_length,
        "return_raw_chat": True,
        # WITHOUT THIS THE AGENT LOOP HAS NO TOKEN BUILDER AT ALL. verl only constructs
        # `AgentLoopBase.continuous_token_builder` when this is enabled -- it defaults to
        # False -- and leaves it None otherwise, so `Trace`'s first `build_initial_tokens`
        # call is an AttributeError on rollout 1 of step 1. `auto` cannot match `mistral4`
        # and resolves to the generic default; `agent_loop._continuous_token_builder`
        # replaces that with the builder `verify --parity` actually measured.
        "continuous_token": {"enable": True, "model_family": "auto"},
    })
    doc.setdefault("algorithm", {})["adv_estimator"] = cfg.rl.algorithm
    # DR. GRPO (arXiv:2503.20783): the advantage is `reward - mean`, NOT `(reward - mean)/std`.
    #     verl divides by the group's standard deviation by default
    #     (`core_algos.py:325-328`). That is a difficulty bias in general, and on THIS corpus
    #     it is actively harmful: only ~36-55% of problem groups have any reward spread at all
    #     (measured, step0val k=4), and most of those that do are near-degenerate -- a 7-1
    #     split at 8 rollouts has std ~0.35. Dividing by a small std multiplies up exactly the
    #     groups carrying the least information, so the noisiest gradients get the largest
    #     weight. Removing it costs nothing and is the right move when spread is scarce.
    doc["algorithm"]["norm_adv_by_std_in_grpo"] = False
    if not cfg.rl.use_rollout_log_probs:
        # WHERE THE FEATURE IS ACTUALLY GATED. `trainer_base.py:1610-1613` enables rollout
        # correction when `algorithm.rollout_correction` is non-None AND the batch carries
        # `rollout_log_probs` -- the actor's `use_rollout_log_probs` does not gate it. So
        # turning the flag off without this leaves the correction ON, and with it
        # `rollout_corr_helper.py:838`, which refuses a batch whose every response token is
        # masked (job 955382). Withholding the logprobs instead is worse: verl reads that key
        # elsewhere and raises `KeyError: 'rollout_log_probs'` (job 955391).
        doc["algorithm"]["rollout_correction"] = None

    # `trainer.v1.sampler.sync_refill_failed_groups` IS DELIBERATELY LEFT AT ITS DEFAULT, False.
    #
    # verl suggests it by name in the error it raises when a batch has no materializable
    # trajectories (`replay_buffer.py:490-492`), so it reads like the fix. It is not the fix
    # here, for two reasons.
    #
    #   * IT CANNOT FIRE. That guard is `not any(...)` -- it needs EVERY group in the batch to
    #     be empty. Since `agent_loop._empty_output` returns a real one-token row for a rollout
    #     that produced nothing, no group is ever empty. The one smoke that hit the error had a
    #     four-problem batch where a single dead group was the whole batch.
    #   * ITS COST IS PAID IN THE EXPERIMENT. It evicts a wholly-failed PROMPT and draws a
    #     different one from the dataloader (`replay_buffer.py:311-317`, `refill_fn`), and it
    #     forces `gen_batch_size` to 1 with `drop_last=True`. This run compares numbers ACROSS
    #     EPOCHS; silently changing which problems are in a step, in a way correlated with
    #     which problems crash containers, is precisely the kind of drift that makes those
    #     comparisons mean nothing. A lost group should shrink the batch and be visible in
    #     `groups_degenerate`, not be quietly replaced.
    doc.setdefault("trainer", {}).update({
        "total_epochs": 1,
        "total_training_steps": total_steps,
        "default_local_dir": str(run_dir / "checkpoints"),
        # BOUND THE CHECKPOINT DIRECTORY. verl defaults `max_actor_ckpt_to_keep` to null,
        # i.e. keep EVERY step forever, and this loop saves every step so that a 48 h
        # reservation can resume exactly where it stopped. Over 9 epochs x 20 steps that is 180
        # checkpoints of roughly a gigabyte each -- unbounded growth by default rather than by
        # decision, on a filesystem that is also purge-eligible.
        #
        # 3, not 1: resume needs only the latest, but a checkpoint can be truncated if a
        # reservation is killed mid-write, and two spares cost ~2 GB against a run that costs
        # days. The FINAL adapter of a phase is moved out by `collect()`, so nothing downstream
        # depends on the intermediate ones surviving.
        "max_actor_ckpt_to_keep": getattr(cfg.rl, "keep_checkpoints", 3),
        "max_critic_ckpt_to_keep": getattr(cfg.rl, "keep_checkpoints", 3),
        "nnodes": int(cl.get("trainer_nodes", 1)),
        "n_gpus_per_node": int(cl.get("gpus_per_node", 1)),
        # NOT `total_steps`. A step is ~2 h and the allocation is 24 h, so a phase of 20
        # steps does not fit in one reservation -- checkpointing only at the end means a
        # requeue resumes from nothing and the whole reservation is lost. `resume_mode:
        # auto` needs something on disk to find.
        "save_freq": cfg.rl.save_every_steps,
        "test_freq": -1,                    # the gate is this loop's, on joint_dev
    })
    doc.setdefault("reward", {})["reward_manager"] = {
        "source": "importlib",
        "name": "LeanRewardManager",
        "module": {"path": str(PKG / "rlhevo" / "reward_manager.py")},
    }
    # ONE REWARD ACTOR, AND IT IS THE SEMANTIC GRADER THAT SAYS SO.
    #
    # verl 0.9's v1 trainer scores each rollout the moment it finishes: `agent_loop.py:1020`
    # picks a reward actor with `random.choice` and calls `compute_score` on a ONE-ROW slice
    # (`reward_loop.py:198` asserts `len(data) == 1`). There is no batch hook left to attach
    # to -- this module's `__call__` is simply never called on this path.
    #
    # Grading a rollout on its own is not an option: the semantic verdict needs a Lean REPL
    # with Mathlib loaded, `AutoLeanServer` runs with its memory governor disabled, and one
    # per rollout OOMs the node. So `LeanRewardManager.run_single` holds each caller at a
    # barrier and grades the step in one pass, exactly as the batch path did.
    #
    # A barrier only closes if every rollout of the step reaches the SAME actor, and with the
    # default 8 they are scattered at random across all of them. Hence one.
    doc["reward"]["num_workers"] = 1

    # verl asserts this in `FSDPActorConfig.validate`, i.e. AFTER Ray is up and a
    # reservation has started. `train_batch_size` is `problems_per_step`, so shrinking the
    # batch without shrinking the mini-batch produces a config that composes, instantiates,
    # and then dies in the job -- which is exactly what the first smoke did.
    if cfg.rl.problems_per_step < cfg.rl.ppo_mini_batch_size:
        raise RLError(
            f"rl.problems_per_step ({cfg.rl.problems_per_step}) is the train_batch_size and "
            f"verl requires it to be >= rl.ppo_mini_batch_size "
            f"({cfg.rl.ppo_mini_batch_size}). Lower ppo_mini_batch_size to match.")

    need = cfg.rl.prompt_length + cfg.rl.response_length
    if cfg.rl.max_model_len < need:
        raise RLError(
            f"rl.max_model_len ({cfg.rl.max_model_len}) is smaller than prompt_length + "
            f"response_length ({need}); vLLM would reject the longest sequence this loop can "
            f"produce.")

    world = int(cl.get("trainer_nodes", 1)) * int(cl.get("gpus_per_node", 1))
    shard = (int(cl.get("tensor_model_parallel_size", 1))
             * int(cl.get("pipeline_model_parallel_size", 1)))
    if world != shard:
        raise RLError(
            f"rl.clusters.{cl.get('system', '?')}: trainer_nodes x gpus_per_node = {world} "
            f"but tensor_model_parallel_size x pipeline_model_parallel_size = {shard}. verl "
            f"allocates the first and vLLM shards by the second; a mismatch surfaces as an "
            f"opaque vLLM error after the model has begun loading.")

    out = run_dir / "verl.yaml"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(doc, sort_keys=False))
    _write_agent_yaml(run_dir)
    _write_env(cfg, run_dir, epoch=epoch, hevo_config=hevo_config,
               agent_workers=_agent_workers(doc))
    return out


def _write_agent_yaml(run_dir: Path) -> Path:
    """verl's agent-loop registry: name -> class. One entry."""
    p = run_dir / "agent.yaml"
    p.write_text(yaml.safe_dump(
        [{"name": al.AGENT_NAME, "_target_": "rlhevo.agent_loop.LeanHarnessAgentLoop"}],
        sort_keys=False))
    return p


def _write_env(cfg: Config, run_dir: Path, *, epoch: int, hevo_config: Path,
               agent_workers: int = 16) -> Path:
    """What the agent loop and the reward manager read out of the environment.

    A file rather than inherited exports, so a job resubmitted by hand three days later runs
    with the same environment the loop intended rather than with whatever the shell has.
    """
    # PATHS INSIDE THE RUN DIR ARE WRITTEN RELATIVE TO $RUN_DIR, NOT ABSOLUTE.
    #
    # This file is written on the VM and read on a ClusterB compute node, where nothing under
    # /home/USER exists -- the first allocated run printed
    # `harness : /home/USER/rlhevo_run/epoch_00/rl/harness.py` and then died on
    # `mkdir: cannot create directory '/home/USER'`. `run_rl_phase.sh` resolves $RUN_DIR to
    # wherever the directory actually landed, so anchoring to it makes the same file correct
    # on both machines. `$PKG_DIR` is the staged package root, likewise machine-independent.
    #
    # `cfg.source` and `hevo_config` are NOT run-dir relative: the config lives with the
    # package and the hevo config with the epoch, so both are expressed against the roots the
    # script exports.
    env = {
        # THE RUN'S OWN CONFIG, NOT THE PACKAGE'S.
        #     This used to be `$PKG_DIR/config.yaml`, i.e. whatever the mirrored package
        #     happened to contain when the job started. The agent loop and the reward manager
        #     both read it on the compute node, so every per-run setting they consume came
        #     from a file the run does not own:
        #
        #       * `interleave.py --config <other.yaml>` changed the DRIVER's behaviour and
        #         nothing on the cluster. A smoke run that set `rollout.timeout: 300` got
        #         2700 anyway and burned its whole 90-minute wall without finishing a step
        #         (job 954008).
        #       * two runs on one machine would read each other's settings.
        #       * a job resubmitted by hand days later would pick up whatever the package had
        #         drifted to -- exactly what `env.sh` exists to prevent, one level up.
        #
        #     `prepare` now copies the effective config into the run directory, so the run is
        #     self-describing in the same way its environment already is.
        al.ENV_CONFIG: "$RUN_DIR/config.yaml",
        al.ENV_HARNESS: "$RUN_DIR/harness.py",
        al.ENV_EPOCH: str(epoch),
        # THE PHASE'S STEP ROOT, not one step's directory. It used to be the literal
        # `steps/current`, which made the name a lie: the reward manager wrote
        # `summary.json` and `scores.jsonl` straight into it, so step 2 overwrote step 1,
        # `collect()`'s `steps/*/summary.json` glob matched exactly ONE file however many
        # steps had run, and `RLResult.steps` was 1 forever. Every per-step metric the run
        # reported -- mean reward, the solve rate, the loss curve anyone would look at to
        # answer "is RL working" -- described the LAST step only, with no sign that the
        # earlier ones had been discarded. The reward manager now keys a subdirectory by
        # verl's own global step under this root.
        al.ENV_STEP_DIR: "$RUN_DIR/steps",
        "RLHEVO_HEVO_CONFIG": "$RUN_DIR/hevo_config.yaml",
        "RLHEVO_RUN_ID": f"e{epoch:02d}",
        "AGENT_WS_ROOT": str(cfg.paths.workspace_root),
        # THE PER-WORKER SHARE OF `rl.max_concurrent_rollouts`, WHICH IS A TOTAL.
        #     The agent loop's semaphore is per Ray worker PROCESS -- actors do not share
        #     memory, so a global limit would need a coordinator this loop does not have. verl
        #     defaults `rollout.agent.num_workers` to 16, so a config value of 192 was really a
        #     cap of 3,072, i.e. no cap at all: a step has 256 rollouts and every one of them
        #     ran at once. The previous value of 48 was 768, also no cap. Both numbers were
        #     above the ceiling, so raising one to the other changed nothing while appearing to
        #     be a 4x throughput decision.
        #     Dividing here makes the config number mean what it says. See `rollout_slots` for
        #     why the divisor is the workers that actually receive a problem.
        "RLHEVO_ROLLOUT_SLOTS": str(rollout_slots(cfg.rl.max_concurrent_rollouts,
                                                  agent_workers, cfg.rl.problems_per_step)),
        # THE TWO ROOTS THE NODE HAS TO REWRITE AGAINST.
        #     `hevo_config.yaml` is generated on the VM and every path in it is a VM path.
        #     `cluster/reanchor_hevo_config.py` swaps those roots for this node's, and it can
        #     only do that if it is told what they were -- deriving them from the file would
        #     mean guessing which prefix was a root. Recorded here, where they are simply known.
        "RLHEVO_VM_REPO": str(PKG.parents[1]),
        "RLHEVO_VM_RUN_ROOT": str(cfg.paths.run_root),
        # THE MODEL PATH, FROM `policy.path`, SO THE PROBE AND THE TRAINER CANNOT DISAGREE.
        #     The trainer reads `actor_rollout_ref.model.path` out of the rendered verl.yaml,
        #     which comes from `cfg.policy.path`. `run_rl_phase.sh --startup-only` and
        #     `cluster/check_epoch_builder.py` instead read $BASE_MODEL, which was a hand-kept
        #     constant in `cluster/<machine>.env` -- two sources of truth for one fact. They
        #     drifted: both env files still named `leanstral_hf_unpacked`, a directory that no
        #     longer exists anywhere, while the run trained from `leanstral_hf_fused`. So the
        #     preflight was validating a checkpoint the run does not use, which is the exact
        #     failure this project keeps paying for -- validate the artifact that RUNS.
        #     env.sh is sourced BEFORE the machine env file, and that file assigns with
        #     `${BASE_MODEL:-...}`, so this wins and the file's value survives only as a
        #     fallback for standalone probes that have no run directory.
        "BASE_MODEL": str(cfg.policy.path),
        "PYTHONPATH": "$PKG_DIR",
        # `cluster.env` describes the VM, where the EVOLUTION phase runs. `cluster.rl_env`
        # overlays the ClusterB equivalents for THIS phase. Applied second so it wins.
        **cfg.cluster_env,
        **cfg.rl_cluster_env,
    }
    # The config the CLUSTER will read, beside the environment that points at it. Copied
    # rather than referenced so the run keeps working if the package moves or changes.
    if cfg.source and cfg.source.is_file():
        (run_dir / "config.yaml").write_text(resolved_yaml(cfg.source))

    p = run_dir / "env.sh"
    # `$RUN_DIR`/`$PKG_DIR` must expand when the script sources this, so those values are
    # emitted UNQUOTED; everything else keeps shell quoting.
    def _emit(k: str, v: str) -> str:
        return f"export {k}={v}\n" if v.startswith("$") else f"export {k}={_q(v)}\n"
    p.write_text("".join(_emit(k, v) for k, v in env.items() if v != ""))
    (run_dir / "env.json").write_text(json.dumps(env, indent=2) + "\n")
    # The hevo config is read by the reward manager ON THE COMPUTE NODE, so it has to travel
    # inside the run dir rather than be referenced at its VM path.
    try:
        shutil.copy2(hevo_config, run_dir / "hevo_config.yaml")
    except OSError:
        pass
    # AND THE SPLIT POOL IT NAMES. `hevo`'s config validator OPENS `task_set.uuid_pool` at
    # load, because an unreadable pool would silently fall back to sampling the whole corpus.
    # The pool lives at `<run_root>/splits/`, two levels above this directory, so it does not
    # ride along with the rsync -- and the reward manager, which loads that config on the node
    # only to read the rung table, died on it for every rollout of job 954976.
    pool = cfg.splits_dir() / "harness_dev.uuids.txt"
    if pool.is_file():
        try:
            shutil.copy2(pool, run_dir / pool.name)
        except OSError:
            pass
    return p


def _quantization_override(cfg: Config) -> dict:
    """A bitsandbytes `quantization_config`, delivered through the HF config.

    WHY THIS WORKS WITHOUT PATCHING verl. verl has no quantization passthrough on the FSDP
    path -- its `utils/qat` is quantization-AWARE TRAINING, which simulates low precision
    during training rather than loading a quantized base. But `from_pretrained` reads
    `config.quantization_config` when no explicit argument is given (that is how any
    pre-quantized checkpoint loads), and verl applies `model.override_config` to the HF config
    before handing it over. So the knob already exists; it just is not named.

    WHY QUANTIZE AT ALL. The base is FROZEN -- LoRA trains adapters in bf16 on top -- so this
    is the QLoRA setting, where a quantized base is well established. It is also not a
    departure from this experiment: every harness fitness in the record was measured against
    the RELEASED checkpoint served by vLLM, and that is fp8
    (`FP8 MoE via FLASHINFER_CUTLASS; quantization=fp8`). bf16 training is the odd one out.

    THE ARITHMETIC, on ClusterA's 8 x GH200 96 GB:

        bf16    223 GB  -> 27.9 GB/GPU + vLLM 27.9 + KV  ~= 57 of 96
        8-bit   119 GB  -> 14.9 GB/GPU + vLLM 14.9 + KV  ~= 31 of 96
        4-bit    60 GB  ->  7.5 GB/GPU + vLLM  7.5 + KV  ~= 16 of 96

    So capacity was never what blocked quantization. The 8-bit attempt failed because
    `device_map="auto"` had ONE 96 GB card for 119 GB (job 955345), and the 4-bit attempt
    failed on `Tried to allocate 93.80 GiB` (job 955351) -- the PER-EXPERT re-pack asking for
    one contiguous block. The fused checkpoint removes that step, so both are worth retrying.

    THE REMAINING RISK IS NOT MEMORY. bitsandbytes stores parameters as tensor SUBCLASSES
    (`Int8Params`, `Params4bit`) and FSDP2 shards parameters into DTensors. That combination on
    a 119B MoE with a live weight sync to vLLM is genuinely unproven, which is why `none` stays
    the default and this is opt-in.
    """
    q = (cfg.policy.quantization or "none").lower()
    if q in ("", "none", "bf16", "off"):
        return {}
    # `llm_int8_skip_modules` names what stays in bf16. The ROUTER is skipped deliberately: it
    # decides WHICH experts fire, so quantisation noise there changes routing rather than
    # precision. `lm_head` is skipped because verl's fused PPO kernel reads its weight
    # directly. The experts are NOT skipped -- they are 116B of the 119B parameters, so
    # skipping them would quantise almost nothing.
    skip = ["lm_head", "model.vision_tower", "model.multi_modal_projector", "mlp.gate"]
    if q in ("8bit", "int8", "8"):
        return {"quantization_config": {
            "quant_method": "bitsandbytes",
            "load_in_8bit": True,
            "llm_int8_skip_modules": skip,
            "llm_int8_threshold": 6.0,
        }}
    if q in ("4bit", "nf4", "4"):
        return {"quantization_config": {
            "quant_method": "bitsandbytes",
            "load_in_4bit": True,
            "bnb_4bit_quant_type": "nf4",
            "bnb_4bit_use_double_quant": True,
            "bnb_4bit_compute_dtype": "bfloat16",
            "llm_int8_skip_modules": skip,
        }}
    raise RLError(f"policy.quantization must be one of none/8bit/4bit, got {q!r}")


def rollout_slots(total: int, agent_workers: int, problems_per_step: int) -> int:
    """The per-worker share of `rl.max_concurrent_rollouts`, which is a TOTAL.

    DIVIDE BY THE WORKERS THAT GET WORK, NOT BY THE WORKERS THAT EXIST.
        verl shards the batch by PROMPT: all `rollout.n` sessions of one problem land on the
        same agent-loop worker. With fewer problems than workers most workers sit idle, so
        dividing by `agent.num_workers` starves the busy ones. Job 998421 (4 problems x 2
        rollouts, cap 4, 16 workers) got 1 slot per worker: 4 rollouts in flight, every
        problem's second rollout queued behind its first on the same worker, the step took
        twice as long -- and raising the cap to 8 would have changed nothing, still 1 slot.
        At production scale (problems >= workers) this is the same number as before.

    Ceiling division, and at least 1, so a small total never rounds down to zero slots and
    deadlocks the phase.
    """
    busy = max(1, min(int(agent_workers), int(problems_per_step)))
    return max(1, -(-int(total) // busy))


def _agent_workers(doc: dict) -> int:
    """How many Ray agent-loop worker processes verl will start. verl's default is 16."""
    try:
        return int(((doc.get("actor_rollout_ref") or {}).get("rollout") or {})
                   .get("agent", {}).get("num_workers") or 16)
    except (TypeError, ValueError):
        return 16


def _q(v: str) -> str:
    import shlex
    return shlex.quote(str(v))


# ===========================================================================
# THE PHASE
# ===========================================================================
def prepare(cfg: Config, *, epoch: int, harness: Path, uuids: list[str], epoch_dir: Path,
            hevo_config: Path, adapter_in: Path | None) -> Path:
    """Everything the RL job needs, on disk, before anything is submitted.

    Separate from `launch` on purpose: this is the part that can be checked without a GPU, and
    `interleave.py verify` runs it into a scratch directory for exactly that reason.
    """
    run_dir = epoch_dir / "rl"
    run_dir.mkdir(parents=True, exist_ok=True)

    # The harness is COPIED into the run directory and made read-only. The next epoch's
    # mutator gets a writable memory root; if this pointed into a memory tree, a session could
    # rewrite the harness this phase's episodes were generated under, after the fact.
    staged = rollout_mod.write_readonly(
        run_dir / "harness.py", lambda f: shutil.copy2(harness, f))

    n = cfg.rl.problems_per_step * cfg.rl.steps_per_epoch
    tasks = load_tasks(cfg, sample_problems(cfg, uuids, epoch=epoch, n=n))
    write_dataset(cfg, tasks, run_dir / "train.parquet")
    # AT THE STEP ROOT, not under a per-step directory. The reward manager now keys its
    # output by verl's global step, so `steps/current` no longer exists -- and this index is
    # the same for every step of the phase, so it belongs to the phase, not to a step.
    # Left at the old path it was simply never found: `_task_index` returns {} for a missing
    # file, the ENGLISH text for faithfulness scoring went missing, and every reward would
    # have been capped at `compiles` (0.30) with `solved` (1.00) unreachable. No error.
    write_task_index(tasks, run_dir / "steps" / "tasks.jsonl")
    # GOLD IS DELIBERATELY NOT WRITTEN HERE ANY MORE.
    #
    # It used to be staged up front, which meant the reference formalisations sat on the
    # compute node for the whole step -- hours during which 48 uncontained agent processes
    # were running as this same user. `gold` already travels as a column in the batch, so
    # `LeanRewardManager` now materialises the file from the batch immediately before the
    # semantic grader needs it and removes it in a `finally`. The exposure window contains no
    # agent process. `write_gold` is kept for the offline re-grade path, which runs with no
    # agent at all.
    (run_dir / "gold").mkdir(parents=True, exist_ok=True)
    render_config(cfg, epoch=epoch, run_dir=run_dir, dataset=run_dir / "train.parquet",
                  hevo_config=hevo_config, adapter_in=adapter_in)
    return run_dir


def launch(cfg: Config, run_dir: Path, *, local: bool = False) -> int:
    """Start the verl job and BLOCK until it finishes. Returns its exit code.

    Blocking, not fire-and-forget: this loop deliberately does not daemonise, and a phase that
    returned immediately would have to be polled by something that also does not exist. On a
    cluster, `sbatch --wait` gives exactly this shape.
    """
    script = VERL_CONFIG / "run_rl_phase.sh"
    if local:
        cmd = ["bash", str(script), str(run_dir)]
        print(f"[rl] launching locally: {' '.join(cmd)}", flush=True)
        return subprocess.call(cmd)

    # SUBMISSION IS REMOTE, AND SO IS THE RUN DIR.
    #
    # This loop runs on a VM that is not a HPC login node: there is no `sbatch` here (the
    # first real launch died with FileNotFoundError on exactly that), and $HOME here is not
    # visible from a compute node, so a run dir under `paths.run_root` cannot be read by the
    # job either. Both are properties of driving HPC over ssh, which is how every other part
    # of this project already works -- see rlhevo/remote.py.
    #
    # So: mirror the prepared run dir onto the cluster, submit there, wait, and mirror the
    # results back. The VM copy stays authoritative for everything the EVOLUTION phase reads,
    # which runs here.
    from . import remote as _remote

    cluster_cfg = cfg.rl.cluster
    c = _remote.get(str(cluster_cfg.get("system", "")))
    if not c.alive():
        raise RLError(f"{c.name}: the ControlMaster socket is dead, so nothing can be "
                      f"submitted. Restart it and re-run this phase.")

    # THE REPO FIRST, THE RUN DIR SECOND.
    #
    # The job imports the graders, `reward.py`, `harness_evolution` and
    # `lean_interaction/run_beq_plus.py` from the cluster's mirror of this repo, and a
    # reservation that waits ~30 h in the queue and then runs stale code is the most
    # expensive way there is to find that out. Mirroring is ~2.7 MB and takes seconds, so it
    # happens on every launch rather than being remembered.
    from . import sync as sync_mod
    # EVERY cluster, not just this one -- see `sync.push_all`. The machine this phase is not
    # training on is the machine the NEXT phase may have to move to, and a mirror that is
    # only current where you already are buys nothing.
    sync_mod.push_all(cfg, required=c.name)

    # THE REMOTE PATH MIRRORS THE LOCAL RUN ROOT'S NAME, rather than hardcoding
    # `rlhevo_run`. Hardcoded, two different runs on the same machine share one staging
    # directory: a smoke run rooted at `/home/USER/rlhevo_smoke_run` staged itself over
    # `/scratch/.../rlhevo_run/epoch_00/rl`, i.e. on top of the production run's tree. Nothing
    # errors -- rsync is perfectly happy to overwrite -- and the next production reservation
    # would have picked up the smoke's `verl.yaml`, its 4-problem parquet and its tiny model
    # path, and reported a completely normal-looking step.
    remote_root = cluster_run_path(c, run_dir.parent.parent, run_dir)
    print(f"[rl] staging {run_dir} -> {c.name}:{remote_root}", flush=True)
    # rsync will not create missing PARENT directories, only the leaf, so the nested
    # `rlhevo_run/epoch_NN/` path has to exist first or the transfer fails with a bare ENOENT.
    c.sh(f"mkdir -p {remote_root}")
    # STRING, not Path: the trailing slash means "the contents of", and Path drops it.
    c.push(f"{run_dir}/", remote_root + "/")
    _assert_staged(c, remote_root)

    nodes = int(cluster_cfg.get("trainer_nodes", 1)) + int(cluster_cfg.get("rollout_nodes", 0))
    remote_script = f"{c.scratch}/rlhevo/verl_config/run_rl_phase.sh"
    target = cfg.rl.steps_per_epoch
    budget = int(cluster_cfg.get("max_reservations", 4))

    # ONE PHASE SPANS SEVERAL RESERVATIONS, AUTOMATICALLY.
    #
    # A step is ~2 h and `time_limit` is 24 h, so `steps_per_epoch: 20` does not fit in one
    # allocation and no schedule of a single `sbatch` ever will. The phase is therefore a
    # CHAIN: submit, wait, and if the wall arrived before the step target, submit again.
    # `trainer.resume_mode: auto` picks up `default_local_dir`'s newest checkpoint, which is
    # on $SCRATCH and outlives the job -- and `rl.save_every_steps` is what puts one there
    # every step rather than only at the end.
    #
    # THE GUARD THAT MAKES THIS SAFE IS PROGRESS, NOT THE EXIT STATE.
    #     Resubmitting on TIMEOUT alone would also resubmit a job that dies in 60 seconds on
    #     a bad path -- three of those in a row is exactly how this phase spent last week --
    #     and each retry costs a fresh ~30 h queue wait for nothing. So a reservation earns
    #     the next one only by ADVANCING the global step. A config error advances nothing and
    #     stops the chain on the first attempt; a genuine wall-clock kill always has.
    reached = _remote_global_step(c, remote_root)
    if reached:
        print(f"[rl] resuming: {remote_root}/checkpoints is already at step {reached}",
              flush=True)

    state = "NOT SUBMITTED"
    for attempt in range(1, budget + 1):
        # ADOPT BEFORE SUBMITTING.
        #
        # This phase now spans days, and the driver is a foreground process on a VM. If it is
        # restarted -- a dropped session, a reboot, a code fix like the one that added this
        # loop -- the reservation it was waiting on is still in the queue, holding its place.
        # Submitting a second one would double-book the allocation AND have two jobs writing
        # the same checkpoint directory. So the job id is recorded next to the run and
        # re-adopted whenever SLURM still calls it live.
        job = _adopt(c, run_dir, remote_root)
        if job:
            print(f"[rl] adopting {c.name} job {job}, already {c.state(job)} "
                  f"(reservation {attempt}/{budget}, step {reached}/{target})", flush=True)
        else:
            # GPUs are requested explicitly where the cluster allocates them as generic
            # resources (`rl.cluster.request_gpus`); a whole-node partition needs no request.
            gpus = (f"--gpus-per-node={cluster_cfg.get('gpus_per_node', 1)} "
                    if str(cluster_cfg.get("request_gpus", "")).lower() in ("1", "true") else "")
            extra = (f"--partition={cluster_cfg.get('partition') or c.partition} "
                     f"--account={cluster_cfg.get('account') or c.account} "
                     f"--nodes={nodes} {gpus}"
                     f"--time={cluster_cfg.get('time_limit', '24:00:00')} "
                     f"--job-name=rlhevo_{run_dir.parent.name} "
                     # The launcher TELLS the script where the package is. Derived from
                     # `$0` it would be SLURM's copy under /var/spool/slurmd, which is how
                     # the production path came to look for `cluster/<machine>.env` in a
                     # directory that has never contained one.
                     f"--export=ALL,RLHEVO_PKG_DIR={c.scratch}/rlhevo "
                     f"--output={remote_root}/slurm_%j.out")
            job = c.sbatch(remote_script, args=remote_root, extra=extra)
            _record_job(c, run_dir, remote_root, job)
            print(f"[rl] {c.name} job {job} (reservation {attempt}/{budget}, "
                  f"step {reached}/{target}); waiting", flush=True)

        state = c.wait(job)
        # Pull results back BEFORE deciding anything: a failed job's step summaries and slurm
        # log are exactly what is needed to see why, and leaving them on scratch -- which is
        # purged -- would lose them.
        c.pull(remote_root + "/", run_dir)
        now = _remote_global_step(c, remote_root)
        print(f"[rl] job {job} finished: {state}; step {reached} -> {now} of {target}",
              flush=True)

        if now >= target:
            return 0
        if now <= reached:
            print(f"[rl] reservation {attempt} advanced no step, so the next one would fail "
                  f"the same way. Stopping the chain; see {run_dir}/slurm_{job}.out",
                  flush=True)
            return 1
        reached = now
        if attempt < budget:
            print(f"[rl] the wall arrived at step {now} of {target}; submitting the next "
                  f"reservation to resume from it", flush=True)

    print(f"[rl] {budget} reservations did not finish the phase (step {reached} of {target}); "
          f"raise rl.cluster.max_reservations to continue it", flush=True)
    return 1


# What the job opens before it can do anything. `harness.py` is not listed: it is read
# through `$RLHEVO_HARNESS`, which `run_rl_phase.sh` asserts itself on the node.
STAGED = ("verl.yaml", "agent.yaml", "env.sh", "config.yaml", "train.parquet",
          "hevo_config.yaml", "harness_dev.uuids.txt")


def _assert_staged(c: Any, remote_root: str) -> None:
    """Confirm the run dir REALLY arrived, right after pushing it.

    Not paranoia about rsync. `$SCRATCH` is shared, purged and writable by everything else
    this project runs, and on 2026-08-29 the epoch-0 run directory was found emptied down to
    a single file with a reservation already queued against it -- so the job would have
    waited ~30 h and then died on a missing `verl.yaml`. rsync exits 0 having faithfully
    copied to a directory something else later cleared, so the transfer's own return code
    cannot answer this. One `ls` closes the window between staging and submitting.
    """
    rc, out = c.sh("ls -1 " + " ".join(f"{remote_root}/{f}" for f in STAGED) + " 2>&1")
    missing = [f for f in STAGED if f"{remote_root}/{f}" not in out]
    if rc != 0 or missing:
        raise RLError(
            f"{c.name}: the run dir did not survive staging -- missing "
            f"{missing or 'unknown'} under {remote_root}. NOTHING HAS BEEN SUBMITTED. The "
            f"local run dir is authoritative; re-run this phase to stage it again."
            f"\n{out[:600]}")

def _job_file(run_dir: Path) -> Path:
    return run_dir / "slurm_job.txt"


def cluster_run_path(c: Any, run_root: Path, local: Path | str) -> str:
    """Where a path under this run's VM `run_root` lives ON THE CLUSTER.

    THE ONE MAPPING. The run root is mirrored to `<scratch>/<run_root.name>/...` and everything
    below it keeps its relative position, so this is `relative_to` plus a prefix. It used to be
    an f-string inside `launch` and nowhere else -- and `serving._launch` then handed vLLM the
    PULLED VM copy's adapter path, `/home/USER/rlhevo_trivial/.../lora_adapter`, on a node
    where `/home/USER` does not exist. Two call sites, two answers; now one.

    A path NOT under `run_root` is returned unchanged: it was never this run's to translate
    (an explicitly configured cluster path, say), and guessing a mapping for it would be worse
    than passing it through.
    """
    local = Path(local)
    try:
        rel = local.resolve().relative_to(Path(run_root).resolve())
    except ValueError:
        return str(local)
    rel_s = str(rel)
    return f"{c.scratch}/{Path(run_root).name}" + ("" if rel_s == "." else f"/{rel_s}")


def _record_job(c: Any, run_dir: Path, remote_root: str, job: str) -> None:
    """On BOTH sides, WITH THE MACHINE'S NAME. The VM copy is what a restarted driver reads;
    the cluster copy survives the VM entirely, so a run can be picked up from a login node
    with the VM gone.

    The name is not decoration. SLURM job ids are per-cluster and this loop can move between
    machines mid-run -- ClusterB numbers jobs in the 3.4 millions and ClusterA in the 900
    thousands, but nothing guarantees the ranges stay apart, and `sacct` on the wrong machine
    answers about a DIFFERENT job with a straight face. See `_adopt`.
    """
    _job_file(run_dir).write_text(f"{c.name} {job}\n")
    c.sh(f"printf '%s %s' {c.name} {job} > {remote_root}/slurm_job.txt")


def _adopt(c: Any, run_dir: Path, remote_root: str) -> str | None:
    """The job this phase already owns ON THIS MACHINE, if SLURM still calls it live.

    A record naming a different cluster is ignored, deliberately and loudly. This exact case
    happened: epoch 0 was submitted to ClusterB as job 3449065, that job FAILED, and the
    phase was then moved to ClusterA. Adopting `3449065` there would have asked ClusterA's
    controller about an id it never issued -- best case "unknown, submit fresh", worst case a
    live and entirely unrelated job of someone else's work, which this loop would then wait
    on and pull results from.
    """
    f = _job_file(run_dir)
    raw = f.read_text().strip() if f.is_file() else ""
    if not raw:
        rc, out = c.sh(f"cat {remote_root}/slurm_job.txt 2>/dev/null")
        raw = out.strip()
    if not raw:
        return None

    parts = raw.split()
    if len(parts) == 2:
        machine, job = parts
    else:
        # A record from before job files carried a machine name. It can only have come from
        # the cluster it is sitting on, so trust it only when that is where we are looking.
        machine, job = c.name, parts[0]
    if machine != c.name:
        print(f"[rl] ignoring job {job}: it was submitted on {machine}, not {c.name}. "
              f"Job ids are per-cluster; this phase will submit a fresh one.", flush=True)
        return None
    if not job.isdigit():
        return None
    from . import remote as remote_mod
    # ADOPTABLE, not LIVE: a COMPLETING job is on its way out and has no work left to do.
    return job if c.state(job) in remote_mod.ADOPTABLE else None

def _remote_global_step(c: Any, remote_root: str) -> int:
    """The newest step verl has checkpointed, as the CLUSTER sees it.

    verl names them `global_step_<n>` under `trainer.default_local_dir`, and that directory is
    what `resume_mode: auto` reads -- so this asks the same question the next reservation will,
    rather than counting this loop's own step summaries, which are written by the reward
    manager and can be one ahead of anything durable.
    """
    rc, out = c.sh(f"ls -1 {remote_root}/checkpoints 2>/dev/null | "
                   f"sed -n 's/^global_step_\\([0-9]\\+\\)$/\\1/p' | sort -n | tail -1")
    if rc != 0 or not out.strip().isdigit():
        return 0
    return int(out.strip())


def collect(cfg: Config, run_dir: Path, *, epoch: int) -> RLResult:
    """Find what the phase produced: the adapter, the step count, and the step summaries.

    A phase that produced NO adapter is reported as such rather than raising. It is a real
    outcome -- the job was killed, or it trained zero steps -- and the epoch must be able to
    record "the policy did not move" and carry on with the harness lever alone.
    """
    ckpt = run_dir / "checkpoints"
    adapter = _latest_adapter(ckpt)
    summaries = sorted((run_dir / "steps").glob("*/summary.json"))
    metrics = _aggregate([json.loads(p.read_text()) for p in summaries])
    _write_steps_jsonl(cfg, epoch, summaries)
    return RLResult(
        adapter=adapter,
        steps=len(summaries),
        policy_id=f"epoch{epoch:02d}:{adapter.name if adapter else 'base'}",
        run_dir=run_dir,
        metrics=metrics,
    )


def _latest_adapter(ckpt: Path) -> Path | None:
    """The newest directory that actually contains a PEFT adapter.

    Checked by CONTENT (`adapter_model.safetensors`), not by name: a checkpoint directory that
    exists but is empty is what a killed job leaves behind, and serving it would silently
    serve the base model while every record said the policy had moved.
    """
    if not ckpt.is_dir():
        return None
    found = [p.parent for p in ckpt.rglob("adapter_model.safetensors")]
    if not found:
        return None
    return max(found, key=lambda p: p.stat().st_mtime)


def _write_steps_jsonl(cfg: Config, epoch: int, summaries: list[Path]) -> None:
    """One append-only line per STEP, at the run root, for the viewer and for resume.

    WHAT ALREADY EXISTED AND WHY IT IS NOT ENOUGH.
        `RUN_LOG.jsonl` is per PHASE -- one line for the whole RL phase, one for evolution, one
        for the gate. That is the narrative, and it is the right granularity for "what did this
        epoch decide". It says nothing about the shape of a 20-step phase.
        The per-step numbers exist, but as one `steps/step_NNNN/summary.json` per step, which a
        viewer has to discover by globbing two directory levels across nine epochs.

    So this projects them into a single file keyed by (epoch, step). REBUILT rather than
    appended-to: `collect()` runs after every reservation, and a phase that resumed would
    otherwise write a step twice -- the resumed reservation re-reads the same summaries. Keying
    by (epoch, step) and rewriting makes it idempotent, which matters precisely because resume
    is the normal case here, not the exception.
    """
    out = cfg.run_root / "STEPS.jsonl"
    rows: dict[tuple[int, int], dict] = {}
    if out.is_file():
        for line in out.read_text().splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
                rows[(int(r["epoch"]), int(r["step"]))] = r
            except (ValueError, KeyError):
                continue          # a truncated line from a killed reservation, not fatal
    for path in summaries:
        try:
            d = json.loads(path.read_text())
        except ValueError:
            continue
        # steps/step_0007/summary.json -> 7
        try:
            step = int(path.parent.name.split("_")[-1])
        except ValueError:
            continue
        rows[(epoch, step)] = {
            "epoch": epoch, "step": step,
            "rollouts": d.get("rollouts"), "groups": d.get("groups"),
            # The number that says whether a step taught anything: GRPO normalises within a
            # problem's K rollouts, so a group whose rollouts all share an outcome contributes
            # exactly zero gradient.
            "groups_with_gradient": d.get("groups_with_gradient"),
            "gradient_fraction": d.get("gradient_fraction"),
            "mean_reward": d.get("mean_reward"),
            "histogram": d.get("histogram"),
            "truncated": d.get("truncated"),
            "no_model_call": d.get("no_model_call"),
            "mean_trained_tokens": d.get("mean_trained_tokens"),
            "prompt_tokens_max": d.get("prompt_tokens_max"),
            "groups_degenerate": d.get("groups_degenerate"),
        }
    with out.open("w") as fh:
        for key in sorted(rows):
            fh.write(json.dumps(rows[key]) + "\n")


def _aggregate(summaries: list[dict]) -> dict:
    if not summaries:
        return {}
    n = len(summaries)
    def mean(key):    # noqa: ANN202
        vals = [float(s.get(key) or 0.0) for s in summaries]
        return sum(vals) / n
    hist: dict[str, int] = {}
    for s in summaries:
        for k, v in (s.get("histogram") or {}).items():
            hist[k] = hist.get(k, 0) + int(v)
    return {
        "steps": n,
        "mean_reward_first": summaries[0].get("mean_reward"),
        "mean_reward_last": summaries[-1].get("mean_reward"),
        "mean_reward": mean("mean_reward"),
        "gradient_fraction": mean("gradient_fraction"),
        "truncated": sum(int(s.get("truncated") or 0) for s in summaries),
        "no_model_call": sum(int(s.get("no_model_call") or 0) for s in summaries),
        "histogram": hist,
    }


def run(cfg: Config, *, epoch: int, harness: Path, uuids: list[str], epoch_dir: Path,
        hevo_config: Path, adapter_in: Path | None, local: bool = False) -> RLResult:
    """prepare -> launch -> collect. The whole phase."""
    run_dir = prepare(cfg, epoch=epoch, harness=harness, uuids=uuids, epoch_dir=epoch_dir,
                      hevo_config=hevo_config, adapter_in=adapter_in)
    rc = launch(cfg, run_dir, local=local)
    result = collect(cfg, run_dir, epoch=epoch)
    if rc != 0 and not result.moved:
        raise RLError(f"the RL job exited {rc} and produced no adapter. Its rollouts and step "
                      f"records are under {run_dir}; nothing has to be re-run to inspect them.")
    if rc != 0:
        print(f"[rl] the job exited {rc} but an adapter exists at {result.adapter}; "
              f"continuing with {result.steps} completed step(s)", flush=True)
    return result
