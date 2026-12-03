#!/usr/bin/env python3
"""Load, validate and freeze `config.yaml`.

Same two jobs, and the same discipline, as `harness_evolution/hevo/config.py`:

  1. VALIDATE EAGERLY. A missing split file or an unreachable seed harness must fail on the
     first command, not four hours into epoch 2's RL phase.
  2. FREEZE WHAT DEFINES THE NUMBERS. `reward`, `splits` and `evolution.task_set` decide what
     a number MEANS, and this loop compares numbers across epochs. They are fingerprinted and
     snapshotted into the run root at `init`, and every later command refuses to run on a
     drift. Everything else -- workers, timeouts, the mutator, the cluster -- is retunable
     between epochs.

WHAT IS *NOT* VALIDATED HERE, AND WHY
    The harness-evolution half of the config is validated by harness evolution, on the
    generated per-epoch `config.yaml`, using its own loader. Re-checking it here would be a
    second opinion about the same fields, and a second opinion that drifts is worse than no
    opinion. `evolution.overrides` is therefore passed through as an opaque mapping and fails
    -- loudly, with hevo's own error message -- when the epoch's config is built.
"""
from __future__ import annotations

import os
import re

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from . import hevo_link

# rlhevo/config.py -> RL_hevo_interleaved -> rlhevo_training -> repo
REPO = Path(__file__).resolve().parents[3]
PKG_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PKG_DIR / "config.yaml"

# The same closed set of rung names `rlhevo_training/reward.py` defines. Duplicated as a
# literal ONLY so a config typo fails here with a clear message; the authority is reward.py,
# and `Reward.parse` cross-checks against it.
RUNG_NAMES = ("no_answer", "no_elaborate", "incomplete", "compiles", "incomplete_half",
              "incomplete_faithful", "compiles_half", "solved")

ALGORITHMS = ("grpo", "gae")
GATE_FAILURE_MODES = ("roll_back", "record_only")


class ConfigError(RuntimeError):
    """A configuration problem. Always fatal: there is no sensible default for any of this."""


def _cluster_for(d: dict) -> dict:
    """`rl.cluster` for the machine this run trains on.

    THE TOPOLOGY IS verl's, NOT OURS. verl sizes its resource pool as
    `RayResourcePool(process_on_nodes=[n_gpus_per_node] * nnodes)` and shards the policy with
    `rollout.tensor_model_parallel_size` / `pipeline_model_parallel_size`. So "run on the
    other cluster" is not a topology to invent -- it is these numbers, per machine, handed to
    knobs verl already has.

    `rl.cluster` holds what both machines share (and `system`, which selects); each entry in
    `rl.clusters.<system>` overrides it. Selecting an unknown system inherits nothing
    machine-specific, so a typo fails loudly rather than submitting a GH200 job with
    ClusterB's node count.
    """
    base = dict(d.get("cluster") or {})
    system = str(base.get("system", "")).lower()
    for name, values in (d.get("clusters") or {}).items():
        if system.startswith(str(name).lower()):
            base.update(values or {})
    return base


def _rl_env_for(raw: dict) -> dict:
    """The RL phase's environment for the cluster this run trains on.

    PER-MACHINE, because the two clusters share `/work` but not an architecture. storage is
    mounted on both, so ClusterB's Mathlib and venvs resolve perfectly from ClusterA and every
    compiled artifact under them is x86_64 -- a path that exists and cannot run. Naming each
    cluster's tree separately is what makes moving a run between them a config change.

    `cluster.rl_env` stays as the shared base so a value common to both is written once;
    `cluster.rl_env_by_system.<system>` overrides it. An unknown system contributes nothing
    rather than silently inheriting the other machine's paths.
    """
    cluster = raw.get("cluster") or {}
    system = str(((raw.get("rl") or {}).get("cluster") or {}).get("system", "")).lower()
    merged = dict(cluster.get("rl_env") or {})
    by_system = cluster.get("rl_env_by_system") or {}
    for name, values in by_system.items():
        if system.startswith(str(name).lower()):
            merged.update(values or {})
    return {str(k): str(v) for k, v in merged.items()}


def _resolve(p: str | Path) -> Path:
    """Repo-relative unless absolute, so config.yaml stays short and works from any cwd."""
    q = Path(str(p)).expanduser()
    return q if q.is_absolute() else (REPO / q)


def _need(d: dict, key: str, where: str) -> Any:
    if key not in d:
        raise ConfigError(f"{where}: missing required key {key!r}")
    return d[key]


def _sha(obj: Any) -> str:
    import hashlib
    import json
    return hashlib.sha256(json.dumps(obj, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()[:16]


_VAR = re.compile(r"\$\{(\w+)(?::-([^}]*))?\}")


def expanded_text(path: str | Path) -> str:
    """A config file's text with `${VAR}` and `${VAR:-default}` replaced from the environment.

    An empty or unset variable takes the default; one without a default is left as written, so
    a missing site value is visible rather than silently empty.
    """
    return _VAR.sub(lambda m: os.environ.get(m[1]) or (m[0] if m[2] is None else m[2]),
                    Path(path).read_text(encoding="utf-8"))


def _merged(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = _merged(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_raw(path: str | Path) -> dict:
    """A config as a dict, expanded, with `extends: <file>` naming a base it overrides key by key.

    Profiles such as `config.paper.yaml` hold only the values they change this way.
    """
    path = Path(path)
    raw = yaml.safe_load(expanded_text(path)) or {}
    base = raw.pop("extends", None) if isinstance(raw, dict) else None
    return _merged(load_raw(path.parent / base), raw) if base else raw


def resolved_yaml(path: str | Path) -> str:
    """The fully resolved config as YAML, for every copy written for the cluster: the compute
    nodes carry neither the control host's environment nor the profile's base file."""
    return yaml.safe_dump(load_raw(path), sort_keys=False)


# ===========================================================================
# SECTIONS
# ===========================================================================
def _policy_path(d: dict, raw: dict) -> str:
    """Which checkpoint THIS run TRAINS from.

    `policy.path` is a Hugging Face checkpoint directory that transformers can load, on
    storage the training nodes can read. `policy.path_by_system.<system>` overrides it for a
    machine that needs a different copy.

    NOT the same thing as `policy.serve_path`, which may name a second copy of the same
    weights in a layout vLLM can read when the two loaders disagree.
    """
    by_system = d.get("path_by_system") or {}
    system = str(((raw.get("rl") or {}).get("cluster") or {}).get("system", "")).lower()
    for name, value in by_system.items():
        if system and system.startswith(str(name).lower()) and value:
            return str(value)
    return _need(d, "path", "policy")


@dataclass(frozen=True)
class Policy:
    model_id: str
    path: Path
    # The copy vLLM serves for the evolution phase and the gate, when its loader needs a
    # different layout of the weights than transformers does. None serves `path` itself. The
    # RL phase never reads it: `rl.rollout_load_format` is `dummy`, and the rollout engine
    # receives the weights through verl's FSDP sync.
    serve_path: Path | None
    # vLLM's names for this model's tool-call and reasoning formats, passed to the policy
    # server as `--tool-call-parser` and `--reasoning-parser`, and used by the RL shim to parse
    # generations exactly as the server does (e.g. `mistral`, `hermes`, `qwen3_coder`).
    tool_parser: str
    reasoning_parser: str
    # The checkpoint was converted from Mistral's native format, so `verify` checks the
    # conversion's config fix and the patches it needs (Leanstral).
    mistral_conversion: bool
    temperature: float
    reasoning_effort: str
    lora_rank: int
    lora_alpha: int
    # "none" | "8bit" | "4bit". See `rl._quantization_override` for what each does and why
    # this is reachable at all without patching verl.
    quantization: str
    lora_target_modules: str
    lora_merge_on_sync: bool

    @staticmethod
    def parse(d: dict, raw: dict | None = None) -> "Policy":
        lora = d.get("lora") or {}
        p = Policy(
            model_id=str(_need(d, "model_id", "policy")),
            path=_resolve(_policy_path(d, raw or {})),
            serve_path=(_resolve(str(d["serve_path"])) if d.get("serve_path") else None),
            tool_parser=str(_need(d, "tool_parser", "policy")),
            # `none` for a model without a reasoning format: an empty variable takes the default.
            reasoning_parser=("" if str(d.get("reasoning_parser") or "").lower() in ("", "none")
                              else str(d["reasoning_parser"])),
            mistral_conversion=str(d.get("mistral_conversion", False)).lower()
            in ("1", "true", "yes"),
            quantization=str(d.get("quantization", "none")).lower(),
            temperature=float(d.get("temperature", 1.0)),
            reasoning_effort=str(d.get("reasoning_effort", "high")),
            lora_rank=int(lora.get("rank", 32)),
            lora_alpha=int(lora.get("alpha", 64)),
            lora_target_modules=str(lora.get("target_modules", "all-linear")),
            lora_merge_on_sync=bool(lora.get("merge_on_sync", True)),
        )
        if p.lora_rank <= 0:
            # Not a supported configuration rather than an unsupported one: a full fine-tune of
            # a 119B MoE does not fit the allocation this loop is written for, and silently
            # accepting rank 0 would fail hours later inside verl with a memory error.
            raise ConfigError("policy.lora.rank must be > 0. The loop trains LoRA adapters "
                              "and merges them on sync; see DESIGN.md §6.")
        return p


@dataclass(frozen=True)
class Splits:
    seed: int
    stratify_by: str
    sizes: dict[str, int]

    @staticmethod
    def parse(d: dict) -> "Splits":
        sizes = {str(k): int(v) for k, v in (d.get("sizes") or {}).items()}
        for k, v in sizes.items():
            if v <= 0:
                raise ConfigError(f"splits.sizes.{k} must be > 0, got {v}")
        for required in ("harness_dev", "joint_dev"):
            if required not in sizes:
                raise ConfigError(f"splits.sizes.{required} is required: "
                                  f"{required} is what a whole lever is measured on")
        return Splits(seed=int(d.get("seed", 0)),
                      stratify_by=str(d.get("stratify_by", "domain")),
                      sizes=sizes)


@dataclass(frozen=True)
class RL:
    steps_per_epoch: int
    problems_per_step: int
    rollouts_per_problem: int
    use_rollout_log_probs: bool
    algorithm: str
    filter_zero_variance_groups: bool
    kl_coef: float
    kl_penalty: str
    clip_ratio: float
    clip_ratio_high: float
    rollout_load_format: str
    layered_summon: bool
    entropy_coef: float
    learning_rate: float
    ppo_mini_batch_size: int
    ppo_epochs: int
    # THE ONLY LENGTH ANYONE DECLARES. Everything else is derived from it -- see the
    # `prompt_length` / `response_length` properties below.
    max_model_len: int
    # An OPTIONAL override, for the case where the automatic ceiling is genuinely wrong.
    # `None` means "derive it", which is what config.yaml does.
    prompt_length_override: int | None
    gpu_memory_utilization: float
    max_concurrent_rollouts: int
    attn_implementation: str
    # WHICH MoE EXPERT KERNEL transformers USES IN THE ACTOR'S FORWARD.
    #     Empty means "leave transformers to choose", which picks `grouped_mm`.
    #     That path expands the batch to tokens x top_k BEFORE the down projection
    #     and holds several copies of it (`integrations/moe.py:465`), which is where
    #     job 1002843 died: a single 4.26 GiB allocation inside `update_actor` with
    #     1.32 GiB free. `eager` runs the experts one at a time instead.
    experts_implementation: str
    model_dtype: str
    save_every_steps: int
    keep_checkpoints: int | None      # None = keep every step's checkpoint
    variant_isolation: bool
    cluster: dict

    # -- THE LENGTH BUDGET, DERIVED ------------------------------------------------------
    #
    # WHY NONE OF THIS IS HAND-SET ANY MORE. There used to be three numbers -- prompt_length,
    # response_length, max_model_len -- for one degree of freedom, kept consistent by an
    # assertion. `prompt_length: 8192` was then a guess nobody had measured, and it was wrong:
    # the harness's system prompt and tool schemas are ~15,800 tokens (job 955706), so every
    # rollout would have failed. Worse, the harness is what harness evolution MUTATES, so the
    # right value is a property of each epoch's candidate rather than a constant of the run.
    #
    # WHAT ACTUALLY CONSTRAINS ANYTHING is the engine window, `max_model_len`: a real choice,
    # traded against KV cache memory. Everything else follows:
    #
    #   * the shim ALREADY bounds every request by `max_model_len - len(prompt)`, i.e. by the
    #     true remaining room, per request (`shim._sampling_params`). Nothing needs a static
    #     split to be correct at generation time.
    #   * the v1 TransferQueue agent-loop path this run uses stores raw, unpadded sequences --
    #     `agent_loop_tq.py` never mentions `prompt_length` -- so it is accounting, not a
    #     mechanism.
    #
    # So the prompt gets a CEILING with room to grow and the response gets the rest. A harness
    # that lengthens its prompt quietly trades away generation room, which is an honest trade
    # its own fitness will reflect; one that exceeds even the ceiling is caught by
    # `reward_manager`, which fails the step and says which budget to raise rather than
    # recording it as a bad harness.
    RESPONSE_FLOOR = 32768
    """Below this a Lean proof episode has no room to work, so a ceiling that eats into it is a
    configuration error rather than a trade."""

    PROMPT_CEILING_FLOOR = 32768
    """The automatic ceiling never goes below this: ~2x the measured seed harness, so a child
    harness can double its prompt before anything needs touching."""

    @property
    def prompt_length(self) -> int:
        """The prompt CEILING -- automatic unless config.yaml sets `prompt_length` explicitly.

        An eighth of the window, floored at `PROMPT_CEILING_FLOOR` and capped so the response
        keeps its floor. This is NOT a measurement of any particular harness: it is the headroom
        inside which a harness may vary without anyone editing a config.
        """
        if self.prompt_length_override is not None:
            return self.prompt_length_override
        want = max(self.PROMPT_CEILING_FLOOR, self.max_model_len // 8)
        return min(want, self.max_model_len - self.RESPONSE_FLOOR)

    @property
    def response_length(self) -> int:
        """Whatever the window has left. Derived, so the two can never disagree."""
        return self.max_model_len - self.prompt_length

    @staticmethod
    def parse(d: dict) -> "RL":
        r = RL(
            steps_per_epoch=int(_need(d, "steps_per_epoch", "rl")),
            problems_per_step=int(_need(d, "problems_per_step", "rl")),
            rollouts_per_problem=int(_need(d, "rollouts_per_problem", "rl")),
            use_rollout_log_probs=bool(d.get("use_rollout_log_probs", True)),
            algorithm=str(d.get("algorithm", "grpo")),
            filter_zero_variance_groups=bool(d.get("filter_zero_variance_groups", True)),
            kl_coef=float(d.get("kl_coef", 0.001)),
            kl_penalty=str(d.get("kl_penalty", "low_var_kl")),
            clip_ratio=float(d.get("clip_ratio", 0.2)),
            clip_ratio_high=float(d.get("clip_ratio_high", d.get("clip_ratio", 0.2))),
            rollout_load_format=str(d.get("rollout_load_format", "dummy")),
            layered_summon=bool(d.get("layered_summon", False)),
            entropy_coef=float(d.get("entropy_coef", 0.0)),
            learning_rate=float(d.get("learning_rate", 1e-6)),
            gpu_memory_utilization=float(d.get("gpu_memory_utilization", 0.75)),
            attn_implementation=str(d.get("attn_implementation", "sdpa")),
            experts_implementation=str(d.get("experts_implementation", "") or ""),
            model_dtype=str(d.get("model_dtype", "bf16")),
            save_every_steps=int(d.get("save_every_steps", 1)),
            # How many step checkpoints verl keeps. 3 suits short phases whose final adapter is
            # collected; a long single phase needs them ALL, or its training curve is deleted as
            # it is written. `null` = keep every one (~0.4 GB each, LoRA-only).
            keep_checkpoints=(None if d.get("keep_checkpoints", 3) is None
                              else int(d.get("keep_checkpoints", 3))),
            ppo_mini_batch_size=int(d.get("ppo_mini_batch_size", 32)),
            ppo_epochs=int(d.get("ppo_epochs", 1)),

            # THE ENGINE'S WINDOW, which is a different thing from the trainer's tensor budget
            # above, and the two were previously conflated at 200k.
            #   max_model_len   what vLLM will accept in one request. Leanstral's full length
            #                   is 1,048,576 and it costs nothing to allow: MLA keeps the KV
            #                   cache at ~22.5 KiB/token. Serving it short is a silent
            #                   handicap -- a request already over the harness's compaction
            #                   threshold is fine against a 1M server and rejected outright by
            #                   a 200k one.
            #   prompt/response the tensors verl ALLOCATES per sequence. Bounded by GPU memory,
            #                   not by the model. Raising these is a hardware decision.
            max_model_len=int(d.get("max_model_len", 1_048_576)),
            prompt_length_override=(int(d["prompt_length"]) if d.get("prompt_length") else None),
            # HOW MANY HARNESS RUNS MAY BE IN FLIGHT AT ONCE, across the whole step.
            # verl has no such knob: `rollout.agent.num_workers` counts Ray ACTORS and each one
            # runs its entire shard concurrently, so the real number is
            # problems_per_step * rollouts_per_problem -- 256 by default. Each run holds a
            # container with a Lean LSP at a measured 1.33 GB (harness_runner/keeper.sh), so
            # the cap is a memory and core budget, not a preference. 0 disables the cap.
            max_concurrent_rollouts=int(d.get("max_concurrent_rollouts", 48)),
            variant_isolation=bool(d.get("variant_isolation", True)),
            cluster=_cluster_for(d),
        )
        if r.algorithm not in ALGORITHMS:
            raise ConfigError(f"rl.algorithm must be one of {ALGORITHMS}, got {r.algorithm!r}")
        if r.algorithm == "grpo" and r.rollouts_per_problem < 2:
            # GRPO's advantage is the within-group z-score. With K=1 every group has zero
            # spread and every advantage is 0 or undefined -- the run would train on nothing
            # and report a plausible loss curve while doing it.
            raise ConfigError(f"rl.rollouts_per_problem must be >= 2 for GRPO (the advantage "
                              f"is normalised WITHIN the group), got {r.rollouts_per_problem}")
        # `response_length` IS DERIVED, so this can only be violated by an absurd ceiling.
        if r.response_length < r.RESPONSE_FLOOR:
            raise ConfigError(
                f"rl.prompt_length = {r.prompt_length} leaves only {r.response_length} tokens "
                f"of rl.max_model_len = {r.max_model_len} for the response, below the floor of "
                f"{r.RESPONSE_FLOOR}. A Lean proof episode needs room to generate; raise "
                f"max_model_len or lower the prompt ceiling.")
        if r.ppo_epochs != 1:
            # Allowed, but it makes the second pass off-policy against rollouts this loop
            # already paid a lot for; say so once rather than have it be a silent choice.
            pass
        return r


@dataclass(frozen=True)
class Evolution:
    rounds: int
    task_set: dict
    overrides: dict

    @staticmethod
    def parse(d: dict) -> "Evolution":
        ts = dict(d.get("task_set") or {})
        for k in ("per_domain", "seed"):
            if k not in ts:
                raise ConfigError(f"evolution.task_set.{k} is required and is PINNED: it "
                                  f"decides which 300 problems every epoch's harness is "
                                  f"scored on")
        return Evolution(rounds=int(_need(d, "rounds", "evolution")),
                         task_set=ts, overrides=dict(d.get("overrides") or {}))


@dataclass(frozen=True)
class Gate:
    enabled: bool
    problems: int
    rollouts_per_problem: int
    margin: float
    on_failure: str

    @staticmethod
    def parse(d: dict) -> "Gate":
        g = Gate(enabled=bool(d.get("enabled", True)),
                 problems=int(d.get("problems", 500)),
                 rollouts_per_problem=int(d.get("rollouts_per_problem", 1)),
                 margin=float(d.get("margin", 0.0)),
                 on_failure=str(d.get("on_failure", "roll_back")))
        if g.on_failure not in GATE_FAILURE_MODES:
            raise ConfigError(f"gate.on_failure must be one of {GATE_FAILURE_MODES}, "
                              f"got {g.on_failure!r}")
        return g


@dataclass(frozen=True)
class Reward:
    rungs: dict[str, float]
    brevity_band: float
    semantic: dict

    @staticmethod
    def parse(d: dict) -> "Reward":
        rungs = {str(k): float(v) for k, v in (_need(d, "rungs", "reward")).items()}
        missing = [n for n in RUNG_NAMES if n not in rungs]
        extra = [n for n in rungs if n not in RUNG_NAMES]
        if missing or extra:
            raise ConfigError(f"reward.rungs must name exactly {list(RUNG_NAMES)}; "
                              f"missing={missing} unexpected={extra}")
        # The two monotone chains of the ladder. Copied from harness_evolution/DESIGN.md §4.3
        # rather than imported, because a config error must be reportable before `hevo` is on
        # the path; `verify()` cross-checks the two packages agree.
        for chain in (("no_answer", "no_elaborate", "incomplete", "compiles", "solved"),
                      ("no_answer", "no_elaborate", "incomplete", "incomplete_faithful",
                       "solved")):
            for a, b in zip(chain, chain[1:]):
                if not rungs[a] < rungs[b]:
                    raise ConfigError(
                        f"reward.rungs must increase along {' < '.join(chain)}, but "
                        f"{a}={rungs[a]} is not below {b}={rungs[b]}. Every step is strictly "
                        f"more of the task done; a flat or inverted step removes the gradient.")
        # A half match (one BEq+ direction) sits between its row's miss and match, and may equal
        # the miss: that is the reward without half credit, which the original run used.
        for lo, half, hi in (("incomplete", "incomplete_half", "incomplete_faithful"),
                             ("compiles", "compiles_half", "solved")):
            if not rungs[lo] <= rungs[half] <= rungs[hi]:
                raise ConfigError(f"reward.rungs.{half} must lie in [{lo}, {hi}], got "
                                  f"{rungs[half]}")
        # `faithfulness_band` is still accepted: the band changed hands on 2026-09-16 from
        # faithfulness (no judge wired) to BREVITY, a length proxy, and a config written
        # before that must keep loading. The default follows `reward.BREVITY_BAND`, not the
        # old 0.15 -- there is one band and the new term is the one that owns it.
        raw_band = d.get("brevity_band", d.get("faithfulness_band"))
        band = 0.10 if raw_band is None else float(raw_band)
        if not 0.0 <= band <= rungs["solved"]:
            raise ConfigError(f"reward.brevity_band must be in [0, rungs.solved], got {band}")
        return Reward(rungs=rungs, brevity_band=band,
                      semantic=dict(d.get("semantic") or {}))


@dataclass(frozen=True)
class Paths:
    run_root: Path
    runner: Path
    type_grader: Path
    semantic_grader: Path
    harness_evolution: Path
    dataset_dir: Path
    workspace_root: Path
    excluded_uuids: tuple[Path, ...]

    @staticmethod
    def parse(d: dict) -> "Paths":
        return Paths(
            run_root=_resolve(_need(d, "run_root", "paths")),
            runner=_resolve(d.get("runner", "harness_runner/runner.py")),
            type_grader=_resolve(d.get("type_grader",
                                       "harness_runner/grade_type_correctness.py")),
            semantic_grader=_resolve(d.get(
                "semantic_grader", "harness_runner/grade_semantic_equivalence.py")),
            harness_evolution=_resolve(d.get("harness_evolution",
                                             "rlhevo_training/harness_evolution")),
            dataset_dir=_resolve(d.get("dataset_dir", "data/locobench/train")),
            workspace_root=_resolve(_need(d, "workspace_root", "paths")),
            excluded_uuids=tuple(_resolve(p) for p in (d.get("excluded_uuids") or [])),
        )


# ===========================================================================
# THE CONFIG
# ===========================================================================
@dataclass(frozen=True)
class Config:
    epochs: int
    policy: Policy
    harness_seed: Path
    harness_extra_args: tuple[str, ...]
    paths: Paths
    splits: Splits
    rl: RL
    evolution: Evolution
    gate: Gate
    reward: Reward
    cluster_env: dict[str, str]
    # The RL phase's OVERLAY on `cluster_env`. Machine-specific because the two phases run on
    # two different machines: evolution drives containers on THIS VM, the RL phase drives them
    # on a ClusterB compute node, and every path in `cluster.env` -- the Mathlib oleans, the
    # vibe and mcp venvs, elan, the workspace root -- differs between them. One shared block
    # cannot be right for both, and a VM path on a compute node fails at the first rollout.
    rl_cluster_env: dict[str, str]
    raw: dict = field(repr=False, default_factory=dict)
    source: Path | None = field(repr=False, default=None)

    # -- the frozen payload --------------------------------------------------
    @property
    def frozen(self) -> dict:
        """Exactly the sections that decide what a NUMBER MEANS. Snapshotted at `init`.

        `policy.model_id` is in here and `policy.path` is not, deliberately: the served model
        NAME is what the harness pins and what every fitness was measured against, while the
        path moves with the checkpoint every single epoch by design.
        """
        return {
            "reward": {"rungs": self.reward.rungs,
                       "brevity_band": self.reward.brevity_band},
            "splits": {"seed": self.splits.seed, "stratify_by": self.splits.stratify_by,
                       "sizes": self.splits.sizes},
            "evolution_task_set": self.evolution.task_set,
            "policy": {"model_id": self.policy.model_id,
                       "temperature": self.policy.temperature,
                       "reasoning_effort": self.policy.reasoning_effort},
            "rl": {"rollouts_per_problem": self.rl.rollouts_per_problem,
                   "algorithm": self.rl.algorithm},
        }

    @property
    def fingerprint(self) -> str:
        return _sha(self.frozen)

    # -- load ----------------------------------------------------------------
    @staticmethod
    def load(path: str | Path | None = None) -> "Config":
        p = Path(path) if path else DEFAULT_CONFIG
        if not p.is_file():
            raise ConfigError(f"no config at {p}")
        raw = load_raw(p)

        paths = Paths.parse(raw.get("paths") or {})
        # Bind harness evolution BEFORE anything else may want to import it. Doing it here
        # rather than at each use site is what makes `hevo_link` a single seam.
        hevo_link.bind(paths.harness_evolution)

        harness = raw.get("harness") or {}
        cfg = Config(
            epochs=int(raw.get("epochs", 1)),
            policy=Policy.parse(raw.get("policy") or {}, raw),
            harness_seed=_resolve(_need(harness, "seed", "harness")),
            harness_extra_args=tuple(str(a) for a in (harness.get("extra_args") or [])),
            paths=paths,
            splits=Splits.parse(raw.get("splits") or {}),
            rl=RL.parse(raw.get("rl") or {}),
            evolution=Evolution.parse(raw.get("evolution") or {}),
            gate=Gate.parse(raw.get("gate") or {}),
            reward=Reward.parse(raw.get("reward") or {}),
            cluster_env={str(k): str(v) for k, v in
                         ((raw.get("cluster") or {}).get("env") or {}).items()},
            rl_cluster_env=_rl_env_for(raw),
            raw=raw, source=p,
        )
        cfg.check_paths()
        return cfg

    # -- validation ----------------------------------------------------------
    #
    # SPLIT IN TWO, BECAUSE THE TWO MACHINES DO DIFFERENT JOBS.
    #
    # `Config.load` runs everywhere, including inside the trainer's container on a compute
    # node, where the agent loop and the reward manager both call it per step. So it may
    # only insist on what is needed THERE. Asserting the authoring inputs from `load` made
    # the config unloadable on the cluster -- the corpus is 494 MB and is deliberately not
    # mirrored, so every rollout would have died on a `ConfigError` about a dataset it never
    # opens.
    #
    # The authoring inputs are checked by `init` and `verify`, which is where they are used
    # and which only ever run on the VM. That is strictly stronger than checking them
    # everywhere: the check now runs at the moment it can still change the outcome.
    def check_paths(self) -> None:
        """What is read wherever a rollout is produced or graded. Checked on load."""
        problems = []
        for label, p in (("paths.runner", self.paths.runner),
                         ("paths.type_grader", self.paths.type_grader),
                         ("paths.semantic_grader", self.paths.semantic_grader),
                         ("paths.harness_evolution", self.paths.harness_evolution)):
            if not p.exists():
                problems.append(f"{label}: {p} does not exist")
        if problems:
            raise ConfigError("configuration problems:\n  " + "\n  ".join(problems))

    def check_authoring_paths(self) -> None:
        """What only the machine that CUTS THE SPLITS and seeds evolution needs.

        Run by `init` and `verify`, never by `load`. The RL phase reads the `train.parquet`
        that `rl.prepare` already wrote and the harness copy already in its run directory, so
        none of these exist on the cluster and none of them need to.
        """
        problems = []
        for label, p in (("harness.seed", self.harness_seed),
                         ("paths.dataset_dir", self.paths.dataset_dir)):
            if not p.exists():
                problems.append(f"{label}: {p} does not exist")
        for p in self.paths.excluded_uuids:
            if not p.is_file():
                problems.append(f"paths.excluded_uuids: {p} does not exist. A missing "
                                f"exclusion list silently trains on held-out problems, so "
                                f"this is fatal rather than a warning.")
        if problems:
            raise ConfigError("configuration problems:\n  " + "\n  ".join(problems))

    def check_reward_matches_shared_definition(self) -> None:
        """Assert this table names the same outcomes `rlhevo_training/reward.py` does.

        The strings are a WIRE FORMAT -- they are the keys of every recorded fitness and every
        episode's outcome -- so a rename upstream must break here rather than silently produce
        a KeyError three hours into a step. Costs an import; run by `verify`.
        """
        shared = hevo_link.fitness().reward
        if tuple(RUNG_NAMES) != tuple(shared.OUTCOMES):
            raise ConfigError(
                f"outcome names have drifted: this package has {RUNG_NAMES}, "
                f"rlhevo_training/reward.py has {shared.OUTCOMES}. Every recorded number in "
                f"both packages is keyed by these strings.")

    # -- convenience ---------------------------------------------------------
    @property
    def run_root(self) -> Path:
        return self.paths.run_root

    def epoch_dir(self, epoch: int) -> Path:
        return self.run_root / f"epoch_{epoch:02d}"

    def splits_dir(self) -> Path:
        return self.run_root / "splits"

    def snapshot(self) -> dict:
        return {"frozen": self.frozen, "fingerprint": self.fingerprint,
                "source": str(self.source)}
