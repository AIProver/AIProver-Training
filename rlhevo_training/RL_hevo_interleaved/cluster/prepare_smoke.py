#!/usr/bin/env python3
"""Prepare a SMALL end-to-end run: rollout -> Lean -> grading -> reward -> checkpoint.

WHY THIS EXISTS
    Everything downstream of "load the weights" has never executed. The real policy can only
    be loaded on ClusterB, whose h100 partition is 24 nodes with a ~16 h wait even for a
    20-minute job -- so "the real model" and "a fast turnaround" are mutually exclusive. This
    runs the SAME code against a stand-in on ClusterA's `gh-dev`, which backfills in minutes.

    Mixtral-8x7B is the stand-in because Leanstral is a Mistral-family MoE (`mistral4`,
    `num_experts_per_tok: 4`) and Mixtral is the same shape one size down: MoE routing, the
    Mistral chat template, and -- like `mistral4` -- NO registered verl ContinuousTokenBuilder
    family, so `agent_loop._continuous_token_builder` picks OUR override for the same reason
    it will in the real run.

ISOLATION IS THE POINT
    A separate `run_root`, a separate remote directory, and an in-memory config override.
    `config.yaml` is never touched, so `policy.path` still names Leanstral and nothing that
    trains for real can pick the stand-in up by accident.
"""
from __future__ import annotations

import argparse
import pathlib
import shutil
import sys

import yaml

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

SMOKE_MODEL = "/work/PROJECT/USER/clustera/smoke_model"
# DERIVED FROM `--run-root`, NEVER A CONSTANT.
#     It used to be a fixed path, so EVERY smoke staged into the same remote directory
#     regardless of its local run root. Preparing a second smoke while a first was running
#     therefore overwrote the live job's verl.yaml, config.yaml, harness.py and train.parquet
#     underneath it: job 961818 was 1h17m into a 16-rollout step when a `--uuids-from` prepare
#     landed on top of it, and it died with no step record, no checkpoint and no error -- the
#     most expensive kind of failure, because it looks like a result.
REMOTE_BASE = "/scratch/PROJECT/USER"


def remote_root(run_root: pathlib.Path) -> str:
    """One remote directory per local run root, so concurrent smokes cannot collide."""
    return f"{REMOTE_BASE}/{pathlib.Path(run_root).name}"


def smoke_config(base: pathlib.Path, run_root: pathlib.Path,
                 real_model: bool = False, preflight: bool = False,
                 nodes: int = 0) -> pathlib.Path:
    raw = yaml.safe_load(base.read_text())

    raw["paths"]["run_root"] = str(run_root)
    # `--real-model` KEEPS LEANSTRAL AND THE PRODUCTION TOPOLOGY. The Mixtral stand-in answers
    # "does the loop close"; it cannot answer "why do rollouts burn 130 turns", because that
    # is a property of THIS policy talking to THIS harness. Job 960143 cost five hours to
    # surface a broken `lake build` that eight stubbed probes could never have seen -- the
    # stub agent loop never starts vibe, never calls a tool, never touches the workspace.
    # Small N + real everything is the configuration that would have caught it in minutes.
    if not real_model:
        raw["policy"]["path"] = SMOKE_MODEL

    rl = raw["rl"]
    # The smoke sizes below are set on `rl.cluster`; a per-cluster override would undo them.
    rl.pop("clusters", None)
    rl["cluster"]["system"] = "clustera"
    # ONE step, a handful of problems. The question is "does the loop close", not "does it
    # learn"; a second step would only repeat what the first proved.
    rl["steps_per_epoch"] = 1
    rl["problems_per_step"] = 4
    rl["rollouts_per_problem"] = 2          # GRPO's minimum: the advantage is within-group
    rl["max_concurrent_rollouts"] = 4
    # THE REWARD BARRIER READS THESE, NOT verl's BATCH. `reward_manager._expected` is
    # `problems_per_step * rollouts_per_problem`, so a smoke that shrank only verl.yaml would
    # park all 8 rollouts waiting for a 256th that never arrives, then sit out the idle flush
    # (`timeout + 1800`). Shrinking them HERE is what makes the barrier close at 8.
    # verl requires `train_batch_size >= ppo_mini_batch_size`, and `train_batch_size` IS
    # `problems_per_step`. Shrinking one without the other is what killed the first smoke.
    rl["ppo_mini_batch_size"] = rl["problems_per_step"]
    # Lean proofs are short. The real 122,880 is sized for the policy's reasoning budget and
    # would make every rollout slow for no extra coverage of the PLUMBING.
    rl["response_length"] = 16384
    # Leanstral serves 1M context; Mixtral's `max_position_embeddings` is 32768 and vLLM
    # refuses `max_model_len` above it. This is a property of the STAND-IN -- the real config
    # keeps 1M, which is checked against the real checkpoint by `check_epoch_config.py`.
    rl["max_model_len"] = 32768
    # Mixtral over TP=2 is ~46 GB per GH200 plus ~2 GB of KV at 32k context. 0.75 collided
    # with the colocated actor (OOM, job 952656) and 0.35 could not even hold the weights
    # ("No available memory for the cache blocks", job 952666). 0.60 = ~58 GB, which fits
    # both with headroom.
    rl["gpu_memory_utilization"] = 0.70

    # NO REFERENCE POLICY, and this is a memory decision rather than an algorithmic one.
    #     `need_reference_policy` is true whenever `use_kl_loss` is, and verl then loads a
    #     SECOND full copy. `render_config` derives `use_kl_loss` from `kl_coef > 0`.
    #     Mixtral is 93 GB, and rank 0 materialises each copy whole
    #     (`fsdp_utils.py:70`) -- 186 GB against a 213 GB ClusterA node, i.e. straight into the
    #     Ray OOM killer at 95%. Dropping the reference halves it. The reference path is
    #     exercised on ClusterB, which has ~1007 GB and does not have to choose.
    rl["kl_coef"] = 0.0

    # Two nodes: 93 GB over TP=2 is ~47 GB per GH200, leaving room for the KV cache. TP must
    # divide `num_key_value_heads` (8 for Mixtral), so 2 is legal.
    # FOUR nodes, not two. Mixtral is 93 GB, so TP=2 leaves ~46 GB of weights per GH200 and
    # the colocated actor pushes it into `cumem_allocator` OOM at every utilisation tried
    # (0.75, 0.60) or leaves no KV cache at all (0.35). TP=4 is ~23 GB/GPU, which fits with
    # room. TP must divide `num_key_value_heads` (8 for Mixtral), so 4 is legal.
    # `--nodes` TRADES TOPOLOGY FIDELITY FOR QUEUE TIME, DELIBERATELY.
    #     Production is 16 nodes at TP=16, and that is the configuration measured stable
    #     (job 960203: 5/5 steps, 5 checkpoints, exit 0). But `gh` is 400+ jobs deep and
    #     `qdevelopment` caps a user at 8 nodes for 2 h, so the faithful topology can only be
    #     run on the slow queue.
    #
    #     8 nodes at TP=8 is NOT equivalent -- it fails stochastically in vLLM's
    #     `wake_up`/`update_weights` handshake, managing 1-3 of 5 steps, because the MoE
    #     expert gather is ~4.3 GB at TP=8 against ~3 GiB of margin (it halves to ~2 GB at
    #     TP=16). What it IS good for is everything that happens BEFORE the actor update:
    #     rollout quality, tool calls, Lean, the reward. Those are the questions that need a
    #     fast loop, and they are answered ~40 minutes in whether or not the step then OOMs.
    #
    #     So: use `--nodes 8` to learn about ROLLOUTS quickly, and the default 16 on `gh` to
    #     learn whether the whole step closes. Do not read a TP=8 OOM as a regression.
    if nodes:
        rl["clusters"]["clustera"].update(
            {"trainer_nodes": nodes, "gpus_per_node": 1,
             "tensor_model_parallel_size": nodes, "pipeline_model_parallel_size": 1})

    if real_model:
        # THE BATCH MUST STILL BE A MULTIPLE OF THE DATA-PARALLEL SIZE.
        #     `verl/utils/config.py:110` asserts
        #         real_train_batch_size % (nnodes * gpus_per_node) == 0
        #     where real_train_batch_size = problems_per_step * rollouts_per_problem. A smoke
        #     is allowed to be small; it is NOT allowed to be smaller than dp. 4 x 2 = 8 was
        #     legal at 8 nodes and died 78 s into job 961332 at 16 with
        #     "real_train_batch_size (8) must be divisible by minimal possible batch size (16)".
        #     So derive it from the cluster instead of hardcoding, and it cannot drift again
        #     when the topology changes.
        vc = rl["clusters"]["clustera"]
        dp = int(vc.get("trainer_nodes", 1)) * int(vc.get("gpus_per_node", 1))
        rl["problems_per_step"] = max(1, dp // int(rl["rollouts_per_problem"]))
        # `ppo_mini_batch_size` must also divide dp (job 957679 asserts it INSIDE update_actor,
        # i.e. after the whole step has been generated and graded).
        rl["ppo_mini_batch_size"] = rl["problems_per_step"]
        # EVERY ROLLOUT OF THE STEP AT ONCE. The flat 4 above was sized for 4 x 2 and, once the
        # batch grows with dp, leaves half the step queued behind the other half (job 998422:
        # 8 x 2 on a cap of 4). The step cannot close before its slowest group does, so a
        # smoke gains nothing from a lower cap. 8 in flight at TP=8 is roughly 45% of the KV
        # cache, measured at 21.7% with 3-4 in flight (job 998421).
        rl["max_concurrent_rollouts"] = rl["problems_per_step"] * int(rl["rollouts_per_problem"])
        # Leanstral needs the production sharding -- 222 GB does not fit on 4 GH200 with an
        # actor beside it -- and the production context. Only the COUNTS shrink.
        rl["response_length"] = raw["rl"].get("response_length", 114688)
        rl["max_model_len"] = 147456
        rl["gpu_memory_utilization"] = 0.55
        rl["kl_coef"] = raw["rl"].get("kl_coef", 0.001)
    else:
        rl["clusters"]["clustera"].update(
            {"trainer_nodes": 4, "gpus_per_node": 1,
             "tensor_model_parallel_size": 4, "pipeline_model_parallel_size": 1})

    # PREFLIGHT: ONE NODE, NO WEIGHTS, AND IT ANSWERS IN MINUTES.
    #     `--startup-only` stops before the trainer, so nothing here ever loads the 222 GB
    #     checkpoint -- it only reads `config.json`. That makes the node count free to be 1,
    #     which matters because `gh-dev` backfills in minutes where a 16-node `gh` request
    #     queues, and because every error this tier catches is a PATH, IMPORT or CONFIG error
    #     that is identical at 1 node and at 16.
    #
    #     What it proves: the container and overlay resolve, verl/torch/transformers import at
    #     the pinned versions, `rlhevo.*` imports, RLHEVO_CONFIG/HARNESS/HEVO_CONFIG all exist
    #     ON THE NODE, the step dir is writable, and $BASE_MODEL names a real checkpoint whose
    #     config transformers can parse.
    #
    #     What it does NOT prove: memory, Ray across nodes, rollout quality, reward. Those need
    #     tiers 2 and 3. The point is that the cheapest tier runs FIRST -- three consecutive
    #     full-length allocations once died in their first 60 seconds on errors this size.
    #
    #     `render_config` asserts nnodes * gpus_per_node == TP * PP, so all four move together.
    if preflight:
        rl["clusters"]["clustera"].update(
            {"trainer_nodes": 1, "gpus_per_node": 1,
             "tensor_model_parallel_size": 1, "pipeline_model_parallel_size": 1})
        # 1 problem x 2 rollouts. NOT 1 rollout: `config.RL.parse` rejects
        # `rollouts_per_problem < 2` because GRPO normalises the advantage WITHIN the group,
        # so a group of one has no advantage at all. Nothing here generates a rollout anyway --
        # `--startup-only` returns before the trainer -- but the config still has to be a legal
        # one, which is part of what this tier checks.
        rl["problems_per_step"] = 1
        rl["rollouts_per_problem"] = 2
        rl["ppo_mini_batch_size"] = 1
        rl["max_concurrent_rollouts"] = 1

    out = run_root / "config.smoke.yaml"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(raw, sort_keys=False))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=pathlib.Path,
                    default=HERE.parent / "config.yaml")
    ap.add_argument("--run-root", type=pathlib.Path,
                    default=pathlib.Path("/home/USER/rlhevo_smoke"))
    ap.add_argument("--real-run-root", type=pathlib.Path,
                    default=pathlib.Path("/home/USER/rlhevo_run"),
                    help="where to copy the authoritative splits from")
    ap.add_argument("--uuids-from", type=str, default="",
                    help="draw problems from this uuid list / jsonl instead of rl_train "
                         "(use ablation C's eval_set.jsonl for a controlled A/B)")
    ap.add_argument("--real-model", action="store_true",
                    help="use the real Leanstral + production sharding; only counts shrink")
    ap.add_argument("--nodes", type=int, default=0,
                    help="override trainer_nodes AND tensor_model_parallel_size together "
                         "(they must satisfy nnodes*gpus == TP*PP). 8 fits gh-dev's 2 h / "
                         "8-node QoS and answers rollout questions fast; 16 is production.")
    ap.add_argument("--preflight", action="store_true",
                    help="TIER 1: one node, no weights loaded. Prepares a run dir for "
                         "`run_rl_phase.sh --startup-only`, which backfills on gh-dev in "
                         "minutes and catches every path/import/config error before a "
                         "full-size reservation is spent on one.")
    args = ap.parse_args()

    # BEFORE ANYTHING TOUCHES DISK. The first version of this guard ran after
    # `smoke_config`, which had already written `config.smoke.yaml` into the production run
    # root -- refusing correctly while still leaving a file behind.
    # HARD GUARD: this option may NEVER point a production run at ablation C's eval set.
    #     C's 300 problems are its BENCHMARK. Training on them would make every later
    #     comparison against fitness 0.7677 meaningless, and the damage would be invisible
    #     -- the run would look normal and the number would just be wrong. The option only
    #     exists on this script, production draws `rl_train` through `rl.sample_problems`,
    #     and the two write to different roots; this makes that structural instead of
    #     incidental, so a copy-paste into the wrong run_root fails loudly and early.
    _rr = str(pathlib.Path(args.run_root).resolve())
    for _forbidden in ("rlhevo_prod", "rlhevo_run"):
        if _forbidden in _rr:
            print(f"[smoke] REFUSING: {_rr} is a PRODUCTION run root.\n"
                  f"        Two separate reasons, and the guard is deliberately broader than\n"
                  f"        either -- it refuses every smoke here, not just `--uuids-from`:\n"
                  f"          1. staging a smoke into a directory a live job owns overwrites\n"
                  f"             that job's verl.yaml and train.parquet underneath it. Job\n"
                  f"             961818 died 1h17m in with no step record and no error.\n"
                  f"          2. with --uuids-from it would point TRAINING at ablation C's\n"
                  f"             eval set, contaminating the benchmark invisibly.\n"
                  f"        Use a fresh --run-root, e.g. /home/USER/rlhevo_smoke_ab2.")
            return 2

    cfg_path = smoke_config(args.config, args.run_root, real_model=args.real_model,
                            preflight=args.preflight, nodes=args.nodes)

    from rlhevo import evolution, remote, rl, splits
    from rlhevo.config import Config

    cfg = Config.load(cfg_path)
    print(f"[smoke] policy   : {cfg.policy.path}")
    print(f"[smoke] cluster  : {cfg.rl.cluster.get('system')} "
          f"nodes={cfg.rl.cluster.get('trainer_nodes')} "
          f"TP={cfg.rl.cluster.get('tensor_model_parallel_size')}")
    print(f"[smoke] batch    : {cfg.rl.problems_per_step} problems x "
          f"{cfg.rl.rollouts_per_problem} rollouts, {cfg.rl.steps_per_epoch} step")

    # REUSE THE REAL CUT. `splits.build` would draw a DIFFERENT rl_train from the same seed
    # space and the smoke would then be exercising problems the real run never sees -- and,
    # worse, a second fingerprint would exist for the same corpus. Copying keeps one cut.
    real_splits = pathlib.Path(args.real_run_root) / "splits"
    smoke_splits = cfg.splits_dir()
    if not smoke_splits.is_dir():
        if not real_splits.is_dir():
            print(f"[smoke] no splits to reuse at {real_splits}; run `interleave.py init`")
            return 1
        smoke_splits.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(real_splits, smoke_splits)
        print(f"[smoke] splits   : copied from {real_splits} (same cut, same fingerprint)")

    split = splits.load(cfg)

    # `--uuids-from` MAKES THE SMOKE A CONTROLLED A/B INSTEAD OF A FRESH DRAW.
    #     The default samples `rl_train` (17,057 problems), so a 16-problem smoke has ~0.13
    #     expected overlap with ablation C's frozen 300 -- and measured 0. Comparing our 6%
    #     solved against C's 70% across DISJOINT problem sets confounds "the RL path is worse"
    #     with "these problems were harder", and there is no way to tell them apart afterwards.
    #     Pointing the smoke at C's own eval set removes the confound entirely: same problems,
    #     same harness bytes, same weights, and C's per-problem verdicts are already on disk in
    #     `memory_tree/.../eval/host_grades.jsonl` to diff against.
    if args.uuids_from:
        import json as _json
        raw = pathlib.Path(args.uuids_from).read_text().splitlines()
        picked = []
        for line in raw:
            line = line.strip()
            if not line:
                continue
            picked.append(_json.loads(line)["uuid"] if line.startswith("{") else line)
        # Keep only what this corpus actually has, so a stale list fails loudly and small
        # rather than producing rows the loader will drop silently.
        # `SplitSet` is not a dict -- it exposes `by_name` and `__getitem__`, no `.get`.
        known = set()
        for _s in split.by_name.values():
            known |= set(_s)
        keep = [u for u in picked if u in known]
        if not keep:
            print(f"[smoke] none of {len(picked)} uuids in {args.uuids_from} are in this corpus")
            return 1
        print(f"[smoke] uuids    : {len(keep)} of {len(picked)} from {args.uuids_from}")
        # Replace ONLY rl_train, leaving the rest of the cut intact, and do it on a copy so
        # the on-disk split files are untouched.
        import copy as _copy
        split = _copy.deepcopy(split)
        split.by_name["rl_train"] = keep
    epoch_dir = cfg.epoch_dir(0)

    # The SAME two calls the real phase makes, in the same order -- so what this exercises is
    # the shipped path and not a reconstruction of it.
    hevo_config = evolution.render_config(
        cfg, epoch=0, seed_harness=cfg.harness_seed, api_base="", policy_id="smoke",
        out=epoch_dir / "hevo" / evolution.CONFIG_NAME)
    run_dir = rl.prepare(cfg, epoch=0, harness=cfg.harness_seed,
                         uuids=split["rl_train"], epoch_dir=epoch_dir,
                         hevo_config=hevo_config, adapter_in=None)
    print(f"[smoke] prepared : {run_dir}")

    c = remote.clustera()
    if not c.alive():
        print("[smoke] clustera socket is down"); return 1
    rr = f"{remote_root(args.run_root)}/epoch_00/rl"
    c.sh(f"mkdir -p {rr}")
    c.push(f"{run_dir}/", rr + "/")
    print(f"[smoke] staged   : clustera:{rr}")
    nodes = cfg.rl.cluster.get("trainer_nodes")
    if args.preflight:
        # The debug queue, 20 minutes, and STARTUP_ONLY so no weights are ever read.
        print(f"\nsbatch -p {c.dev_partition} -A {c.account} -N {nodes} "
              f"--ntasks-per-node=1 -t 00:20:00 -J rlhevo_preflight \\\n"
              f"  -o {rr}/slurm_%j.out \\\n"
              f"  --export=ALL,RLHEVO_PKG_DIR={REMOTE_BASE}/rlhevo,"
              f"RLHEVO_ENV=clustera.env,RLHEVO_STARTUP_ONLY=1 \\\n"
              f"  {REMOTE_BASE}/rlhevo/verl_config/run_rl_phase.sh {rr}")
    else:
        part, wall = ((c.dev_partition, "02:00:00") if int(nodes or 0) <= 8
                      else (c.partition, "03:00:00"))
        print(f"\nsbatch -p {part} -A {c.account} -N {nodes} "
              f"--ntasks-per-node=1 -t {wall} -J rlhevo_smoke \\\n"
              f"  -o {rr}/slurm_%j.out \\\n"
              f"  --export=ALL,RLHEVO_PKG_DIR={REMOTE_BASE}/rlhevo,RLHEVO_ENV=clustera.env \\\n"
              f"  {REMOTE_BASE}/rlhevo/verl_config/run_rl_phase.sh {rr}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
