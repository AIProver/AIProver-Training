#!/usr/bin/env python3
"""Stage a TRIVIAL-task RL smoke: rollout -> reward -> BACKPROP -> checkpoint -> weight sync.

    python3 cluster/prepare_trivial_smoke.py [--nodes 8] [--steps 2]
    # then submit the sbatch line it prints

WHAT THIS IS FOR, AND WHAT IT IS NOT
    Stage 3 is green on real problems (job 998903: 8/8 compile, mean_reward 0.650 against ablation
    C's 0.7677) but BOTH real smokes then died in `update_actor` with CUDA OOM at TP=8, ~1.5 h in.
    The optimizer step, the checkpoint, and the FSDP->vLLM weight sync that follows it have never
    executed. Their cost is dominated by sequence length -- those rollouts trained on 6.7k-45k tokens
    each -- so `1 + 1 = 2` problems shrink the backward pass by an order of magnitude and let the
    whole loop close in one gh-dev allocation instead of waiting for 16 nodes on `gh`.

    `--steps 2` is deliberate and is the point: step 2 can only run if step 1's update landed AND its
    weights were synced back into the rollout engine, which is the single most expensive thing to
    discover late.

    It measures PLUMBING, not quality. Every rollout should land on `solved`, so the within-group
    variance and the gradient are both ~0 -- `groups_with_gradient: 0` here is expected and is not a
    failure. Read this smoke for: a `checkpoints/` directory, two step records, and exit 0.

HOW THE TRIVIAL CORPUS BECOMES A REAL CORPUS
    `splits._domain_files` resolves `evolution.task_set.domains` ({domain: filename}) under
    `paths.dataset_dir`, so pointing both at a directory holding one synthetic jsonl makes every
    downstream stage -- splits, sampling, `Task.from_row`, the harness prompt, gold, BEq+ -- run the
    shipped path on the tiny corpus. Three overrides are forced by code that would otherwise refuse:
      * `paths.excluded_uuids: []` -- `splits._check_exclusions_matched` RAISES when an exclusion list
        matches nothing, and the MoME holdout matches nothing here. That guard is right; it is about
        the real corpus.
      * `splits.sizes` shrunk -- `cut()` refuses when the evaluation splits exhaust the corpus.
      * batch kept divisible by the data-parallel size (nodes x gpus_per_node), as `verl` asserts
        INSIDE `update_actor`, i.e. after the step has already been generated and graded.
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import yaml

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import make_trivial_tasks  # noqa: E402  (same directory)

REMOTE_BASE = "/scratch/PROJECT/USER"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=pathlib.Path, default=HERE.parent / "config.yaml")
    ap.add_argument("--run-root", type=pathlib.Path, default=pathlib.Path("/home/USER/rlhevo_trivial"))
    ap.add_argument("--nodes", type=int, default=8)
    ap.add_argument("--steps", type=int, default=2, help="2 proves the weight sync, not just the update")
    ap.add_argument("--problems", type=int, default=4)
    ap.add_argument("--rollouts", type=int, default=2, help="GRPO needs >= 2")
    ap.add_argument("--tasks", type=int, default=0, help="corpus size (default: all trivial tasks)")
    # UNDER THE REPO, NOT THE RUN ROOT. `cluster/reanchor_hevo_config.py` rewrites `paths.dataset_dir`
    # with the REPO root mapping, so a corpus under the run root stays VM-rooted and the node refuses
    # the job in 9 s (`[reanchor] FATAL: still VM-rooted after rewrite: ['dataset_dir=...']`, job
    # 999283). The repo mirror also carries the file to the cluster, which a run-root path would not.
    ap.add_argument("--dataset-dir", type=pathlib.Path,
                    default=HERE.parent.parent / "data" / "trivial")
    ap.add_argument("--response-length", type=int, default=4096)
    ap.add_argument("--rollout-timeout", type=int, default=1200)
    ap.add_argument("--max-turns", type=int, default=16)
    a = ap.parse_args()

    run_root: pathlib.Path = a.run_root
    dataset_dir: pathlib.Path = a.dataset_dir
    n_tasks = make_trivial_tasks.write(dataset_dir / "train_trivial.jsonl", a.tasks)

    raw = yaml.safe_load(a.config.read_text())
    raw["paths"]["run_root"] = str(run_root)
    raw["paths"]["dataset_dir"] = str(dataset_dir)
    raw["paths"]["excluded_uuids"] = []
    raw["paths"]["workspace_root"] = f"{REMOTE_BASE}/w_trivial"

    ev = raw.setdefault("evolution", {})
    ts = ev.setdefault("task_set", {})
    ts["domains"] = {"trivial": "train_trivial.jsonl"}
    ts["per_domain"] = max(2, min(8, n_tasks - 4))
    ro = ev.setdefault("overrides", {}).setdefault("rollout", {})
    ro["timeout"] = a.rollout_timeout
    ro["max_turns_ceiling"] = a.max_turns
    ro["workers"] = a.problems * a.rollouts

    # Evaluation splits must leave rl_train non-empty (`cut()` refuses otherwise) and every size
    # must be > 0 (`Splits.parse` refuses 0 -- an empty held-out split is a silent mistake in a real
    # run). 2 + 2 + 1 of 24 leaves 19 for rl_train.
    raw["splits"]["sizes"] = {"harness_dev": 2, "joint_dev": 2, "locolib_test": 1}

    rl = raw["rl"]
    # The smoke sizes below are set on `rl.cluster`; a per-cluster override would undo them.
    rl.pop("clusters", None)
    rl["cluster"]["system"] = "clustera"
    # THE PARTITION AND WALL CLOCK, set here because production's are wrong for a smoke.
    #     partition   production says `gh`, which measured 571/576 nodes allocated with 408
    #                 jobs queued -- an 8-node smoke there waits days. `gh-dev` waits hours.
    #     time_limit  production OMITS it, so `rl.launch` falls back to `24:00:00`, and
    #                 gh-dev REJECTS anything over its 2 h MaxWall at submit time.
    # The RL-only smoke never hit either, because it is launched by a hand-written `sbatch -p
    # gh-dev -t 01:00:00`. The full loop is not: `interleave.py run` submits through
    # `rl.launch`, which reads these keys -- and job 1001423 went to `gh` because of it.
    rl["clusters"]["clustera"].update({"partition": "gh-dev", "time_limit": "01:00:00"})
    # Serving must outlive an evolution round AND the gate, so it takes gh-dev's maximum.
    raw.setdefault("serving", {}).update({"partition": "gh-dev", "time_limit": "02:00:00"})
    rl["clusters"]["clustera"].update({"trainer_nodes": a.nodes, "gpus_per_node": 1,
                                    "tensor_model_parallel_size": a.nodes,
                                    "pipeline_model_parallel_size": 1})
    rl["steps_per_epoch"] = a.steps
    rl["problems_per_step"] = a.problems
    rl["rollouts_per_problem"] = a.rollouts
    rl["ppo_mini_batch_size"] = a.problems
    rl["max_concurrent_rollouts"] = a.problems * a.rollouts
    # THE WHOLE POINT: a short response budget is what makes the backward pass fit at TP=8.
    rl["response_length"] = a.response_length
    rl["max_model_len"] = 147456
    rl["gpu_memory_utilization"] = 0.55

    dp = a.nodes
    if (a.problems * a.rollouts) % dp:
        print(f"[trivial] batch {a.problems}x{a.rollouts} is not divisible by dp={dp}; verl asserts "
              f"this INSIDE update_actor, after the step has been generated and graded")
        return 2

    out = run_root / "config.trivial.yaml"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(raw, sort_keys=False))

    from rlhevo import evolution, remote, rl as rl_mod, splits
    from rlhevo.config import Config

    cfg = Config.load(out)
    s = splits.build(cfg, force=True)
    print(f"[trivial] corpus   : {n_tasks} tasks -> {dataset_dir}")
    print(f"[trivial] splits   : {s.counts()} fingerprint={s.fingerprint}")
    print(f"[trivial] batch    : {a.problems} problems x {a.rollouts} rollouts x {a.steps} steps, "
          f"response_length {a.response_length}")

    epoch_dir = cfg.epoch_dir(0)
    hevo_config = evolution.render_config(cfg, epoch=0, seed_harness=cfg.harness_seed,
                                          api_base="", policy_id="trivial",
                                          out=epoch_dir / "hevo" / evolution.CONFIG_NAME)
    run_dir = rl_mod.prepare(cfg, epoch=0, harness=cfg.harness_seed,
                             uuids=s.by_name["rl_train"], epoch_dir=epoch_dir,
                             hevo_config=hevo_config, adapter_in=None)
    print(f"[trivial] prepared : {run_dir}")

    c = remote.clustera()
    if not c.alive():
        print("[trivial] clustera socket is down"); return 1
    rr = f"{REMOTE_BASE}/{run_root.name}/epoch_00/rl"
    c.sh(f"mkdir -p {rr}")
    c.push(f"{run_dir}/", rr + "/")
    print(f"[trivial] staged   : clustera:{rr}")
    print(f"\nsbatch -p gh-dev -A ALLOCATION_A -N {a.nodes} --ntasks-per-node=1 -t 01:00:00 "
          f"-J rlhevo_trivial \\\n"
          f"  -o {rr}/slurm_%j.out \\\n"
          f"  --export=ALL,RLHEVO_PKG_DIR={REMOTE_BASE}/rlhevo,RLHEVO_ENV=clustera.env \\\n"
          f"  {REMOTE_BASE}/rlhevo/verl_config/run_rl_phase.sh {rr}")
    print("\nread it for: checkpoints/ written, TWO step records, exit 0. "
          "`groups_with_gradient: 0` is EXPECTED here -- trivial tasks have no variance.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
