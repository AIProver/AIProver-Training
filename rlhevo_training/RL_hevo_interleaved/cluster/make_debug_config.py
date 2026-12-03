#!/usr/bin/env python3
"""Derive a ONE-HOUR debug config from the real one: real model, real cluster, tiny workload.

The point of a short reservation is to exercise every stage END TO END, not just the parts
that happen early. With the production numbers a single RL step is ~2 h (32 problems x 8
rollouts, each running a Lean harness), so a one-hour job reaches the rollout server and stops
there -- which leaves backprop, the FSDP->vLLM weight sync and the checkpoint untested, and
those are exactly the stages nothing offline can reach.

So: the MODEL, the CLUSTER, the topology and every verl setting stay as they are in production.
Only the amount of work shrinks -- 4 problems x 2 rollouts, one step, a 5-minute harness
timeout -- which is enough for GRPO to form a group, take an optimizer step, sync the weights
back into vLLM and write a checkpoint.
"""
import sys
from pathlib import Path

import yaml

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
d = yaml.safe_load(src.read_text())

rl = d["rl"]
rl["steps_per_epoch"] = 1
rl["problems_per_step"] = 4
rl["rollouts_per_problem"] = 2
rl["ppo_mini_batch_size"] = 2          # <= problems_per_step, per render_config's assert
rl["save_every_steps"] = 1             # force a checkpoint, exercising resume_mode: auto
rl["max_concurrent_rollouts"] = 4
rl["cluster"]["time_limit"] = "01:00:00"
rl["cluster"]["max_reservations"] = 1

# The harness timeout dominates the wall for a policy that has not been trained yet, and the
# agent loop reads it from `evolution.overrides.rollout.timeout` (2700 s by default).
d.setdefault("evolution", {}).setdefault("overrides", {}).setdefault("rollout", {})["timeout"] = 300
d["paths"]["run_root"] = "/home/USER/rlhevo_debug_run"
d["epochs"] = 1
d["splits"]["sizes"] = {"harness_dev": 40, "joint_dev": 20, "locolib_test": 10}
if "task_set" in d.get("evolution", {}):
    d["evolution"]["task_set"]["per_domain"] = 2
if "gate" in d:
    d["gate"]["rollouts_per_problem"] = 1

dst.write_text(yaml.safe_dump(d, sort_keys=False, width=100))
print(f"[debug-cfg] {dst}")
print(f"[debug-cfg] model   {d['policy']['path']}")
print(f"[debug-cfg] cluster {rl['cluster']['system']}  "
      f"{rl['clusters'][rl['cluster']['system']]['trainer_nodes']} node(s) x "
      f"{rl['clusters'][rl['cluster']['system']]['gpus_per_node']} gpu")
print(f"[debug-cfg] work    {rl['problems_per_step']} problems x {rl['rollouts_per_problem']}"
      f" rollouts = {rl['problems_per_step']*rl['rollouts_per_problem']} sequences, "
      f"{rl['steps_per_epoch']} step, {d['evolution']['overrides']['rollout']['timeout']}s timeout")
