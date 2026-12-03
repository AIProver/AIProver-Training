#!/usr/bin/env python3
"""Derive a SMOKE config from the real one, changing only size -- never structure.

THE POINT IS THAT EVERY CODE PATH IS THE PRODUCTION PATH. The smoke must not get its own
launcher, its own render_config or its own reward manager, because then it tests something
other than what runs. So this rewrites `config.yaml` in place-by-copy with the smallest
numbers that still exercise every branch:

  * the smoke model should share the production model's architecture, so `render_config`,
    the FSDP loader, the LoRA targets, vLLM's loader and the weight sync all take the same
    branches the full run will take.
  * one step, four problems, two rollouts -- enough for GRPO to form a group and for the
    optimizer to take a step, which is what makes the WEIGHT SYNC happen. That sync is the
    only thing left that cannot be probed offline.
  * `steps_per_epoch: 1` with `save_every_steps: 1` also forces a checkpoint write, so the
    resume path that the reservation chain depends on is exercised too.
"""
import sys
from pathlib import Path

import yaml

src, dst, model = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
d = yaml.safe_load(src.read_text())

d["policy"]["path"] = model
# LoRA rank stays as-is: the regex and the merge path are what is under test, not the rank.

rl = d["rl"]
# The smoke sizes below are set on `rl.cluster`; a per-cluster override would undo them.
rl.pop("clusters", None)
rl["steps_per_epoch"] = 1
rl["problems_per_step"] = 4
rl["rollouts_per_problem"] = 2
rl["ppo_mini_batch_size"] = 2          # <= problems_per_step, per render_config's assert
rl["save_every_steps"] = 1             # force a checkpoint, exercising resume_mode: auto
# THE LENGTH BUDGET IS NOT A SIZE KNOB AND IS NO LONGER SET HERE.
#     Everything else in this file can be made small because it scales with the MODEL or the
#     BATCH. The prompt does not: it is the HARNESS's system prompt plus its tool schemas,
#     ~15,800 tokens (measured, job 955706), byte-identical whatever model is behind it. This
#     file used to set `prompt_length: 2048`, so every smoke rollout failed `check_prompt_fits`
#     -- a fixture artifact that looked exactly like the real 8192 bug it was hiding.
#
#     Now only the WINDOW is set, and `RL.prompt_length` / `RL.response_length` derive from it,
#     so the smoke cannot express a split the production path could not. 65536 keeps the
#     32768 prompt ceiling the real config gets while leaving a small response budget, which
#     is the part it is legitimate to shrink.
rl["max_model_len"] = 65536
rl["max_concurrent_rollouts"] = 4
# THE ONE PRODUCTION SETTING THIS SMOKE TURNS OFF, and only because the fixture cannot
# satisfy the check it gates. `rollout_corr_helper.py:838` refuses a batch with no unmasked
# response token; a random-weight model never emits a parseable tool call, so every smoke
# rollout is empty and the step dies BEFORE `update_actor` -- which leaves backprop and the
# FSDP -> vLLM weight sync, the two stages that have never run, untestable. The check reads
# `response_mask.any()` across the WHOLE batch, so a single real rollout satisfies it and it
# can only ever fire on a fixture. Production keeps it True.
rl["use_rollout_log_probs"] = False
rl["cluster"] = {"system": "clustera", "time_limit": "01:30:00", "max_reservations": 1}
rl["clusters"]["clustera"] = {
    "partition": "gh-dev", "account": "ALLOCATION_A",
    "trainer_nodes": 1, "gpus_per_node": 1,
    "tensor_model_parallel_size": 1, "pipeline_model_parallel_size": 1,
}
# One node means the multi-node Ray block is inert -- deliberately, so a smoke failure is
# never ambiguous between "the pipeline is broken" and "Ray did not come up".

# UNDER `paths`, NOT AT THE TOP LEVEL. Setting a top-level `run_root` was silently ignored,
# so the smoke inherited the REAL run root and `init --force` re-cut the production splits
# out from under a queued job. They were deterministic and restored exactly, but that was
# luck about the seed, not a safety property.
# THE ROLLOUT TIMEOUT, WHICH IS THE WHOLE RUNTIME OF THIS SMOKE.
#     `agent_loop` takes it from `evolution.overrides.rollout.timeout` (2700 s). The tiny
#     model has RANDOM weights, so it never emits a usable tool call and every rollout runs to
#     that limit -- 8 rollouts at 4 concurrent is ~90 minutes of pure waiting, which is the
#     dev-queue wall. The step would then never complete and the WEIGHT SYNC, the one thing
#     that cannot be probed any other way, would go untested. Five minutes is plenty to prove
#     the harness starts, runs Lean and returns a graded result.
d.setdefault("evolution", {}).setdefault("overrides", {}).setdefault("rollout", {})["timeout"] = 300
d["paths"]["run_root"] = "/home/USER/rlhevo_smoke_run"
d["epochs"] = 1
d["splits"]["sizes"] = {"harness_dev": 40, "joint_dev": 20, "locolib_test": 10}
ev = d.get("evolution", {})
if "task_set" in ev:
    ev["task_set"]["per_domain"] = 2
if "gate" in d:
    d["gate"]["rollouts_per_problem"] = 1

dst.write_text(yaml.safe_dump(d, sort_keys=False, width=100))
print(f"[smoke-cfg] wrote {dst}")
print(f"[smoke-cfg] model={model}")
print(f"[smoke-cfg] {rl['problems_per_step']} problems x {rl['rollouts_per_problem']} rollouts "
      f"= {rl['problems_per_step'] * rl['rollouts_per_problem']} sequences, "
      f"{rl['steps_per_epoch']} step")
