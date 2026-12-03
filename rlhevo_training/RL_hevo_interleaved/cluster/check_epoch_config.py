#!/usr/bin/env python3
"""Validate the composed EPOCH config against the node it will actually train on.

`check_verl_api.py` composes `verl_config/grpo.yaml`, the base. The trainer reads
`<run_dir>/verl.yaml`, which `rl.render_config` writes on the VM and `rl.launch` rsyncs to
the cluster verbatim -- so every key that distinguishes the two lives in the half nothing
composed. Three were wrong at once, and each would have burned a 24 h reservation:

  * `data.train_files` pointed at `/home/USER/...`, which exists on the VM and not here;
  * `data.continuous_token` was unset, so verl leaves `AgentLoopBase.continuous_token_builder`
    None and `Trace`'s first `build_initial_tokens` is an AttributeError;
  * `trainer.save_freq` equalled `total_training_steps`, so the single checkpoint was due at
    a step the wall clock does not reach and `resume_mode: auto` would find nothing.

Usage: check_epoch_config.py <composed.yaml>
"""
import json
import os
import sys

import yaml

FAIL, OK = "FAIL", "OK  "


def main(path: str) -> int:
    doc = yaml.safe_load(open(path))

    def get(dotted: str):
        cur = doc
        for key in dotted.split("."):
            if not isinstance(cur, dict) or key not in cur:
                return "<ABSENT>"
            cur = cur[key]
        return cur

    bad = 0

    def check(ok: bool, label: str, value, note: str = "") -> None:
        nonlocal bad
        bad += 0 if ok else 1
        suffix = "" if ok else (f"   <- {note}" if note else "")
        print(f"    {OK if ok else FAIL} {label:52s} {value}{suffix}")

    # Resolved against THIS node, which is the only place the answer means anything: every
    # one of these was a VM path that passed every check ever run on the VM.
    for key in ("data.train_files", "data.val_files",
                "reward.reward_manager.module.path",
                "actor_rollout_ref.rollout.agent.agent_loop_config_path",
                "actor_rollout_ref.model.path"):
        v = get(key)
        check(isinstance(v, str) and os.path.exists(v), key, v, "does not exist on this node")

    d = get("trainer.default_local_dir")
    check(isinstance(d, str) and os.access(os.path.dirname(d.rstrip("/")) or "/", os.W_OK),
          "trainer.default_local_dir (writable)", d, "not writable from this node")

    check(get("data.continuous_token.enable") is True,
          "data.continuous_token.enable", repr(get("data.continuous_token.enable")),
          "agent loop gets builder=None and rollout 1 dies")

    # `use_shm` COPIES THE WHOLE CHECKPOINT into /dev/shm. The policy is 222 GB and a ClusterA
    # GH200 node has 119 GB of it, so the copy fails after the job has started -- measured on
    # a compute node. Checked by arithmetic here rather than by attempting it.
    if get("actor_rollout_ref.model.use_shm") is True:
        import shutil
        mp = get("actor_rollout_ref.model.path")
        need = sum(f.stat().st_size for f in __import__("pathlib").Path(mp).glob("*.safetensors")) \
            if isinstance(mp, str) and os.path.isdir(mp) else 0
        free = shutil.disk_usage("/dev/shm").free if os.path.isdir("/dev/shm") else 0
        check(free > need, "use_shm fits in /dev/shm",
              f"need {need / 2**30:.0f} GiB, free {free / 2**30:.0f} GiB",
              "the checkpoint copy will fail after the job has started")
    else:
        print(f"    {OK} {'use_shm':52s} off (loads from the shared filesystem)")

    # vLLM REFUSES `max_model_len > max_position_embeddings`, and it does so when the rollout
    # server starts -- after Ray, the dataloader and the worker group are all up. The model's
    # own config.json is the only place the limit is written, and it is not readable from the
    # VM (the checkpoint lives on /work), so this belongs here rather than in render_config.
    mp, mml = get("actor_rollout_ref.model.path"), get("actor_rollout_ref.rollout.max_model_len")
    if isinstance(mp, str) and os.path.isdir(mp) and isinstance(mml, int):
        try:
            with open(os.path.join(mp, "config.json")) as fh:
                mpe = int(json.load(fh).get("max_position_embeddings", 0))
        except Exception:                                           # noqa: BLE001
            mpe = 0
        if mpe:
            check(mml <= mpe, "max_model_len <= model context",
                  f"{mml} <= {mpe}", "vLLM refuses this when the rollout server starts")

    sf, ts = get("trainer.save_freq"), get("trainer.total_training_steps")
    check(isinstance(sf, int) and isinstance(ts, int) and 0 < sf < ts,
          "trainer.save_freq < total_training_steps", f"{sf} < {ts}",
          "nothing on disk to resume from when the reservation ends")

    print(f"[epochcfg] config failures: {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
