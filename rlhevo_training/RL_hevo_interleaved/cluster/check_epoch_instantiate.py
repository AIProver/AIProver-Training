#!/usr/bin/env python3
"""INSTANTIATE the epoch config, which is what actually validates it.

`main_ppo --cfg job` composes and prints; it does NOT build the structured configs. Every
`__post_init__` assertion in verl therefore survives composition and fires later, when the
trainer builds its workers -- about a minute into a reservation that waited hours.

That is exactly how `[actor] Please set at least one of 'actor.ppo_micro_batch_size' or
'actor.ppo_micro_batch_size_per_gpu'` reached a running 4-node job on ClusterA holding a config
this probe had already reported green.

So: compose the epoch's own config with the launcher's overrides, then call
`hydra.utils.instantiate` on the worker configs the same way verl does.
"""
import sys
from pathlib import Path


def main(run_dir: str, pkg: str) -> int:
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate

    overrides = [
        f"actor_rollout_ref.rollout.agent.agent_loop_config_path={run_dir}/agent.yaml",
        f"reward.reward_manager.module.path={pkg}/rlhevo/reward_manager.py",
        f"data.train_files={run_dir}/train.parquet",
        f"data.val_files={run_dir}/train.parquet",
        f"trainer.default_local_dir={run_dir}/checkpoints",
    ]
    with initialize_config_dir(config_dir=str(Path(run_dir).resolve()), version_base=None):
        cfg = compose(config_name="verl", overrides=overrides)

    bad = 0
    # `actor_rollout_ref.model` is deliberately NOT instantiated: `HFModelConfig` COPIES the
    # checkpoint into /dev/shm when `use_shm` is set, and a probe must not move 222 GB. That
    # instantiation is how the `use_shm` bug was found, so the check did not go away -- it
    # moved to `check_epoch_config.py`, which compares the model size against /dev/shm
    # without touching either.
    # `actor_rollout_ref.ref` is NOT instantiated standalone. Its `_target_` is
    # `FSDPActorConfig`, but its own schema carries the deprecated `log_prob_micro_batch_size`
    # which that dataclass does not accept -- so instantiating the node directly fails on
    # verl's OWN default value. verl does not build it this way; the failure is this probe's,
    # not the config's, and reporting it would train us to ignore the check.
    for name in ("actor_rollout_ref.actor", "actor_rollout_ref.rollout"):
        node = cfg
        for part in name.split("."):
            node = getattr(node, part, None) if node is not None else None
        if node is None:
            print(f"    SKIP {name:34s} not present in this config", flush=True)
            continue
        try:
            # `_convert_="all"` turns ListConfig into list before the dataclasses see it;
            # without it verl's own `NPUToolConfig` asserts on its own default value, which
            # is a probe artefact rather than a fault in the config.
            instantiate(node, _convert_="all")
            print(f"    OK   {name:34s} builds", flush=True)
        except Exception as e:                                      # noqa: BLE001
            bad += 1
            msg = str(e).replace("\n", " ")[:220]
            print(f"    FAIL {name:34s} {type(e).__name__}: {msg}", flush=True)

    print(f"[epochcfg] instantiate failures: {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
