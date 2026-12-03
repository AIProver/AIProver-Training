#!/usr/bin/env python3
"""Write a PEFT adapter from a verl FSDP checkpoint, WITHOUT materialising the base model.

    python3 export_lora_adapter.py <CKPT>/actor [<TARGET_DIR>]

WHY THIS EXISTS RATHER THAN `python -m verl.model_merger merge`
    The documented command cannot run on this model. `merge_and_save` assembles the sharded
    state dict -- which is cheap, and is what we want -- and then hands it to
    `save_hf_model_and_tokenizer`, which:

        model = auto_model_class.from_config(...); model.to_empty(device="cpu")

    materialises a FULL 119B bf16 model in host RAM (~238 GB) on nodes that report 122.87 GiB
    available, and then writes another ~222 GB base model to scratch with `save_pretrained`.
    The adapter we actually want is written as a SIDE EFFECT of that function, on the line
    before the part that OOMs (`base_model_merger.py:419`).

    So this calls verl's shard-merging -- its tested code, including the DTensor placement
    handling -- and then calls `save_lora_adapter` directly, skipping the model entirely.
    Peak memory is the size of the LoRA parameters, not of the policy.

WHAT IT WRITES
    <TARGET_DIR>/lora_adapter/adapter_model.safetensors
    <TARGET_DIR>/lora_adapter/adapter_config.json      (rank/alpha from lora_train_meta.json)

    which is exactly what `rl._latest_adapter` looks for, and what
    `verl_config/serve_policy.sbatch --lora-modules` serves.
"""
import sys
from pathlib import Path


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    local_dir = Path(argv[0]).resolve()
    target_dir = Path(argv[1]).resolve() if len(argv) > 1 else local_dir
    if not local_dir.is_dir():
        print(f"FATAL: {local_dir} is not a directory")
        return 2

    from verl.model_merger.base_model_merger import ModelMergerConfig
    from verl.model_merger.fsdp_model_merger import FSDPModelMerger

    # `hf_model_config_path` is where AutoConfig reads the architecture from. verl's own default
    # for the fsdp backend is <local_dir>/huggingface, which the checkpoint writes (config.json
    # + tokenizer) even when it saves no weights there.
    hf_cfg = local_dir / "huggingface"
    cfg = ModelMergerConfig(
        operation="merge",
        backend="fsdp",
        local_dir=str(local_dir),
        target_dir=str(target_dir),
        hf_model_config_path=str(hf_cfg if hf_cfg.is_dir() else local_dir),
        trust_remote_code=True,
    )
    merger = FSDPModelMerger(cfg)

    # The assembly half of `merge_and_save`, verbatim, minus the save.
    world_size = merger._get_world_size()
    rank_zero = merger._load_rank_zero_state_dict(world_size)
    mesh, mesh_dim_names = merger._extract_device_mesh_info(rank_zero, world_size)
    total_shards, mesh_shape = merger._calculate_shard_configuration(mesh, mesh_dim_names)
    print(f"[export] world_size={world_size} shards={total_shards} mesh={mesh_shape}", flush=True)
    state_dict = merger._load_and_merge_state_dicts(
        world_size, total_shards, mesh_shape, mesh_dim_names)

    n_lora = sum(1 for k in state_dict if "lora_" in k)
    print(f"[export] {n_lora} LoRA tensors of {len(state_dict)} total", flush=True)
    if n_lora == 0:
        # LOUD. The downstream symptom is silent: the loop serves the BASE model and labels it
        # this epoch's policy.
        print("FATAL: the checkpoint contains no LoRA parameters. Either the run trained full "
              "weights, or `actor.checkpoint.save_lora_only` filtered everything away.")
        return 1

    lora_path = merger.save_lora_adapter(state_dict)
    if not lora_path:
        print("FATAL: save_lora_adapter produced nothing")
        return 1
    out = Path(lora_path) / "adapter_model.safetensors"
    if not out.is_file():
        print(f"FATAL: {out} was not written")
        return 1
    print(f"[export] wrote {out} ({out.stat().st_size / 2**20:.1f} MiB)")

    _fix_target_modules(local_dir, Path(lora_path))
    return 0


def _fix_target_modules(local_dir: Path, lora_path: Path) -> None:
    """Rewrite `target_modules` to the REGEX the run was configured with.

    verl derives the field from the weight names it found -- `lora_key.split(".")[-3]`
    (`base_model_merger.py:339`) -- which yields a bare NAME LIST:

        [q_a_proj, q_b_proj, kv_a_proj_with_mqa, kv_b_proj, o_proj,
         gate_proj, up_proj, down_proj]

    That is wrong twice over. Firstly it is imprecise: bare `gate_proj` matches the ROUTED
    experts and the dense MLP as well as `shared_experts.gate_proj`, and those carry no trained
    weights -- the config's regex deliberately selects only the shared experts. Secondly it
    breaks the next epoch outright: `rl._assert_adapter_matches` compares this field against
    `policy.lora_target_modules`, a regex STRING, and a list never equals a string, so epoch 1
    would die with "the adapter targets [...] but this config asks for (?!.*vision_tower)...".

    PEFT accepts either form -- a str is treated as a regex -- so writing the configured regex
    is both more accurate and the one that round-trips.
    """
    import json
    # <run_dir>/checkpoints/global_step_N/actor -> <run_dir>
    verl_yaml = local_dir.parents[2] / "verl.yaml" if len(local_dir.parents) >= 3 else None
    want = None
    if verl_yaml is not None and verl_yaml.is_file():
        try:
            import yaml
            doc = yaml.safe_load(verl_yaml.read_text()) or {}
            want = (((doc.get("actor_rollout_ref") or {}).get("model") or {})
                    .get("target_modules"))
        except Exception as e:                                   # noqa: BLE001
            print(f"[export] could not read {verl_yaml}: {e}")
    cfg_path = lora_path / "adapter_config.json"
    if not isinstance(want, str) or not cfg_path.is_file():
        print(f"[export] WARNING: leaving verl's derived target_modules in place. The next "
              f"epoch's `_assert_adapter_matches` will reject this adapter.")
        return
    d = json.loads(cfg_path.read_text())
    before = d.get("target_modules")
    if before == want:
        return
    d["target_modules"] = want
    cfg_path.write_text(json.dumps(d, ensure_ascii=False, indent=4))
    print(f"[export] target_modules: {before!r} -> the configured regex")


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
