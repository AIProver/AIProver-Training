#!/usr/bin/env python3
"""Load the base weights with `dcp.load`, so no rank ever reads the whole checkpoint.

THE PROBLEM. verl's FSDP2 path loads through a rank-0 broadcast
(`workers/engine/fsdp/transformer_impl.py:452-454`):

    full_state = module.state_dict()
    apply_fsdp2(module, fsdp_kwargs, self.engine_config)
    fsdp2_load_full_state_dict(module, full_state, fsdp_mesh, offload_policy)

`set_model_state_dict(..., broadcast_from_rank0=True)` does stream one tensor at a time, so the
PER-STEP peak is one tensor -- but `full_state` is captured before sharding and held for the
whole load, so rank 0 must read all 222.4 GiB through its own address space. On a node with
212.7 GiB that cannot work, and the failure walked through three disguises before the cause was
clear:

    Ray OOM monitor on    killed workers at 203.06 / 212.75 GB (job 955931)
    monitor off           SIGBUS on 6 of 8 nodes -- Ray's plasma store is a /dev/shm mmap, and
                          tmpfs pages are anonymous, so ~64 GiB of the node could not be
                          reclaimed (jobs 955972, 956026)
    object store capped    SIGBUS gone; the KERNEL OOM killer took the worker instead
                          (job 956034). A genuine shortage, not a heuristic.

THE FIX IS TO STOP FUNNELLING THE CHECKPOINT THROUGH ONE RANK. `torch.distributed.checkpoint`
states the property directly: "each rank only reads data for their local shards", and
`HuggingFaceStorageReader` implements it against safetensors with a real partial read --
`safe_open(...).get_slice(fqn)[slices]` touches only those bytes. With an 8-rank mesh each node
reads ~28 GB instead of one rank reading 223 GB, there is no broadcast at all, and the eight
nodes read Lustre in parallel.

This is not exotic: it is how torchtitan loads DeepSeek-V3 and Kimi-K2, both far larger than any
node's RAM, and the API is public torch (present in every tag from 2.9 through 2.13; this
container has 2.13).

WHAT HAS TO BE HANDLED, and each of these is a real trap:

  * `to_empty()` WIPES rank 0's real weights and every buffer. The LoRA parameters are created
    by `get_peft_model` inside verl's init context and are NOT in the checkpoint, and the rotary
    `inv_freq` buffers are non-persistent so they are not either. Both are captured before the
    wipe and restored after.
  * The FQNs must match. Verified on this model before writing this (job 956067): 579 plan keys,
    0 missing from the checkpoint, 222 checkpoint keys unused (the stripped vision tower and
    projector). PEFT's `base_model.model.` / `.base_layer` decoration is undone with verl's own
    `normalize_peft_param_name` rule.
  * Buffers are broadcast in SORTED name order, because FSDP2 returns them in different orders
    on different ranks and a mismatched order deadlocks NCCL. verl's own loader does this at
    `fsdp_utils.py:503-512`; the same care is taken here.

IDEMPOTENT; `--check` reports without writing so `verify` can assert it before a reservation.
"""
import argparse
import pathlib
import sys

MARKER = "# [rlhevo] load base weights with dcp.load"

OLD = """            full_state = module.state_dict()
            apply_fsdp2(module, fsdp_kwargs, self.engine_config)
            fsdp2_load_full_state_dict(module, full_state, fsdp_mesh, offload_policy)
"""

NEW = '''            __MARKER__, so no rank reads the whole
            # checkpoint. The stock path captures `module.state_dict()` before sharding and
            # broadcasts it from rank 0, which requires rank 0 to read every byte -- 222.4 GiB
            # through a 212.7 GiB node here. `dcp.load` has each rank read only the slices for
            # its own shard (~28 GB on an 8-rank mesh) and needs no broadcast at all.
            import torch.distributed.checkpoint as _dcp
            from torch.distributed.checkpoint import HuggingFaceStorageReader as _HFReader
            from torch.distributed.checkpoint.state_dict import (
                StateDictOptions as _SDOpts, set_model_state_dict as _set_sd)

            def _is_adapter(name):
                return ("lora_" in name) or (".adapter_" in name)

            def _ckpt_name(name):
                # verl's own rule, fsdp_utils.py::normalize_peft_param_name
                return (name.replace("base_model.model.", "")
                            .replace("base_model.", "")
                            .replace(".base_layer", ""))

            # BEFORE to_empty() wipes them: the adapters (created by get_peft_model, absent from
            # the checkpoint) and every materialised buffer (rotary inv_freq is non-persistent,
            # so it is absent too).
            _saved_adapters = {k: v.detach().clone()
                               for k, v in module.state_dict().items() if _is_adapter(k)}
            _saved_buffers = {n: b.detach().clone()
                              for n, b in module.named_buffers() if not b.is_meta}

            # Shard with rank 0 on meta as well. Leaving real weights there makes fully_shard
            # allocate rank 0's shard as fresh CPU memory -- pinned under CPUOffloadPolicy, so
            # neither swappable nor reclaimable -- and then copy it H2D for nothing.
            module = module.to(torch.device("meta"))
            apply_fsdp2(module, fsdp_kwargs, self.engine_config)
            module.to_empty(device=get_device_id())

            _plan = {_ckpt_name(k): v for k, v in module.state_dict().items()
                     if not _is_adapter(k)}
            logger.info(f"dcp.load: {len(_plan)} base tensors from "
                        f"{self.model_config.local_path}; each rank reads only its own shards")
            _dcp.load(_plan, storage_reader=_HFReader(
                path=self.model_config.local_path, thread_count=4))

            # The adapters are ~200 MB at rank 32, so the broadcast path costs nothing and
            # keeps every rank's initialisation identical to rank 0's.
            if _saved_adapters:
                _set_sd(module, _saved_adapters, options=_SDOpts(
                    full_state_dict=True, broadcast_from_rank0=True, strict=False))

            # SORTED, like verl's own loader: FSDP2 returns buffers in different orders on
            # different ranks and a mismatched order deadlocks the broadcast.
            for _name, _buf in sorted(module.named_buffers(), key=lambda x: x[0]):
                if _name in _saved_buffers:
                    _buf.data.copy_(_saved_buffers[_name].to(_buf.device))
                torch.distributed.broadcast(_buf, src=0)
'''.replace("__MARKER__", MARKER)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path", help="path to verl/workers/engine/fsdp/transformer_impl.py")
    ap.add_argument("--check", action="store_true", help="report only; change nothing")
    a = ap.parse_args()

    p = pathlib.Path(a.path)
    if not p.is_file():
        print(f"FAIL transformer_impl.py not found: {p}")
        return 2
    s = p.read_text()

    if MARKER in s:
        print(f"OK   already patched: {p}")
        return 0
    if a.check:
        print(f"FAIL NOT patched: {p}\n"
              f"     rank 0 will try to read the whole checkpoint and the node will OOM")
        return 1
    if s.count(OLD) != 1:
        print(f"FAIL anchor not found exactly once in {p} -- verl's source has moved. "
              f"Re-read the fsdp2 branch of `_build_fsdp_module` before forcing this.")
        return 3

    p.with_suffix(".py.rlhevo-orig-dcp").write_text(s)
    p.write_text(s.replace(OLD, NEW))
    print(f"OK   patched {p}  (original kept beside it as .py.rlhevo-orig-dcp)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
