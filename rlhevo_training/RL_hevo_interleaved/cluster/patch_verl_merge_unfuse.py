#!/usr/bin/env python3
"""Apply `unfuse_moe_params` on the MERGE branch too, not just the adapter-only one.

THE BUG. `verl/workers/engine/fsdp/transformer_impl.py` converts packed Transformers-5 MoE
experts into the per-expert keys vLLM's loader places -- but only at the BOTTOM of the
function (line ~1008):

    per_tensor_param = unfuse_moe_params(per_tensor_param, self.model_config.hf_config.model_type)

and the `merge lora` branch never reaches it (line ~986):

    else:  # merge lora
        return self._merged_lora_per_tensor_param(), None      # <- early return

So with `merge=true` the actor ships packed 3-D tensors (`...mlp.experts.gate_up_proj`) that
vLLM's `deepseek_v2.py` has no parameter for; its loader does an unqualified
`params_dict[name]` and raises `KeyError`. This is upstream's bug, present on main, and it
breaks `merge=true` for ANY Transformers-5 packed-MoE model on FSDP -- not just this one.

WHY THIS RUN WANTS THE MERGE BRANCH AT ALL. It is what makes `rollout.load_format: dummy`
usable, and that in turn is what lets the checkpoint on disk be FUSED:

    per-expert on disk   vLLM reads it natively, but transformers must RE-PACK 128 experts
                         per layer at load. That re-pack is why rank 0 needs 220.3 GB of
                         anonymous host memory (measured, job 3451927) and why a quantised
                         load asks for a 93.8 GiB contiguous GPU block (job 955351). Both
                         numbers are what rule out a 213 GB / 95 GiB ClusterA node.
    fused on disk        transformers' native layout: no re-pack, so the safetensors can stay
                         mmap'd and file-backed. vLLM never reads the directory at all under
                         `load_format: dummy` -- it receives weights through this sync.

`unfuse_moe_params` itself is correct for DeepSeek-V3 despite a docstring that says
"Qwen-style MoE": it dispatches on the parameter NAME plus `dim() == 3`, and DeepSeek-V3's
`gate_up_proj` / `down_proj` have exactly the shapes it chunks and indexes. It is simply never
called on this path.

`hf_config.model_type` will be `mistral3` rather than `deepseek_v3`. That is harmless: the
argument only gates a `gpt_oss` special case, and the general path keys off the tensor name.

IDEMPOTENT; `--check` reports without writing so `verify` can assert it before a reservation.
"""
import argparse
import pathlib
import sys

MARKER = "# [rlhevo] unfuse on the merge branch too"

OLD = """                return self._merged_lora_per_tensor_param(), None
"""

NEW = f"""                {MARKER}: the bottom of this function
                # converts packed MoE experts to the per-expert keys vLLM places, and this
                # early return skips it -- so merged weights arrive as 3-D tensors that
                # `deepseek_v2.py` has no parameter for and rejects with a bare KeyError.
                return unfuse_moe_params(
                    self._merged_lora_per_tensor_param(),
                    self.model_config.hf_config.model_type,
                ), None
"""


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
              f"     with lora.merge=true the rollout engine will reject packed MoE tensors")
        return 1
    if s.count(OLD) != 1:
        print(f"FAIL anchor not found exactly once in {p} -- verl's source has moved. "
              f"Re-read the `merge lora` branch before forcing this.")
        return 3

    p.with_suffix(".py.rlhevo-orig-merge").write_text(s)
    p.write_text(s.replace(OLD, NEW))
    print(f"OK   patched {p}  (original kept beside it as .py.rlhevo-orig-merge)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
