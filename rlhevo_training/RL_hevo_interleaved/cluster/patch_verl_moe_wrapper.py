#!/usr/bin/env python3
"""Teach verl's MoE weight-loader patch to unwrap a MULTIMODAL wrapper generically.

THE BUG. `verl/utils/vllm/patch.py::patch_vllm_moe_model_weight_loader` finds the module that
owns the decoder layers with

    inner_model = getattr(model, "model", None) or getattr(model, "language_model", None)
    if type(inner_model).__name__ in ("Qwen3MoeLLMForCausalLM", "Qwen3_5MoeForCausalLM"):
        inner_model = inner_model.model          # Qwen3-VL needs one MORE unwrap
    for layer_idx, layer in enumerate(inner_model.layers):

For a plain `DeepseekV3ForCausalLM` one unwrap lands on the `DeepseekV2Model`, which has
`.layers`. For a MULTIMODAL WRAPPER over that backbone -- which is exactly Leanstral's
`Mistral3ForConditionalGeneration` -- the first unwrap lands on the
`DeepseekV3ForCausalLM` itself, and it has no `.layers`:

    RuntimeError: Worker failed with error ''DeepseekV3ForCausalLM' object has no attribute
    'layers''            (measured end to end, job 953868)

verl already knows this shape; it just enumerates the Qwen classes by NAME. So the fix is not
to add a third name -- it is to ask the structural question the names are standing in for.

WHY THIS MATTERS MORE THAN A CRASH. This function is what gives the fused MoE parameters
(`w13_weight` / `w2_weight`) a `weight_loader`, which is how the actor's weights reach the
rollout engine after every optimizer step. It is the FSDP -> vLLM weight sync. Without it the
rollout server cannot even start, which is the good case; the bad case would have been a
silent partial patch.

IDEMPOTENT. Re-running is a no-op, and `--check` reports without writing, so `verify` can
assert the patch is present on a cluster before a reservation is spent finding out.
"""
import argparse
import pathlib
import sys

MARKER = "# [rlhevo] generic multimodal unwrap"

OLD = '''    if type(inner_model).__name__ in ("Qwen3MoeLLMForCausalLM", "Qwen3_5MoeForCausalLM"):
        inner_model = inner_model.model  # Reassign inner_model in Qwen3-vl
'''

NEW = f'''    if type(inner_model).__name__ in ("Qwen3MoeLLMForCausalLM", "Qwen3_5MoeForCausalLM"):
        inner_model = inner_model.model  # Reassign inner_model in Qwen3-vl

    {MARKER}: a multimodal wrapper puts the decoder one level deeper than a bare
    # CausalLM does, so the single unwrap above lands on the *ForCausalLM rather than on the
    # module that owns `.layers`. The Qwen3-VL line handles precisely this, by class name;
    # asking the structural question instead covers every wrapper, including Leanstral's
    # `Mistral3ForConditionalGeneration` over a DeepSeek-V3 backbone.
    for _ in range(2):
        if hasattr(inner_model, "layers"):
            break
        deeper = getattr(inner_model, "model", None) or getattr(inner_model, "language_model", None)
        if deeper is None:
            break
        inner_model = deeper
'''


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path", help="path to verl/utils/vllm/patch.py")
    ap.add_argument("--check", action="store_true", help="report only; change nothing")
    a = ap.parse_args()

    p = pathlib.Path(a.path)
    if not p.is_file():
        print(f"FAIL patch.py not found: {p}")
        return 2
    s = p.read_text()

    if MARKER in s:
        print(f"OK   already patched: {p}")
        return 0
    if a.check:
        print(f"FAIL NOT patched: {p}\n"
              f"     the rollout server will die with "
              f"\"'DeepseekV3ForCausalLM' object has no attribute 'layers'\"")
        return 1
    if s.count(OLD) != 1:
        print(f"FAIL anchor not found exactly once in {p} -- verl's source has moved. "
              f"Re-read `patch_vllm_moe_model_weight_loader` before forcing this.")
        return 3

    p.with_suffix(".py.rlhevo-orig").write_text(s)
    p.write_text(s.replace(OLD, NEW))
    print(f"OK   patched {p}  (original kept beside it as .py.rlhevo-orig)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
