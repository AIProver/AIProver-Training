#!/usr/bin/env python3
"""Stop FSDP2 from sharding `lm_head` separately, so the fused PPO kernel can read its weight.

THE BUG, and it is an interaction between two settings this run needs for unrelated reasons.

`verl/utils/fsdp_utils.py::_select_fsdp2_wrap_targets` gives `lm_head` its OWN `fully_shard`
call unless the model ties its embeddings:

    _tie = getattr(model.config, "tie_word_embeddings", False)
    _wrap_by_name = set() if _tie else {"embed_tokens", "lm_head"}

A separately-sharded module's parameters are DTensors, all-gathered by a pre-forward hook that
fires when the module is CALLED. But verl's fused log-prob path never calls it -- it reads the
weight as an ATTRIBUTE, `verl/models/transformers/dense_common.py:123`:

    fused_linear_for_ppo.forward(hidden_states=..., vocab_weights=self.lm_head.weight, ...)

so the hook never runs, the weight is still sharded, and
`verl/utils/experimental/torch_functional.py:33` does `hidden_states @ vocab_weights.t()` with
one plain tensor and one DTensor:

    RuntimeError: aten.mm.default got mixed torch.Tensor and DTensor, need to convert all
    torch.Tensor to DTensor before calling distributed operators!   (measured, job 955019)

WHY NEITHER SETTING CAN SIMPLY BE TURNED OFF.

  `tie_word_embeddings: False` is not a preference. The checkpoint's top-level config says
  `true` while its `text_config` says `false`, and verl reads the top-level one for TWO
  decisions: this wrap policy, and `use_meta_tensor = not tie_word_embeddings`, which is what
  makes non-zero ranks skip materialising the whole 223 GB checkpoint in host RAM. Leaving it
  `true` also hits verl's own note, `# NOTE(fix me): tie_word_embedding causes meta_tensor
  init to hang`.

  `use_fused_kernels: True` is not a preference either. `_compute_old_log_prob` passes
  `calculate_entropy=True` unconditionally, so the unfused path materialises an fp32
  [response_length, 131072] logits tensor every step. At this run's 122880-token responses
  that is tens of terabytes.

THE FIX is the narrower of the two: keep `embed_tokens` sharded and leave `lm_head` to the
ROOT's parameter group. The root is unsharded in its own pre-forward and, per verl's own
comment, "fsdp2 will not reshard_after_forward for root module" -- so the weight is a plain
tensor for the whole forward, which is exactly what the fused kernel needs.

THE COST is one un-sharded `lm_head` per rank during forward: 131072 x 4096 in bf16 = 1.07 GB.
Against 94 GB of HBM with ~35 GB spare at TP=8, that is affordable, and it buys back the
fused kernel, which saves orders of magnitude more.

IDEMPOTENT, and `--check` reports without writing so `verify` can assert it before a
reservation is spent discovering it is missing.
"""
import argparse
import pathlib
import sys

MARKER = "# [rlhevo] lm_head stays in the root's param group"

OLD = '''    _tie = getattr(model.config, "tie_word_embeddings", False)
    _wrap_by_name = set() if _tie else {"embed_tokens", "lm_head"}
'''

NEW = f'''    _tie = getattr(model.config, "tie_word_embeddings", False)
    _wrap_by_name = set() if _tie else {{"embed_tokens", "lm_head"}}

    {MARKER}: verl's fused PPO log-prob path reads
    # `self.lm_head.weight` as an attribute (models/transformers/dense_common.py), which
    # bypasses the pre-forward hook that would all-gather it. Sharded separately, that weight
    # is still a DTensor when `hidden_states @ vocab_weights.t()` runs, and the matmul refuses
    # the mix. Left to the root's group it is unsharded for the whole forward.
    _wrap_by_name.discard("lm_head")
'''


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path", help="path to verl/utils/fsdp_utils.py")
    ap.add_argument("--check", action="store_true", help="report only; change nothing")
    a = ap.parse_args()

    p = pathlib.Path(a.path)
    if not p.is_file():
        print(f"FAIL fsdp_utils.py not found: {p}")
        return 2
    s = p.read_text()

    if MARKER in s:
        print(f"OK   already patched: {p}")
        return 0
    if a.check:
        print(f"FAIL NOT patched: {p}\n"
              f"     the actor will die in compute_log_prob with \"aten.mm.default got mixed "
              f"torch.Tensor and DTensor\"")
        return 1
    if s.count(OLD) != 1:
        print(f"FAIL anchor not found exactly once in {p} -- verl's source has moved. "
              f"Re-read `_select_fsdp2_wrap_targets` before forcing this.")
        return 3

    p.with_suffix(".py.rlhevo-orig").write_text(s)
    p.write_text(s.replace(OLD, NEW))
    print(f"OK   patched {p}  (original kept beside it as .py.rlhevo-orig)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
