#!/usr/bin/env python3
"""Make transformers' `deepseek_v3` compute LEANSTRAL, not DeepSeek-V3, when the config says so.

THE BUG IT FIXES
    RL's checkpoints (`policy.path`, `serve_path`) carry `text_config.model_type: deepseek_v3` —
    the community BF16 conversion `leanstral_hf/LEANSTRAL_HF.md` §6 warns about. That type is
    what vLLM's native loader and verl's FSDP path need, so it stays. But Leanstral is not
    DeepSeek-V3 in three places, and transformers' `modeling_deepseek_v3.py` hardcodes DeepSeek's
    choice in each (job 998544: mean reward 0.144 vs ablation C's 0.7677, agent lost from turn 1):

      router       DeepSeek: sigmoid + correction bias.   Leanstral: SOFTMAX (params.json
                   has no bias; vLLM's mistral remapper sets `scoring_func: softmax`; transformers'
                   own `mistral4` uses `.softmax(-1)`). The checkpoint's bias is all zeros and
                   `n_group == topk_group == 1`, so softmax is the ONLY difference.
      attn scale   DeepSeek `deepseek_yarn`: softmax scale x mscale^2 (~2.2) when mscale_all_dim
                   is set. Leanstral `apply_scale: false` -> vLLM's `deepseek_llama_scaling`: NO
                   extra factor (vLLM deepseek_v2.py applies it only for `deepseek_yarn`).
      llama_4      Leanstral multiplies q by `1 + beta*log(1 + floor(pos/8192))`. deepseek_v3 has
                   no such code. Identity below 8,192 tokens; every RL prompt is >= 15k.

    `cluster/fix_leanstral_config.py` writes the config keys (`scoring_func: softmax`,
    `rope_parameters.apply_yarn_scaling: false` + `mscale`/`mscale_all_dim: 1`, `llama_4_scaling`)
    that vLLM 0.27.1's `deepseek_v2.py` already honours natively. This patch makes the TRAINER read
    the same keys, so the actor and the rollout engine compute one model — the one C was served.
    Every branch is gated on a config key, so a real DeepSeek-V3 config is unaffected.

    python3 patch_transformers_deepseek_v3_leanstral.py <verlenv>/transformers/models/deepseek_v3/modeling_deepseek_v3.py [--check]

IDEMPOTENT. `--check` reports without writing. Anchors must match exactly once or it refuses.
"""
import argparse
import pathlib
import shutil
import sys

MARKER = "# [rlhevo] leanstral"

EDITS = [
    ("router scoring",
     """        router_logits = router_logits.sigmoid()
        router_logits_for_choice = router_logits + self.gate.e_score_correction_bias
""",
     f"""        {MARKER}: Leanstral routes with SOFTMAX (params.json; vLLM's mistral remapper; transformers'
        # own mistral4). The config says which; a DeepSeek-V3 config keeps sigmoid.
        if getattr(self.config, "scoring_func", "sigmoid") == "softmax":
            router_logits = router_logits.softmax(-1)
        else:
            router_logits = router_logits.sigmoid()
        router_logits_for_choice = router_logits + self.gate.e_score_correction_bias
"""),
    ("attention mscale",
     """            if mscale_all_dim:
                mscale = yarn_get_mscale(scaling_factor, mscale_all_dim)
                self.scaling = self.scaling * mscale * mscale
""",
     f"""            {MARKER}: `apply_yarn_scaling: false` (params.json `yarn.apply_scale`) means NO softmax
            # rescale -- vLLM deepseek_v2.py applies mscale^2 only for `deepseek_yarn`.
            if mscale_all_dim and self.config.rope_parameters.get("apply_yarn_scaling", True):
                mscale = yarn_get_mscale(scaling_factor, mscale_all_dim)
                self.scaling = self.scaling * mscale * mscale
"""),
    ("llama_4 query scale",
     """        query_states = torch.cat((q_pass, q_rot), dim=-1)
        key_states = torch.cat((k_pass, k_rot), dim=-1)
""",
     f"""        query_states = torch.cat((q_pass, q_rot), dim=-1)
        key_states = torch.cat((k_pass, k_rot), dim=-1)

        {MARKER}: llama_4_scaling, q *= 1 + beta*log(1 + floor(pos / orig)), exactly as transformers'
        # mistral4 and vLLM deepseek_v2.py (`_get_llama_4_scaling`). Identity below `orig` tokens.
        _l4 = getattr(self.config, "llama_4_scaling", None)
        if _l4:
            _pos = kwargs.get("position_ids")
            if _pos is None:
                raise RuntimeError("llama_4_scaling is configured but DeepseekV3Attention received no "
                                   "position_ids; the query scale cannot be computed")
            _scale = 1 + _l4["beta"] * torch.log(
                1 + torch.floor(_pos.to(torch.float32) / _l4["original_max_position_embeddings"]))
            query_states = query_states * _scale[:, None, :, None].to(query_states.dtype)
"""),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path", help="…/transformers/models/deepseek_v3/modeling_deepseek_v3.py")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    p = pathlib.Path(a.path)
    if not p.is_file():
        print(f"FAIL not found: {p}")
        return 2
    s = p.read_text()
    if s.count(MARKER) >= len(EDITS):
        print(f"OK   already patched ({s.count(MARKER)} markers): {p}")
        return 0
    if a.check:
        print(f"FAIL NOT patched: {p}\n     the trainer computes DeepSeek-V3 routing/scaling, not Leanstral's")
        return 1
    if MARKER in s:
        print(f"FAIL partially patched ({s.count(MARKER)} of {len(EDITS)} markers) -- restore the "
              f".rlhevo-orig-leanstral copy and re-run")
        return 3
    for name, old, new in EDITS:
        n = s.count(old)
        if n != 1:
            print(f"FAIL anchor '{name}' found {n} times (need 1) -- transformers' source has moved")
            return 3
    backup = p.with_suffix(".py.rlhevo-orig-leanstral")
    if not backup.exists():
        backup.write_text(s)
    for name, old, new in EDITS:
        s = s.replace(old, new, 1)
    p.write_text(s)
    # A same-length edit once left stale bytecode running; this edit is not same-length, but the
    # cache is cheap to drop and the failure it prevents is silent.
    shutil.rmtree(p.parent / "__pycache__", ignore_errors=True)
    print(f"OK   patched {p} ({len(EDITS)} edits; original kept as {backup.name}; __pycache__ cleared)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
