#!/usr/bin/env python3
"""Does PATCHED transformers `deepseek_v3` + the fixed config compute the official `mistral4` model?

CPU only, seconds, no checkpoint. Tiny random weights in float32 (transformers 5.10's grouped-MoE
    CPU kernel `torch._grouped_mm` rejects float64; both models run that same kernel), eager attention.

WHY
    The RL trainer loads Leanstral through `deepseek_v3` (the community conversion's type, which vLLM
    and verl's FSDP path need). `cluster/fix_leanstral_config.py` adds Leanstral's keys and
    `cluster/patch_transformers_deepseek_v3_leanstral.py` makes deepseek_v3 honour them. transformers'
    own `mistral4` is the official implementation of this model family. If the two produce the same
    logits from the same weights -- on a sequence long enough to cross `llama_4_scaling`'s threshold --
    the trainer computes Leanstral. The controls prove the test can fail: the community config, and
    each fixed key reverted on its own, must each produce a clear difference.

    The real config's STRUCTURE is kept (MLA with q/kv LoRA, head_dim == qk_rope_head_dim, interleaved
    rope, one shared expert, n_group == topk_group == 1, silu, zero correction bias); sizes shrink and
    `original_max_position_embeddings` drops 8192 -> 16 so a 48-token input exercises llama_4 and yarn.

    run with transformers 5.10.4 (the overlay's version), deepseek_v3 PATCHED:
    python3 check_deepseek_v3_patch_cpu.py
"""
import copy
import sys

import torch
import transformers
from transformers import DeepseekV3Config, DeepseekV3ForCausalLM
from transformers.models.mistral4.configuration_mistral4 import Mistral4Config
from transformers.models.mistral4.modeling_mistral4 import Mistral4ForCausalLM
from transformers.models.deepseek_v3 import modeling_deepseek_v3

ORIG = 16
SIZES = dict(vocab_size=128, hidden_size=64, intermediate_size=64, moe_intermediate_size=16,
             num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4, q_lora_rank=32,
             kv_lora_rank=16, qk_nope_head_dim=8, qk_rope_head_dim=8, v_head_dim=16,
             n_routed_experts=8, num_experts_per_tok=2, n_shared_experts=1, n_group=1, topk_group=1,
             first_k_dense_replace=0, norm_topk_prob=True, routed_scaling_factor=1.0, hidden_act="silu",
             rms_norm_eps=1e-6, max_position_embeddings=1024, rope_interleave=True,
             attention_bias=False, tie_word_embeddings=False, initializer_range=0.2)
YARN = {"rope_type": "yarn", "rope_theta": 10000.0, "factor": 4.0, "original_max_position_embeddings": ORIG,
        "beta_fast": 32.0, "beta_slow": 1.0}


def fixed_ds3() -> DeepseekV3Config:
    """What fix_leanstral_config.py writes (scaled down)."""
    return DeepseekV3Config(**SIZES, head_dim=SIZES["qk_rope_head_dim"], topk_method="noaux_tc",
                            scoring_func="softmax",
                            llama_4_scaling={"original_max_position_embeddings": ORIG, "beta": 0.1},
                            rope_parameters={**YARN, "apply_yarn_scaling": False, "mscale": 1.0,
                                             "mscale_all_dim": 1.0})


def community_ds3() -> DeepseekV3Config:
    """The checkpoint as it was: no llama_4, no mscale keys, sigmoid router."""
    return DeepseekV3Config(**SIZES, head_dim=SIZES["qk_rope_head_dim"], topk_method="noaux_tc",
                            scoring_func="sigmoid", rope_parameters=dict(YARN))


def official_m4() -> Mistral4Config:
    return Mistral4Config(**SIZES, rope_parameters={
        "type": "yarn", "rope_type": "yarn", "rope_theta": 10000.0, "factor": 4.0,
        "original_max_position_embeddings": ORIG, "beta_fast": 32.0, "beta_slow": 1.0,
        "mscale_all_dim": 1.0, "mscale": 1.0, "llama_4_scaling_beta": 0.1,
        "partial_rotary_factor": SIZES["qk_rope_head_dim"] / (SIZES["qk_nope_head_dim"] + SIZES["qk_rope_head_dim"])})


def build(cls, cfg, state=None):
    cfg._attn_implementation = "eager"
    torch.manual_seed(0)
    m = cls(cfg).float().eval()
    if state is not None:
        missing, unexpected = m.load_state_dict(state, strict=False)
        bad_unexp = [k for k in unexpected if not k.endswith("e_score_correction_bias")]
        if missing or bad_unexp:
            raise SystemExit(f"FAIL weight names do not line up: missing={missing[:5]} unexpected={bad_unexp[:5]}")
    return m


def logits(m, ids):
    with torch.no_grad():
        return m(input_ids=ids, use_cache=False).logits


def main() -> int:
    patched = modeling_deepseek_v3.__file__
    if "[rlhevo] leanstral" not in open(patched).read():
        print(f"FAIL {patched} is NOT patched -- run cluster/patch_transformers_deepseek_v3_leanstral.py first")
        return 2
    print(f"transformers {transformers.__version__}, torch {torch.__version__}; deepseek_v3 patched: {patched}")
    torch.manual_seed(1)
    ids = torch.randint(0, SIZES["vocab_size"], (2, 3 * ORIG))

    ds3 = build(DeepseekV3ForCausalLM, fixed_ds3())
    state = ds3.state_dict()
    ref = logits(build(Mistral4ForCausalLM, official_m4(), state), ids)
    fixed = logits(ds3, ids)

    def delta(a, b, lo=0, hi=None):
        return (a[:, lo:hi] - b[:, lo:hi]).abs().max().item()

    ok = True
    d = delta(fixed, ref)
    print(f"\npatched deepseek_v3 + FIXED config  vs official mistral4:  max|dlogit| = {d:.3e}  "
          f"(< {ORIG} tokens {delta(fixed, ref, 0, ORIG):.3e}, >= {ORIG} tokens {delta(fixed, ref, ORIG):.3e})")
    ok &= d < 2e-5
    print("  ->", "MATCH (float32 noise)" if d < 2e-5 else "MISMATCH")

    controls = [("community config (as trained before the fix)", community_ds3())]
    for name, mutate in [("router reverted to sigmoid", lambda c: setattr(c, "scoring_func", "sigmoid")),
                         ("llama_4_scaling removed", lambda c: setattr(c, "llama_4_scaling", None)),
                         ("apply_yarn_scaling reverted to true", lambda c: c.rope_parameters.update({"apply_yarn_scaling": True}))]:
        c = copy.deepcopy(fixed_ds3())
        mutate(c)
        controls.append((name, c))
    print("\ncontrols (each must DIFFER from mistral4, or the test proves nothing):")
    for name, cfg in controls:
        out = logits(build(DeepseekV3ForCausalLM, cfg, state), ids)
        d_all, d_lo, d_hi = delta(out, ref), delta(out, ref, 0, ORIG), delta(out, ref, ORIG)
        differs = d_all > 1e-3
        ok &= differs
        print(f"  {name:44s} max|dlogit| = {d_all:.3e}  (< {ORIG}: {d_lo:.3e}, >= {ORIG}: {d_hi:.3e})  "
              f"{'differs, as it must' if differs else 'DOES NOT DIFFER -- test is blind to this'}")
    print("\nRESULT:", "PASS -- the patched trainer computes the official mistral4 model" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
