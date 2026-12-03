"""Make `AutoModelForCausalLM` resolve a mistral4 checkpoint.

WHY THIS IS NEEDED
    transformers ships `Mistral4ForCausalLM` and lists "mistral4" in MODEL_MAPPING_NAMES,
    MODEL_FOR_PRETRAINING_MAPPING_NAMES, MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES and both
    classification mappings -- but NOT in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES. Verified on
    5.15.0 and present the same way in 5.10.4.

    That single omission matters because verl (and TRL, and most trainers) load the actor with
    `AutoModelForCausalLM.from_pretrained`.

WHY NOT `AutoModelForCausalLM.register`
    It is the documented API and it does not work here: after calling it,
    `Mistral4Config in AutoModelForCausalLM._model_mapping` is still False and `_extra_content`
    is empty, because the Auto class exposes a freshly-built lazy mapping on each access.
    Measured, not assumed.

So the entry is added to the public name dict instead -- one key, the value transformers itself
would have used. Nothing is monkeypatched and no model code is touched.
"""
from __future__ import annotations


def enable() -> str:
    from transformers.models.auto import modeling_auto

    names = modeling_auto.MODEL_FOR_CAUSAL_LM_MAPPING_NAMES
    if names.get("mistral4") == "Mistral4ForCausalLM":
        return "mistral4 already in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES"
    names["mistral4"] = "Mistral4ForCausalLM"
    return "added mistral4 -> Mistral4ForCausalLM to MODEL_FOR_CAUSAL_LM_MAPPING_NAMES"


if __name__ == "__main__":
    import json
    import tempfile
    from pathlib import Path

    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, __version__
    from transformers.models.mistral4 import Mistral4Config

    print(f"transformers {__version__}")
    print(enable())
    cfg = Mistral4Config(num_hidden_layers=1, n_routed_experts=4, num_experts_per_tok=2,
                         vocab_size=256, hidden_size=64, intermediate_size=128,
                         moe_intermediate_size=64, num_attention_heads=2,
                         num_key_value_heads=2, q_lora_rank=16, kv_lora_rank=8,
                         qk_rope_head_dim=8, qk_nope_head_dim=8, v_head_dim=16)
    with tempfile.TemporaryDirectory() as d:
        cfg.save_pretrained(d)
        try:
            with torch.device("meta"):
                m = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(d))
            print(f"  AutoModelForCausalLM.from_config -> OK ({type(m).__name__})")
        except Exception as e:
            print(f"  AutoModelForCausalLM.from_config -> FAIL {type(e).__name__}: "
                  f"{str(e)[:100]}")
        # A real end-to-end load needs weights; save a randomly-initialised tiny model so the
        # from_pretrained path is exercised for real rather than stubbed.
        with torch.device("cpu"):
            from transformers.models.mistral4 import Mistral4ForCausalLM
            tiny = Mistral4ForCausalLM(cfg)
        tiny.save_pretrained(d)
        try:
            m2 = AutoModelForCausalLM.from_pretrained(d, dtype=torch.bfloat16)
            print(f"  AutoModelForCausalLM.from_pretrained -> OK ({type(m2).__name__}, "
                  f"{sum(p.numel() for p in m2.parameters())} params)")
        except Exception as e:
            print(f"  AutoModelForCausalLM.from_pretrained -> FAIL {type(e).__name__}: "
                  f"{str(e)[:100]}")
