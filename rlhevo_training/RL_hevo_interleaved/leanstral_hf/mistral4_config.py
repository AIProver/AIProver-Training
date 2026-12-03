"""Build Leanstral's HF config with transformers' OWN Mistral4Config.

WHY THIS EXISTS, AND WHAT IT REPLACED
    Two earlier attempts targeted `DeepseekV3ForCausalLM`. The first used a config I hand-wrote
    from params.json; the second used vLLM's converter output. Both passed shape parity on all
    14,295 tensors and both failed logit parity, for four separate reasons that shapes cannot
    see: `mscale_all_dim` (I wrote 0.0; the right value is 1), `scoring_func` (transformers'
    DeepseekV3 hardcodes sigmoid; this model is softmax), `head_dim` (vLLM emits 128, but
    transformers builds the ROTARY from it and MLA rotates only 64), and `llama_4_scaling`
    (DeepseekV3 has no such concept).

    `transformers.models.mistral4` exists and was written for this model family. Its config
    DEFAULTS are this checkpoint's values, and its __post_init__ derives every one of the four
    values above correctly, including `partial_rotary_factor = qk_rope/(qk_nope+qk_rope) = 0.5`,
    which is the proper mechanism the `head_dim` hack was standing in for.

    So nothing here is reverse-engineered. params.json supplies the sizes; the library derives
    everything else; and `check_derived()` asserts the library's derived values still equal the
    checkpoint's, so a future checkpoint that differs from the defaults fails loudly.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

# params.json key -> Mistral4Config kwarg. Flat keys first, then the `moe` sub-dict.
_FLAT = {
    "vocab_size": "vocab_size", "dim": "hidden_size", "hidden_dim": "intermediate_size",
    "n_layers": "num_hidden_layers", "n_heads": "num_attention_heads",
    "n_kv_heads": "num_key_value_heads", "kv_lora_rank": "kv_lora_rank",
    "q_lora_rank": "q_lora_rank", "qk_rope_head_dim": "qk_rope_head_dim",
    "qk_nope_head_dim": "qk_nope_head_dim", "v_head_dim": "v_head_dim",
    "max_position_embeddings": "max_position_embeddings", "norm_eps": "rms_norm_eps",
    "tied_embeddings": "tie_word_embeddings",
}
_MOE = {
    "expert_hidden_dim": "moe_intermediate_size", "num_shared_experts": "n_shared_experts",
    "num_experts": "n_routed_experts", "routed_scale": "routed_scaling_factor",
    "num_expert_groups": "n_group", "num_expert_groups_per_tok": "topk_group",
    "num_experts_per_tok": "num_experts_per_tok",
    "first_k_dense_replace": "first_k_dense_replace",
}


def build(model_dir: Path, **overrides):
    """(Mistral4Config, params.json dict). Every size comes from the file, nothing is assumed."""
    from transformers.models.mistral4 import Mistral4Config

    p = json.loads((model_dir / "params.json").read_text())
    kw = {dst: p[src] for src, dst in _FLAT.items() if src in p}
    kw.update({dst: p["moe"][src] for src, dst in _MOE.items() if src in p.get("moe", {})})
    missing = (set(_FLAT.values()) | set(_MOE.values())) - set(kw)
    if missing:
        raise KeyError(f"params.json is missing: {sorted(missing)} -- refusing to fall back to "
                       f"library defaults, because a wrong architectural default produces a "
                       f"model that loads and is silently not this model")
    # tekken.json is the authority on special tokens. The community BF16 conversion of this
    # model got these off by one (bos=0, eos=1), which is why they are read, not assumed.
    tek = json.loads((model_dir / "tekken.json").read_text())
    ids = {s["token_str"]: s["rank"] for s in tek.get("special_tokens", [])}
    for tok, key in (("<s>", "bos_token_id"), ("</s>", "eos_token_id"),
                     ("<pad>", "pad_token_id")):
        if tok in ids:
            kw[key] = ids[tok]
    kw.update(overrides)
    return Mistral4Config(**kw), p


def check_derived(cfg, p: dict) -> list[tuple[str, object, object, bool]]:
    """Assert the library's DERIVED rope values still equal this checkpoint's."""
    rp = cfg.rope_parameters
    rows = [
        ("rope_theta", rp.get("rope_theta"), p["rope_theta"]),
        ("factor", rp.get("factor"), p["yarn"]["factor"]),
        ("original_max_position_embeddings", rp.get("original_max_position_embeddings"),
         p["yarn"]["original_max_position_embeddings"]),
        ("beta_fast", rp.get("beta_fast"), p["yarn"]["beta"]),
        ("beta_slow", rp.get("beta_slow"), p["yarn"]["alpha"]),
        ("llama_4_scaling_beta", rp.get("llama_4_scaling_beta"),
         p["llama_4_scaling"]["beta"]),
        ("partial_rotary_factor", rp.get("partial_rotary_factor"),
         p["qk_rope_head_dim"] / (p["qk_rope_head_dim"] + p["qk_nope_head_dim"])),
    ]
    return [(n, g, w, float(g) == float(w)) for n, g, w in rows]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--out", type=Path, help="directory to save_pretrained the config into")
    a = ap.parse_args()
    cfg, p = build(a.model)

    print("=== derived by transformers, checked against params.json ===")
    rows = check_derived(cfg, p)
    for n, got, want, ok in rows:
        print(f"  {n:34s} library={got!r:10s} params={want!r:10s} {'OK' if ok else 'MISMATCH'}")
    bad = [n for n, _, _, ok in rows if not ok]
    if bad:
        raise SystemExit(f"derived values disagree with the checkpoint: {bad}")
    print(f"  head_dim={cfg.head_dim} qk_head_dim={cfg.qk_head_dim} "
          f"experts={cfg.n_routed_experts} top_k={cfg.num_experts_per_tok}")
    print(f"  bos={cfg.bos_token_id} eos={cfg.eos_token_id} pad={cfg.pad_token_id}")

    if a.out:
        cfg.save_pretrained(str(a.out))
        print(f"\nwrote {a.out}/config.json  (model_type={cfg.model_type})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
