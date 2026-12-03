#!/usr/bin/env python3
"""A tiny model with Leanstral's EXACT architecture, for smoke tests without a GPU.

Keeps the structural features (Mistral3ForConditionalGeneration over a deepseek_v3
text_config, the MLA ranks, the routing keys, vocab 131072 with the real tekken tokenizer and
chat template, the vision tower and projector) and shrinks only depth and width. Experts are
written in the fused layout transformers uses natively.

    python scripts/make_tiny_leanstral.py --dst $SCRATCH/leanstral_tiny_fused

~0.7 GB, loads in seconds; `sam.model.build()` on it exercises the real module tree.
"""

import argparse
import glob
import json
import os
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file

_CACHES = [h for h in (os.environ.get("HF_HOME"), str(Path.home() / "scratch" / "hf_cache"),
                       str(Path.home() / ".cache/huggingface")) if h]
_CONFIG_GLOB = "hub/models--sahilchachra--Leanstral-1.5-119B-A6B-BF16/snapshots/*/config.json"
_TOK_GLOB = "hub/models--mistralai--Leanstral-1.5-119B-A6B/snapshots/*"


def _find(pattern):
    for h in _CACHES:
        hits = sorted(glob.glob(str(Path(h) / pattern)))
        if hits:
            return hits[-1]
    raise FileNotFoundError(f"{pattern} not found under any of {_CACHES}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="the fused checkpoint's config.json")
    ap.add_argument("--tokenizer-dir", default=None, help="dir with tekken.json, params.json, chat_template.jinja")
    ap.add_argument("--dst", required=True)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--experts", type=int, default=8)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--moe-inter", type=int, default=256)
    a = ap.parse_args()
    cfg_path = Path(a.config or _find(_CONFIG_GLOB))
    tok_dir = Path(a.tokenizer_dir or _find(_TOK_GLOB))
    dst = Path(a.dst)
    dst.mkdir(parents=True, exist_ok=True)

    cfg = json.loads(cfg_path.read_text())
    t = cfg["text_config"]
    t.update(num_hidden_layers=a.layers, n_routed_experts=a.experts, num_experts_per_tok=4,
             hidden_size=a.hidden, intermediate_size=a.hidden, moe_intermediate_size=a.moe_inter,
             num_attention_heads=8, num_key_value_heads=8)
    # MLA latent sizes are kernel constraints (vLLM supports 256+64), NOT free parameters.
    t.setdefault("topk_method", "noaux_tc")
    t.setdefault("scoring_func", "sigmoid")
    v = cfg.get("vision_config") or {}
    if v:
        v.update(num_hidden_layers=2, hidden_size=256, intermediate_size=512, num_attention_heads=4,
                 head_dim=64)
    cfg["hidden_size"] = t["hidden_size"]                # duplicated top-level key
    (dst / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    H, I = t["hidden_size"], t["moe_intermediate_size"]
    E, L, V = t["n_routed_experts"], t["num_hidden_layers"], t["vocab_size"]
    qk_nope, qk_rope, vhd = t["qk_nope_head_dim"], t["qk_rope_head_dim"], t["v_head_dim"]
    nh, qlr, kvlr = t["num_attention_heads"], t["q_lora_rank"], t["kv_lora_rank"]
    shared_I = t["moe_intermediate_size"] * t.get("n_shared_experts", 1)
    torch.manual_seed(0)

    def r(*shape):
        return (torch.randn(*shape) * t.get("initializer_range", 0.02)).to(torch.bfloat16)

    w = {}
    P = "model.language_model"
    w[f"{P}.embed_tokens.weight"] = r(V, H)
    w[f"{P}.norm.weight"] = torch.ones(H, dtype=torch.bfloat16)
    w["lm_head.weight"] = r(V, H)
    for i in range(L):
        p = f"{P}.layers.{i}"
        w[f"{p}.input_layernorm.weight"] = torch.ones(H, dtype=torch.bfloat16)
        w[f"{p}.post_attention_layernorm.weight"] = torch.ones(H, dtype=torch.bfloat16)
        w[f"{p}.self_attn.q_a_proj.weight"] = r(qlr, H)
        w[f"{p}.self_attn.q_a_layernorm.weight"] = torch.ones(qlr, dtype=torch.bfloat16)
        w[f"{p}.self_attn.q_b_proj.weight"] = r(nh * (qk_nope + qk_rope), qlr)
        w[f"{p}.self_attn.kv_a_proj_with_mqa.weight"] = r(kvlr + qk_rope, H)
        w[f"{p}.self_attn.kv_a_layernorm.weight"] = torch.ones(kvlr, dtype=torch.bfloat16)
        w[f"{p}.self_attn.kv_b_proj.weight"] = r(nh * (qk_nope + vhd), kvlr)
        w[f"{p}.self_attn.o_proj.weight"] = r(H, nh * vhd)
        w[f"{p}.mlp.gate.weight"] = r(E, H)
        w[f"{p}.mlp.gate.e_score_correction_bias"] = torch.zeros(E, dtype=torch.float32)
        for n, (x, y) in (("gate_proj", (shared_I, H)), ("up_proj", (shared_I, H)), ("down_proj", (H, shared_I))):
            w[f"{p}.mlp.shared_experts.{n}.weight"] = r(x, y)
        # transformers' native packing: [E, 2I, H] with gate first, up second; [E, H, I].
        w[f"{p}.mlp.experts.gate_up_proj"] = torch.cat(
            [torch.stack([r(I, H) for _ in range(E)]), torch.stack([r(I, H) for _ in range(E)])], dim=1).contiguous()
        w[f"{p}.mlp.experts.down_proj"] = torch.stack([r(H, I) for _ in range(E)]).contiguous()
    if v:
        VH, VI, VL = v["hidden_size"], v["intermediate_size"], v["num_hidden_layers"]
        merge = cfg.get("spatial_merge_size", 2)
        w["model.vision_tower.ln_pre.weight"] = torch.ones(VH, dtype=torch.bfloat16)
        w["model.vision_tower.patch_conv.weight"] = r(VH, v.get("num_channels", 3), v["patch_size"], v["patch_size"])
        for i in range(VL):
            q = f"model.vision_tower.transformer.layers.{i}"
            for n in ("q_proj", "k_proj", "v_proj", "o_proj"):
                w[f"{q}.attention.{n}.weight"] = r(VH, VH)
            w[f"{q}.attention_norm.weight"] = torch.ones(VH, dtype=torch.bfloat16)
            w[f"{q}.ffn_norm.weight"] = torch.ones(VH, dtype=torch.bfloat16)
            w[f"{q}.feed_forward.gate_proj.weight"] = r(VI, VH)
            w[f"{q}.feed_forward.up_proj.weight"] = r(VI, VH)
            w[f"{q}.feed_forward.down_proj.weight"] = r(VH, VI)
        w["model.multi_modal_projector.patch_merger.merging_layer.weight"] = r(VH, VH * merge * merge)
        w["model.multi_modal_projector.norm.weight"] = torch.ones(VH, dtype=torch.bfloat16)
        w["model.multi_modal_projector.linear_1.weight"] = r(H, VH)
        w["model.multi_modal_projector.linear_2.weight"] = r(H, H)

    save_file(w, str(dst / "model.safetensors"), metadata={"format": "pt"})
    total = sum(x.numel() * x.element_size() for x in w.values())
    (dst / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": total}, "weight_map": {k: "model.safetensors" for k in w}}, indent=2) + "\n")
    for name in ("tekken.json", "params.json", "chat_template.jinja", "preprocessor_config.json"):
        if (tok_dir / name).is_file():
            shutil.copy2(tok_dir / name, dst / name)
    print(f"[tiny] {dst}: tensors={len(w)} size={total/2**20:.0f} MiB layers={L} experts={E} hidden={H} vocab={V}")


if __name__ == "__main__":
    main()
