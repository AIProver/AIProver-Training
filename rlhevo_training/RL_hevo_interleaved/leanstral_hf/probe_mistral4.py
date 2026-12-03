"""Dump Mistral4ForCausalLM's real parameter names and shapes, on the meta device.

Authoritative and free: no weights are read, no GPU is touched, but the result is the exact
contract the converter must satisfy. The config comes from transformers' OWN Mistral4Config --
we supply only params.json and the library derives everything else (rope, mscale,
llama_4_scaling_beta, partial_rotary_factor). That is deliberate: every one of those values had
to be reverse-engineered when targeting DeepseekV3, and each reverse-engineered value was a
chance to be wrong.

It also answers the question that decides whether verl can use this at all: does
`AutoModelForCausalLM` resolve a mistral4 checkpoint? verl calls exactly that.
"""
import json
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.models.mistral4 import Mistral4Config, Mistral4ForCausalLM


def config_from_params(model_dir: str, **overrides) -> Mistral4Config:
    p = json.loads(Path(f"{model_dir}/params.json").read_text())
    moe = p["moe"]
    kw = dict(
        vocab_size=p["vocab_size"], hidden_size=p["dim"], intermediate_size=p["hidden_dim"],
        moe_intermediate_size=moe["expert_hidden_dim"], num_hidden_layers=p["n_layers"],
        num_attention_heads=p["n_heads"], num_key_value_heads=p["n_kv_heads"],
        n_shared_experts=moe["num_shared_experts"], n_routed_experts=moe["num_experts"],
        routed_scaling_factor=moe["routed_scale"], kv_lora_rank=p["kv_lora_rank"],
        q_lora_rank=p["q_lora_rank"], qk_rope_head_dim=p["qk_rope_head_dim"],
        qk_nope_head_dim=p["qk_nope_head_dim"], v_head_dim=p["v_head_dim"],
        n_group=moe["num_expert_groups"], topk_group=moe["num_expert_groups_per_tok"],
        num_experts_per_tok=moe["num_experts_per_tok"],
        first_k_dense_replace=moe["first_k_dense_replace"],
        max_position_embeddings=p["max_position_embeddings"], rms_norm_eps=p["norm_eps"],
        tie_word_embeddings=p["tied_embeddings"],
    )
    kw.update(overrides)
    return Mistral4Config(**kw), p


MODEL = sys.argv[1]
cfg, p = config_from_params(MODEL)
print("=== rope_parameters the LIBRARY derived ===")
print(json.dumps(cfg.rope_parameters, indent=2, default=str))
print(f"head_dim={cfg.head_dim}  qk_head_dim={cfg.qk_head_dim}")

checks = [("rope_theta", cfg.rope_parameters.get("rope_theta"), p["rope_theta"]),
          ("factor", cfg.rope_parameters.get("factor"), p["yarn"]["factor"]),
          ("original_max_position_embeddings",
           cfg.rope_parameters.get("original_max_position_embeddings"),
           p["yarn"]["original_max_position_embeddings"]),
          ("beta_fast", cfg.rope_parameters.get("beta_fast"), p["yarn"]["beta"]),
          ("beta_slow", cfg.rope_parameters.get("beta_slow"), p["yarn"]["alpha"]),
          ("llama_4_scaling_beta", cfg.rope_parameters.get("llama_4_scaling_beta"),
           p["llama_4_scaling"]["beta"])]
print("\n=== library default vs params.json ===")
bad = sum(float(g) != float(w) for _, g, w in checks)
for n, g, w in checks:
    print(f"  {n:34s} library={g!r:10s} params.json={w!r:10s} "
          f"{'OK' if float(g) == float(w) else 'MISMATCH'}")
print(f"  -> {'all derived values match' if not bad else f'{bad} MISMATCH(ES)'}")

# The direct class always works; Auto is what verl uses, so it is tested separately below.
with torch.device("meta"):
    m = Mistral4ForCausalLM(cfg)
print(f"\n=== {type(m).__name__}: {len(list(m.named_parameters()))} params ===")
pat, shapes = Counter(), {}
for n, t in m.named_parameters():
    q = re.sub(r"\.\d+\.", ".N.", n)
    pat[q] += 1
    shapes.setdefault(q, tuple(t.shape))
for q, c in sorted(pat.items()):
    print(f"  {c:4d}  {q:56s} {shapes[q]}")
persistent = set(m.state_dict().keys())
buf = [(n, tuple(b.shape)) for n, b in m.named_buffers() if n in persistent]
print(f"\n=== persistent buffers (must come from the checkpoint): {buf or 'none'}")

# CAN verl LOAD THIS? verl calls AutoModelForCausalLM.from_pretrained(path).
print("\n=== the Auto path, which is what verl uses ===")
tiny, _ = config_from_params(MODEL, num_hidden_layers=1, n_routed_experts=4,
                            num_experts_per_tok=2, vocab_size=256)
with tempfile.TemporaryDirectory() as d:
    tiny.save_pretrained(d)
    saved = json.loads(Path(d, "config.json").read_text())
    print(f"  saved model_type   : {saved.get('model_type')!r}")
    print(f"  saved architectures: {saved.get('architectures')!r}")
    try:
        c2 = AutoConfig.from_pretrained(d)
        print(f"  AutoConfig.from_pretrained      -> OK ({type(c2).__name__})")
    except Exception as e:
        print(f"  AutoConfig.from_pretrained      -> FAIL {type(e).__name__}: {str(e)[:120]}")
    try:
        with torch.device("meta"):
            m2 = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(d))
        print(f"  AutoModelForCausalLM.from_config -> OK ({type(m2).__name__})")
    except Exception as e:
        print(f"  AutoModelForCausalLM.from_config -> FAIL {type(e).__name__}: {str(e)[:120]}")
