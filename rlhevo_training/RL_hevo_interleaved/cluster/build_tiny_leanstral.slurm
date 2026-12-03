#!/bin/bash
#SBATCH -J rlhevo_tiny
#SBATCH -o /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -e /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -p gh-dev
#SBATCH -A ALLOCATION_A
#SBATCH -N 1
#SBATCH -t 00:20:00
#
# A TINY MODEL WITH LEANSTRAL'S EXACT ARCHITECTURE, so the whole pipeline can be smoke-tested
# without a 24 h h100 reservation.
#
# NOT "a similar small MoE". Every structural feature that any code path in this loop branches
# on is preserved EXACTLY, and only depth and width are reduced:
#
#   kept   architectures = Mistral3ForConditionalGeneration over a deepseek_v3 text_config
#          MLA:      q_lora_rank / kv_lora_rank / qk_nope / qk_rope / v_head_dim ratios
#          routing:  topk_method=noaux_tc, scoring_func=sigmoid, n_group, topk_group,
#                    norm_topk_prob, routed_scaling_factor, n_shared_experts,
#                    first_k_dense_replace=0
#          vocab:    131072, with the REAL tekken.json/params.json copied beside it, so
#                    `tokenizer_mode='mistral'` and every token id behave identically
#          layout:   PER-EXPERT weights, as `unpack_experts.slurm` produces
#          tie_word_embeddings: the same top-level `true` the real one has, so the
#                    `model.override_config` fix is exercised rather than side-stepped
#
#   shrunk 36 -> 2 layers, 128 -> 8 experts, hidden 4096 -> 1024, moe_inter 2048 -> 256
#
# Result is ~0.7 GB and loads in seconds, so a full RL step costs a dev-queue slot instead of
# a reservation.
set -uo pipefail
set +u; module load hpc-apptainer; set -u
source /scratch/PROJECT/USER/rlhevo/cluster/clustera.env

SRC=${SRC:-/work/PROJECT/USER/leanstral_hf_fused}
DST=${DST:-/work/PROJECT/USER/leanstral_tiny}
BIND=(--bind /scratch --bind /work --bind /tmp)
RUN=("$APPTAINER" exec "${BIND[@]}" --env PYTHONPATH="$VERLENV" --env HF_HUB_OFFLINE=1 "$CONTAINER")

"${RUN[@]}" python3 -u - "$SRC" "$DST" <<'PY'
import json, os, shutil, sys, torch
from pathlib import Path
from safetensors.torch import save_file

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
dst.mkdir(parents=True, exist_ok=True)
cfg = json.loads((src / "config.json").read_text())
t = cfg["text_config"]

# --- shrink, preserving every ratio the code branches on ---------------------------------
t.update(num_hidden_layers=2, n_routed_experts=8, num_experts_per_tok=4,
         hidden_size=1024, intermediate_size=1024, moe_intermediate_size=256,
         num_attention_heads=8, num_key_value_heads=8)
# THE MLA LATENT IS A KERNEL CONSTRAINT, NOT A FREE PARAMETER -- do not shrink it.
#     vLLM sizes its MLA attention head as `kv_lora_rank + qk_rope_head_dim` and only
#     supports particular values. A first attempt set kv_lora_rank=128, giving 128+64=192,
#     and vLLM refused at runtime with
#         ValueError: Head dimension 192 is not supported by MLA.
#     The real model's 256+64 = 320 is supported (job 953603 ran on it). So kv_lora_rank,
#     q_lora_rank, qk_nope_head_dim, qk_rope_head_dim and v_head_dim are all left at their
#     REAL values -- which is what makes this a faithful stand-in rather than merely a small
#     MoE. n_shared_experts, the routing keys and vocab_size are untouched for the same
#     reason.
v = cfg.get("vision_config") or {}
if v:
    v.update(num_hidden_layers=2, hidden_size=256, intermediate_size=512, num_attention_heads=4)
(dst / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

H, I = t["hidden_size"], t["moe_intermediate_size"]
E, L, V = t["n_routed_experts"], t["num_hidden_layers"], t["vocab_size"]
qk_nope, qk_rope, vhd = t["qk_nope_head_dim"], t["qk_rope_head_dim"], t["v_head_dim"]
nh, qlr, kvlr = t["num_attention_heads"], t["q_lora_rank"], t["kv_lora_rank"]
# THE SHARED EXPERT IS SIZED FROM THE MoE INTERMEDIATE, NOT THE DENSE ONE.
#     `DeepseekV3MLP(config, intermediate_size=config.moe_intermediate_size *
#      config.n_shared_experts)`. Using `intermediate_size` produced [1024,1024] weights
#     against a [256,1024] module and transformers refused with
#         RuntimeError: You set `ignore_mismatched_sizes` to `False` ...
#     which is the RIGHT behaviour -- it declined to silently reinitialise three tensors per
#     layer. `first_k_dense_replace: 0` means no layer uses `intermediate_size` at all here.
shared_I = t["moe_intermediate_size"] * t.get("n_shared_experts", 1)

torch.manual_seed(0)
def r(*shape):
    return (torch.randn(*shape) * t.get("initializer_range", 0.02)).to(torch.bfloat16)

w = {}
P = "model.language_model"
w[f"{P}.embed_tokens.weight"] = r(V, H)
w[f"{P}.norm.weight"] = torch.ones(H, dtype=torch.bfloat16)
w["lm_head.weight"] = r(V, H)          # separate from embed_tokens: the model is NOT tied

for i in range(L):
    p = f"{P}.layers.{i}"
    w[f"{p}.input_layernorm.weight"] = torch.ones(H, dtype=torch.bfloat16)
    w[f"{p}.post_attention_layernorm.weight"] = torch.ones(H, dtype=torch.bfloat16)
    # MLA, with the real decomposition
    w[f"{p}.self_attn.q_a_proj.weight"] = r(qlr, H)
    w[f"{p}.self_attn.q_a_layernorm.weight"] = torch.ones(qlr, dtype=torch.bfloat16)
    w[f"{p}.self_attn.q_b_proj.weight"] = r(nh * (qk_nope + qk_rope), qlr)
    w[f"{p}.self_attn.kv_a_proj_with_mqa.weight"] = r(kvlr + qk_rope, H)
    w[f"{p}.self_attn.kv_a_layernorm.weight"] = torch.ones(kvlr, dtype=torch.bfloat16)
    w[f"{p}.self_attn.kv_b_proj.weight"] = r(nh * (qk_nope + vhd), kvlr)
    w[f"{p}.self_attn.o_proj.weight"] = r(H, nh * vhd)
    # MoE: router + shared expert + PER-EXPERT routed experts
    w[f"{p}.mlp.gate.weight"] = r(E, H)
    w[f"{p}.mlp.gate.e_score_correction_bias"] = torch.zeros(E, dtype=torch.float32)
    for n, (a, b) in (("gate_proj", (shared_I, H)), ("up_proj", (shared_I, H)),
                      ("down_proj", (H, shared_I))):
        w[f"{p}.mlp.shared_experts.{n}.weight"] = r(a, b)
    if os.environ.get("FUSE") == "1":
        # transformers' native packing: [E, 2I, H] with gate first, up second; [E, H, I].
        w[f"{p}.mlp.experts.gate_up_proj"] = torch.cat(
            [torch.stack([r(I, H) for _ in range(E)]),
             torch.stack([r(I, H) for _ in range(E)])], dim=1).contiguous()
        w[f"{p}.mlp.experts.down_proj"] = torch.stack([r(H, I) for _ in range(E)]).contiguous()
    else:
        for e in range(E):
            w[f"{p}.mlp.experts.{e}.gate_proj.weight"] = r(I, H)
            w[f"{p}.mlp.experts.{e}.up_proj.weight"] = r(I, H)
            w[f"{p}.mlp.experts.{e}.down_proj.weight"] = r(H, I)

# THE VISION TOWER AND PROJECTOR. Omitting them made this fixture UNFAITHFUL in a way that
# wasted a debugging cycle: `Mistral3ForConditionalGeneration` declares them, so transformers
# reported every one MISSING and randomly initialised them, and the state dict the actor
# shipped did not match what the rollout engine expected -- which presented as a hung weight
# sync (job 954799) and was mistaken for a pipeline bug. The real checkpoint has all of them.
V = v["hidden_size"]; VI = v["intermediate_size"]; VL = v["num_hidden_layers"]
merge = cfg.get("spatial_merge_size", 2)
w["model.vision_tower.ln_pre.weight"] = torch.ones(V, dtype=torch.bfloat16)
w["model.vision_tower.patch_conv.weight"] = r(V, v.get("num_channels", 3),
                                              v["patch_size"], v["patch_size"])
for i in range(VL):
    q = f"model.vision_tower.transformer.layers.{i}"
    for n in ("q_proj", "k_proj", "v_proj", "o_proj"):
        w[f"{q}.attention.{n}.weight"] = r(V, V)
    w[f"{q}.attention_norm.weight"] = torch.ones(V, dtype=torch.bfloat16)
    w[f"{q}.ffn_norm.weight"] = torch.ones(V, dtype=torch.bfloat16)
    w[f"{q}.feed_forward.gate_proj.weight"] = r(VI, V)
    w[f"{q}.feed_forward.up_proj.weight"] = r(VI, V)
    w[f"{q}.feed_forward.down_proj.weight"] = r(V, VI)
# Shapes follow the real checkpoint: merging_layer [V, V*merge^2], linear_1 [T, V],
# linear_2 [T, T], norm [V].
w["model.multi_modal_projector.patch_merger.merging_layer.weight"] = r(V, V * merge * merge)
w["model.multi_modal_projector.norm.weight"] = torch.ones(V, dtype=torch.bfloat16)
w["model.multi_modal_projector.linear_1.weight"] = r(H, V)
w["model.multi_modal_projector.linear_2.weight"] = r(H, H)

save_file(w, str(dst / "model.safetensors"), metadata={"format": "pt"})
total = sum(x.numel() * x.element_size() for x in w.values())
(dst / "model.safetensors.index.json").write_text(json.dumps(
    {"metadata": {"total_size": total},
     "weight_map": {k: "model.safetensors" for k in w}}, indent=2) + "\n")

# THE REAL TOKENIZER AND METADATA, unchanged -- vocab_size was deliberately not shrunk.
for name in ("tekken.json", "params.json", "chat_template.jinja", "preprocessor_config.json"):
    if (src / name).is_file():
        shutil.copy2(src / name, dst / name)

print(f"[tiny] tensors={len(w)}  size={total/2**20:.0f} MiB")
print(f"[tiny] layers={L} experts={E} hidden={H} vocab={V}")
print(f"[tiny] tie_word_embeddings(top)={cfg.get('tie_word_embeddings')} "
      f"(text)={t.get('tie_word_embeddings')}")
print(f"[tiny] topk_method={t.get('topk_method')} scoring_func={t.get('scoring_func')}")
PY
rc=$?
echo "[tiny] build exit=$rc"; [ $rc -ne 0 ] && exit $rc
du -sh "$DST"; ls "$DST"

echo "[tiny] === does vLLM load it natively? ==="
"$APPTAINER" exec --nv "${BIND[@]}" --bind "$VERLENV":/verlenv --env PYTHONPATH=/verlenv \
  --env VLLM_CACHE_ROOT=/tmp/vllmcache "$CONTAINER" python3 -u -c "
from vllm import LLM, SamplingParams
llm = LLM(model='$DST', tensor_parallel_size=1, max_model_len=2048,
          gpu_memory_utilization=0.60, tokenizer_mode='mistral',
          trust_remote_code=True, limit_mm_per_prompt={'image': 0}, enforce_eager=True)
mc = llm.llm_engine.vllm_config.model_config
print('[tiny] vLLM loaded. use_mla =', getattr(mc, 'use_mla', None))
o = llm.generate(['theorem t : 1 = 1 := by'], SamplingParams(temperature=0.0, max_tokens=8))
print('[tiny] generated (gibberish is EXPECTED -- random weights):', repr(o[0].outputs[0].text))
print('[tiny] RESULT: vLLM native OK')
"
echo "[tiny] vllm exit=$?"
