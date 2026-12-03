# Leanstral‑1.5‑119B‑A6B → HuggingFace transformers

Notes from converting `mistralai/Leanstral-1.5-119B-A6B` into something you can **train**
(SFT / LoRA / RL). Everything below was verified on the real checkpoint against a live vLLM
server, on HPC ClusterB + ClusterA, 2026‑08‑28.

---

## 0. Quick start — one script does all of it

```bash
cd rlhevo_training/RL_hevo_interleaved/leanstral_hf
bash prepare.sh status     # what exists already
bash prepare.sh all        # fetch -> convert -> text-only -> reference -> verify
```

`prepare.sh` runs **from the VM** and drives both HPC systems over the persistent ssh
ControlMaster sockets. Every stage is idempotent — it skips whatever is already on disk — so a
re-run after an interruption costs nothing. Stages:

| stage | what it does | where | ~time |
|---|---|---|---|
| `fetch` | download transformers' official converter (repo-only, not in the wheel) | VM | seconds |
| `convert` | `--output_format bf16` → multimodal HF checkpoint | ClusterB `rtx-small` (needs ≥370 GB RAM) | 14 min |
| `text` | strip the vision tower → `Mistral4ForCausalLM` | ClusterA `gh-dev` (streams; any node) | 8 min |
| `reference` | capture vLLM's logprobs on fixed prompts | VM (tunnel answers in 0.15 s) | seconds |
| `verify` | token parity + logit parity on GPUs | ClusterA `gh` | 8 min |

It refuses to start if either ControlMaster socket is dead, because that failure mode is a
silent hang rather than an error: HPC requires MFA, and a dead socket makes ssh fall back to a
fresh connection and block on a prompt no script can answer.

**Code referenced by this document**

| file | role |
|---|---|
| [`prepare.sh`](prepare.sh) | the driver above |
| [`convert_mistral4_weight_to_hf.py`](convert_mistral4_weight_to_hf.py) | transformers' official converter, fetched verbatim |
| [`extract_text_only.py`](extract_text_only.py) | vision-tower strip → `Mistral4ForCausalLM` |
| [`parity_vllm.py`](parity_vllm.py) | `tokens` / `reference` / `logits` — the acceptance tests |
| [`mistral4_enable.py`](mistral4_enable.py) | the one-line `AutoModelForCausalLM` registration |
| [`mistral4_config.py`](mistral4_config.py) | build `Mistral4Config` from `params.json` and assert the library's derived values |
| [`inspect_fp8.py`](inspect_fp8.py) | read safetensors headers only, to see the quantization layout |
| [`check_fp8_scale.py`](check_fp8_scale.py) | prove the dequantization direction and the fused-expert order |
| [`check_head_layout.py`](check_head_layout.py) | per-head vs blocked layout of `q_b_proj` / `kv_b_proj` |
| [`probe_mistral4.py`](probe_mistral4.py) | dump the 543 expected parameter names on the meta device |
| `../cluster/*.slurm`, `../cluster/*.sbatch` | the job scripts each stage submits |

---

## TL;DR

| | |
|---|---|
| What Mistral shipped | **inference‑only**: `library_name: vllm`, `params.json`, `tekken.json`, `consolidated-*.safetensors`, **fp8_e4m3**. No `config.json`, no HF tokenizer files. |
| Target transformers class | **`Mistral4ForCausalLM` / `model_type: "mistral4"`** — *not* `deepseek_v3`. |
| transformers version | `mistral4` exists in **5.10.4 and 5.15.0**. (Matters: verl 0.9.0 pins `transformers<5.11`.) |
| **Use the official converter** | `src/transformers/models/mistral4/convert_mistral4_weight_to_hf.py` — in the transformers **GitHub repo**, NOT in the installed wheel. `python convert_mistral4_weight_to_hf.py IN OUT --output_format bf16`. Don't write your own; I did, and it was worse. |
| Memory to run it | it builds the full state dict in RAM, ~222 GB in bf16 (+model). Needs a **≥370 GB** node. Took **13m48s**; on a 212 GB node it dies with SIGKILL. |
| Weights out | 223 GB bf16, 6 shards, plus `config.json`, `tokenizer.json`, `tokenizer_config.json`, `processor_config.json`, `generation_config.json`. |
| What it emits | `Mistral3ForConditionalGeneration` (`model_type: mistral3`) with `text_config.model_type: mistral4` — a **multimodal wrapper**, because the checkpoint has a Pixtral vision tower. |
| One upstream gap | `AutoModelForCausalLM` can't resolve `mistral4`; one‑line fix below. |

---

## 1. Use `mistral4`, and let it derive everything

`transformers.models.mistral4` was written for this model family. Its **config defaults are
this checkpoint's values** (`hidden_size 4096`, `num_hidden_layers 36`, `n_routed_experts 128`,
`num_experts_per_tok 4`, `n_shared_experts 1`, `q_lora_rank 1024`, `kv_lora_rank 256`,
`qk_nope/qk_rope 64/64`, `v_head_dim 128`, `first_k_dense_replace 0`, `max_position_embeddings
1048576`, `pad_token_id 11`).

`Mistral4Config.__post_init__` derives the whole RoPE block correctly:

```python
{"type": "yarn", "rope_theta": 10000.0, "factor": 128.0,
 "original_max_position_embeddings": 8192, "beta_fast": 32.0, "beta_slow": 1.0,
 "mscale_all_dim": 1.0, "mscale": 1.0, "llama_4_scaling_beta": 0.1,
 "partial_rotary_factor": 0.5}     # = qk_rope / (qk_nope + qk_rope)
```

All seven of those match `params.json` exactly — verified. So pass only the **sizes** from
`params.json` and assert the derived values afterwards; never fall back to defaults silently.

Read special tokens from `tekken.json`, don't assume them:
`<unk> 0, <s> 1, </s> 2, [INST] 3, [/INST] 4, [AVAILABLE_TOOLS] 5, [TOOL_RESULTS] 7,
[TOOL_CALLS] 9, [IMG] 10, <pad> 11`, and `[SYSTEM_PROMPT] 17`, `[MODEL_SETTINGS] 36`.

---

## 2. The one upstream gap

transformers ships `Mistral4ForCausalLM` and registers `"mistral4"` in `MODEL_MAPPING_NAMES`,
`MODEL_FOR_PRETRAINING_MAPPING_NAMES`, `MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES` and both
classification mappings — but **not** in `MODEL_FOR_CAUSAL_LM_MAPPING_NAMES`. So
`AutoModelForCausalLM.from_pretrained` (what verl and TRL call) raises
`Unrecognized configuration class`.

`AutoModelForCausalLM.register(Mistral4Config, Mistral4ForCausalLM)` **does not work** — after
calling it, `Mistral4Config in AutoModelForCausalLM._model_mapping` is still `False` (the Auto
class rebuilds a lazy mapping per access). Measured, not assumed.

What does work, one line, before your first model load:

```python
from transformers.models.auto import modeling_auto
modeling_auto.MODEL_FOR_CAUSAL_LM_MAPPING_NAMES["mistral4"] = "Mistral4ForCausalLM"
```

`Mistral4ForCausalLM.from_pretrained(...)` directly works with no fix at all.

---

## 3. Quantization

Every quantized linear carries three tensors:

```
layers.N.attention.wq_a.weight          F8_E4M3   [1024, 4096]
layers.N.attention.wq_a.qscale_weight   BF16      []        <- a SCALAR (per tensor)
layers.N.attention.wq_a.qscale_act      BF16      []
```

`params.json`: `{"qscheme_act": "TENSOR", "qformat_weight": "fp8_e4m3"}`. So:

```python
w_bf16 = w_fp8.to(torch.float32).mul_(qscale_weight).to(torch.bfloat16)
```

Per‑tensor, **not** DeepSeek‑V3's blockwise `weight_scale_inv` over 128×128 tiles — the two are
not interchangeable. `qscale_act` is an inference artifact (activation scaling before an fp8
matmul); training in bf16 doesn't quantize activations, so drop it.

Norms and the router gate are already BF16 and unquantized.

---

## 4. Weight name map

`Mistral4ForCausalLM` has **543 parameters and no persistent buffers**.

| Leanstral (mistral‑native) | transformers `mistral4` |
|---|---|
| `tok_embeddings.weight` | `model.embed_tokens.weight` |
| `norm.weight` | `model.norm.weight` |
| `output.weight` | `lm_head.weight` |
| `layers.N.attention_norm.weight` | `model.layers.N.input_layernorm.weight` |
| `layers.N.ffn_norm.weight` | `model.layers.N.post_attention_layernorm.weight` |
| `layers.N.attention.wq_a` | `…self_attn.q_a_proj.weight` |
| `layers.N.attention.q_a_norm` | `…self_attn.q_a_layernorm.weight` |
| `layers.N.attention.wq_b` | `…self_attn.q_b_proj.weight` |
| `layers.N.attention.wkv_a_with_mqa` | `…self_attn.kv_a_proj_with_mqa.weight` (`[320,4096]` = kv_lora 256 + qk_rope 64) |
| `layers.N.attention.kv_a_norm` | `…self_attn.kv_a_layernorm.weight` |
| `layers.N.attention.wkv_b` | `…self_attn.kv_b_proj.weight` |
| `layers.N.attention.wo` | `…self_attn.o_proj.weight` |
| `layers.N.gate.weight` | `…mlp.gate.weight` `[128,4096]` |
| `layers.N.shared_experts.w1 / w3 / w2` | `…mlp.shared_experts.gate_proj / up_proj / down_proj.weight` |
| `layers.N.experts.{0..127}.w1,w3` | **fused** → `…mlp.experts.gate_up_proj` `[128, 4096, 4096]` |
| `layers.N.experts.{0..127}.w2` | **fused** → `…mlp.experts.down_proj` `[128, 4096, 2048]` |

**Fusion rule** (from `Mistral4Experts`, `gate_up_proj = Parameter(E, 2*intermediate, hidden)`,
used as `F.linear(x, gate_up_proj[e]).chunk(2, dim=-1)`):

```python
gate_up_proj[e] = torch.cat([w1[e], w3[e]], dim=0)   # GATE FIRST, then up
down_proj[e]    = w2[e]
```

`w1 = gate_proj`, `w3 = up_proj`, `w2 = down_proj`. **Both halves are the same shape**, so
`cat([w3, w1])` and swapping `w1/w3` are shape‑legal and silently wrong. Only logit parity
catches it.

**Drop the vision tower** for text work: `vision_encoder.*` (24 layers), `patch_merger.*`,
`pre_mm_projector_norm.*`, `vision_language_adapter.*`. That's 28,446 of the checkpoint's
42,741 tensors (vision + all the fp8 scale scalars).

---

## 5. Tokenizer

`AutoTokenizer.from_pretrained(<original dir>)` **works** — it reads `tekken.json` and its raw
`encode` matches vLLM's token‑for‑token. But that directory has no `tokenizer_config.json`, so
**no chat template is attached** and `apply_chat_template` silently produces garbage. Write a
`tokenizer_config.json` with the template inline (a sibling `chat_template.jinja` was *not*
picked up), plus `bos/eos/unk/pad`.

Two gotchas:

- **`apply_chat_template(tokenize=True)` returns a `BatchEncoding`**, not a list. `len()` on it
  is `2` (`['input_ids','attention_mask']`). This cost me an hour chasing a "broken template".
- **`reasoning_effort` is a template variable defaulting to `'none'`.** The template emits
  `[MODEL_SETTINGS]{"reasoning_effort": "none"}[/MODEL_SETTINGS]`. Pass
  `apply_chat_template(..., reasoning_effort="high")`, or server‑side
  `chat_template_kwargs={"reasoning_effort":"high"}`. Miss it and you silently train/serve with
  reasoning off. `add_generation_prompt` is a **no‑op** in this template.

Rendered form, for reference:

```
<s>[SYSTEM_PROMPT]…[/SYSTEM_PROMPT][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]…[/INST]
```

---

## 6. Traps that pass every shape check and still give you a wrong model

I hit all of these. Shape parity on **14,295 tensors with 0 mismatches** does not protect you.

| Trap | Symptom |
|---|---|
| targeting `deepseek_v3` instead of `mistral4` | its router hardcodes `router_logits.sigmoid()`; this model is **softmax**. Same experts chosen (both monotone), different combination weights → quiet quality loss. |
| `mscale_all_dim` | must be **1**. I wrote `0.0` → attention softmax scale off by ~2.2× at *every* position (`factor=128` ⇒ mscale `0.1·log(128)+1 = 1.485`). |
| `head_dim` (only if you use `deepseek_v3`) | its rotary is built from `head_dim`, but MLA rotates only `qk_rope_head_dim`. `head_dim: 128` ⇒ `RuntimeError: size of tensor a (32) must match b (64)`. `mistral4` handles it via `partial_rotary_factor: 0.5` instead. |
| carrying `quantization_config` over | vLLM's converter emits the *original* fp8 scheme. On dequantized bf16 shards transformers installs an fp8 quantizer looking for `qscale_weight` tensors that no longer exist. |
| `llama_4_scaling` | **not a RoPE variant** — a position‑dependent *query* scale: `q *= 1 + beta·log(1 + floor(pos / 8192))`. Exactly **1.0 below 8192**, so short‑prompt parity can never validate it. `mistral4` implements it; `deepseek_v3` does not. |
| the community `…-BF16` repo | `sahilchachra/Leanstral-1.5-119B-A6B-BF16` exists but uses `model_type: deepseek_v3` (sigmoid router), has no `llama_4_scaling`, and sets **`bos_token_id: 0, eos_token_id: 1`** — off by one vs tekken (`<s>`=1, `</s>`=2). Don't trust it without parity. |

---

## 6b. Text‑only, for a CausalLM trainer

The official output is an image‑text‑to‑text model, so `AutoModelForCausalLM.from_pretrained`
(what verl and TRL call) cannot load it. For text→text work, strip it — a pure rename, no
recomputation, streamable one shard at a time:

```
language_model.model.*            -> model.*
language_model.lm_head.weight     -> lm_head.weight
vision_tower.*                    -> drop   (24 layers)
multi_modal_projector.*           -> drop
config["text_config"]             -> promote to top level, architectures=["Mistral4ForCausalLM"]
```

765 tensors in, 543 out. Run by [`extract_text_only.py`](extract_text_only.py).

**Dropping the vision tower is provably free for text.** The wrapper only runs the vision path
when `pixel_values` are passed (it splices image features in at `[IMG]` positions), the
extraction copies tensors byte-identically, and the embedding matrix and `lm_head` keep the full
131072 vocab. Measured — the same parity run against both checkpoints:

```
multimodal (119.4B)  top-1 125/160 = 78.1%   mean NLL hf 3.4872  vllm 3.6376  delta -0.1504
text-only  (119.0B)  top-1 125/160 = 78.1%   mean NLL hf 3.4872  vllm 3.6376  delta -0.1504
```

Identical to four decimal places. The 0.4B difference is exactly the vision half. The only
caveat: a prompt containing `[IMG]` (id 10) would be treated as an ordinary token rather than an
image placeholder — irrelevant for Lean.

---

## 7. Verify against vLLM — and get the metric right

**The metric matters more than the test.** My first three attempts all reported
"CONVERSION IS WRONG" and one of those verdicts was my measurement, not the model.

Two checks, cheapest first. vLLM serving the **original** checkpoint is your ground truth.

**a) Token/template parity — no GPU.** Compare `apply_chat_template` ids against the server's
`POST /tokenize` (with `chat_template_kwargs`), exact integer equality, on fixtures that
include tool definitions and an assistant `tool_calls` turn plus a tool result. Mine: 5/5 match
(32, 32, 99, 127, 44 ids).

**b) Logit parity.** Send the *same token ids* to `POST /v1/completions` with
`prompt_logprobs: 0, max_tokens: 1`, run one HF forward pass on those ids, compare per‑token
logprobs. Note `prompt_logprobs[0]` is `null` — align on that.

### Do NOT expect token-for-token agreement

`params.json` says `qscheme_act: TENSOR` — vLLM quantizes **activations** to fp8 per tensor, not
just weights. So a bf16 model is a *different numerical model*, and demanding 98% top‑1
agreement is the wrong bar. Measured on the correct official conversion:

```
top-1 agreement   125/160 = 78.1%
mean NLL   hf 3.4872   vllm 3.6376   delta -0.1504
```

**The right criterion is the signed mean‑NLL delta.** The bf16 model is *better* by 0.15 nats,
which is what dropping activation quantization should do. Every way of getting the conversion
wrong — bad scale, swapped `w1/w3`, sigmoid routing, wrong rope — makes the model **worse**, so
a conversion error shows up as a large **positive** delta and cannot hide in symmetric noise.

For reference, a hand-rolled conversion of mine scored 61–68% top-1 on the same fixtures and has been deleted; the official converter is strictly better and there is no reason to maintain a second one.

Divergence signatures, which make this diagnostic rather than pass/fail:

```
grows with position            -> RoPE / llama_4_scaling
uniform and large everywhere   -> fp8 scale, or w1/w3 swapped
moderate, token-dependent      -> router scoring (sigmoid vs softmax)
only past 8192 tokens          -> llama_4_scaling / yarn
```

---

## 8. Hardware, for SFT sizing

- bf16 weights **222 GB**; fp8 original **113 GB** (133 GB on disk with tokenizer).
- **ClusterB `h100`: 4×80 GB = 320 GB/node, NVLink** → 222 GB fits in one node with ~98 GB for
  activations/optimizer. This is the right box for training.
- **ClusterA `gh`: 1×95.6 GB GH200 per node** (+~120 GB Grace LPDDR) → needs 3–4 nodes and every
  layer boundary crosses InfiniBand. Fine for *serving*, poor for training.
- `/work` (storage) is shared between ClusterB and ClusterA — convert once, use from both.
- 36 layers × 128 experts: stream the conversion **one layer per shard** (~6.5 GB peak) rather
  than building a 222 GB state_dict.
- LoRA: the routed experts are `nn.Parameter` 3‑D tensors (`mlp.experts.gate_up_proj`,
  `mlp.experts.down_proj`), **not `nn.Linear`**, so PEFT's `all-linear` cannot attach to them —
  they stay frozen automatically. LoRA lands on the MLA projections
  (`q_a_proj`/`q_b_proj`/`kv_a_proj_with_mqa`/`kv_b_proj`/`o_proj`) and the shared expert. That
  neatly avoids the fused‑MoE‑LoRA problem, and note verl issue #3279 ("LoRA for DeepSeek‑V3 in
  RL") was closed with no resolution, stating the Megatron backend is full‑parameter only.
  verl's LoRA keys (FSDP/FSDP2 only): `actor_rollout_ref.model.{lora_rank,lora_alpha,
  target_modules,exclude_modules}` and `actor_rollout_ref.rollout.load_format: safetensors`.

---

## 9. Operational notes

- `/work` (storage) is **shared between ClusterB and ClusterA** — convert once, use from both.
- `/work` has a **1 TB quota** and each checkpoint is ~222 GB. Three of them do not fit; the
  text-only one currently lives on `/scratch`, which has no quota but **is purged after
  inactivity**. Move it to `/work` once obsolete conversions are removed.
- Reference capture must run where the vLLM tunnel is (the VM). The identical request from
  inside a container on a compute node hung indefinitely; do not debug that, just decouple.
- The reference endpoint may be a **production** server. Capture the reference once to a file
  and re-run the GPU half against the file.

## 10. Files

| | |
|---|---|
`mistral4_config.py` | `Mistral4Config` from `params.json` + assert the library's derived values |
`mistral4_enable.py` | the one‑line `AutoModelForCausalLM` registration |
`convert_mistral4_weight_to_hf.py` | **transformers' official converter** (fetched from the GitHub repo) — use this |
`extract_text_only.py` | strip the vision tower to get a `Mistral4ForCausalLM` checkpoint |
`parity_vllm.py` | token parity and logit parity against a live vLLM server |
`inspect_fp8.py` | read safetensors headers only, to see the quantization layout |
`probe_mistral4.py` | dump `Mistral4ForCausalLM`'s parameter names/shapes on the meta device |
