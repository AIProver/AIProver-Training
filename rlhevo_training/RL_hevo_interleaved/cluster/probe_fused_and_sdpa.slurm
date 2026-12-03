#!/bin/bash
#SBATCH -J rlhevo_probe
#SBATCH -o /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -e /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -p gh-dev
#SBATCH -A ALLOCATION_A
#SBATCH -N 1
#SBATCH -t 00:25:00
#
# TWO THINGS THAT WOULD OTHERWISE FAIL INSIDE A 24 h RESERVATION, AFTER AN 11 h QUEUE.
#
# Both were raised by review as MUST-VERIFY, both are cheap, and neither needs the real
# weights -- they are API and memory-shape questions, so a 1-layer randomly-initialised model
# with THIS model's config answers them exactly.
#
#   A. `use_fused_kernels: true` is now load-bearing (without it `_compute_old_log_prob`
#      materialises fp32 [seq, vocab] every step). verl's `dense_common.forward_base_model`
#      passes `return_dict` / `output_attentions` / `cache_position` POSITIONALLY into
#      `self.model(...)`. transformers models decorated with `@check_model_inputs` can reject
#      `return_dict` outright -- a TypeError on the first optimizer step.
#
#   B. `attn_implementation: sdpa` with `use_remove_padding: false` means verl hands
#      transformers an explicit attention mask. If `_ignore_causal_mask_sdpa` does NOT fire,
#      a [1, 1, S, S] mask at S=131072 is ~17 TB. It should return None for a causal,
#      all-ones, batch-1 mask -- but "should" is what this probe replaces.
set -uo pipefail
set +u; module load hpc-apptainer; set -u
source /scratch/PROJECT/USER/rlhevo/cluster/clustera.env

BIND=(--bind /scratch --bind /work --bind /tmp)
RUN=("$APPTAINER" exec --nv "${BIND[@]}" --bind "$VERLENV":/verlenv
     --env PYTHONPATH=/verlenv --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 "$CONTAINER")

"${RUN[@]}" python3 -u - <<'PY'
import json, sys, torch, traceback
bad = 0
def check(ok, label, detail=""):
    global bad
    bad += 0 if ok else 1
    print(f"  {'OK  ' if ok else 'FAIL'} {label}{('  ' + detail) if detail else ''}", flush=True)

CKPT = "/work/PROJECT/USER/leanstral_hf_unpacked"
cfg_full = json.load(open(f"{CKPT}/config.json"))
tc = dict(cfg_full["text_config"])
# ONE layer, tiny experts: the API and the mask logic do not care about depth, and this keeps
# the probe inside a 25-minute dev slot with no weight download.
# SHRINK ONLY WHAT IS SAFE TO SHRINK. The first attempt also scaled the MLA head dims and
# produced a config that is not internally consistent -- `q_b_proj` still emitted 128-wide
# heads while the split asked for qk_nope(16)+qk_rope(8), and the probe died on
#   split_with_sizes expects split_sizes to sum exactly to 128 ... got [16, 8]
# which says nothing about verl. The MLA geometry and hidden size are therefore left at the
# REAL values -- they are what the code under test actually indexes -- and only depth, expert
# count and vocabulary are reduced.
tc.update(num_hidden_layers=1, n_routed_experts=8, num_experts_per_tok=2,
          moe_intermediate_size=256, vocab_size=2048,
          first_k_dense_replace=0, n_group=1, topk_group=1)
tc["tie_word_embeddings"] = False

from transformers import AutoConfig, AutoModelForCausalLM
from transformers.models.deepseek_v3 import DeepseekV3Config
conf = DeepseekV3Config(**{k: v for k, v in tc.items()
                           if k in DeepseekV3Config().to_dict() or k in tc})
conf._attn_implementation = "sdpa"
print(f"[probe] model_type={conf.model_type} layers={conf.num_hidden_layers} "
      f"experts={getattr(conf,'n_routed_experts',None)} topk_method={getattr(conf,'topk_method',None)}")

torch.manual_seed(0)
model = AutoModelForCausalLM.from_config(conf, attn_implementation="sdpa").to(torch.bfloat16).cuda()
check(True, "1-layer deepseek_v3 instantiates with sdpa")

# ---- A. verl's fused-kernel monkey patch -------------------------------------------------
try:
    from verl.models.transformers.monkey_patch import apply_monkey_patch
    apply_monkey_patch(model=model, use_remove_padding=False, ulysses_sp_size=1,
                       use_fused_kernels=True, fused_kernels_backend="torch")
    check(True, "apply_monkey_patch(use_fused_kernels=True) applied")
except Exception as e:
    traceback.print_exc(); check(False, "apply_monkey_patch", f"{type(e).__name__}: {e}")

ids = torch.randint(0, conf.vocab_size, (1, 64), device="cuda")
mask = torch.ones_like(ids)
try:
    with torch.no_grad():
        # EXACTLY WHAT verl PASSES. `transformer_impl.py:1288` sets
        # `extra_args["return_dict"] = True` on the fused path, and
        # `dense_common.forward_with_torch_backend:106` raises NotImplementedError without it.
        # Omitting it is a probe bug, not a finding -- the first run made exactly that mistake.
        out = model(input_ids=ids, attention_mask=mask, return_dict=True,
                    temperature=1.0, labels=ids)
    keys = [k for k in ("log_probs", "entropy", "logits") if getattr(out, k, None) is not None]
    check(True, "fused forward returns", f"fields={keys}")
    check(getattr(out, "log_probs", None) is not None,
          "fused path produced log_probs (not full logits)")
except TypeError as e:
    traceback.print_exc()
    check(False, "fused forward", f"TypeError -- this is the return_dict hazard: {e}")
except Exception as e:
    traceback.print_exc(); check(False, "fused forward", f"{type(e).__name__}: {e}")

# ---- B. does sdpa drop an all-ones causal mask? ------------------------------------------
try:
    from transformers.masking_utils import create_causal_mask
except Exception:
    create_causal_mask = None
if create_causal_mask is None:
    print("  SKIP create_causal_mask not importable in this transformers")
else:
    # INTROSPECT THE SIGNATURE rather than guess the keyword. The first attempt passed
    # `input_embeds=` and got `TypeError: unexpected keyword argument` -- a failure of the
    # probe, not of the thing being probed.
    import inspect
    sig = inspect.signature(create_causal_mask)
    print(f"  create_causal_mask params: {list(sig.parameters)}")
    S = 131072
    emb_name = next((n for n in sig.parameters if "embed" in n), None)
    kw = {"config": conf,
          "attention_mask": torch.ones((1, S), dtype=torch.long, device="cuda"),
          "cache_position": torch.arange(S, device="cuda"),
          "past_key_values": None}
    if emb_name:
        kw[emb_name] = torch.zeros((1, S, 8), dtype=torch.bfloat16, device="cuda")
    if "position_ids" in sig.parameters:
        kw["position_ids"] = None
    kw = {k: v for k, v in kw.items() if k in sig.parameters}
    m = create_causal_mask(**kw)
    check(m is None, "sdpa drops the all-ones causal mask at S=131072",
          "returned None -- no [1,1,S,S] tensor" if m is None
          else f"MATERIALISED {tuple(m.shape)} = {m.numel()*m.element_size()/2**40:.1f} TiB")

print(f"[probe] failures: {bad}")
sys.exit(1 if bad else 0)
PY
echo "[probe] exit=$?"
