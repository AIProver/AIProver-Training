#!/bin/bash
#SBATCH -J rlhevo_sam2rl
#SBATCH -o /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -e /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -p gh
#SBATCH -A ALLOCATION_A
#SBATCH -N 1
#SBATCH -t 00:30:00
#
# THE WHOLE SAM -> RL SEAM, ON A TINY MODEL WITH LEANSTRAL'S EXACT ARCHITECTURE.
#
# Knowing that `load_base()` opens the checkpoint and that the target NAMES match is not the
# same as knowing an adapter trained this way will fit. The question that matters is whether
# the artifact SAM writes can be merged back into the canonical base and still serve. So run
# the actual chain, with train_sam's own unmodified code:
#
#     sam.model.build()            LoRA attaches to the wrapped architecture
#     forward + backward           gradients reach the LoRA parameters
#     save_pretrained()            a standard PEFT adapter appears on disk
#     PeftModel + merge_and_unload the adapter applies to the canonical base
#     weight diff                  ...and actually CHANGED it (PEFT merges nothing, silently,
#                                  when names do not match -- no exception either way)
#     vLLM load + generate         the merged result is still servable, still MLA
#
# Anything that breaks after they start training would break here first.
set -uo pipefail
set +u; module load hpc-apptainer; set -u
source /scratch/PROJECT/USER/rlhevo/cluster/clustera.env

TINY=${TINY:-/work/PROJECT/USER/leanstral_tiny}
WORK=${WORK_DIR:-/scratch/PROJECT/USER/sam2rl}
SAMDIR=/scratch/PROJECT/USER/AIProver_code/rlhevo_training/train_sam
BIND=(--bind /scratch --bind /work --bind /tmp)
RUN=("$APPTAINER" exec --nv "${BIND[@]}" --bind "$VERLENV":/verlenv
     --env PYTHONPATH=/verlenv:$SAMDIR:/scratch/PROJECT/USER/AIProver_code
     --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 "$CONTAINER")

rm -rf "$WORK"; mkdir -p "$WORK"

"${RUN[@]}" python3 -u - "$TINY" "$WORK" <<'PY'
import sys, traceback
from pathlib import Path
import torch

bad = 0
def check(ok, label, detail=""):
    global bad
    bad += 0 if ok else 1
    print(f"  {'OK  ' if ok else 'FAIL'} {label}{('  ' + detail) if detail else ''}", flush=True)

tiny, work = Path(sys.argv[1]), Path(sys.argv[2])
adapter_dir = work / "adapter"

# ---- 1. THEIR build(), unmodified -------------------------------------------------------
from sam import model as sam_model
try:
    sam, n_lora = sam_model.build(str(tiny), pred_token="<SPECIAL_999>",
                                  lora_r=8, lora_alpha=16, proj_dim=64,
                                  dtype=torch.bfloat16)
    check(n_lora > 0, "sam.model.build() attaches LoRA", f"{n_lora:,} trainable")
except Exception as e:
    traceback.print_exc(); check(False, "sam.model.build()", f"{type(e).__name__}: {e}")
    print(f"[e2e] failures: {bad}"); sys.exit(1)

sam = sam.cuda()
trainable = [n for n, p in sam.named_parameters() if p.requires_grad]
lora_names = [n for n in trainable if "lora_" in n]
check(bool(lora_names), "LoRA parameters exist", f"{len(lora_names)} tensors")
check(any("language_model" in n for n in lora_names),
      "LoRA reached the LANGUAGE model (not only the vision tower)")

# ---- 2. a real forward + backward --------------------------------------------------------
try:
    ids = torch.randint(0, 2048, (2, 32), device="cuda")
    labels = ids.clone(); labels[:, :8] = -100          # answer-only, as collate.py does
    out = sam.base(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels)
    out.loss.backward()
    got_grad = sum(1 for n, p in sam.named_parameters()
                   if p.requires_grad and p.grad is not None and p.grad.abs().sum() > 0)
    check(got_grad > 0, "backward reaches LoRA parameters", f"{got_grad} tensors with grad")
except Exception as e:
    traceback.print_exc(); check(False, "forward/backward", f"{type(e).__name__}: {e}")

# ---- 3. what train.py:330 writes ---------------------------------------------------------
try:
    with torch.no_grad():                      # make the delta non-zero so the merge is visible
        for n, p in sam.named_parameters():
            if "lora_B" in n:
                p.add_(torch.randn_like(p) * 0.01)
    sam.base.save_pretrained(str(adapter_dir))
    files = sorted(p.name for p in adapter_dir.iterdir())
    check("adapter_config.json" in files, "save_pretrained wrote a PEFT adapter", str(files))
except Exception as e:
    traceback.print_exc(); check(False, "save_pretrained", f"{type(e).__name__}: {e}")
    print(f"[e2e] failures: {bad}"); sys.exit(1)

del sam
torch.cuda.empty_cache()

# ---- 4. THE ACTUAL QUESTION: does it merge back into the canonical base? -----------------
try:
    from peft import PeftModel
    from transformers import AutoConfig
    import transformers as tf
    cfg = AutoConfig.from_pretrained(tiny)
    base = getattr(tf, cfg.architectures[0]).from_pretrained(tiny, dtype=torch.bfloat16)
    before = {n: p.detach().clone() for n, p in base.named_parameters()
              if n.endswith("q_a_proj.weight")}
    merged = PeftModel.from_pretrained(base, str(adapter_dir)).merge_and_unload()
    after = dict(merged.named_parameters())
    moved = sum(1 for n, old in before.items() if not torch.equal(old, after[n]))
    check(moved > 0, "merge_and_unload CHANGED the base weights",
          f"{moved} of {len(before)} q_a_proj tensors differ")
    merged.save_pretrained(str(work / "merged"), safe_serialization=True)
    import shutil, json
    for f in ("tekken.json", "params.json", "chat_template.jinja", "preprocessor_config.json"):
        if (tiny / f).is_file():
            shutil.copy2(tiny / f, work / "merged" / f)
    mc = json.loads((work / "merged" / "config.json").read_text())
    tc = mc.get("text_config", mc)
    tc.setdefault("topk_method", "noaux_tc"); tc.setdefault("scoring_func", "sigmoid")
    mc["hidden_size"] = tc["hidden_size"]
    (work / "merged" / "config.json").write_text(json.dumps(mc, indent=2) + "\n")
    check(mc["architectures"] == ["Mistral3ForConditionalGeneration"],
          "merged checkpoint keeps the canonical architecture", str(mc["architectures"]))
except Exception as e:
    traceback.print_exc(); check(False, "merge", f"{type(e).__name__}: {e}")

print(f"[e2e] stage-1 failures: {bad}")
sys.exit(1 if bad else 0)
PY
rc=$?; echo "[e2e] python exit=$rc"; [ $rc -ne 0 ] && exit $rc

echo "[e2e] === 5. can vLLM still serve the MERGED checkpoint? ==="
"$APPTAINER" exec --nv "${BIND[@]}" --bind "$VERLENV":/verlenv --env PYTHONPATH=/verlenv \
  --env VLLM_CACHE_ROOT=/tmp/vllmcache "$CONTAINER" python3 -u -c "
from vllm import LLM, SamplingParams
llm = LLM(model='$WORK/merged', tensor_parallel_size=1, max_model_len=2048,
          gpu_memory_utilization=0.60, tokenizer_mode='mistral', trust_remote_code=True,
          limit_mm_per_prompt={'image': 0}, enforce_eager=True)
mc = llm.llm_engine.vllm_config.model_config
print('[e2e] merged base in vLLM: use_mla =', getattr(mc, 'use_mla', None))
o = llm.generate(['theorem t : 1 = 1 := by'], SamplingParams(temperature=0.0, max_tokens=6))
print('[e2e] generated:', repr(o[0].outputs[0].text))
print('[e2e] RESULT: SAM adapter -> merged base -> vLLM works end to end')
"
echo "[e2e] exit=$?"
