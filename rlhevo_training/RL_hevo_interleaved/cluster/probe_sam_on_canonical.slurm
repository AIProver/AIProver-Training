#!/bin/bash
#SBATCH -J rlhevo_samprobe
#SBATCH -o /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -e /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -p gh-dev
#SBATCH -A ALLOCATION_A
#SBATCH -N 1
#SBATCH -t 00:25:00
#
# CAN SAM TRAIN ON THE CANONICAL RL CHECKPOINT, UNMODIFIED?
#
# The two pipelines must consume ONE base checkpoint, and it has to be the
# `Mistral3ForConditionalGeneration` / `deepseek_v3` one, because RL cannot use anything else
# (vLLM has no `Mistral4ForCausalLM`) while SFT is flexible -- `sam/model.py::load_base`
# already falls back to resolving the class from `cfg.architectures`.
#
# `train_sam/` IS NOT TO BE MODIFIED, so every incompatibility found here has to be fixed on
# OUR side -- in the checkpoint we hand them, not in their code. This probe finds which ones
# exist, against the tiny model that carries the exact architecture.
#
# The specific suspicion: `sam/model.py:37` reads `base.config.hidden_size`, and a composite
# `Mistral3Config` keeps that under `text_config`. If it does not proxy, the fix is a
# harmless duplicated key in the config we ship -- data, not code.
set -uo pipefail
set +u; module load hpc-apptainer; set -u
source /scratch/PROJECT/USER/rlhevo/cluster/clustera.env

TINY=${TINY:-/work/PROJECT/USER/leanstral_tiny}
SAM=${SAM:-/scratch/PROJECT/USER/AIProver_code/rlhevo_training/train_sam}
BIND=(--bind /scratch --bind /work --bind /tmp)
RUN=("$APPTAINER" exec --nv "${BIND[@]}" --bind "$VERLENV":/verlenv
     --env PYTHONPATH=/verlenv:$SAM:/scratch/PROJECT/USER/AIProver_code
     --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 "$CONTAINER")

"${RUN[@]}" python3 -u - "$TINY" <<'PY'
import sys, traceback
import torch
bad = 0
def check(ok, label, detail=""):
    global bad
    bad += 0 if ok else 1
    print(f"  {'OK  ' if ok else 'FAIL'} {label}{('  ' + detail) if detail else ''}", flush=True)

path = sys.argv[1]
from transformers import AutoConfig, AutoTokenizer
cfg = AutoConfig.from_pretrained(path)
print(f"[sam] config class = {type(cfg).__name__}  arch = {cfg.architectures}")

# --- 1. the suspicion: does `config.hidden_size` resolve on a composite config? ----------
h = getattr(cfg, "hidden_size", None)
check(h is not None, "config.hidden_size resolves (sam/model.py:37)",
      f"= {h}" if h is not None else "ABSENT -- would need a duplicated key in our config.json")

# --- 2. tokenizer + the [PRED] slot they rely on ----------------------------------------
try:
    tok = AutoTokenizer.from_pretrained(path)
    pid = tok.convert_tokens_to_ids("<SPECIAL_999>")
    check(pid is not None and pid >= 0, "tekken <SPECIAL_999> exists (no vocab resize)",
          f"id={pid}")
except Exception as e:
    traceback.print_exc(); check(False, "tokenizer", f"{type(e).__name__}: {e}")

# --- 3. their loader, unmodified ---------------------------------------------------------
try:
    from sam import model as sam_model
    base = sam_model.load_base(path, dtype=torch.bfloat16)
    check(True, "sam.model.load_base() on the canonical checkpoint",
          f"-> {type(base).__name__}")
except Exception as e:
    traceback.print_exc(); check(False, "sam.model.load_base()", f"{type(e).__name__}: {e}")
    print(f"[sam] failures: {bad}"); sys.exit(1)

check(base.get_input_embeddings() is not None, "get_input_embeddings() works on the wrapper")

# --- 4. do THEIR suffix targets actually match modules in THIS architecture? -------------
names = [n for n, _ in base.named_modules()]
for suf in sam_model.ATTN_TARGETS:
    hits = [n for n in names if n.endswith("." + suf)]
    check(bool(hits), f"target {suf}", f"{len(hits)} module(s), e.g. {hits[0] if hits else '-'}")

# --- 5. AND the modules RL adds on top -- the superset question -------------------------
for suf in ("shared_experts.gate_proj", "shared_experts.up_proj", "shared_experts.down_proj"):
    hits = [n for n in names if n.endswith("." + suf)]
    check(bool(hits), f"RL-only target {suf}", f"{len(hits)} module(s)")

print(f"[sam] failures: {bad}")
sys.exit(1 if bad else 0)
PY
echo "[sam] exit=$?"
