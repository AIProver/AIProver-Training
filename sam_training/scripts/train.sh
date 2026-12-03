#!/bin/bash
# Training recipe. One arm per invocation; every hyperparameter is explicit.
#   SAM_LAM=1 bash scripts/train.sh            # SAM
#   SAM_LAM=0 bash scripts/train.sh            # SFT control, identical code path
# Probe (memory worst case, ~30 min):  SAM_LIMIT=64 SAM_LIMIT_LONGEST=1 SAM_EPOCHS=1 SAM_NAME=probe
set -euo pipefail
lam=${SAM_LAM:?set SAM_LAM (0, 1, 2)}
name=${SAM_NAME:-l${lam}}
# An arm that has already finished exits before loading the base.
if [ -n "${SAM_RESUME:-}" ] && [ -f "${SAM_RUN_ROOT:?}/$name/DONE" ]; then
  echo "[train] $name already DONE ($(cat "$SAM_RUN_ROOT/$name/DONE")); nothing to resume"; exit 0
fi
args=(
  --model "${SAM_MODEL:?}" --name "$name" --lam "$lam"
  --temperature 0.07 --proj-dim 512 --proj-depth "${SAM_PROJ_DEPTH:-2}"   # InfoNCE temperature; head width/depth
  --lora-r 32 --lora-alpha 64 --lora-dropout 0.05          # MLA attention only (default regex)
  --lr 1e-4 --weight-decay 0.0 --warmup-ratio 0.03 --clip 1.0
  --epochs "${SAM_EPOCHS:-2}"
  --batch-size "${SAM_BATCH:-32}" --grad-accum "${SAM_GRAD_ACCUM:-1}"   # batch = the InfoNCE pool under TP
  --max-len "${SAM_MAX_LEN:-8192}" --max-tokens "${SAM_MAX_TOKENS:-24576}"
  --grad-checkpoint "${SAM_GRAD_CKPT:-0}"
  --seed 42 --save-every "${SAM_SAVE_EVERY:-100}" --trace-steps "${SAM_TRACE:-0}" --log-every "${SAM_LOG_EVERY:-10}"
  --val-loss-n 128 --retrieval-pool 512                   # per epoch, no Lean
  --device-map auto
  --peak-tflops "${SAM_PEAK_TFLOPS:-989}"
)
# MoE kernel: train.py fuses the experts post-load (grouped_mm) on the DeepseekV3 text
# sub-model, the ~5-10x MFU path. Set SAM_EXPERTS (e.g. eager) to override that target.
[ -n "${SAM_EXPERTS:-}" ] && args+=(--experts-impl "$SAM_EXPERTS")
# Corpus: both (default, the paper's arms: Mathlib/CSLib + FormalRx-judged Mizar) | mathlib | mizar.
# SAM_MIZAR_JUDGED=0 keeps unjudged Mizar rows. See sam/data.py load_mizar.
args+=(--train-source "${SAM_TRAIN_SOURCE:-both}")
[ -n "${SAM_TARGETS:-}" ] && args+=(--lora-target "$SAM_TARGETS")      # a regex over module names
[ -n "${SAM_PRED_TOKEN:-}" ] && args+=(--pred-token "$SAM_PRED_TOKEN")  # a reserved token, if any
[ "${SAM_MIZAR_JUDGED:-1}" != "0" ] && args+=(--mizar-judged-only)
[ -n "${SAM_LIMIT:-}" ] && args+=(--limit "$SAM_LIMIT")
[ -n "${SAM_LIMIT_LONGEST:-}" ] && args+=(--limit-longest)
[ -n "${SAM_RESUME:-}" ] && args+=(--resume)
# SAM_TP=1 tensor-parallels the frozen base across the ranks (~44 GiB/rank at 8 nodes).
# The gpu/cpu-mem knobs are the host-offload path and are ignored under SAM_TP=1.
if [ -n "${SAM_TP:-}" ] && [ "${SAM_TP}" != "0" ]; then
  args+=(--tp)
else
  [ -n "${SAM_GPU_MEM:-}" ] && args+=(--gpu-mem "$SAM_GPU_MEM")
  [ -n "${SAM_CPU_MEM:-}" ] && args+=(--cpu-mem "$SAM_CPU_MEM")
fi

# Data parallelism: SAM_NPROC processes per node (each with its own copy of the base on its
# own GPU), SAM_NNODES nodes. One process and one node is the plain single-process path.
nproc=${SAM_NPROC:-1}; nnodes=${SAM_NNODES:-1}
if [ "$nproc" = "1" ] && [ "$nnodes" = "1" ]; then
  python train.py "${args[@]}" "$@"
else
  torchrun --nnodes "$nnodes" --nproc_per_node "$nproc" \
    --rdzv_backend c10d --rdzv_endpoint "${SAM_MASTER:-localhost}:${SAM_PORT:-29517}" \
    --rdzv_id "${SLURM_JOB_ID:-sam}" train.py "${args[@]}" "$@"
fi
