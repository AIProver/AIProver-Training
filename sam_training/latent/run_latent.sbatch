#!/bin/bash
#SBATCH --job-name=sam_latent
#SBATCH --ntasks-per-node=1
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# Latent-space diagnostics: embed the text list with each arm's encoder (tensor parallel, model
# resident, no decoding). Arms run in priority order and each one is capped, so a slow arm cannot
# starve the next; an arm whose embeddings exist is skipped, so the job can be resubmitted.
#   sbatch -N 8 --export=ALL,LAT_DIR=<dir>,SAM_MODEL=<base> latent/run_latent.sbatch
. "$SLURM_SUBMIT_DIR/scripts/env.sh"
export SAM_STAGE=0 SAM_NNODES=${SLURM_JOB_NUM_NODES:-8}
export SAM_MASTER=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
RUNS=${SAM_RUN_ROOT:?}
# LAT_DIRS: several text sets in one job, in order; LAT_DIR alone still works.
for LAT_DIR in ${LAT_DIRS:-${LAT_DIR:?}}; do
  ARMS=${LAT_ARMS:-"both_l1 base both_l0"}; CAP=${LAT_ARM_MINUTES:-38}
  echo "[latent] $SAM_NNODES nodes, master $SAM_MASTER, dir=$LAT_DIR, model=${SAM_MODEL:?}, arms=$ARMS, cap=${CAP}m"
  for ARM in $ARMS; do
    [ -f "$LAT_DIR/emb_$ARM/z.npy" ] && { echo "[latent] $ARM already embedded"; continue; }
    case "$ARM" in base) RUNARG="";; rl) RUNARG="--run ${SAM_RL_RUN:?set SAM_RL_RUN to the RLSF checkpoint} --config $RUNS/both_l1/config.json";; *) RUNARG="--run $RUNS/$ARM";; esac
    echo "[latent] === $ARM start $(date -Is)"
    export ARM RUNARG LAT_DIR
    timeout "${CAP}m" srun --ntasks="$SAM_NNODES" --ntasks-per-node=1 bash -c '
      numactl --membind=0 torchrun --nnodes "$SAM_NNODES" --nproc_per_node 1 \
        --rdzv_backend c10d --rdzv_endpoint "$SAM_MASTER:29571" --rdzv_id "${SLURM_JOB_ID}_$ARM" \
        latent/embed_texts.py -- --arm "$ARM" $RUNARG --model "$SAM_MODEL" --tp \
          --texts "$LAT_DIR/texts.jsonl" --out "$LAT_DIR/emb_$ARM"' \
      && echo "[latent] === $ARM done $(date -Is)" || echo "[latent] === $ARM FAILED/TIMED OUT $(date -Is)"
  done
  echo "[latent] embeddings finished $(date -Is)"
done
