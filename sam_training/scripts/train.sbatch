#!/bin/bash
#SBATCH --job-name=sam_train
#SBATCH --ntasks-per-node=1
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# One arm per job, with the base tensor-parallel across 8 nodes:
#   SAM_LAM=1 SAM_TP=1 SAM_NAME=both_l1 sbatch -N 8 scripts/train.sbatch    # SAM
#   SAM_LAM=0 SAM_TP=1 SAM_NAME=both_l0 sbatch -N 8 scripts/train.sbatch    # SFT (lambda=0)
. "$SLURM_SUBMIT_DIR/scripts/env.sh"
stage_weights
export SAM_NNODES=${SLURM_JOB_NUM_NODES:-1} SAM_NPROC=${SAM_NPROC:-1}
if [ "$SAM_NNODES" -gt 1 ]; then
  export SAM_MASTER=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
  echo "[train] $SAM_NNODES nodes, master $SAM_MASTER, gpu_mem=${SAM_GPU_MEM:-} cpu_mem=${SAM_CPU_MEM:-}"
  srun --ntasks="$SAM_NNODES" --ntasks-per-node=1 bash scripts/train.sh
else
  bash scripts/train.sh
fi
