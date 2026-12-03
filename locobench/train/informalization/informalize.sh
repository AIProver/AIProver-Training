#!/bin/bash
# Informalizes the Lean training sources (Lean to NL), one batch per Slurm array task.
# Usage, from the repository root:
#   OPENROUTER_API_KEY=... sbatch --array=0-23 locobench/train/informalization/informalize.sh
# Scheduler options (account, partition, modules) belong in the submission command or in
# the site's environment, not in this file.
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=8:00:00
#SBATCH --job-name=informalization
#SBATCH --output=logs/informalization_%A_%a.out

set -euo pipefail
BATCH_SIZE=${BATCH_SIZE:-1000}
OFFSET=${OFFSET:-0}
START=$(((${SLURM_ARRAY_TASK_ID:-0} + OFFSET) * BATCH_SIZE))

mkdir -p logs
PYTHONUNBUFFERED=1 python -u locobench/train/informalization/generateInformalization.py \
  --strt_indx "$START" \
  --raw_root data/locobench/train/rawFiles_leanAndNL \
  --batch_size "$BATCH_SIZE"
