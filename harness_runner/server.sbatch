#!/bin/bash
#SBATCH -p h100
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -t 24:00:00
#SBATCH -J leanstral_gpu
#SBATCH -A ALLOCATION_B
#SBATCH -o /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -e /scratch/PROJECT/USER/joblogs/%x_%j.err
# Leanstral vLLM server. Every ablation client (model-only inference, harness rollouts)
# talks to this over HTTP and needs no GPU of its own, so one server serves them all.
# /scratch/PROJECT/USER/leanstral_server.txt is how clients find it -- written before the model finishes loading, and
# clients poll /v1/models rather than assuming readiness.
set -uo pipefail
# cwd and log both on scratch. This pointed at rlhevo_training/seed_harness_OLDv2/eval, which
# no longer exists -- so `cd` failed and the vLLM log landed wherever the job happened to
# start, inside the repo. Job output belongs in joblogs, never in a source tree.
MODEL_DIR=/work/PROJECT/USER/clusterb/leanstral_training/model
PORT=${PORT:-8041}
HERE=/scratch/PROJECT/USER/vllm_run
mkdir -p "$HERE" && cd "$HERE" || exit 1
source ~/lean_env/bin/activate
# Carry the jobid and model so a stale handoff file cannot silently point a client at a dead
# node -- or at a different live server than the one it thinks it is using.
echo "node=$(hostname) port=$PORT job=$SLURM_JOB_ID model=mistralai/Leanstral-1.5-119B-A6B started=$(date -Is)" \
  | tee /scratch/PROJECT/USER/leanstral_server.txt
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
# FULL context length, not the harness's compaction threshold. This read 200000, which merely
# MATCHED vibe's `auto_compact_threshold` in the harness -- and equal is the trap: compaction
# fires when the context REACHES the threshold, so a request already over it gets rejected
# here while the identical request succeeds against ClusterA's 1M server. 16 init rollouts died
# of context overflow on this endpoint alone during the 2026-08-27 step0val eval; best, on
# ClusterA, could not hit that failure at all. The server must have headroom above the harness.
#
# It costs nothing. MLA keeps the KV cache at ~22.5 KiB/token ((kv_lora_rank 256 +
# qk_rope_head_dim 64) x 36 layers x 2B), and this node already allocates 2,463,120 tokens of
# it at TP=4, so 1M per request is 2.35x concurrency -- the same headroom ClusterA runs at.
#
# NOTE Slurm snapshots this file at SUBMIT time. Editing it does not change an already-queued
# job; that job has to be resubmitted to pick this up.
vllm serve "$MODEL_DIR" --served-model-name mistralai/Leanstral-1.5-119B-A6B \
  --port $PORT --max-model-len 1048576 --tensor-parallel-size 4 \
  --attention-backend FLASH_ATTN_MLA --tool-call-parser mistral \
  --enable-auto-tool-choice --reasoning-parser mistral \
  > /scratch/PROJECT/USER/joblogs/vllm_$SLURM_JOB_ID.log 2>&1
