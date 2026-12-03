#!/bin/bash
#SBATCH -p gh
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -t 02:00:00
#SBATCH -J rlhevo_paritygh
#SBATCH -A ALLOCATION_A
#SBATCH -o /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -e /scratch/PROJECT/USER/joblogs/%x_%j.err
#
# The same acceptance test as parity_logits.sbatch, on ClusterA instead, because h100 is 28 jobs
# deep and gh has idle nodes. Whichever finishes first answers the question.
#
# THE SQUEEZE: the converted checkpoint is 222 GB. A GH200 node is 95.6 GB HBM plus ~120 GB of
# Grace LPDDR -- about 216 GB, just barely short. So accelerate is given an explicit budget and
# the remainder spills to disk. A 127-token forward pass streams the weights once; at Lustre
# read speeds that is minutes, not hours, and we only need five prompts.
#
# This is a CORRECTNESS test, not a benchmark. Nothing about its wall time says anything about
# training throughput -- training belongs on ClusterB's 4-GPU NVLink node.
set -uo pipefail
set +u; module load hpc-apptainer; set -u
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")}/clustera.env"

# The TEXT-ONLY extraction of the official conversion: what verl will actually load.
HF=${HF:-/scratch/PROJECT/USER/leanstral_hf_text}
PKG=/scratch/PROJECT/USER/rlhevo/leanstral_hf
OFFLOAD=/scratch/PROJECT/USER/rlhevo/offload
HANDOFF=${HANDOFF:-/scratch/PROJECT/USER/servers/leanstral_clustera.txt}

mkdir -p "$OFFLOAD"
# NO server call from inside the job. The reference logprobs were captured on the VM, where the
# tunnel answers in 0.13 s; a request from inside the container on a compute node hung
# indefinitely (job 949006 sat on one for 4 minutes after a 90 s model load). Decoupling the
# halves also means this expensive job can be re-run without re-querying a PRODUCTION endpoint
# that is serving a live experiment.
REF=${REF:-/scratch/PROJECT/USER/rlhevo/leanstral_hf/reference.json}
[ -f "$REF" ] || { echo "[gh-logits] FATAL no reference: $REF (run: parity_vllm.py reference)"; exit 1; }

echo "[gh-logits] host=$(hostname) reference=$REF"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
free -g | head -2

BIND=(--bind "$HF":/hf:ro --bind "$PKG":/pkg --bind "$OFFLOAD":/offload)
# CC/CXX: ClusterA's modules export CC=nvc, which does not exist inside the container, and
# torch's Inductor then fails to build cuda_utils.c (leanstral_clustera_vllm.slurm FIX 6).
# Caches node-local: two ranks on one Lustre cache dir died with ESTALE once (FIX 8).
ENVS=(--env CC=$CONTAINER_CC --env CXX=$CONTAINER_CXX
      --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1
      --env TRITON_CACHE_DIR=/tmp/triton_$SLURM_JOB_ID
      --env VLLM_CACHE_ROOT=/tmp/vllm_$SLURM_JOB_ID
      --env PARITY_OFFLOAD=/offload
      --env PARITY_MAX_MEM='{"0":"86GiB","cpu":"100GiB"}')
# PARITY_MAX_MEM is JSON, so its GPU key arrives as the STRING "0". accelerate only accepts an
# int for a device ordinal and raises 'Device 0 is not recognized' -- which is what killed job
# 948628 after 31 s. parity_vllm.py coerces digit-like keys to int; this comment is the record.

$APPTAINER exec --nv "${BIND[@]}" "${ENVS[@]}" "$CONTAINER" \
    python3 /pkg/parity_vllm.py logits --model /hf --reference /pkg/reference.json \
        --device auto --tol 0.05 --fixtures 2
RC=$?
echo "[gh-logits] exit=$RC"
rm -rf "$OFFLOAD"
exit $RC
