#!/bin/bash
#SBATCH -p h100
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -t 01:30:00
#SBATCH -J rlhevo_paritylogit
#SBATCH -A ALLOCATION_A
#SBATCH -o /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -e /scratch/PROJECT/USER/joblogs/%x_%j.err
#
# THE ACCEPTANCE TEST for the Leanstral -> HF conversion.
#
# Runs on CLUSTERB, not ClusterA, for one reason: 4 x H100 80 GB = 320 GB of HBM in a single
# NVLink domain, and the converted bf16 checkpoint is 222 GB. A ClusterA GH200 node has 95.6 GB
# on one GPU, so the same model needs 3-4 nodes and every layer boundary crosses InfiniBand.
# /work is shared between the two systems, so the checkpoint written on ClusterA is read here
# with no copy.
#
# Ground truth is the vLLM server ALREADY RUNNING on this system with the ORIGINAL fp8
# checkpoint. Same token ids into both implementations; compare per-token logprobs. That is
# the only check that can see the five things shape parity cannot: llama_4_scaling RoPE, the
# router's sigmoid-vs-softmax scoring, the gate/up concat order, the w1/w3 assignment, and the
# fp8 dequantization scale.
set -uo pipefail

HF=${HF:-/work/PROJECT/USER/clustera/leanstral_hf_bf16}
PKG=${PKG:-/work/PROJECT/USER/clustera/rlhevo_code/leanstral_hf}
HANDOFF=${HANDOFF:-/scratch/PROJECT/USER/servers/leanstral.txt}

NODE=$(sed -n 's/.*node=\([^ ]*\).*/\1/p' "$HANDOFF")
PORT=$(sed -n 's/.*port=\([^ ]*\).*/\1/p' "$HANDOFF")
API="http://${NODE}:${PORT}"

echo "[logits] host=$(hostname) job=${SLURM_JOB_ID:-none}"
echo "[logits] converted model : $HF"
echo "[logits] ground truth    : $API"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

curl -s -m 30 "$API/v1/models" >/dev/null || { echo "[logits] FATAL: the reference server is not answering"; exit 1; }
echo "[logits] reference server answers"

source ~/lean_env/bin/activate
python3 -c "import torch,transformers;print('[logits] torch',torch.__version__,'transformers',transformers.__version__,'gpus',torch.cuda.device_count())"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
# 222 GB over 4 x 80 GB needs sharding; accelerate places whole layers per GPU.
python3 "$PKG/parity_vllm.py" logits --model "$HF" --api "$API" --device auto --tol 0.05 --fixtures 1
RC=$?
echo "[logits] exit=$RC"
exit $RC
