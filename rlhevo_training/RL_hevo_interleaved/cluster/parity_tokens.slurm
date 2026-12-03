#!/bin/bash
#SBATCH -p gh-dev
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -t 00:25:00
#SBATCH -J rlhevo_paritytok
#SBATCH -A ALLOCATION_A
#SBATCH -o /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -e /scratch/PROJECT/USER/joblogs/%x_%j.err
#
# 1. Finish the converted checkpoint's metadata (the full conversion ran before
#    tokenizer_config.json emission existed). convert.py is restartable: emit() skips a shard
#    that is already on disk, so this rewrites config.json, the index and the tokenizer config
#    without touching 222 GB.
# 2. Compare apply_chat_template ids against the LIVE vLLM server's /tokenize ids, exactly, on
#    the message shapes the harness actually produces -- including an assistant turn carrying
#    tool_calls and a tool result, which is where an incremental encoder drifts.
#
# The endpoint is the compute node from the handoff, reached DIRECTLY. Compute nodes route to
# each other; the localhost:1805x ports are ssh forwards that exist only on the VM.
set -uo pipefail
set +u; module load hpc-apptainer; set -u
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")}/clustera.env"

MODEL=${MODEL:-/work/PROJECT/USER/clusterb/leanstral_training/model}
HF=${HF:-/work/PROJECT/USER/clustera/leanstral_hf_bf16}
PKG=/scratch/PROJECT/USER/rlhevo/leanstral_hf
HANDOFF=${HANDOFF:-/scratch/PROJECT/USER/servers/leanstral_clustera.txt}

NODE=$(sed -n 's/.*node=\([^ ]*\).*/\1/p' "$HANDOFF")
PORT=$(sed -n 's/.*port=\([^ ]*\).*/\1/p' "$HANDOFF")
API="http://${NODE}:${PORT}"
echo "[parity] host=$(hostname) endpoint=$API (from $HANDOFF)"
curl -s -m 20 "$API/v1/models" >/dev/null || { echo "[parity] FATAL endpoint dead"; exit 1; }
echo "[parity] endpoint answers"

BIND=(--bind "$MODEL":/model:ro --bind "$HF":/hf --bind "$PKG":/pkg)
ENVS=(--env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1)

echo "[parity] ===== 1. finish the checkpoint metadata"
$APPTAINER exec "${BIND[@]}" "${ENVS[@]}" "$CONTAINER" \
    python3 /pkg/convert.py weights --model /model --out /hf 2>&1 | tail -6
ls -la "$HF"/*.json "$HF"/*.jinja 2>/dev/null | awk '{print "   ", $5, $9}'

echo "[parity] ===== 2. token / chat-template parity vs vLLM"
$APPTAINER exec "${BIND[@]}" "${ENVS[@]}" "$CONTAINER" \
    python3 /pkg/parity_vllm.py tokens --model /hf --api "$API"
echo "[parity] tokens exit=$?"
echo "[parity] done"
