#!/bin/bash
# Step 0: Deploy Modal vLLM from CONFIG.conf.
# Usage:
#   ./step0_deploy_modal.sh
# Then wait for cold start (./step1_check_modal_status.sh), then:
#   ./step1_run_inference.sh

set -euo pipefail
cd "$(dirname "$0")"

# modal lives in lean_env on the cluster login node
if [ -f "$HOME/lean_env/bin/activate" ]; then
    source "$HOME/lean_env/bin/activate"
fi

source CONFIG.conf

if ! command -v modal >/dev/null 2>&1; then
    echo "ERROR: modal CLI not found. Run: source ~/lean_env/bin/activate" >&2
    exit 1
fi

DEPLOY_ENV_FILE=".modal_deploy.env"
cat > "$DEPLOY_ENV_FILE" <<EOF
# Written by step0_deploy_modal.sh — read by modal_vllm_serverSetup.py at deploy time.
MODAL_MODEL_ID=$MODEL_ID
MODAL_NUM_GPUS=$NUM_GPUS
MODAL_NUM_SAMPLES_K=$NUM_SAMPLES_K
MODAL_VLLM_MAX_MODEL_LEN=$VLLM_MAX_MODEL_LEN
MODAL_GPU_TYPE=${MODAL_GPU_TYPE:-H200}
EOF

echo "Deploying Modal vLLM:"
echo "  MODEL_ID=$MODEL_ID  (saved to $DEPLOY_ENV_FILE)"
echo "  MODAL_GPU_TYPE=${MODAL_GPU_TYPE:-H200}"
echo "  NUM_GPUS=$NUM_GPUS"
echo "  VLLM_MAX_MODEL_LEN=$VLLM_MAX_MODEL_LEN"
echo "  NUM_SAMPLES_K=$NUM_SAMPLES_K"

export MODAL_MODEL_ID="$MODEL_ID"
export MODAL_NUM_GPUS="$NUM_GPUS"
export MODAL_NUM_SAMPLES_K="$NUM_SAMPLES_K"
export MODAL_VLLM_MAX_MODEL_LEN="$VLLM_MAX_MODEL_LEN"
export MODAL_GPU_TYPE="${MODAL_GPU_TYPE:-H200}"

echo "[step0] verify baked config:"
python3 -c "import modal_vllm_serverSetup as m; print('  baked MODEL_ID =', m.MODEL_ID); print('  baked GPU =', m.GPU_CONFIG); print('  deploy env =', m._DEPLOY_ENV)"

echo "[step0] stopping old containers (if any)..."
modal app stop example-vllm-inference 2>/dev/null || true

DEPLOY_LOG=$(mktemp)
echo "[step0] modal deploy modal_vllm_serverSetup.py"
modal deploy modal_vllm_serverSetup.py 2>&1 | tee "$DEPLOY_LOG"
DEPLOY_EXIT=${PIPESTATUS[0]}
if [ "$DEPLOY_EXIT" -ne 0 ]; then
    echo "ERROR: modal deploy failed (exit $DEPLOY_EXIT)" >&2
    exit 1
fi

DEPLOYED_URL=$(
    sed -e 's/\x1b\[[0-9;]*[a-zA-Z]//g' "$DEPLOY_LOG" \
    | grep -oE 'https://[a-zA-Z0-9_-]+--example-vllm-inference-serve\.modal\.run' \
    | head -1
)
rm -f "$DEPLOY_LOG"

if [ -z "$DEPLOYED_URL" ]; then
    echo "ERROR: could not parse deploy URL from modal output." >&2
    exit 1
fi

MODAL_URL="${DEPLOYED_URL}/v1"
echo "[step0] URL: $MODAL_URL"

if [ -w CONFIG.conf ]; then
    sed -i.bak "s|^MODAL_URL=.*|MODAL_URL=\"$MODAL_URL\"|" CONFIG.conf
    rm -f CONFIG.conf.bak
    echo "[step0] wrote MODAL_URL to CONFIG.conf"
fi

echo ""
echo "Deploy complete. Wait for cold start (~15-20 min for 30B), then verify:"
echo "  ./step1_check_modal_status.sh"
echo "  ./step1_run_inference.sh"
