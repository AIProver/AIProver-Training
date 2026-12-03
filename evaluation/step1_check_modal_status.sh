#!/bin/bash
# Quick status check for the Modal vLLM deployment in CONFIG.conf.
# Run from evaluation/:  ./step1_check_modal_status.sh

set -euo pipefail
cd "$(dirname "$0")"

if [ -f "$HOME/lean_env/bin/activate" ]; then
    source "$HOME/lean_env/bin/activate"
fi

source CONFIG.conf

if [ "${INFERENCE_BACKEND:-}" != "modal" ]; then
    echo "CONFIG.conf INFERENCE_BACKEND is not 'modal' (got: ${INFERENCE_BACKEND:-unset})"
fi

APP_NAME="example-vllm-inference"
BASE="${MODAL_URL%/v1}"

echo "========== CONFIG =========="
echo "MODEL_ID=${MODEL_ID:-unset}"
echo "MODAL_GPU_TYPE=${MODAL_GPU_TYPE:-H200}"
echo "NUM_GPUS=${NUM_GPUS:-unset}"
echo "MODAL_URL=${MODAL_URL:-<empty — next step1 run will deploy>}"
echo ""

if [ -z "${MODAL_URL:-}" ]; then
    echo "No MODAL_URL set. Run ./step0_deploy_modal.sh first."
    exit 0
fi

echo "========== HTTP probes =========="
echo "--- GET ${BASE}/health ---"
curl -sS -m 60 -w "\nHTTP %{http_code}\n" "${BASE}/health" || echo "(request failed)"
echo ""
echo "--- GET ${BASE}/v1/models ---"
MODELS_JSON=$(curl -sS -m 120 -w "\nHTTP_CODE:%{http_code}" "${BASE}/v1/models" 2>&1) || true
echo "$MODELS_JSON" | sed '/^HTTP_CODE:/d' | python -m json.tool 2>/dev/null || echo "$MODELS_JSON" | sed '/^HTTP_CODE:/d'
HTTP_CODE=$(echo "$MODELS_JSON" | sed -n 's/^HTTP_CODE://p')
echo "HTTP ${HTTP_CODE:-unknown}"
echo ""

python - <<PY
import json, os, sys
text = """${MODELS_JSON}""".split("HTTP_CODE:")[0].strip()
expected = "${MODEL_ID}"
try:
    data = json.loads(text) if text.startswith("{") else {}
except json.JSONDecodeError:
    print("Could not parse /v1/models JSON (endpoint may be cold-starting).")
    sys.exit(0)
ids = [m.get("id") for m in data.get("data", []) if m.get("id")]
if not ids:
    print("Models: (none yet — vLLM still loading or container not up)")
else:
    print("Models:", ", ".join(ids))
    if expected in ids or os.path.basename(expected) in ids:
        print("OK: expected model is available.")
    else:
        print(f"WARN: expected '{expected}' but endpoint serves {ids[0]!r}")
        print("     Run: source ~/lean_env/bin/activate && ./step0_deploy_modal.sh")
PY

echo ""
echo "========== Modal CLI =========="
if command -v modal >/dev/null 2>&1; then
    echo "--- modal app list (grep ${APP_NAME}) ---"
    modal app list 2>/dev/null | grep -E "${APP_NAME}|^┡|^│" || modal app list 2>/dev/null | head -20
    echo ""
    echo "--- modal app logs ${APP_NAME} (last 40 lines) ---"
    modal app logs "${APP_NAME}" 2>&1 | tail -40
else
    echo "modal CLI not in PATH"
fi

echo ""
echo "Dashboard: https://modal.com/apps/WORKSPACE/main/deployed/${APP_NAME}"
