#!/bin/bash
#SBATCH -J serve_adapter
#SBATCH -p gh-dev
#SBATCH -A ALLOCATION_A
#SBATCH -N 8
#SBATCH --ntasks-per-node=1
#SBATCH -t 01:00:00
#SBATCH -o /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -e /scratch/PROJECT/USER/joblogs/%x_%j.out
#
# Serve an epoch's LoRA ADAPTER and prove the endpoint answers AS the adapter, then stop.
#
#   sbatch smoke_serve_adapter.slurm <ADAPTER_DIR> [MODEL_DIR]
#
# WHY THIS EXISTS
#     `serve_policy_clustera.slurm` has only ever been run on the BASE model (job 1000538). Epoch
#     >= 1 serves `--enable-lora --max-lora-rank <r> --lora-modules <name>=<dir>`, and vLLM
#     applies LoRA only to layer types it supports. This adapter targets MLA projections
#     (q_a_proj, q_b_proj, kv_a_proj_with_mqa, kv_b_proj, o_proj) and the SHARED experts --
#     unusual enough that "vLLM supports LoRA" is not the same claim as "vLLM supports LoRA
#     HERE". That question cannot be answered from the login node: vLLM lives inside the .sif
#     and apptainer is compute-node-only. So it is answered here, once, cheaply.
#
# WHAT WOULD OTHERWISE GO WRONG SILENTLY
#     A `--lora-modules` path vLLM cannot apply, or an empty one, leaves the endpoint answering
#     from the BASE weights under this epoch's name. Every downstream number would be plausible
#     and describe the wrong policy. So this asserts the ADAPTER name is served, not just that
#     something answers.
set -uo pipefail
ADAPTER=${1:?usage: smoke_serve_adapter.slurm <ADAPTER_DIR> [MODEL_DIR]}
MODEL_DIR=${2:-/scratch/PROJECT/USER/leanstral_hf_bf16_unpacked}
PKG=${RLHEVO_PKG_DIR:-/scratch/PROJECT/USER/rlhevo}
OUT=${OUT_DIR:-/scratch/PROJECT/USER/serve_adapter_smoke}
NAME=${SERVED_NAME:-policy}
export PORT=${PORT:-8062}
mkdir -p "$OUT"

echo "adapter : $ADAPTER"
echo "model   : $MODEL_DIR"
[ -f "$ADAPTER/adapter_model.safetensors" ] || { echo "FATAL: no adapter_model.safetensors"; exit 2; }

bash "$PKG/cluster/serve_policy_clustera.slurm" "$MODEL_DIR" "$ADAPTER" "$OUT/handoff" "$NAME" \
  > "$OUT/serve.log" 2>&1 &
SERVER=$!

deadline=$(( $(date +%s) + 2400 ))
until curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; do
  if ! kill -0 "$SERVER" 2>/dev/null; then
    echo "FATAL: the server exited before it was ready"; tail -40 "$OUT/serve.log"; exit 3
  fi
  [ "$(date +%s)" -gt "$deadline" ] && {
    echo "FATAL: not ready in time"; tail -40 "$OUT/serve.log"; kill "$SERVER"; exit 4; }
  sleep 20
done
echo "ready   : $(date -Is)"

MODELS=$(curl -sf "http://127.0.0.1:$PORT/v1/models")
echo "models  : $MODELS" | cut -c1-600
rc=0
# THE ADAPTER'S NAME, specifically. `${NAME}-base` is the base model and will always be there.
echo "$MODELS" | grep -q "\"id\":\"$NAME\"\|\"id\": \"$NAME\"" || {
  echo "FATAL: '$NAME' is not served -- vLLM did not apply the adapter"; rc=5; }

if [ "$rc" = 0 ]; then
  REPLY=$(curl -sf "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
    -d "{\"model\":\"$NAME\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with the single word: ok\"}],\"max_tokens\":16,\"temperature\":0}")
  if [ -z "$REPLY" ]; then
    echo "FATAL: the adapter is listed but answered nothing"; rc=6
  else
    echo "reply   : $(echo "$REPLY" | cut -c1-400)"
    echo "ADAPTER SERVING: OK -- '$NAME' is the adapter and it generated"
  fi
fi

kill "$SERVER" 2>/dev/null
echo "=== smoke_serve_adapter exit $rc"
exit "$rc"
