#!/bin/bash
#SBATCH -J rlhevo_serve
#SBATCH -N 1
# Serve one epoch's policy for the evolution phase and the gate.
#
#   sbatch serve_policy.sbatch <BASE_MODEL_DIR> <ADAPTER_DIR|""> <HANDOFF_FILE> <SERVED_NAME>
#
# Submitted by `rlhevo.serving._launch` when `serving.backend: slurm`; the partition, account
# and time limit are passed on the command line so this file carries no cluster policy.
#
# THE HANDOFF IS WRITTEN BEFORE THE MODEL FINISHES LOADING, on purpose. Clients poll
# /v1/models rather than assuming readiness -- the same contract harness_runner/server.sbatch
# uses, and the reason keeper.sh can survive a server moving between nodes mid-run.
#
# WHY THE ADAPTER IS SERVED RATHER THAN MERGED
#     vLLM loads a LoRA adapter at runtime, so an epoch's policy is (base weights + a few
#     hundred MB) instead of a fresh 238 GB checkpoint per epoch. It also keeps the base
#     weights byte-identical across the whole run, which is what makes "the policy changed"
#     mean exactly one thing: the adapter changed.
set -uo pipefail

MODEL_DIR=${1:?usage: serve_policy.sbatch <BASE_MODEL_DIR> <ADAPTER_DIR|""> <HANDOFF> <NAME>}
ADAPTER=${2:-}
HANDOFF=${3:?missing handoff path}
SERVED_NAME=${4:-policy}
PORT=${PORT:-8061}

mkdir -p "$(dirname "$HANDOFF")"
[ -n "${VLLM_ENV:-}" ] && source "$VLLM_ENV/bin/activate"

# The jobid and the adapter go into the handoff so a stale file cannot silently point a client
# at a dead node -- or, worse, at a live server running a DIFFERENT epoch's policy, which
# produces a completely plausible number for the wrong weights.
echo "node=$(hostname) port=$PORT job=${SLURM_JOB_ID:-none} model=$SERVED_NAME" \
     "adapter=${ADAPTER:-none} started=$(date -Is)" | tee "$HANDOFF"

command -v nvidia-smi >/dev/null && \
  nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

ARGS=(serve "$MODEL_DIR"
      --port "$PORT"
      # The model's context window, set ABOVE the harness's compaction threshold: vibe
      # compacts when the context reaches that threshold, so a request can already exceed it
      # when sent, and a server sized exactly at the threshold rejects it. The RL engine's
      # `rl.max_model_len` deliberately stays below the threshold instead, so compaction never
      # rewrites a trajectory that is being recorded.
      --max-model-len "${MAX_MODEL_LEN:?set MAX_MODEL_LEN (serving.max_model_len)}"
      --tensor-parallel-size "${TP:-4}"
      # The harness is a TOOL-CALLING agent and its prompt was evolved against the parsed
      # message shape, so the model's own vLLM parsers are required (`policy.tool_parser`,
      # `policy.reasoning_parser`). Dropping them hands the agent raw tool-call text.
      --tool-call-parser "${TOOL_CALL_PARSER:?set TOOL_CALL_PARSER (policy.tool_parser)}"
      --enable-auto-tool-choice)
[ -n "${REASONING_PARSER:-}" ] && ARGS+=(--reasoning-parser "$REASONING_PARSER")
# Site- or model-specific vLLM flags, e.g. "--gpu-memory-utilization 0.85".
read -ra EXTRA <<< "${VLLM_EXTRA_ARGS:-}"
ARGS+=("${EXTRA[@]}")

if [ -n "$ADAPTER" ] && [ -d "$ADAPTER" ]; then
  # THE ADAPTER TAKES THE HARNESS'S MODEL NAME, and the base weights are renamed out of the
  # way. The harness asks for `MODEL["model_id"]` and that name is FROZEN -- harness
  # evolution's validator rejects a child that changes it, because every fitness in the
  # memory was measured against it. So the endpoint has to make that name mean "this epoch's
  # policy", not "the base model", or every epoch would evaluate the weights we started from
  # and report them as the new ones.
  #
  # `--max-lora-rank` must be >= the trained rank, or vLLM refuses the adapter at load time --
  # after the base weights are already resident, i.e. after the expensive part.
  ARGS+=(--served-model-name "${SERVED_NAME}-base"
         --enable-lora
         --max-lora-rank "${MAX_LORA_RANK:-32}"
         --lora-modules "${SERVED_NAME}=${ADAPTER}")
  echo "serving adapter $ADAPTER as '$SERVED_NAME' (base weights as '${SERVED_NAME}-base')"
else
  ARGS+=(--served-model-name "$SERVED_NAME")
  echo "serving the BASE model as '$SERVED_NAME': this should only happen in epoch 0"
fi

exec vllm "${ARGS[@]}"
