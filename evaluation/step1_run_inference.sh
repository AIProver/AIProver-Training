#!/bin/bash
# ----------------------------------------------------------------------------
# Unified inference step. One script for all backends; the choice is driven
# entirely by INFERENCE_BACKEND in CONFIG.conf:
#
#   local_gpu  - launch vLLM here, then call it through localhost:$PORT.
#                Intended to be run under SLURM (the #SBATCH directives
#                below take effect when invoked via sbatch).
#   modal      - call an existing Modal vLLM deployment at $MODAL_URL.
#                Run directly with `bash step1_run_inference.sh`.
#   openrouter - call OpenRouter's OpenAI-compatible API using
#                $OPENROUTER_API_KEY. Run directly with `bash`.
#   aristotle  - call Harmonic's Aristotle formalization API using
#                $ARISTOTLE_API_KEY (requires aristotlelib). Run with `bash`.
#   claude_chat - plain Claude completion (no tools) via claude-agent-sdk;
#                 uses cached `claude login` on this machine. Run with `bash`.
#   claude_code - full Claude Code agent via claude-agent-sdk; same login.
#   anthropic_api - Anthropic Messages API via the official SDK (ANTHROPIC_API_KEY).
#   openai_api  - OpenAI Responses API via the official SDK (OPENAI_API_KEY).
#   codex_code  - OpenAI Codex agent SDK with tools; provider configured in
#                 ~/.codex/config.toml.
#   opengauss   - math-inc/OpenGauss managed Lean autoformalize workflow, run
#                 non-interactively. Spawns codex or claude-code (OPENGAUSS_BACKEND),
#                 or its own native agent. See the OPENGAUSS_* block in CONFIG.conf.
#
# In all cases, this script iterates over every *.jsonl file under
# the configured DATASET_DIR (LoCoBench has one per domain).
# ----------------------------------------------------------------------------
#SBATCH --account=def-ALLOCATION          # Your PI's account
#SBATCH --gpus-per-node=h100:1         # Request 1 H100 GPU (use :2 if needed)
#SBATCH --mem=128000
#SBATCH --time=0-4:59                  # Walltime (adjust as needed)
#SBATCH --job-name=vllm4
#SBATCH --output=../LOGS/vllm4_%j.out
#SBATCH --error=../LOGS/vllm4_%j.err

# Load required modules (no-op outside SLURM / when `module` is absent).
command -v module >/dev/null 2>&1 && module load gcc arrow/23.0.1 opencv/4.13.0

# Activate Lean virtual environment
source ~/lean_env/bin/activate

# Retrieve the configuration file
source CONFIG.conf

# Sanity: DATASET_DIR is set by CONFIG.conf.
if [ -z "$DATASET_DIR" ] || [ ! -d "$DATASET_DIR" ]; then
    echo "DATASET_DIR is missing or not a directory: $DATASET_DIR" >&2
    exit 1
fi
mkdir -p "$EVAL_DIR"

# Discover input jsonl files in the dataset directory.
shopt -s nullglob
INPUT_JSONLS=("$DATASET_DIR"/*.jsonl)
shopt -u nullglob
if [ ${#INPUT_JSONLS[@]} -eq 0 ]; then
    echo "No .jsonl files found in $DATASET_DIR" >&2
    exit 1
fi
echo "Found ${#INPUT_JSONLS[@]} input jsonl file(s) under $DATASET_DIR"

# -------------------- Backend setup --------------------
# Compute INFERENCE_BACKEND_PY / API_BASE / API_KEY / SAMPLES_STRATEGY.
INFERENCE_BACKEND_PY="openai"
case "${INFERENCE_BACKEND:-local_gpu}" in
  local_gpu)
    echo "[backend] local_gpu: launching vLLM server on this machine"
    nvidia-smi
    PORT=$(shuf -i 10000-20000 -n 1)
    echo "Using port $PORT"
    # VLLM_EXTRA_ARGS (optional, unset by default): raw extra flags appended
    # verbatim to `vllm serve`. Existing CONFIG.conf files that don't set it
    # get the exact same command as before — this is purely additive, for
    # models that need e.g. a non-default --attention-backend or a
    # --reasoning-parser / --tool-call-parser per their own model card.
    # VLLM_LOCAL_MODEL_PATH (optional, unset by default): if set, serve THIS
    # local directory instead of pulling $MODEL_ID from the HF hub (avoids
    # re-downloading an already-locally-present model, which for large
    # models can blow the $HOME disk quota via the default HF cache dir).
    # --served-model-name keeps the API-visible model id as $MODEL_ID either
    # way, so gpu_inference.py's --model_id "$MODEL_ID" still matches.
    nohup vllm serve "${VLLM_LOCAL_MODEL_PATH:-$MODEL_ID}" --port $PORT \
      --served-model-name "$MODEL_ID" \
      --tensor-parallel-size $NUM_GPUS \
      --max_model_len $VLLM_MAX_MODEL_LEN \
      ${VLLM_EXTRA_ARGS:-} &
    VLLM_PID=$!
    API_BASE="http://localhost:${PORT}/v1"
    echo "Waiting for vLLM server (pid $VLLM_PID) to become ready at $API_BASE ..."
    READY=0
    for i in $(seq 1 "${VLLM_READY_TIMEOUT_ITERS:-90}"); do
        if ! kill -0 "$VLLM_PID" 2>/dev/null; then
            echo "ERROR: vLLM server process exited before becoming ready." >&2
            exit 1
        fi
        if curl -sf --max-time 5 "http://localhost:${PORT}/v1/models" >/dev/null 2>&1; then
            echo "vLLM server ready after ~$((i * 20))s."
            READY=1
            break
        fi
        sleep 20
    done
    if [ "$READY" -ne 1 ]; then
        echo "ERROR: vLLM server did not become ready within $(( ${VLLM_READY_TIMEOUT_ITERS:-90} * 20 / 60 )) min." >&2
        exit 1
    fi
    API_KEY="EMPTY"
    SAMPLES_STRATEGY="n_param"
    ;;

  modal)
    if [ -z "$MODAL_URL" ]; then
        echo "[backend] modal: MODAL_URL is empty — run ./step0_deploy_modal.sh first" >&2
        exit 1
    fi
    echo "[backend] modal: using $MODAL_URL (model=$MODEL_ID)"
    echo "[backend] modal: cold start? check ./step1_check_modal_status.sh or Modal app logs"
    API_BASE="$MODAL_URL"
    API_KEY="EMPTY"
    SAMPLES_STRATEGY="n_param"
    ;;

  openrouter)
    if [ -z "$OPENROUTER_API_KEY" ]; then
        echo "ERROR: INFERENCE_BACKEND=openrouter but OPENROUTER_API_KEY is not set" >&2
        exit 1
    fi
    echo "[backend] openrouter: model=$MODEL_ID"
    API_BASE="https://openrouter.ai/api/v1"
    API_KEY="$OPENROUTER_API_KEY"
    # OpenRouter providers (Gemini, Anthropic, ...) often don't honour n>1,
    # so we sample sequentially.
    SAMPLES_STRATEGY="loop_calls"
    ;;

  aristotle)
    if [ -z "$ARISTOTLE_API_KEY" ]; then
        echo "ERROR: INFERENCE_BACKEND=aristotle but ARISTOTLE_API_KEY is not set" >&2
        exit 1
    fi
    if ! python -c "import aristotlelib" 2>/dev/null; then
        echo "ERROR: aristotlelib is not installed. Run: pip install aristotlelib" >&2
        exit 1
    fi
    echo "[backend] aristotle: model=${MODEL_ID:-aristotle}"
    INFERENCE_BACKEND_PY="aristotle"
    API_BASE=""
    API_KEY="EMPTY"
    SAMPLES_STRATEGY="loop_calls"
    ;;

  claude_chat)
    if ! command -v claude >/dev/null 2>&1; then
        echo "ERROR: claude CLI not found. Run: npm install -g @anthropic-ai/claude-code" >&2
        exit 1
    fi
    if ! python -c "import claude_agent_sdk" 2>/dev/null; then
        echo "ERROR: claude-agent-sdk not installed. Run: pip install claude-agent-sdk" >&2
        exit 1
    fi
    echo "[backend] claude_chat: model=$MODEL_ID (cached claude login)"
    INFERENCE_BACKEND_PY="claude_chat"
    API_BASE=""
    API_KEY="EMPTY"
    SAMPLES_STRATEGY="loop_calls"
    ;;

  claude_code)
    if ! command -v claude >/dev/null 2>&1; then
        echo "ERROR: claude CLI not found. Run: npm install -g @anthropic-ai/claude-code" >&2
        exit 1
    fi
    if ! python -c "import claude_agent_sdk" 2>/dev/null; then
        echo "ERROR: claude-agent-sdk not installed. Run: pip install claude-agent-sdk" >&2
        exit 1
    fi
    echo "[backend] claude_code: model=$MODEL_ID max_turns=${CLAUDE_MAX_TURNS:-15}"
    INFERENCE_BACKEND_PY="claude_code"
    API_BASE=""
    API_KEY="EMPTY"
    SAMPLES_STRATEGY="loop_calls"
    ;;

  anthropic_api)
    if ! python -c "import anthropic" 2>/dev/null; then
        echo "ERROR: anthropic SDK not installed. Run: pip install anthropic" >&2
        exit 1
    fi
    [ -n "${ANTHROPIC_API_KEY:-}" ] || echo "WARNING: ANTHROPIC_API_KEY is not set (an \`ant auth login\` profile also works)" >&2
    echo "[backend] anthropic_api: model=$MODEL_ID"
    INFERENCE_BACKEND_PY="anthropic_api"
    API_BASE=""
    API_KEY="EMPTY"
    SAMPLES_STRATEGY="loop_calls"
    ;;

  openai_api)
    if ! python -c "import openai" 2>/dev/null; then
        echo "ERROR: openai SDK not installed. Run: pip install openai" >&2
        exit 1
    fi
    [ -n "${OPENAI_API_KEY:-}" ] || { echo "ERROR: OPENAI_API_KEY is not set" >&2; exit 1; }
    echo "[backend] openai_api: model=$MODEL_ID effort=${OPENAI_REASONING_EFFORT:-medium}"
    INFERENCE_BACKEND_PY="openai_api"
    API_BASE=""
    API_KEY="EMPTY"
    SAMPLES_STRATEGY="loop_calls"
    ;;

  codex_code)
    if ! python -c "import openai_codex" 2>/dev/null; then
        echo "ERROR: openai-codex not installed. Run: pip install openai-codex" >&2
        exit 1
    fi
    echo "[backend] codex_code: model=$MODEL_ID sandbox=${CODEX_SANDBOX:-workspace_write}"
    echo "[backend] codex_code: provider configured in ~/.codex/config.toml"
    INFERENCE_BACKEND_PY="codex_code"
    API_BASE=""
    API_KEY="EMPTY"
    SAMPLES_STRATEGY="loop_calls"
    ;;

  opengauss)
    OPENGAUSS_BACKEND="${OPENGAUSS_BACKEND:-codex}"
    # Make uv/uvx (pip --user) and lake/lean (elan) reachable: the lean-lsp MCP
    # server shells out to `lake`/`lean`, so ~/.elan/bin must be on PATH for the
    # agent to get real Lean feedback against the built Mathlib project.
    export PATH="$HOME/.elan/bin:$HOME/.local/bin:$PATH"
    if [ "$OPENGAUSS_BACKEND" = "native" ]; then
        # The NATIVE agent is OpenGauss's own tool-calling loop talking straight
        # to an OpenAI-compatible endpoint (its README's local-vLLM path). It
        # spawns no vendor CLI, so none of the codex/claude/uvx/lean-lsp checks
        # below apply -- what it needs instead is a reachable endpoint and a
        # BUILT Mathlib, both checked in opengauss_native_utils.
        if [ ! -f "${OPENGAUSS_REPO:-$HOME/OpenGauss}/run_agent.py" ]; then
            echo "ERROR: OpenGauss not found at ${OPENGAUSS_REPO:-$HOME/OpenGauss} (no run_agent.py)." >&2
            echo "       git clone https://github.com/math-inc/OpenGauss.git \"${OPENGAUSS_REPO:-$HOME/OpenGauss}\"" >&2
            exit 1
        fi
        if [ -z "${OPENGAUSS_NATIVE_BASE_URL:-}" ]; then
            echo "ERROR: OPENGAUSS_NATIVE_BASE_URL is unset (e.g. http://localhost:8043/v1)." >&2; exit 1
        fi
        # PROVE the endpoint is up before launching hundreds of rows against it.
        # A dead endpoint does not error loudly here -- it produces a run full of
        # well-formed empty samples, which is far more expensive to discover late.
        if ! curl -s -m 20 "${OPENGAUSS_NATIVE_BASE_URL%/}/models" | grep -q '"object"'; then
            echo "ERROR: no OpenAI-compatible server answering at ${OPENGAUSS_NATIVE_BASE_URL}." >&2
            echo "       Check the ssh tunnel and the vLLM job before starting step1." >&2
            exit 1
        fi
        echo "[backend] opengauss: native agent -> ${OPENGAUSS_NATIVE_BASE_URL} model=${OPENGAUSS_NATIVE_MODEL}"
        echo "[backend] opengauss: lean template=${OPENGAUSS_NATIVE_LEAN_TEMPLATE} reasoning_effort=${OPENGAUSS_NATIVE_REASONING_EFFORT:-high}"
        export OPENGAUSS_REPO OPENGAUSS_BACKEND OPENGAUSS_TIMEOUT OPENGAUSS_MAX_RETRIES
        export OPENGAUSS_NATIVE_BASE_URL OPENGAUSS_NATIVE_API_KEY OPENGAUSS_NATIVE_MODEL
        export OPENGAUSS_NATIVE_MAX_ITERATIONS OPENGAUSS_NATIVE_REASONING_EFFORT
        export OPENGAUSS_NATIVE_TEMPERATURE
        export OPENGAUSS_NATIVE_MAX_TOKENS OPENGAUSS_NATIVE_LEAN_TEMPLATE
        export OPENGAUSS_NATIVE_WORKSPACE_DIR OPENGAUSS_NATIVE_KEEP_WORKSPACES
        export OPENGAUSS_NATIVE_PYTHON OPENGAUSS_NATIVE_SAMPLE_PARALLEL
    else
    if [ ! -d "${OPENGAUSS_REPO:-$HOME/OpenGauss}/gauss_cli" ]; then
        echo "ERROR: OpenGauss not found at ${OPENGAUSS_REPO:-$HOME/OpenGauss}." >&2
        echo "       git clone https://github.com/math-inc/OpenGauss.git \"${OPENGAUSS_REPO:-$HOME/OpenGauss}\"" >&2
        exit 1
    fi
    if ! command -v git >/dev/null 2>&1; then
        echo "ERROR: git is required to stage OpenGauss lean4-skills." >&2; exit 1
    fi
    if ! command -v rg >/dev/null 2>&1; then
        echo "ERROR: ripgrep (rg) is required for OpenGauss Lean local search." >&2; exit 1
    fi
    if ! command -v uvx >/dev/null 2>&1 && ! command -v uv >/dev/null 2>&1; then
        echo "ERROR: uv/uvx not found (needed for the lean-lsp MCP server). Run: pip install --user uv" >&2; exit 1
    fi
    if [ "$OPENGAUSS_BACKEND" = "codex" ]; then
        command -v codex >/dev/null 2>&1 || { echo "ERROR: codex CLI not found." >&2; exit 1; }
    else
        command -v claude >/dev/null 2>&1 || { echo "ERROR: claude CLI not found." >&2; exit 1; }
    fi
    echo "[backend] opengauss: managed=$OPENGAUSS_BACKEND workflow=${OPENGAUSS_WORKFLOW:-autoformalize} project=${OPENGAUSS_PROJECT_DIR:-../opengauss_project}"
    echo "[backend] opengauss: repo=${OPENGAUSS_REPO:-$HOME/OpenGauss}"
    # opengauss_utils.py reads these from the environment, so export them.
    export OPENGAUSS_REPO OPENGAUSS_BACKEND OPENGAUSS_WORKFLOW OPENGAUSS_PROJECT_DIR
    export OPENGAUSS_LEAN_TOOLCHAIN OPENGAUSS_AUTH_MODE OPENGAUSS_TIMEOUT OPENGAUSS_MAX_RETRIES
    export OPENGAUSS_CODEX_MODEL OPENGAUSS_CODEX_PROVIDER
    export OPENGAUSS_CLAUDE_MODEL
    fi
    INFERENCE_BACKEND_PY="opengauss"
    API_BASE=""
    API_KEY="EMPTY"
    SAMPLES_STRATEGY="loop_calls"
    ;;

  *)
    echo "ERROR: unknown INFERENCE_BACKEND='${INFERENCE_BACKEND}'" >&2
    echo "       expected one of: local_gpu, modal, openrouter, aristotle, claude_chat, claude_code, anthropic_api, openai_api, codex_code, opengauss" >&2
    exit 1
    ;;
esac

# -------------------- Run inference per input jsonl --------------------
for DATASET_PATH in "${INPUT_JSONLS[@]}"; do
    echo "================================================================"
    echo "Running inference on: $DATASET_PATH"
    echo "================================================================"
    python ./gpu_inference.py \
      --inference_backend "$INFERENCE_BACKEND_PY" \
      --api_base "$API_BASE" \
      --api_key "$API_KEY" \
      --samples_strategy "$SAMPLES_STRATEGY" \
      --num_samples_per_task $NUM_SAMPLES_K \
      --model_id "$MODEL_ID" \
      --output_model_name "$SAFE_MODEL_NAME" \
      --method_tag "$METHOD_TAG" \
      --eval_dir "$EVAL_DIR" \
      --dataset_path "$DATASET_PATH" \
      --max_output_tokens $MAX_OUTPUT_TOKENS \
      --temperature ${TEMPERATURE:-0.6} \
      --reasoning_effort "${REASONING_EFFORT:-}" \
      --claude_max_turns ${CLAUDE_MAX_TURNS:-15} \
      --openai_reasoning_effort ${OPENAI_REASONING_EFFORT:-medium} \
      --codex_sandbox ${CODEX_SANDBOX:-workspace_write} \
      --codex_workspace_dir "${CODEX_WORKSPACE_DIR:-}" \
      --codex_keep_workspaces ${CODEX_KEEP_WORKSPACES:-0} \
      --use_examples_in_prompt $USE_EXAMPLES
done
