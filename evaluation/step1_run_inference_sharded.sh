#!/bin/bash
# ----------------------------------------------------------------------------
# Parallel (sharded) variant of step1_run_inference.sh for the opengauss
# backend. It does NOT replace step1_run_inference.sh — that single-stream
# script is untouched and still works. This one fans the REMAINING rows out
# across N workers, each in its own tmux session with its OWN copy of the Lean
# project, so concurrent agents never clobber each other's .lean files or the
# shared output jsonl.
#
# Design (why it's safe alongside the existing pipeline):
#   * gpu_inference.py rewrites the WHOLE output file per finished row, so two
#     workers on the same dataset would overwrite each other. Each worker
#     therefore writes a per-shard file "..._output-rows{S}to{E}.jsonl" (via the
#     new --start_row/--end_row args). The canonical "..._output.jsonl" that
#     step2 consumes is produced afterwards by step2b-style concat
#     (concat_step1_shards.py). Nothing downstream changes.
#   * The opengauss backend reuses OPENGAUSS_PROJECT_DIR as-is; parallel agents
#     in the SAME project tree would collide. So each worker gets its own copy
#     at <PROJECT_DIR>_w<i>. Copies are made with reflink when the filesystem
#     supports it (near-free on xfs/btrfs), else a normal recursive copy.
#
# Usage:
#   WORKERS=4 OPENGAUSS_BACKEND=claude-code ./step1_run_inference_sharded.sh
#
# Then, when all worker tmux sessions have exited:
#   ./step1_concat_shards.sh        # merge shards into canonical _output.jsonl
#
# Env knobs (all optional):
#   WORKERS                 number of parallel workers (default 4)
#   OPENGAUSS_BACKEND       codex | claude-code (as in CONFIG.conf)
#   SHARD_SESSION_PREFIX    tmux session name prefix (default "s1shard")
#   KEEP_PROJECT_COPIES=1   keep per-worker project copies after the run
# ----------------------------------------------------------------------------
set -euo pipefail

cd "$(dirname "$0")"

command -v module >/dev/null 2>&1 && module load gcc arrow/23.0.1 opencv/4.13.0 || true
# Activate Lean virtual environment (same as step1).
source ~/lean_env/bin/activate
source CONFIG.conf

WORKERS="${WORKERS:-4}"
SHARD_SESSION_PREFIX="${SHARD_SESSION_PREFIX:-s1shard}"

# Optional dedicated tmux server socket. When TMUX_SOCKET is set, all tmux
# commands route through `tmux -L <socket>`, isolating these workers on their
# own server so a `tmux kill-server` on the DEFAULT socket (e.g. from a step2c
# relaunch that clears the sem* fleet) cannot reach them. Watch them with
# `tmux -L <socket> ls`. Leave unset to use the default server.
TMUX_SOCKET="${TMUX_SOCKET:-}"
TMUX_BIN="tmux"
[ -n "$TMUX_SOCKET" ] && TMUX_BIN="tmux -L $TMUX_SOCKET"

if [ "$INFERENCE_BACKEND" != "opengauss" ]; then
    echo "ERROR: sharded runner currently supports INFERENCE_BACKEND=opengauss only " \
         "(got '$INFERENCE_BACKEND'). Use step1_run_inference.sh for others." >&2
    exit 1
fi

# Make uv/uvx + lake/lean reachable, same as step1's opengauss branch.
export PATH="$HOME/.elan/bin:$HOME/.local/bin:$PATH"
OPENGAUSS_BACKEND="${OPENGAUSS_BACKEND:-native}"

# The MANAGED backends (codex / claude-code) reuse ONE Lean project for every
# sample, so parallel workers would clobber each other's .lean files — hence the
# per-worker copy below. The NATIVE backend does not work that way: it builds a
# fresh project per SAMPLE whose .lake/packages is a SYMLINK to the prebuilt
# Mathlib, so workers are already isolated and copying anything would be both
# pointless and ruinous (the built Mathlib is ~6 GB; N copies of it is not a
# thing this disk can hold).
if [ "$OPENGAUSS_BACKEND" = "native" ]; then
    SRC_PROJECT=""
    if [ -z "${OPENGAUSS_NATIVE_BASE_URL:-}" ]; then
        echo "ERROR: OPENGAUSS_NATIVE_BASE_URL is unset (e.g. http://localhost:8043/v1)." >&2; exit 1
    fi
    # One probe here, not one per worker: launching N workers against a dead
    # endpoint produces N logs full of well-formed empty samples.
    if ! curl -s -m 20 "${OPENGAUSS_NATIVE_BASE_URL%/}/models" | grep -q '"object"'; then
        echo "ERROR: no OpenAI-compatible server answering at ${OPENGAUSS_NATIVE_BASE_URL}." >&2
        echo "       Check the ssh tunnel and the vLLM job before sharding." >&2
        exit 1
    fi
    if [ ! -f "${OPENGAUSS_NATIVE_LEAN_TEMPLATE}/.lake/packages/mathlib/.lake/build/lib/lean/Mathlib/Tactic.olean" ]; then
        echo "ERROR: OPENGAUSS_NATIVE_LEAN_TEMPLATE='${OPENGAUSS_NATIVE_LEAN_TEMPLATE}' is not a BUILT Mathlib project." >&2
        exit 1
    fi
else
    # Resolve the real Lean project dir the workers will copy from. Must be a real
    # (user-supplied) Lean project — sharding a per-sample scratch dir makes no sense.
    SRC_PROJECT="${OPENGAUSS_PROJECT_DIR:-../opengauss_project}"
    if [ ! -d "$SRC_PROJECT" ] || { [ ! -f "$SRC_PROJECT/lakefile.toml" ] && [ ! -f "$SRC_PROJECT/lakefile.lean" ]; }; then
        echo "ERROR: OPENGAUSS_PROJECT_DIR='$SRC_PROJECT' is not a Lean project root." >&2
        echo "       Sharding requires a real built Lean/Mathlib project to copy per worker." >&2
        exit 1
    fi
fi

if [ ! -d "$DATASET_DIR" ]; then
    echo "ERROR: DATASET_DIR missing: $DATASET_DIR" >&2; exit 1
fi
mkdir -p "$EVAL_DIR" ../LOGS

echo "[sharded] backend=$OPENGAUSS_BACKEND workers=$WORKERS prefix=$SAFE_MODEL_NAME"
if [ "$OPENGAUSS_BACKEND" = "native" ]; then
    echo "[sharded] native agent -> ${OPENGAUSS_NATIVE_BASE_URL} model=${OPENGAUSS_NATIVE_MODEL}"
    echo "[sharded] lean template=${OPENGAUSS_NATIVE_LEAN_TEMPLATE} (symlinked per sample, not copied)"
else
    echo "[sharded] src project=$SRC_PROJECT (each worker gets its own copy)"
fi

# -------------------- Plan the shards --------------------
mapfile -t SHARDS < <(python3 plan_step1_shards.py \
    --eval_dir "$EVAL_DIR" \
    --dataset_dir "$DATASET_DIR" \
    --prefix "$SAFE_MODEL_NAME" \
    --method_tag "$METHOD_TAG" \
    --workers "$WORKERS")

if [ "${#SHARDS[@]}" -eq 0 ]; then
    echo "[sharded] Nothing remaining to do — all rows already INFERENCE_DONE."
    exit 0
fi

echo "[sharded] Planned ${#SHARDS[@]} shard(s):"
for line in "${SHARDS[@]}"; do
    IFS=$'\t' read -r ds s e rem <<<"$line"
    echo "  $(basename "$ds")  rows ${s}-${e}  (${rem} remaining)"
done

# Helper: make a per-worker copy of the project, preferring reflink (cheap on
# xfs/btrfs), falling back to a plain recursive copy.
make_project_copy() {
    local dst="$1"
    if [ -d "$dst" ]; then
        echo "[sharded] reusing existing project copy: $dst"
        return 0
    fi
    echo "[sharded] creating project copy: $dst"
    if cp -a --reflink=auto "$SRC_PROJECT" "$dst" 2>/dev/null; then
        return 0
    fi
    cp -a "$SRC_PROJECT" "$dst"
}

# -------------------- Launch one tmux worker per shard --------------------
i=0
for line in "${SHARDS[@]}"; do
    IFS=$'\t' read -r DS S E REM <<<"$line"
    i=$((i + 1))
    if [ "$OPENGAUSS_BACKEND" = "native" ]; then
        WPROJ=""                      # native isolates per sample, not per worker
    else
        WPROJ="${SRC_PROJECT}_w${i}"
        make_project_copy "$WPROJ"
    fi

    SESS="${SHARD_SESSION_PREFIX}${i}"
    WLOG="../LOGS/step1_shard_w${i}_$(basename "$DS" .jsonl)_rows${S}to${E}.log"

    if $TMUX_BIN has-session -t "$SESS" 2>/dev/null; then
        echo "[sharded] tmux session $SESS already exists — skipping (kill it first to relaunch)"
        continue
    fi

    echo "[sharded] worker $i -> tmux '$SESS': $(basename "$DS") rows ${S}-${E}, project=$WPROJ"
    $TMUX_BIN new-session -d -s "$SESS" -c "$PWD"
    # NOTE the </dev/null on the python call: OpenGauss staging shells out to
    # `claude plugin marketplace add`, which blocks forever on an interactive
    # prompt if it inherits a tty. Detached stdin makes staging non-interactive.
    $TMUX_BIN send-keys -t "$SESS" "$(cat <<EOF
export PATH="\$HOME/.elan/bin:\$HOME/.local/bin:\$PATH"
export OPENGAUSS_BACKEND="$OPENGAUSS_BACKEND"
export OPENGAUSS_REPO="${OPENGAUSS_REPO:-\$HOME/OpenGauss}"
export OPENGAUSS_WORKFLOW="${OPENGAUSS_WORKFLOW:-autoformalize}"
export OPENGAUSS_PROJECT_DIR="$WPROJ"
export OPENGAUSS_LEAN_TOOLCHAIN="${OPENGAUSS_LEAN_TOOLCHAIN:-leanprover/lean4:v4.23.0}"
export OPENGAUSS_AUTH_MODE="${OPENGAUSS_AUTH_MODE:-login}"
export OPENGAUSS_TIMEOUT="${OPENGAUSS_TIMEOUT:-1200}"
export OPENGAUSS_MAX_RETRIES="${OPENGAUSS_MAX_RETRIES:-3}"
export OPENGAUSS_CODEX_MODEL="${OPENGAUSS_CODEX_MODEL:-}"
export OPENGAUSS_CODEX_PROVIDER="${OPENGAUSS_CODEX_PROVIDER:-}"
export OPENGAUSS_CODEX_REGION="${OPENGAUSS_CODEX_REGION:-}"
export OPENGAUSS_CODEX_PROFILE="${OPENGAUSS_CODEX_PROFILE:-}"
export OPENGAUSS_CLAUDE_MODEL="${OPENGAUSS_CLAUDE_MODEL:-}"
export OPENGAUSS_NATIVE_BASE_URL="${OPENGAUSS_NATIVE_BASE_URL:-}"
export OPENGAUSS_NATIVE_API_KEY="${OPENGAUSS_NATIVE_API_KEY:-EMPTY}"
export OPENGAUSS_NATIVE_MODEL="${OPENGAUSS_NATIVE_MODEL:-}"
export OPENGAUSS_NATIVE_MAX_ITERATIONS="${OPENGAUSS_NATIVE_MAX_ITERATIONS:-40}"
export OPENGAUSS_NATIVE_REASONING_EFFORT="${OPENGAUSS_NATIVE_REASONING_EFFORT:-high}"
export OPENGAUSS_NATIVE_TEMPERATURE="${OPENGAUSS_NATIVE_TEMPERATURE:-1.0}"
export OPENGAUSS_NATIVE_MAX_TOKENS="${OPENGAUSS_NATIVE_MAX_TOKENS:-32000}"
export OPENGAUSS_NATIVE_LEAN_TEMPLATE="${OPENGAUSS_NATIVE_LEAN_TEMPLATE:-}"
# Per-WORKER workspace root, so one worker's sweep of finished sample dirs can
# never race another's in-flight sample inside the same parent.
export OPENGAUSS_NATIVE_WORKSPACE_DIR="${OPENGAUSS_NATIVE_WORKSPACE_DIR:-\$HOME/opengauss_native_workspaces}/w$i"
export OPENGAUSS_NATIVE_KEEP_WORKSPACES="${OPENGAUSS_NATIVE_KEEP_WORKSPACES:-0}"
export OPENGAUSS_NATIVE_PYTHON="${OPENGAUSS_NATIVE_PYTHON:-\$HOME/gauss_env/bin/python}"
export OPENGAUSS_NATIVE_SAMPLE_PARALLEL="${OPENGAUSS_NATIVE_SAMPLE_PARALLEL:-2}"
python ./gpu_inference.py \
  --inference_backend opengauss \
  --api_base "" --api_key EMPTY \
  --samples_strategy loop_calls \
  --num_samples_per_task $NUM_SAMPLES_K \
  --model_id "$MODEL_ID" \
  --output_model_name "$SAFE_MODEL_NAME" \
  --method_tag "$METHOD_TAG" \
  --eval_dir "$EVAL_DIR" \
  --dataset_path "$DS" \
  --start_row $S --end_row $E \
  --max_output_tokens $MAX_OUTPUT_TOKENS \
  --claude_max_turns ${CLAUDE_MAX_TURNS:-15} \
  --openai_reasoning_effort ${OPENAI_REASONING_EFFORT:-medium} \
  --codex_sandbox ${CODEX_SANDBOX:-workspace_write} \
  --codex_workspace_dir "${CODEX_WORKSPACE_DIR:-}" \
  --codex_keep_workspaces ${CODEX_KEEP_WORKSPACES:-0} \
  --use_examples_in_prompt $USE_EXAMPLES </dev/null 2>&1 | tee "$WLOG"
echo "*** worker $i DONE rc=\${PIPESTATUS[0]} ***"
EOF
)" C-m
    # Stagger worker starts so they don't run OpenGauss staging simultaneously.
    # All workers share one managed plugin cache (.../lean4-skills/lean4/<ver>);
    # concurrent staging races on creating that dir ("plugin install path does
    # not exist: .../4.4.10"). A short stagger lets the first worker finish
    # staging (which populates the shared cache) before the next starts; the
    # staging-retry in opengauss_utils.py is the backstop. Skip after the last.
    if [ "$i" -lt "${#SHARDS[@]}" ]; then
        # The 45 s default exists solely to serialise MANAGED plugin-cache
        # staging. The native backend stages nothing, so it only needs enough
        # of a gap to avoid N Mathlib imports faulting in at the same instant
        # (~5 GB RSS each, mostly shared page cache once warm).
        if [ "$OPENGAUSS_BACKEND" = "native" ]; then
            sleep "${SHARD_STAGGER_SECS:-10}"
        else
            sleep "${SHARD_STAGGER_SECS:-45}"
        fi
    fi
done

echo
echo "[sharded] Launched $i worker(s). Watch with:  ${TMUX_BIN} ls | grep $SHARD_SESSION_PREFIX"
echo "[sharded] When all sessions report DONE, merge shards into the canonical"
echo "[sharded] output files with:  ./step1_concat_shards.sh"
