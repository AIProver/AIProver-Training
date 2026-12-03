#!/bin/bash
# Step 2c: dual-judge semantic-equivalence evaluation.
#   Judge1 = claude, backend auto-selected by evaluate.py at runtime:
#            the Anthropic API (official SDK, JUDGE_MODEL_ID) if ANTHROPIC_API_KEY (or an
#            `ant auth login` profile) resolves, else the Claude subscription judge
#            (JUDGE_CLAUDE_MODEL) if CLAUDE_CODE_OAUTH_TOKEN is set in the environment.
#   Judge2 = gpt-5.5 (OpenAI Responses API, JUDGE2_MODEL_ID) — needs OPENAI_API_KEY.
# For each judge it runs an FL-FL check (gold formal vs candidate Lean, 3-level
# score + placeholder) and an NL-NL check (informalize both sides, compare yes/no).
# Reads the syntax baseline (<stem>_syntaxEval.jsonl from step2b) and writes a
# SEPARATE <stem>_semanticEval.jsonl. The run is resumable: completed (row,judge)
# pairs are skipped, and on an API/credential failure evaluate.py saves finished
# work and exits non-zero so re-running continues from there.
# Run step2a then step2b first.

# Make a python|tee failure propagate python's non-zero exit (the resume abort),
# not tee's success, so we can stop on credential errors instead of marching on.
set -o pipefail

source ~/lean_env/bin/activate
source $HOME/.elan/env

source CONFIG.conf

if [ -z "$DATASET_DIR" ] || [ ! -d "$DATASET_DIR" ]; then
    echo "DATASET_DIR is missing or not a directory: $DATASET_DIR" >&2
    exit 1
fi

# Judge1 uses the Anthropic SDK (or the Claude subscription judge as fallback); Judge2 the
# OpenAI SDK. evaluate.py picks Judge1's backend per run, so only warn here, don't block.
if ! python -c "import anthropic" 2>/dev/null; then
    echo "WARNING: anthropic SDK not installed; Judge1 will fall back to the Claude" >&2
    echo "         subscription judge if CLAUDE_CODE_OAUTH_TOKEN is set. Run: pip install anthropic" >&2
fi
if [ -n "${JUDGE2_MODEL_ID:-}" ] && ! python -c "import openai" 2>/dev/null; then
    echo "ERROR: Judge2 (gpt-5.5) needs the OpenAI SDK. Run: pip install openai" >&2
    exit 1
fi

shopt -s nullglob
INPUT_JSONLS=("$DATASET_DIR"/*.jsonl)
shopt -u nullglob
if [ ${#INPUT_JSONLS[@]} -eq 0 ]; then
    echo "No .jsonl files found in $DATASET_DIR" >&2
    exit 1
fi

# Judge1: claude via the Anthropic API if a credential resolves, else the Claude
# subscription judge (CLAUDE_CODE_OAUTH_TOKEN) — evaluate.py decides.
JUDGE_MODEL=${JUDGE_MODEL_ID:-claude-opus-4-8}
JUDGE_CLAUDE_MODEL_ARG=${JUDGE_CLAUDE_MODEL:-claude-opus-4-8}

# Judge2: gpt-5.5 via the OpenAI Responses API (empty = Judge1 only)
JUDGE2_MODEL=${JUDGE2_MODEL_ID:-gpt-5.5}
JUDGE2_EFFORT=${JUDGE2_REASONING_EFFORT:-medium}

# Semantic eval reads the syntax baseline (<stem>_syntaxEval.jsonl) and writes a
# SEPARATE <stem>_semanticEval.jsonl. evaluate.py resumes from that output every
# run — completed (row,judge) pairs are skipped, and an API/credential failure
# (e.g. an expired token) makes evaluate.py persist finished work and exit
# non-zero, so re-running this script simply continues where it stopped.
for DATASET_PATH in "${INPUT_JSONLS[@]}"; do
    DATASET_STEM=$(basename "$DATASET_PATH" .jsonl)
    FILE_PREFIX="${SAFE_MODEL_NAME}-${METHOD_TAG}-${DATASET_STEM}"
    SYNTAX_EVAL="${EVAL_DIR}/${FILE_PREFIX}_syntaxEval.jsonl"
    SEMANTIC_EVAL="${EVAL_DIR}/${FILE_PREFIX}_semanticEval.jsonl"

    if [ ! -f "$SYNTAX_EVAL" ]; then
        echo "[skip] Syntax baseline missing for $DATASET_STEM: $SYNTAX_EVAL (run step2a+step2b first)" >&2
        continue
    fi

    # FORCE=1 means recompute from scratch: remove the resume checkpoint so
    # evaluate.py does not skip already-completed judges.
    if [ "${FORCE:-0}" = "1" ] && [ -f "$SEMANTIC_EVAL" ]; then
        echo "[force] Removing existing semantic output for clean re-run: $SEMANTIC_EVAL" >&2
        rm -f "$SEMANTIC_EVAL"
    fi

    # Opt-in skip for the batch runner: treat a stem as "done" only when its
    # semantic OUTPUT exists, has all rows AND carries no judge-failure markers.
    # A run can fail in two ways: aborted early (fewer rows) OR completed-but-
    # with-errors (full rows, but some judge fields hold "judge call failed" /
    # "NOT ATTEMPTED" / "ERROR [" from a dead token). Both must be resumed —
    # evaluate.py redoes exactly the missing/errored (row,judge) pairs.
    if [ "${SKIP_EXISTING_SEMANTIC:-0}" = "1" ] && [ -f "$SEMANTIC_EVAL" ]; then
        SYN_ROWS=$(wc -l < "$SYNTAX_EVAL")
        SEM_ROWS=$(wc -l < "$SEMANTIC_EVAL")
        ERR_ROWS=$(grep -c -e "judge call failed" -e "NOT ATTEMPTED" -e "ERROR \[" "$SEMANTIC_EVAL" || true)
        if [ "$SEM_ROWS" -ge "$SYN_ROWS" ] && [ "$ERR_ROWS" -eq 0 ]; then
            echo "[skip] Semantics already complete for $DATASET_STEM ($SEM_ROWS/$SYN_ROWS rows, no errors)" >&2
            continue
        fi
        echo "[resume] Semantics incomplete for $DATASET_STEM ($SEM_ROWS/$SYN_ROWS rows, $ERR_ROWS errored line(s)); continuing" >&2
    fi

    TOTAL_ROWS=$(wc -l < "$SYNTAX_EVAL")
    echo "================================================================"
    echo "Step2c semantic: $DATASET_STEM total_rows=$TOTAL_ROWS"
    echo "================================================================"

    # Append (-a) to the semantic LOG so a resumed run does not clobber the log
    # of the work that already succeeded.
    python ./evaluate.py \
        --input_jsonl "$SYNTAX_EVAL" \
        --startRow 1 --endRow "$TOTAL_ROWS" --offset 0 \
        --eval_dir "$EVAL_DIR" \
        --dataset_dir "$DATASET_DIR" \
        --eval_mode semantic \
        --judge_model "$JUDGE_MODEL" \
        --judge_claude_model "$JUDGE_CLAUDE_MODEL_ARG" \
        --judge2_model "$JUDGE2_MODEL" \
        --judge2_reasoning_effort "$JUDGE2_EFFORT" \
    | tee -a "${EVAL_DIR}/${FILE_PREFIX}_evalSemanticLOG.txt"
    rc=${PIPESTATUS[0]}

    if [ "$rc" = "3" ]; then
        # evaluate.py aborted on an API/credential failure (e.g. expired token).
        # Stop now — the same dead credential would fail every remaining stem.
        # Finished work is saved; re-run this script (or the batch) to resume.
        echo "[ABORT] Semantic eval hit an API/credential error on $DATASET_STEM." >&2
        echo "[ABORT] Saved partial _semanticEval.jsonl. Refresh credentials and re-run to resume." >&2
        exit 3
    elif [ "$rc" != "0" ]; then
        echo "[WARN] evaluate.py exited $rc for $DATASET_STEM" >&2
    fi
done
