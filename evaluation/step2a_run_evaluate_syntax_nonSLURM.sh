#!/bin/bash
# Step 2a: Lean REPL syntax check only.
# Reads inference *_output.jsonl, writes syntax fields to *_eval-*.jsonl shards.

# LEAN_VENV is overridable because the default ~/lean_env on this dev desktop is
# Python 3.9, and lean_interaction/checkLEAN.py uses 3.10+ type syntax
# (`Path | None`) at import time -- so step2a fails to import it there. The 3.11
# venv at ~/lean_env311 is the one that works.
source "${LEAN_VENV:-$HOME/lean_env}/bin/activate"
if [ -d "/scratch/${USER}/.elan/bin" ]; then
  export ELAN_HOME="/scratch/${USER}/.elan"
elif [ -z "${ELAN_HOME:-}" ]; then
  export ELAN_HOME="$HOME/.elan"
fi
source "$ELAN_HOME/env"

source CONFIG.conf

if [ -z "$DATASET_DIR" ] || [ ! -d "$DATASET_DIR" ]; then
    echo "DATASET_DIR is missing or not a directory: $DATASET_DIR" >&2
    exit 1
fi

shopt -s nullglob
INPUT_JSONLS=("$DATASET_DIR"/*.jsonl)
shopt -u nullglob
if [ ${#INPUT_JSONLS[@]} -eq 0 ]; then
    echo "No .jsonl files found in $DATASET_DIR" >&2
    exit 1
fi

ROWS_PER_TASK=${EVAL_ROWS_PER_SHARD:-4}

# Cap concurrent shards. Each shard is a Lean REPL holding all of Mathlib (~4-6G
# resident), so the unthrottled fan-out below is one process per shard -- 118 of them
# for a 471-row stem. Set STEP2A_MAX_PARALLEL when the machine is shared with another
# job; 0 (default) keeps the original unbounded behaviour.
STEP2A_MAX_PARALLEL=${STEP2A_MAX_PARALLEL:-0}

for DATASET_PATH in "${INPUT_JSONLS[@]}"; do
    DATASET_STEM=$(basename "$DATASET_PATH" .jsonl)
    OUTPUT_JSONL="${EVAL_DIR}/${SAFE_MODEL_NAME}-${METHOD_TAG}-${DATASET_STEM}_output.jsonl"

    if [ ! -f "$OUTPUT_JSONL" ]; then
        echo "[skip] Inference output missing for $DATASET_STEM: $OUTPUT_JSONL"
        continue
    fi

    TOTAL_ROWS=$(wc -l < "$OUTPUT_JSONL")
    NUM_TASKS=$(( (TOTAL_ROWS + ROWS_PER_TASK - 1) / ROWS_PER_TASK ))
    echo "================================================================"
    echo "Step2a syntax: $DATASET_STEM total_rows=$TOTAL_ROWS num_tasks=$NUM_TASKS"
    echo "================================================================"

    for TASK_ID in $(seq 1 $NUM_TASKS)
    do
    if [ "$STEP2A_MAX_PARALLEL" -gt 0 ]; then
        while [ "$(jobs -rp | wc -l)" -ge "$STEP2A_MAX_PARALLEL" ]; do wait -n; done
    fi
    (
        START=$(( (TASK_ID - 1) * ROWS_PER_TASK + 1 ))
        END=$(( START + ROWS_PER_TASK - 1 ))
        LOG_SUFFIX=$(printf "%06d" $((TASK_ID * 1000)))

        python ./evaluate.py \
            --input_jsonl "$OUTPUT_JSONL" \
            --startRow $START --endRow $END --offset 0 \
            --eval_dir "$EVAL_DIR" \
            --dataset_dir "$DATASET_DIR" \
            --eval_mode syntax \
        | tee "${EVAL_DIR}/${SAFE_MODEL_NAME}-${METHOD_TAG}-${DATASET_STEM}_evalSyntaxLOG-${LOG_SUFFIX}.txt"
    ) &
    done

    wait
done
