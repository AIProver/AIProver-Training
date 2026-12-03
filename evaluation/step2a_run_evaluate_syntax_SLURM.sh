#!/bin/bash
#SBATCH --account=def-ALLOCATION
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=8:00:00
#SBATCH --job-name=lean_eval_syntax
#SBATCH --output=../LOGS/lean_eval_syntax_%A_%a.out
#SBATCH --error=../LOGS/lean_eval_syntax_%A_%a.err
# Submit with `sbatch --array=1-N` where N is the total shard count.

module load gcc arrow/23.0.1 opencv/4.13.0

source ~/lean_env/bin/activate
# Prefer scratch elan if present (home NFS toolchain can be stale on some nodes).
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

declare -a TASK_JSONL
declare -a TASK_SHARD
declare -a TASK_LABEL
TOTAL_TASKS=0
for DATASET_PATH in "${INPUT_JSONLS[@]}"; do
    DATASET_STEM=$(basename "$DATASET_PATH" .jsonl)
    OUTPUT_JSONL="${EVAL_DIR}/${SAFE_MODEL_NAME}-${METHOD_TAG}-${DATASET_STEM}_output.jsonl"
    if [ ! -f "$OUTPUT_JSONL" ]; then
        echo "[skip] Inference output missing for $DATASET_STEM: $OUTPUT_JSONL"
        continue
    fi
    TOTAL_ROWS=$(wc -l < "$OUTPUT_JSONL")
    NUM_SHARDS=$(( (TOTAL_ROWS + ROWS_PER_TASK - 1) / ROWS_PER_TASK ))
    for S in $(seq 1 $NUM_SHARDS); do
        TOTAL_TASKS=$((TOTAL_TASKS + 1))
        TASK_JSONL[$TOTAL_TASKS]="$OUTPUT_JSONL"
        TASK_SHARD[$TOTAL_TASKS]=$S
        TASK_LABEL[$TOTAL_TASKS]="$DATASET_STEM"
    done
done

echo "Step2a syntax: total shards=$TOTAL_TASKS"
echo "Recommended SBATCH --array=1-${TOTAL_TASKS}"

if [ -z "$SLURM_ARRAY_TASK_ID" ]; then
    echo "SLURM_ARRAY_TASK_ID not set; nothing to do." >&2
    exit 0
fi

ID=$SLURM_ARRAY_TASK_ID
if [ "$ID" -gt "$TOTAL_TASKS" ]; then
    echo "Array task $ID > total $TOTAL_TASKS, exiting cleanly."
    exit 0
fi

INPUT_JSONL=${TASK_JSONL[$ID]}
SHARD=${TASK_SHARD[$ID]}
DATASET_STEM=${TASK_LABEL[$ID]}
START=$(( (SHARD - 1) * ROWS_PER_TASK + 1 ))
END=$(( START + ROWS_PER_TASK - 1 ))
LOG_SUFFIX=$(printf "%06d" $((SHARD * 1000)))

echo "Step2a syntax: dataset=$DATASET_STEM shard=$SHARD rows=[$START..$END]"

python ./evaluate.py \
    --input_jsonl "$INPUT_JSONL" \
    --startRow $START --endRow $END --offset 0 \
    --eval_dir "$EVAL_DIR" \
    --dataset_dir "$DATASET_DIR" \
    --eval_mode syntax \
| tee "${EVAL_DIR}/${SAFE_MODEL_NAME}-${METHOD_TAG}-${DATASET_STEM}_evalSyntaxLOG-${LOG_SUFFIX}.txt"
