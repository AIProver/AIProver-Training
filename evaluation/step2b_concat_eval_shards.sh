#!/bin/bash
# Step 2b: concat step2a per-shard eval JSONL + syntax logs into one file per dataset stem.
# Output mirrors step1 layout: {MODEL}-{METHOD}-{DATASET_STEM}_eval.jsonl
# Verifies combined files (row counts vs shards and step1 *_output.jsonl), then deletes shards.
# Run after step2a finishes (all shards present).

source CONFIG.conf

if [ -z "$EVAL_DIR" ] || [ ! -d "$EVAL_DIR" ]; then
    echo "EVAL_DIR is missing or not a directory: $EVAL_DIR" >&2
    exit 1
fi

python ./concat_eval_shards.py \
    --eval_dir "$EVAL_DIR" \
    --model_name "$SAFE_MODEL_NAME" \
    --method_tag "$METHOD_TAG"
