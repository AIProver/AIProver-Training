#!/bin/bash
# Step1 (sharded) post-step: merge per-shard inference output files
# ({MODEL}-{METHOD}-{STEM}_output-rows{S}to{E}.jsonl) back into the canonical
# {MODEL}-{METHOD}-{STEM}_output.jsonl that step2 consumes. Backs up the
# canonical file first; does NOT delete shards unless you pass --cleanup.
#
# Run AFTER all step1_run_inference_sharded.sh workers report DONE.
#
# Usage:
#   ./step1_concat_shards.sh            # merge, keep shards
#   ./step1_concat_shards.sh --dry_run  # report only
#   ./step1_concat_shards.sh --cleanup  # merge, then delete shard files
set -euo pipefail
cd "$(dirname "$0")"
source CONFIG.conf

if [ -z "${EVAL_DIR:-}" ] || [ ! -d "$EVAL_DIR" ]; then
    echo "EVAL_DIR is missing or not a directory: ${EVAL_DIR:-}" >&2; exit 1
fi

python ./concat_step1_shards.py \
    --eval_dir "$EVAL_DIR" \
    --prefix "$SAFE_MODEL_NAME" \
    --method_tag "$METHOD_TAG" \
    --dataset_dir "$DATASET_DIR" \
    "$@"
