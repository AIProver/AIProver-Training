#!/bin/bash

# Load required modules
module load gcc arrow/23.0.1 opencv/4.13.0

# Activate Lean virtual environment
source ~/lean_env/bin/activate

# Retrieve the configuration file
source CONFIG.conf

# Output file prefix from CONFIG.conf (SAFE_MODEL_NAME).

#----GET METRICS COMMAND----
# metrics.py aggregates combined *_eval.jsonl (step2b) when present, else
# step2a shards, in EVAL_DIR. It reports overall pass@k, per-dataset-file pass@k (if multiple files),
# and per-source_subset partition pass@k.
python ./metrics.py \
  --eval_dir "$EVAL_DIR" \
  --model_name "$SAFE_MODEL_NAME" \
  --method_tag "$METHOD_TAG" \
  --num_samples_k $NUM_SAMPLES_K
