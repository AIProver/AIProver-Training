#!/bin/bash
# Score a harness condition with the evaluation pipeline, on a single host.
#
#   bash run_eval_local.sh <EVAL_DIR> <METHOD_TAG> [K] [MAXPAR] [STEPS]
#
#   EVAL_DIR    where the *_output.jsonl live and every artefact is written
#   METHOD_TAG  e.g. harnessInit / harnessBest
#   K           NUM_SAMPLES_K (default 4)
#   MAXPAR      concurrent Lean REPLs in step2a (default 6)
#   STEPS       any of 2a,2b,2c,3  (default "2a,2b,3"; 2c needs a judge credential)
#
# WHY THIS EXISTS RATHER THAN step2a_run_evaluate_syntax_nonSLURM.sh
#     That script fans out EVERY shard at once (`... &` in a loop, then one `wait`). At the
#     default 4 rows per shard the 471-row validation split becomes 118 simultaneous
#     processes, each starting a Mathlib REPL of several GB. On a cluster node per shard that
#     is fine; on one host it is an instant OOM, and an OOM mid-step2a leaves a partial shard
#     set that step2b then refuses -- so the whole syntax pass has to be redone.
#
#     Everything else is deliberately unchanged: the same `evaluate.py`, the same
#     `concat_eval_shards.py`, the same `metrics.py`, the same CONFIG.conf overrides the
#     ablation runner uses. Only the SCHEDULING of step2a differs, so the numbers remain
#     comparable to every other model in results.
#
# WHY step3 IS NOT step3_run_getMetrics.sh
#     That script starts with `module load gcc arrow opencv`, which does not exist on a plain
#     host; it would fail before reaching python. `metrics.py` is invoked directly with the
#     same arguments.
set -uo pipefail

EVAL_DIR_IN=${1:?usage: run_eval_local.sh <EVAL_DIR> <METHOD_TAG> [K] [MAXPAR] [STEPS]}
TAG=${2:?missing METHOD_TAG}
K=${3:-4}
MAXPAR=${4:-6}
STEPS=${5:-2a,2b,3}

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
PIPE="$REPO/evaluation"
EVAL_DIR=$(cd "$EVAL_DIR_IN" && pwd) || { echo "no such EVAL_DIR: $EVAL_DIR_IN" >&2; exit 2; }

# The graders resolve Mathlib and elan at MODULE IMPORT time, and their defaults are the
# CONTAINER mount points (/mathlib, /elan) which do not exist on a host.
[ -d "$HOME/lean_env" ] && source "$HOME/lean_env/bin/activate"
export ELAN_HOME="${ELAN_HOME:-$HOME/.elan}"
[ -f "$ELAN_HOME/env" ] && source "$ELAN_HOME/env"

cd "$PIPE" || exit 2
# CONFIG.conf is sourced by the pipeline scripts and would otherwise clobber these.
export ABLATION_EVAL_DIR="$EVAL_DIR"
export METHOD_TAG="$TAG"
export NUM_SAMPLES_K="$K"
source ./CONFIG.conf

echo "condition   : $TAG"
echo "eval dir    : $EVAL_DIR"
echo "dataset dir : $DATASET_DIR"
echo "model name  : $SAFE_MODEL_NAME"
echo "K           : $NUM_SAMPLES_K   step2a concurrency: $MAXPAR"
echo "steps       : $STEPS"

shopt -s nullglob
INPUTS=("$DATASET_DIR"/*.jsonl)
shopt -u nullglob
[ ${#INPUTS[@]} -gt 0 ] || { echo "no *.jsonl in $DATASET_DIR" >&2; exit 2; }

has() { [[ ",$STEPS," == *",$1,"* ]]; }

# ---------------------------------------------------------------- step2a: Lean syntax
if has 2a; then
  ROWS=${EVAL_ROWS_PER_SHARD:-4}
  for DS in "${INPUTS[@]}"; do
    STEM=$(basename "$DS" .jsonl)
    OUT="$EVAL_DIR/${SAFE_MODEL_NAME}-${TAG}-${STEM}_output.jsonl"
    [ -f "$OUT" ] || { echo "[skip] no inference output for $STEM"; continue; }
    TOTAL=$(wc -l < "$OUT"); NTASK=$(( (TOTAL + ROWS - 1) / ROWS ))
    echo "=== step2a $STEM: $TOTAL rows, $NTASK shards of $ROWS, $MAXPAR at a time"
    for T in $(seq 1 "$NTASK"); do
      # Bounded fan-out: block until a slot frees instead of starting all $NTASK at once.
      while [ "$(jobs -rp | wc -l)" -ge "$MAXPAR" ]; do wait -n 2>/dev/null || sleep 2; done
      (
        S=$(( (T - 1) * ROWS + 1 )); E=$(( S + ROWS - 1 ))
        SUF=$(printf "%06d" $((T * 1000)))
        python ./evaluate.py \
          --input_jsonl "$OUT" \
          --startRow "$S" --endRow "$E" --offset 0 \
          --eval_dir "$EVAL_DIR" \
          --dataset_dir "$DATASET_DIR" \
          --eval_mode syntax \
          > "$EVAL_DIR/${SAFE_MODEL_NAME}-${TAG}-${STEM}_evalSyntaxLOG-${SUF}.txt" 2>&1
      ) &
    done
    wait
    echo "=== step2a $STEM done: $(ls "$EVAL_DIR/${SAFE_MODEL_NAME}-${TAG}-${STEM}"_syntaxEval-*.jsonl 2>/dev/null | wc -l) shard file(s)"
  done
fi

# ---------------------------------------------------------------- step2b: merge shards
if has 2b; then
  echo "=== step2b: merge shards (verifies row counts, then deletes shards)"
  python ./concat_eval_shards.py --eval_dir "$EVAL_DIR" \
      --model_name "$SAFE_MODEL_NAME" --method_tag "$TAG" || {
    echo "step2b FAILED -- shards left in place on purpose; nothing is deleted unless it verifies" >&2
    exit 3; }
fi

# ---------------------------------------------------------------- step2c: semantic judges
if has 2c; then
  echo "=== step2c: semantic judge"
  if [ -z "${CLAUDE_CODE_OAUTH_TOKEN:-}" ] && [ -z "${ANTHROPIC_API_KEY:-}" ]; then
    echo "step2c needs a judge credential: CLAUDE_CODE_OAUTH_TOKEN (subscription judge)" >&2
    echo "  or ANTHROPIC_API_KEY. Get a token with: claude setup-token" >&2
    exit 4
  fi
  bash ./step2c_run_evaluate_semantics_nonSLURM.sh || exit $?
fi

# ---------------------------------------------------------------- step3: metrics
if has 3; then
  echo "=== step3: metrics (pass@k overall, per dataset file, per source_subset)"
  python ./metrics.py --eval_dir "$EVAL_DIR" \
      --model_name "$SAFE_MODEL_NAME" --method_tag "$TAG" \
      --num_samples_k "$NUM_SAMPLES_K" \
      | tee "$EVAL_DIR/${SAFE_MODEL_NAME}-${TAG}_metrics.txt"
fi

echo "done: $TAG"
