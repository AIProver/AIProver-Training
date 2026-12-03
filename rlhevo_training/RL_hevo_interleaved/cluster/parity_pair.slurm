#!/bin/bash
#SBATCH -J parity_pair
#SBATCH -p gh-dev
#SBATCH -A ALLOCATION_A
#SBATCH -N 4
#SBATCH --ntasks-per-node=1
#SBATCH -t 01:15:00
#SBATCH -o /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -e /scratch/PROJECT/USER/joblogs/%x_%j.out
#
# BOTH halves of the Leanstral-config acceptance test in ONE allocation, then the comparison.
#
#   sbatch parity_pair.slurm
#
# WHY ONE JOB, NOT TWO `parity_reference.slurm` RUNS
#     qdevelopment runs ONE job per user at a time, so a second job waits for the first to END and
#     then queues again from scratch -- on 2026-09-15 that put the second answer past 15:35 when
#     the first could start at 15:05. Serving back to back inside one 4-node allocation costs two
#     model loads (~10 min each) instead of two queue waits.
#
#   phase 1  fp8ref    the OFFICIAL fp8 Leanstral, mistral format -- the model ablation C was scored on
#   phase 2  bf16fixed the bf16 checkpoint RL trains from, AFTER `fix_leanstral_config.py`
#   then     parity_compare.py by position bucket; the RL engine's recorded logprobs ride along
#
# Each phase runs `serve_policy_clustera.slurm` in its own SESSION (setsid), so killing that process
# group takes down vLLM AND the `srun ... ray start --block` steps it launched -- which is what frees
# the four GPUs and the Ray ports before phase 2 starts its own cluster on different ports.
set -uo pipefail
PKG=${RLHEVO_PKG_DIR:-/scratch/PROJECT/USER/rlhevo}
OUT=${PARITY_DIR:-/scratch/PROJECT/USER/parity_sync}
FP8=${FP8_MODEL:-/work/PROJECT/USER/clusterb/leanstral_training/model}
BF16=${BF16_MODEL:-/scratch/PROJECT/USER/leanstral_hf_bf16_unpacked}
mkdir -p "$OUT"
[ -f "$OUT/turns.json" ] || { echo "FATAL: $OUT/turns.json missing"; exit 2; }
python3 "$PKG/cluster/fix_leanstral_config.py" "$BF16" --check \
  || { echo "FATAL: $BF16 config is not fixed -- phase 2 would test the broken model"; exit 2; }

phase() {  # phase <MODEL_DIR> <TAG> <HTTP_PORT> <RAY_PORT> [extra vLLM args...]
  local model=$1 tag=$2 port=$3 rayport=$4; shift 4
  echo "=== phase $tag: model=$model port=$port ray=$rayport extra='$*' $(date -Is)"
  PORT=$port RAY_PORT=$rayport VLLM_EXTRA_ARGS="$*" \
    setsid bash "$PKG/cluster/serve_policy_clustera.slurm" "$model" "" "$OUT/handoff_$tag" policy \
    > "$OUT/serve_$tag.log" 2>&1 &
  local server=$!
  local deadline=$(( $(date +%s) + 1800 ))
  until curl -sf "http://127.0.0.1:$port/v1/models" >/dev/null 2>&1; do
    if ! kill -0 "$server" 2>/dev/null; then
      echo "FATAL[$tag]: server exited before ready"; tail -60 "$OUT/serve_$tag.log"; return 3
    fi
    if [ "$(date +%s)" -gt "$deadline" ]; then
      echo "FATAL[$tag]: not ready after 30 min"; tail -60 "$OUT/serve_$tag.log"
      kill -- -"$server" 2>/dev/null; return 4
    fi
    sleep 15
  done
  echo "ready[$tag]: $(date -Is)"
  python3 "$PKG/cluster/parity_sync.py" --api "http://127.0.0.1:$port" --turns "$OUT/turns.json" \
    --dump "$OUT/logprobs_$tag.json" --out "$OUT/summary_$tag.json" --sample 4 \
    > "$OUT/parity_$tag.txt" 2>&1
  local rc=$?
  grep -E "^OVERALL|^SAMPLES" "$OUT/parity_$tag.txt"
  echo "scored[$tag]: rc=$rc $(date -Is); tearing down"
  kill -- -"$server" 2>/dev/null
  sleep 60
  return $rc
}

phase "$FP8" fp8ref 8061 6380 --tokenizer-mode mistral --config-format mistral --load-format mistral
rc1=$?
phase "$BF16" bf16fixed 8062 6390
rc2=$?

if [ -f "$OUT/logprobs_fp8ref.json" ] && [ -f "$OUT/logprobs_bf16fixed.json" ]; then
  python3 "$PKG/cluster/parity_compare.py" --turns "$OUT/turns.json" --ref "$OUT/logprobs_fp8ref.json" \
    --cand "$OUT/logprobs_bf16fixed.json" 2>&1 | tee "$OUT/compare.txt"
else
  echo "COMPARE SKIPPED: a dump is missing (fp8ref rc=$rc1, bf16fixed rc=$rc2)"
fi
echo "done: fp8ref rc=$rc1 bf16fixed rc=$rc2 $(date -Is)"
exit $(( rc1 != 0 || rc2 != 0 ))
