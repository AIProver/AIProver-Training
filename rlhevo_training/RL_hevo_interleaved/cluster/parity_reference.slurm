#!/bin/bash
#SBATCH -J parity_ref
#SBATCH -p gh-dev
#SBATCH -A ALLOCATION_A
#SBATCH -N 8
#SBATCH --ntasks-per-node=1
#SBATCH -t 01:30:00
#SBATCH -o /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -e /scratch/PROJECT/USER/joblogs/%x_%j.out
#
# Serve ONE checkpoint, score RL's recorded token sequences against it, shut down.
#
#   sbatch parity_reference.slurm <MODEL_DIR> <TAG> [extra vLLM args...]
#
#   official fp8 (ablation C's model, the reference):
#     sbatch parity_reference.slurm /work/PROJECT/USER/clusterb/leanstral_training/model fp8ref \
#            --tokenizer-mode mistral --config-format mistral --load-format mistral
#   the bf16 checkpoint RL trains from, after its config is fixed:
#     sbatch parity_reference.slurm /scratch/PROJECT/USER/leanstral_hf_bf16_unpacked bf16fixed
#
# WHY THIS EXISTS
#     Job 998544 scored 0.144 against C's 0.7677 on the same problems with the agent lost from
#     turn 1. The RL checkpoints carry a deepseek_v3 config missing `llama_4_scaling`, with the
#     wrong yarn attention factor, a sigmoid router and bos/eos off by one (BRINGUP "LIKELY ROOT
#     CAUSE"). The trainer and the synced vLLM share that config, so they agree with each other;
#     the only meaningful reference is the model C was served. Each run of this script leaves
#     `logprobs_<TAG>.json` (every position of every recorded sequence) for `parity_compare.py`.
#
# It runs `serve_policy_clustera.slurm` as a CHILD inside this allocation (its #SBATCH lines are
# ignored; its srun/Ray bring-up uses this job's nodes), polls the API on the head node -- which is
# this batch host -- and scores from here, so no tunnel or login-node route is involved.
set -uo pipefail
MODEL_DIR=${1:?usage: parity_reference.slurm <MODEL_DIR> <TAG> [extra vLLM args...]}
TAG=${2:?missing tag}
shift 2
PKG=${RLHEVO_PKG_DIR:-/scratch/PROJECT/USER/rlhevo}
OUT=${PARITY_DIR:-/scratch/PROJECT/USER/parity_sync}
export PORT=${PORT:-8061}
# NO CONTEXT OVERRIDE. Lowering `--max-model-len` frees NOTHING -- vLLM gives the whole remaining
# budget to the KV cache regardless (65536 freed exactly zero bytes in jobs 1000380/1000394). The
# serve script now derives both the context and a hard `--kv-cache-memory` from TP, so this runs
# under the SAME configuration the evolution phase will use, which is worth more than a short one:
# it scores ~24k-token sequences, so anything above that is equivalent for fidelity.
export VLLM_EXTRA_ARGS="$*"
mkdir -p "$OUT"
[ -f "$OUT/turns.json" ] || { echo "FATAL: $OUT/turns.json missing"; exit 2; }

# IS THE RECORDING OLDER THAN THE MODEL IT IS BEING SCORED AGAINST?
#     `turns.json` is a FROZEN capture of what some past RL job emitted. If the checkpoint's
#     config has been edited since, this job compares a recording of one model against a
#     different model and reports "DIVERGES" -- correctly, and uselessly. That is exactly what
#     job 1000538 did: the turns were captured 2026-09-15 13:09 and `fix_leanstral_config.py`
#     rewrote both checkpoints at 13:43, 34 minutes later. The divergence was the PROOF THAT
#     THE FIX WORKED, but the verdict line says "the RL engine is not computing the model the
#     known-good loader computes", which reads like a fresh defect. Say so here instead.
if [ -f "$MODEL_DIR/config.json" ] && [ "$MODEL_DIR/config.json" -nt "$OUT/turns.json" ]; then
  echo "########################################################################"
  echo "# STALE BASELINE. $MODEL_DIR/config.json is NEWER than the recording:"
  echo "#   turns.json : $(date -r "$OUT/turns.json" -Is)"
  echo "#   config.json: $(date -r "$MODEL_DIR/config.json" -Is)"
  echo "# A 'DIVERGES' verdict below is EXPECTED and means the config change took"
  echo "# effect. It is NOT evidence of a defect. Re-record turns.json from a run"
  echo "# on the CURRENT config before reading this as a parity failure."
  echo "########################################################################"
fi

echo "parity  : model=$MODEL_DIR tag=$TAG extra='$VLLM_EXTRA_ARGS' job=$SLURM_JOB_ID host=$(hostname)"
bash "$PKG/cluster/serve_policy_clustera.slurm" "$MODEL_DIR" "" "$OUT/handoff_$TAG" policy \
  > "$OUT/serve_$TAG.log" 2>&1 &
SERVER=$!

# Loading 222 GB took 519 s at TP=4 (job 953603); the deadline leaves room for fp8 + Ray bring-up.
deadline=$(( $(date +%s) + 3000 ))
until curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; do
  if ! kill -0 "$SERVER" 2>/dev/null; then
    echo "FATAL: the server exited before it was ready"; tail -60 "$OUT/serve_$TAG.log"; exit 3
  fi
  if [ "$(date +%s)" -gt "$deadline" ]; then
    echo "FATAL: not ready after 50 min"; tail -60 "$OUT/serve_$TAG.log"; kill "$SERVER"; exit 4
  fi
  sleep 20
done
echo "ready   : $(date -Is)"

python3 "$PKG/cluster/parity_sync.py" --api "http://127.0.0.1:$PORT" --turns "$OUT/turns.json" \
  --dump "$OUT/logprobs_$TAG.json" --out "$OUT/summary_$TAG.json" --sample 4 2>&1 \
  | tee "$OUT/parity_$TAG.txt"
rc=${PIPESTATUS[0]}
echo "done    : rc=$rc $(date -Is)"
kill "$SERVER" 2>/dev/null
exit "$rc"
