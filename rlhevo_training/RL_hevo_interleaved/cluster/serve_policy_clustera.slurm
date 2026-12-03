#!/bin/bash
#SBATCH -J rlhevo_serve
#SBATCH -p gh
#SBATCH -A ALLOCATION_A
#SBATCH -N 8
#SBATCH --ntasks-per-node=1
#SBATCH -t 24:00:00
#SBATCH -o /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -e /scratch/PROJECT/USER/joblogs/%x_%j.out
#
# Serve one epoch's policy on CLUSTERA, for the evolution phase and the gate.
#
#   sbatch serve_policy_clustera.slurm <MODEL_DIR> <ADAPTER_DIR|""> <HANDOFF_FILE> <SERVED_NAME>
#
# WHY THIS EXISTS RATHER THAN verl_config/serve_policy.sbatch
#     That script runs `vllm` from PATH after sourcing ~/lean_env, and declares no node count.
#     Both are ClusterB assumptions: there, one h100 node has 4x80 GB so TP=4 needs no Ray,
#     and lean_env really does hold a vllm. On ClusterA a `gh` node has ONE GH200 (96 GB), vLLM
#     lives inside the apptainer container, and 222.4 GiB of weights needs FOUR nodes with a
#     Ray cluster spanning them. Measured: TP=4 on 4 GH200 loads at 55.99 GiB/GPU and reports
#     a 1,170,032-token KV cache (job 953603). READ THAT NUMBER CAREFULLY -- it is the cache's
#     CAPACITY, not a context length, and 953603 was served with `max_model_len: 8192`. It has
#     never been demonstrated that this model starts at `max_model_len: 1048576`; every attempt
#     so far (1000354, 1000380, 1000394) died in `_check_enough_kv_cache_memory`. 1.17M tokens
#     of capacity would admit ONE 1M request at concurrency 1.1, so even a success here leaves
#     no room for the concurrent sessions the harness opens.
#
# WHY NODE COUNT AND TP ARE BOTH 8 AND MOVE TOGETHER
#     222.4 / 4 = 55.6 GiB/GPU does fit the weights on four nodes, and four nodes is what this
#     script used until 2026-09-16 -- but it cannot then SERVE. MLA's KV cache is replicated on
#     every TP rank (see the memory plan below), so a full 1M context costs 22.5 GiB per GPU no
#     matter how many ranks there are, and the prefill transient at TP=4 is another 14.3 GiB.
#     55.6 + 22.5 + 14.3 + 2.7 = 95.1 on a 95.0 GiB card: four nodes is short by exactly one
#     rounding error, and jobs 1000434 and 1000467 both died proving it. TP=8 halves BOTH the
#     weights (27.8) and the transient (7.2) and leaves 20 GiB spare at the full context.
#     Three nodes does not fit at all. vLLM's rollout path has NO pipeline
#     parallelism, so this is TP across InfiniBand -- the case vLLM explicitly names as
#     acceptable, and the same shape the training path runs at TP=8/16.
#
# THE HANDOFF IS WRITTEN BEFORE THE MODEL FINISHES LOADING, on purpose. Clients poll
# /v1/models rather than assuming readiness -- the contract harness_runner/keeper.sh has
# survived multi-day runs on, across SLURM job turnover and tunnel death.
set -uo pipefail

MODEL_DIR=${1:?usage: serve_policy_clustera.slurm <MODEL_DIR> <ADAPTER|""> <HANDOFF> <NAME>}
ADAPTER=${2:-}
HANDOFF=${3:?missing handoff path}
SERVED_NAME=${4:-policy}
PORT=${PORT:-8061}
TP=${TP:-8}
# PIPELINE PARALLELISM, because MLA's KV cache is NOT sharded by TP. The latent has no head
# dimension, so every TP rank holds a FULL copy: 256 (kv_lora_rank) + 64 (qk_rope) = 320 dims
# x 2 bytes x 36 layers = 22.5 KiB per token, on each GPU, whatever TP is. Adding TP ranks buys
# weight capacity and exactly zero KV capacity. PP splits the LAYERS, and the cache goes with
# them -- at PP=4 a full 1,048,576-token context costs 5.6 GiB per GPU instead of 22.5.
# BUT DO NOT REACH FOR PP=4/TP=1 ON FOUR NODES: it trades the cache for the transient. With
# TP=1 nothing shards the hidden dimension, so the prefill activation that measured 14.3 GiB at
# TP=4 becomes ~4x that, and the 17 GiB PP just saved does not cover it. PP earns its keep only
# ALONGSIDE tensor parallelism (TP=2 x PP=4 on eight nodes), and TP=8 on those same eight nodes
# is simpler and already fits. Left here because the arithmetic is right and the conclusion is not.
PP=${PP:-1}
GPUS=$(( TP * PP ))                    # one GH200 per node, so this is also the node count
ENFORCE_EAGER=${ENFORCE_EAGER:-1}      # set empty to let vLLM capture CUDA graphs

set +u; module load hpc-apptainer 2>/dev/null; set -u
# WHERE AM I. NOT `dirname "${BASH_SOURCE[0]}"` ALONE.
#     `sbatch` COPIES the script to /var/spool/slurmd/job<id>/slurm_script before running it, so
#     BASH_SOURCE points into the spool directory, where `clustera.env` has never existed. Serving
#     job 1001996 waited hours in the gh-dev queue and then died in its first 6 seconds on
#     exactly that: `/var/spool/slurmd/job1001996/clustera.env: No such file or directory`.
#     Every earlier serving test ran this script as a CHILD (`bash <real path>` inside
#     `parity_reference.slurm`), which keeps BASH_SOURCE honest -- so the `sbatch` path the loop
#     actually uses was the one path never exercised. `run_rl_phase.sh` hit the same trap first
#     and this is its fix: trust RLHEVO_PKG_DIR from the launcher, then BASH_SOURCE, then the
#     path SLURM itself recorded, and refuse rather than guess.
_looks_like_pkg() { [ -f "$1/cluster/clustera.env" ] && [ -d "$1/rlhevo" ]; }
_pkg_from_scontrol() {
  [ -n "${SLURM_JOB_ID:-}" ] || return 1
  local cmd
  cmd=$(scontrol show job "$SLURM_JOB_ID" 2>/dev/null \
        | sed -n 's/^ *Command=\([^ ]*\).*/\1/p' | head -1)
  [ -n "$cmd" ] || return 1
  (cd "$(dirname "$cmd")/.." 2>/dev/null && pwd)
}
PKG=""
for cand in "${RLHEVO_PKG_DIR:-}" \
            "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." 2>/dev/null && pwd)" \
            "$(_pkg_from_scontrol || true)"; do
  [ -n "$cand" ] || continue
  cand=$(cd "$cand" 2>/dev/null && pwd) || continue
  if _looks_like_pkg "$cand"; then PKG=$cand; break; fi
done
[ -n "$PKG" ] || {
  echo "FATAL: cannot locate the rlhevo package (and so clustera.env). Pass RLHEVO_PKG_DIR."
  echo "       tried RLHEVO_PKG_DIR='${RLHEVO_PKG_DIR:-}' BASH_SOURCE='${BASH_SOURCE[0]}'"
  exit 3; }
ENV_DIR="$PKG/cluster"
# shellcheck source=/dev/null
. "$ENV_DIR/clustera.env"

: "${CONTAINER:?serve_policy_clustera needs CONTAINER from clustera.env}"
APPTAINER_BIN=${APPTAINER:-$(command -v apptainer)}

mkdir -p "$(dirname "$HANDOFF")" "/scratch/PROJECT/USER/joblogs"

# THE MODEL DIRECTORY MUST BE THE PER-EXPERT LAYOUT, AND THIS IS WHERE THAT GOES WRONG.
#     vLLM's native deepseek_v2 loader only ever generates per-expert names, so the FUSED
#     checkpoint the trainer uses (`policy.path`) dies here with
#         KeyError: layers.0.mlp.experts.down_proj
#     AFTER the allocation is granted. `policy.serve_path` is the per-expert copy; checked up
#     front because a four-node reservation is too expensive to spend on a wrong argument.
if ! ls "$MODEL_DIR"/*.safetensors >/dev/null 2>&1; then
  echo "FATAL: $MODEL_DIR holds no .safetensors"; exit 3
fi
if python3 - "$MODEL_DIR" <<'PY'
import json, sys, os
idx = os.path.join(sys.argv[1], "model.safetensors.index.json")
try:
    wm = json.load(open(idx))["weight_map"]
except Exception:
    sys.exit(1)                      # no index: let vLLM decide
packed = [k for k in wm if k.endswith("mlp.experts.gate_up_proj") or k.endswith("mlp.experts.down_proj")]
sys.exit(0 if packed else 1)
PY
then
  echo "FATAL: $MODEL_DIR is the FUSED (packed) expert layout, which vLLM's native loader"
  echo "       cannot read. Point this at policy.serve_path (the per-expert copy), not"
  echo "       policy.path. See config.yaml and ENVIRONMENT.md 5."
  exit 3
fi

echo "node=$(hostname) port=$PORT job=${SLURM_JOB_ID:-none} model=$SERVED_NAME" \
     "adapter=${ADAPTER:-none} cluster=clustera nodes=$SLURM_NNODES started=$(date -Is)" \
  | tee "$HANDOFF"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

# ---------------------------------------------------------------------------------------------
# EVERY GPU IN THE ALLOCATION MUST BE EMPTY BEFORE WE START.
#     vLLM's profiler computes a rank's KV budget as `total * gpu_memory_utilization - (what is
#     already resident)`, counting memory held by ANY process on that GPU, not just its own. One
#     node left dirty by a previous job therefore reports <= 0 and the engine dies with `No
#     available memory for the cache blocks` while its three healthy peers report ~26 GiB -- the
#     exact contradiction in jobs 1000380 and 1000394. Checking costs two seconds and turns a
#     ten-minute load into an immediate, named failure.
# ---------------------------------------------------------------------------------------------
GPU_PREFLIGHT=$(srun --nodes="$SLURM_NNODES" --ntasks-per-node=1 --kill-on-bad-exit=0 \
  bash -c 'echo "$(hostname) $(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | tr -d "," | tr "\n" " ")"' 2>/dev/null)
echo "gpu     : pre-flight"
echo "$GPU_PREFLIGHT" | sed 's/^/          /'
DIRTY=$(echo "$GPU_PREFLIGHT" | awk '$2 + 0 > 2000 {print $1" ("$2" MiB in use)"}')
if [ -n "$DIRTY" ]; then
  echo "FATAL: a GPU in this allocation is already occupied, so vLLM's KV budget on that rank"
  echo "       will profile as <= 0 and the engine will die ~10 min from now. Dirty node(s):"
  echo "$DIRTY" | sed 's/^/         /'
  exit 10
fi

CONTAINER_EXEC=("$APPTAINER_BIN" exec --nv
        --bind "$VERLENV":/verlenv
        --bind "${RAYENV:-$VERLENV}":/rayenv
        --bind /scratch --bind /work --bind /tmp
        # COMPILE CACHES ON NODE-LOCAL /tmp, NOT ON $HOME.
        #     vLLM writes AOT-compiled kernels to `$HOME/.cache/vllm` and torch to
        #     `/tmp/torchinductor_$USER`, and $HOME here is Lustre, shared by all four nodes. Four
        #     ranks compiling the same kernels into one directory is what produced
        #     `OSError: [Errno 116] Stale file handle` out of `triton_heuristics.py` on rank 1 of
        #     job 999048, followed by `No available shared memory broadcast block found in 60
        #     seconds` -- the collective never completed because one rank had fallen out of it.
        #     Per-node caches cost a recompile per job (~26 s) and cannot go stale under a peer.
        # THE C COMPILER, because ClusterA's default modules export CC=nvc and apptainer inherits it
        # (`cluster/clustera.env` says so, and `run_rl_phase.sh:308` has always passed this). torch
        # inductor then builds its CUDA shims with nvc, which rejects gcc's flags:
        # `nvc-Error-Unknown switch: -Wno-psabi` -> InductorError -> the engine dies on startup.
        # Job 1000332 hit it only because per-job caches force a REAL compile; the fp8 run before
        # it survived by reusing kernels already in the shared $HOME cache.
        --env CC="${CONTAINER_CC:-/usr/bin/gcc}" --env CXX="${CONTAINER_CXX:-/usr/bin/g++}"
        --env VLLM_CACHE_ROOT="/tmp/vllm_cache_${SLURM_JOB_ID:-0}"
        --env TORCHINDUCTOR_CACHE_DIR="/tmp/inductor_${SLURM_JOB_ID:-0}"
        --env TRITON_CACHE_DIR="/tmp/triton_${SLURM_JOB_ID:-0}"
        --env PYTHONPATH="/verlenv:/rayenv:${PYTHONPATH:-}"
        --env RAY_memory_monitor_refresh_ms="${RAY_memory_monitor_refresh_ms:-0}"
        # ONE LINE PER RANK. Ray collapses identical worker log lines into "[repeated 3x
        # across cluster]" and prints ONE sample. `No available memory for the cache
        # blocks` is raised when the MINIMUM across ranks is <= 0, so the sample Ray
        # chose to print (26.32 GiB on TP1, job 1000394) is precisely the rank that is
        # fine, and the starved one was never shown. Dedup off, always: the log is the
        # only instrument we have on a node we cannot ssh into.
        --env RAY_DEDUP_LOGS="${RAY_DEDUP_LOGS:-0}"
        --env VLLM_LOGGING_LEVEL="${VLLM_LOGGING_LEVEL:-INFO}"
        "$CONTAINER")
RUNNER=("${CONTAINER_EXEC[@]}" python3)

# ---------------------------------------------------------------------------------------------
# The Ray cluster. Every line of this is lifted from run_rl_phase.sh, where each was paid for:
#   * `python3 -m ray.scripts.scripts`, NOT `ray` -- the overlay was pip --target installed, so
#     no console script exists anywhere on PATH inside the container.
#   * `hostname -I` on the head, first IPv4 -- `getent hosts` returns an IPv6 link-local here,
#     which Ray cannot bind.
#   * the object store capped at 8 GB -- Ray defaults to ~30% of node RAM in /dev/shm, whose
#     tmpfs pages are ANONYMOUS and unreclaimable, and touching one that cannot be backed
#     raises SIGBUS while a 222 GiB checkpoint streams through the page cache.
#   * POLL for the head, never sleep a guess: a worker that starts too early fails permanently.
#   * the head as a real `srun` job step -- started as a bare background process it worked only
#     because SLURM makes the batch node NODES[0], i.e. a coincidence.
# ---------------------------------------------------------------------------------------------
mapfile -t NODES < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
if [ "${#NODES[@]}" -lt "$GPUS" ]; then
  echo "FATAL: TP=$TP x PP=$PP needs $GPUS nodes, the allocation has ${#NODES[@]}"; exit 9
fi
HEAD=${NODES[0]}
HEAD_IP=$(srun --nodes=1 --ntasks=1 -w "$HEAD" hostname -I | awk '{print $1; exit}')
[ -n "$HEAD_IP" ] || { echo "FATAL: could not resolve an IPv4 for $HEAD"; exit 9; }
RAY_PORT=${RAY_PORT:-6380}
OBJ_STORE_BYTES=${OBJ_STORE_BYTES:-8000000000}
echo "ray     : head $HEAD ($HEAD_IP:$RAY_PORT), ${#NODES[@]} node(s), TP=$TP PP=$PP"

srun --nodes=1 --ntasks=1 -w "$HEAD" \
  "${RUNNER[@]}" -m ray.scripts.scripts start --head --node-ip-address="$HEAD_IP" \
    --port="$RAY_PORT" --num-gpus=1 --num-cpus="${SLURM_CPUS_ON_NODE:-16}" \
    --object-store-memory="$OBJ_STORE_BYTES" --block &

for _ in $(seq 1 60); do
  timeout 2 bash -c "</dev/tcp/$HEAD_IP/$RAY_PORT" 2>/dev/null && break
  sleep 2
done
timeout 2 bash -c "</dev/tcp/$HEAD_IP/$RAY_PORT" 2>/dev/null || {
  echo "FATAL: the Ray head never began listening on $HEAD_IP:$RAY_PORT"; exit 9; }
echo "ray     : head is up"

for n in "${NODES[@]:1:$((GPUS-1))}"; do
  srun --nodes=1 --ntasks=1 -w "$n" \
    "${RUNNER[@]}" -m ray.scripts.scripts start --address="$HEAD_IP:$RAY_PORT" \
      --num-gpus=1 --num-cpus="${SLURM_CPUS_ON_NODE:-16}" \
      --object-store-memory="$OBJ_STORE_BYTES" --block &
done
sleep 25

export RAY_ADDRESS="$HEAD_IP:$RAY_PORT"
# WAIT FOR EVERY GPU. A cluster with 3 of 4 workers joined answers `ray.init` happily and then
# vLLM blocks forever creating a placement group that can never be filled -- no error, no
# server, and the handoff already written.
"${RUNNER[@]}" - <<PYRAY || { echo "FATAL: the Ray cluster never reached $GPUS GPUs"; exit 9; }
import ray, sys, time
ray.init(address="auto")
for _ in range(60):
    g = ray.cluster_resources().get("GPU", 0)
    if g >= $GPUS:
        print(f"ray     : {int(g)} GPU(s) visible"); sys.exit(0)
    time.sleep(5)
print("ray     : only", ray.cluster_resources().get("GPU", 0), "GPU(s)"); sys.exit(1)
PYRAY

# ---------------------------------------------------------------------------------------------
# vLLM. `--max-model-len` is Leanstral's FULL 1,048,576 and that is not negotiable: the harness
# compacts at `auto_compact_threshold` 200,000, and a server capped at the SAME number rejects a
# request that is already over it by the time it is sent. 16 rollouts died that way on a 200k
# endpoint during the step0val eval while the arm on a 1M server could not hit the failure at
# all. MLA makes it affordable -- 22.5 KiB/token, not full per-head K/V.
#
# The parsers are not optional either: the harness's prompt was evolved against exactly these,
# and dropping them hands the agent raw `[TOOL_CALLS]` text, which reads as a model that has
# stopped calling tools.
# ---------------------------------------------------------------------------------------------
# CONTEXT AND KV BUDGET, DERIVED FROM TP -- not a preference, arithmetic.
#     Per GPU: 95.0 GiB total, 0.9 utilization = 85.5 GiB budget, and the weights plus non-torch
#     overhead measured at 58.3 GiB (TP=4) leave 26 GiB. One 1,048,576-token request needs ~24.7
#     GiB of KV at the measured 23.0 KiB/token, i.e. the whole remainder, and job 1000434 died
#     exactly there -- served /v1/models, then OOMed on a 4.00 GiB prefill transient with 4.91
#     GiB free. So at TP=4 the full 1M context and a servable engine are mutually exclusive.
#     524,288 is the honest default there: 2.6x the harness's 200,000 compaction threshold (the
#     number `serve-full-context-length` was actually protecting -- an endpoint capped AT the
#     threshold rejects a request that is already over it), with 22 GiB left free.
#     At TP=8 the weights fall to 27.8 GiB/GPU and the full 1M fits with room to spare.
# ---------------------------------------------------------------------------------------------
# ---------------------------------------------------------------------------------------------
# THE MEMORY PLAN, COMPUTED -- not three hand-picked constants that were right for one layout.
# All per GPU, in MiB, from measurements on these nodes (job 1000434):
#   total 97280 (95.0 GiB)   utilization 0.9 -> budget 87552   non-torch overhead ~2700
#   weights 222.4 GiB / GPUS      KV 22.5 KiB per token, DIVIDED BY PP AND NOTHING ELSE
# The reserve is the point: vLLM's profiler under-counts MLA chunked prefill by ~2x (1.83 GiB
# measured, 4.00 GiB actually requested), so a plan that spends the budget down to zero starts
# cleanly and then 500s on its first request.
# ---------------------------------------------------------------------------------------------
KV_PER_TOKEN=$(( 23040 / PP ))          # 320 dims x 2 bytes x 36 layers, split by PP alone
WEIGHTS_MIB=$(( 227738 / GPUS ))        # 222.4 GiB of bf16 weights
BUDGET_MIB=$(( 87552 ))                 # 0.9 x 95.0 GiB
# THE RESERVE IS MEASURED, NOT GUESSED, AND IT IS THE WHOLE BALLGAME. At the moment job 1000467
# died, the process held 89.85 GiB with a 21.26 GiB cache and 58.3 GiB of weights+overhead: the
# transient was 14.3 GiB, against the 1.83 GiB vLLM's profiler had reported. That is an 8x
# under-count, not the 2x the first OOM suggested. It shards with TP (per-GPU activations shrink
# as the hidden dim is split), so the reserve scales as 1/TP: 21.5 GiB at TP=4, 10.5 at TP=8,
# each ~1.5x the transient measured at that width.
RESERVE_MIB=${RESERVE_MIB:-$(( 86016 / TP ))}
AVAIL_MIB=$(( BUDGET_MIB - WEIGHTS_MIB - 2700 - RESERVE_MIB ))
MML_EXPLICIT=${MAX_MODEL_LEN:+yes}      # an ASKED-FOR context is a promise; a default is not
MAX_MODEL_LEN=${MAX_MODEL_LEN:-1048576}
NEED_MIB=$(( MAX_MODEL_LEN * KV_PER_TOKEN / 1048576 ))   # one division, so 22.5 KiB stays 22.5
# A DEFAULT ADAPTS AND SAYS SO; A REQUEST IS HONOURED OR REFUSED. Halving beats refusing here
# because every consumer of this endpoint cares about one number -- staying clear of the
# harness's 200,000 compaction threshold -- and not about 1M as such.
while [ -z "$MML_EXPLICIT" ] && [ "$NEED_MIB" -gt "$AVAIL_MIB" ] && [ "$MAX_MODEL_LEN" -gt 262144 ]; do
  MAX_MODEL_LEN=$(( MAX_MODEL_LEN / 2 ))
  NEED_MIB=$(( MAX_MODEL_LEN * KV_PER_TOKEN / 1048576 ))
  echo "memory  : the full context does not fit at TP=$TP PP=$PP; falling back to $MAX_MODEL_LEN" \
       "(still $(( MAX_MODEL_LEN / 200000 ))x the harness's 200k compaction threshold)"
done
if [ -z "${KV_CACHE_BYTES:-}" ]; then
  # Twice one max-length request is enough concurrency for the harness; never above what fits.
  KV_MIB=$(( NEED_MIB * 2 )); [ "$KV_MIB" -gt "$AVAIL_MIB" ] && KV_MIB=$AVAIL_MIB
  KV_CACHE_BYTES=$(( KV_MIB * 1048576 ))
fi
echo "memory  : TP=$TP PP=$PP gpus=$GPUS weights=${WEIGHTS_MIB}Mi avail=${AVAIL_MIB}Mi" \
     "max_model_len=$MAX_MODEL_LEN need=${NEED_MIB}Mi kv=$(( KV_CACHE_BYTES / 1048576 ))Mi"

# REFUSE A CONFIGURATION THAT CANNOT SERVE -- here, in one second, rather than ten minutes and
# 222 GiB of weight-loading from now, which is how jobs 1000354, 1000380, 1000394 and 1000434
# each spent their morning before saying the same thing.
if [ "$NEED_MIB" -gt "$AVAIL_MIB" ]; then
  echo "FATAL: max_model_len=$MAX_MODEL_LEN needs ${NEED_MIB} MiB of KV per GPU at PP=$PP, but"
  echo "       only ${AVAIL_MIB} MiB is available (budget ${BUDGET_MIB} - weights ${WEIGHTS_MIB}"
  echo "       - overhead 2700 - reserve ${RESERVE_MIB}). RAISE PP: it is the only knob that"
  echo "       divides the KV cache, because MLA's latent is replicated across every TP rank."
  echo "       Lowering --max-model-len is the other option; raising the cache is NOT -- that"
  echo "       just moves the failure from startup to the first request."
  exit 11
fi

ARGS=(serve "$MODEL_DIR"
      --port "$PORT"
      --host 0.0.0.0
      # 1M IS THE DEFAULT AND IS NOT NEGOTIABLE FOR THE HARNESS (see above), but a caller that
      # only replays short sequences may lower it: at TP=4 the 1M context needs 22.5 GiB of KV
      # per GPU on top of 55.6 GiB of weights, and vLLM refuses to start when that does not fit
      # (`ValueError: To serve at least one request with the model's max seq len (1048576)...`,
      # job 1000354). `parity_reference.slurm` sets 65536 because its longest recorded sequence
      # is ~24k tokens.
      --max-model-len "$MAX_MODEL_LEN"
      --gpu-memory-utilization "${GPU_UTIL:-0.90}"
      # A HARD KV BUDGET, BECAUSE `gpu_memory_utilization` ALONE CANNOT LEAVE HEADROOM.
      #     vLLM hands the ENTIRE remaining budget to the KV cache, so lowering --max-model-len
      #     frees nothing (jobs 1000380/1000394 proved it: 65536 freed exactly zero bytes). At
      #     TP=4 the arithmetic is fixed -- 95.0 total, 58.3 weights+non-torch, 85.5 budget --
      #     leaving 26 GiB that all becomes KV and just 4.91 GiB for everything transient.
      #     Job 1000434 then served /v1/models happily and died on its FIRST request: a 23,747
      #     token prompt, chunked at max_num_batched_tokens=8192, tried to allocate 4.00 GiB.
      #     vLLM's profiler had measured peak activation at 1.83 GiB -- it under-estimates MLA
      #     chunked prefill by ~2x, so the budget it sets is one that cannot run.
      #     `--kv-cache-memory` caps the cache directly and leaves the remainder genuinely free.
      #     14 GiB holds ~638k tokens at 23.0 KiB/token (measured: 25.95 GiB <-> 1,181,888) and
      #     leaves ~22 GiB of headroom, 5x the largest transient observed.
      ${KV_CACHE_BYTES:+--kv-cache-memory "$KV_CACHE_BYTES"}
      # EAGER, LIKE THE RL ROLLOUT ENGINE (`config.yaml` renders `enforce_eager: true`, and that
      # is the configuration these weights have actually been served under). With CUDA graphs on,
      # job 1000380 profiled 55.86 GiB of weights and 24.02 GiB free for KV -- ample for any
      # context -- and still died with `No available memory for the cache blocks`, because graph
      # capture claims memory after the KV budget is set. Eager also sidesteps the whole compile
      # path (nvc, inductor caches) that cost jobs 1000332 and 999048.
      ${ENFORCE_EAGER:+--enforce-eager}
      --tensor-parallel-size "$TP"
      --pipeline-parallel-size "$PP"
      --distributed-executor-backend ray
      --tool-call-parser mistral
      --enable-auto-tool-choice
      --reasoning-parser mistral
      # TEXT ONLY, exactly as the RL rollout engine runs (`rl.py`: engine_kwargs.vllm
      # .limit_mm_per_prompt {image: 0}; tests/test_units.py::test_rollout_disables_images).
      # The HF checkpoint is a Mistral3 VISION wrapper, so without this vLLM profiles a dummy
      # `[IMG]` through PixtralProcessor and dies before serving: `ValueError: Mismatch in image
      # token count between text and input_ids. Got ids=[0] and text=[1]` (job 998902, phase 2).
      # The harness never sends an image.
      --limit-mm-per-prompt '{"image": 0}')

# EXTRA vLLM ARGS, for a checkpoint that is NOT in HF layout. The one real use: the OFFICIAL
# mistral-native fp8 Leanstral (`--tokenizer-mode mistral --config-format mistral --load-format
# mistral`), which is what ablation C was measured against and so is the reference that
# `parity_reference.slurm` scores RL's recorded tokens against.
if [ -n "${VLLM_EXTRA_ARGS:-}" ]; then
  read -r -a _EXTRA <<< "$VLLM_EXTRA_ARGS"
  ARGS+=("${_EXTRA[@]}")
fi

# THE TOKENIZER, EXPLICITLY. This checkpoint has NO HF tokenizer (no tokenizer.json /
# tokenizer_config.json) -- only Mistral's `tekken.json` -- so vLLM's `auto` mode loads transformers'
# MistralCommonBackend, which can neither use a default template nor accept an HF one:
#   job 1002674 (no flag):          400 "default chat template is no longer allowed"
#   job 1002914 (--chat-template):  501 "MistralCommonBackend does not implement get_chat_template"
# Both passed /v1/models; the readiness chat canary caught the second before a round ran.
# `--tokenizer-mode mistral` templates natively (tools and reasoning included), exactly as the
# hevo server's official fp8 recipe does.
if [ -f "$MODEL_DIR/tekken.json" ] && [ ! -f "$MODEL_DIR/tokenizer.json" ] \
   && [[ "${VLLM_EXTRA_ARGS:-}" != *"tokenizer-mode"* ]]; then
  ARGS+=(--tokenizer-mode mistral)
fi

if [ -n "$ADAPTER" ] && [ -d "$ADAPTER" ]; then
  # THE ADAPTER TAKES THE HARNESS'S MODEL NAME and the base is renamed out of the way. The
  # harness asks for `policy.model_id`, which is FROZEN -- harness evolution's validator
  # rejects a child that changes it -- so the endpoint has to make that name mean "this
  # epoch's policy", or every epoch would silently evaluate the weights we started from.
  # `--max-lora-rank` must be >= the trained rank or vLLM refuses the adapter AFTER the base
  # weights are resident, i.e. after the expensive part. So READ IT FROM THE ADAPTER rather
  # than trusting a default to keep pace with `config.yaml`: the adapter states its own rank
  # in `adapter_config.json`, and that is the only number vLLM will actually check against.
  #
  # SERVE THE vLLM LAYOUT OF THE ADAPTER. vLLM fuses MLA's q_a_proj + kv_a_proj_with_mqa into
  # one fused_qkv_a_proj and refuses LoRAs addressed to the two halves (job 1002248). The
  # trained adapter is left untouched -- the next epoch resumes from it -- and an exact repack
  # is written beside it, once, by the container's own torch. See cluster/vllm_adapter.py.
  if [ -f "$ADAPTER/adapter_model.safetensors" ]; then
    VADAPTER="${ADAPTER%/}_vllm"
    if [ ! -f "$VADAPTER/adapter_model.safetensors" ]; then
      "${RUNNER[@]}" "$ENV_DIR/vllm_adapter.py" "$ADAPTER" "$VADAPTER"; rc=$?
      if [ $rc -ne 0 ] && [ $rc -ne 3 ]; then
        echo "FATAL: repacking $ADAPTER for vLLM failed (rc=$rc)"; exit 13
      fi
    fi
    if [ -f "$VADAPTER/adapter_model.safetensors" ]; then
      ADAPTER="$VADAPTER"
      [ -z "${MAX_LORA_RANK:-}" ] && [ -f "$ADAPTER/max_lora_rank" ] && MAX_LORA_RANK=$(tr -dc 0-9 < "$ADAPTER/max_lora_rank")
    fi
  fi
  if [ -z "${MAX_LORA_RANK:-}" ] && [ -f "$ADAPTER/adapter_config.json" ]; then
    MAX_LORA_RANK=$(sed -n 's/.*"r"[[:space:]]*:[[:space:]]*\([0-9]\+\).*/\1/p' \
                    "$ADAPTER/adapter_config.json" | head -1)
  fi
  MAX_LORA_RANK=${MAX_LORA_RANK:-32}
  # AND REFUSE A MISSING ADAPTER HERE, not ten minutes into a load. An `--lora-modules` path
  # with no weights makes vLLM serve the BASE model under this epoch's name -- a completely
  # plausible number for the wrong weights, which is the failure this whole loop is built to
  # avoid.
  if [ ! -f "$ADAPTER/adapter_model.safetensors" ]; then
    echo "FATAL: $ADAPTER has no adapter_model.safetensors. Serving it would answer with the"
    echo "       BASE model under the name '${SERVED_NAME}', and every number this epoch"
    echo "       produced would look plausible and mean nothing."
    exit 12
  fi
  echo "adapter : rank=$MAX_LORA_RANK from $ADAPTER"
  ARGS+=(--served-model-name "${SERVED_NAME}-base"
         --enable-lora --max-lora-rank "$MAX_LORA_RANK"
         --lora-modules "${SERVED_NAME}=${ADAPTER}")
  echo "serving adapter $ADAPTER as '$SERVED_NAME' (base as '${SERVED_NAME}-base')"
else
  ARGS+=(--served-model-name "$SERVED_NAME")
  echo "serving the BASE model as '$SERVED_NAME': expected only in epoch 0"
fi

echo "vllm    : ${ARGS[*]}"
exec "${CONTAINER_EXEC[@]}" vllm "${ARGS[@]}"
