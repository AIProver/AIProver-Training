#!/bin/bash
#SBATCH -J rlhevo_actorprobe
#SBATCH -o /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -e /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -p gh
#SBATCH -A ALLOCATION_A
#SBATCH -N 8
#SBATCH -t 01:30:00
#
# REACH `update_actor` IN MINUTES INSTEAD OF FOUR HOURS.
#
#   sbatch cluster/probe_actor_step.slurm
#   PROBE_UTIL=0.75 PROBE_SLOTS=6 sbatch cluster/probe_actor_step.slurm
#
# Jobs 958394 and 958695 each generated and graded 256 real rollouts for ~4 h and then died in
# the actor step -- once in an FSDP all-gather, once in a CUDA OOM in the MoE backward. The
# actor step is the LAST thing in a training step and the most expensive thing to reach, so
# every retry paid the full 4 h before it could ask the question. This job stubs generation
# and reward (`rlhevo/probe_stubs.py`) and keeps everything that decides memory REAL: the
# epoch's own verl.yaml, the 222 GB model, FSDP2 with offload, the vLLM engine and its KV
# reservation, the FSDP->vLLM weight sync, the wake/sleep cycle, and the checkpoint write.
#
# NODE COUNT MUST MATCH THE THING BEING TESTED. `verl.yaml` carries `nnodes: 8` and
# `tensor_model_parallel_size: 8`, and `rl.render_config` asserts nnodes*gpus == TP*PP. A
# 1-node probe would test a sharding the run never uses, so this asks for 8 -- which is also
# why it is 90 minutes and not 20: 8 nodes backfill less readily than 1.
set -uo pipefail
set +u; module load hpc-apptainer; set -u

# LOCATING THE PACKAGE -- `dirname $0` CANNOT DO IT.
#     Submitted with `sbatch <this file>`, SLURM runs a COPY at
#     /var/spool/slurmd/job*/slurm_script, so ${BASH_SOURCE[0]} is that copy and $PKG would
#     resolve to /var/spool. That is precisely the bug that killed the first production
#     launches, documented at length in run_rl_phase.sh; a probe that reintroduced it would
#     fail for a reason that has nothing to do with what it tests.
_looks_like_pkg() { [ -d "$1/cluster" ] && [ -d "$1/rlhevo" ] && [ -d "$1/verl_config" ]; }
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
            "$(_pkg_from_scontrol || true)" \
            "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." 2>/dev/null && pwd)" \
            "${SLURM_SUBMIT_DIR:-}" "${SLURM_SUBMIT_DIR:-}/.." ; do
  [ -n "$cand" ] || continue
  cand=$(cd "$cand" 2>/dev/null && pwd) || continue
  if _looks_like_pkg "$cand"; then PKG=$cand; break; fi
done
[ -n "$PKG" ] || { echo "[actorprobe] FATAL: cannot locate the rlhevo package"; exit 3; }
HERE=$PKG/cluster
source "$HERE/${RLHEVO_ENV:-clustera.env}"

SRC_RUN_DIR=${SRC_RUN_DIR:-/scratch/PROJECT/USER/rlhevo_prod1/epoch_00/rl}
PROBE_DIR=${PROBE_DIR:-/scratch/PROJECT/USER/rlhevo_probe/actor_${SLURM_JOB_ID:-manual}}

# Defaults reproduce PRODUCTION so a first run answers "does the real config OOM" rather than
# "does some other config work". Override to test a fix.
PROBE_STEPS=${PROBE_STEPS:-2}
PROBE_SLOTS=${PROBE_SLOTS:-192}
PROBE_ROWS=${PROBE_ROWS:-0}
PROBE_TURNS=${PROBE_TURNS:-43}

echo "[actorprobe] host=$(hostname) job=${SLURM_JOB_ID:-none}"
echo "[actorprobe] src   = $SRC_RUN_DIR"
echo "[actorprobe] probe = $PROBE_DIR"

# ---------------------------------------------------------------------------------------------
# 1. BUILD THE PROBE RUN DIR
#
# On the batch node, inside the container: pandas and pyyaml live in the overlay, not on the
# host. The package runs at its REAL path -- `config.py` computes REPO from `parents[3]` and
# binding it to /pkg raises IndexError, which is how an earlier probe tested a layout
# run_rl_phase.sh never uses.
# ---------------------------------------------------------------------------------------------
BIND=(--bind "$VERLENV":/verlenv --bind "$RAYENV":/rayenv
      --bind /scratch --bind /work --bind /tmp)
ENVS=(--env PYTHONPATH=/verlenv:/rayenv:$PKG --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1)

BUILD_ARGS=(build "$SRC_RUN_DIR" "$PROBE_DIR"
            --steps "$PROBE_STEPS" --rows "$PROBE_ROWS" --slots "$PROBE_SLOTS"
            --turns "$PROBE_TURNS" --stubs-path "$PKG/rlhevo/probe_stubs.py")
[ -n "${PROBE_UTIL:-}" ]      && BUILD_ARGS+=(--util "$PROBE_UTIL")
[ -n "${PROBE_MAX_SEQS:-}" ]  && BUILD_ARGS+=(--max-num-seqs "$PROBE_MAX_SEQS")
[ -n "${PROBE_SHARDS:-}" ]    && BUILD_ARGS+=(--shards "$PROBE_SHARDS")
[ -n "${PROBE_OFFLOAD_POLICY:-}" ] && BUILD_ARGS+=(--offload-policy "$PROBE_OFFLOAD_POLICY")
[ -n "${PROBE_TP:-}" ]        && BUILD_ARGS+=(--tp "$PROBE_TP")
[ -n "${PROBE_NNODES:-}" ]    && BUILD_ARGS+=(--nnodes "$PROBE_NNODES")
[ -n "${PROBE_PROMPT_LEN:-}" ] && BUILD_ARGS+=(--prompt-len "$PROBE_PROMPT_LEN")
[ -n "${PROBE_RESPONSE_LEN:-}" ] && BUILD_ARGS+=(--response-len "$PROBE_RESPONSE_LEN")
[ "${PROBE_WORST_CASE:-0}" = "1" ] && BUILD_ARGS+=(--worst-case)

$APPTAINER exec "${BIND[@]}" "${ENVS[@]}" "$CONTAINER" \
  python3 -u "$PKG/cluster/probe_actor_step.py" "${BUILD_ARGS[@]}"
RC=$?
[ $RC -eq 0 ] || { echo "[actorprobe] build failed rc=$RC"; exit $RC; }

# ---------------------------------------------------------------------------------------------
# 2. SAMPLE GPU MEMORY ON EVERY NODE
#
# THIS IS THE INSTRUMENT, not decoration. The 958695 OOM reported "this process has 79.43 GiB
# ... Process 1833271 has 14.67 GiB" -- i.e. the trainer and a vLLM worker sharing one 95 GiB
# GH200, with 541 MiB free. Whether vLLM's residency actually goes away at sleep level 2 is
# THE question behind both the OOM and the KV-cache squeeze, and torch's own allocator cannot
# see another process. nvidia-smi can, so it is sampled from outside.
# ---------------------------------------------------------------------------------------------
# THE BATCH NODE ONLY, AND WITHOUT `srun`. Two reasons, both learned from this tree:
#   * `run_rl_phase.sh` starts the Ray head and every worker with its own plain
#     `srun --nodes=1 --ntasks=1 -w <node>`, no `--overlap`. Sampler steps holding those same
#     nodes can make those srun calls queue behind them, and a Ray head that never binds
#     fails the run -- instrumentation that breaks the thing it measures.
#   * The 958695 OOM was reported by TaskRunnerV1 and WorkerDict at the SAME address
#     (203.0.113.0), i.e. the head node, which also hosts a vLLM server. Sampling node 0
#     therefore covers the process pair that actually collided.
mkdir -p "$PROBE_DIR/gpu"
(
  while true; do
    ts=$(date +%s)
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)
    apps=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null | tr '\n' ';')
    echo "$ts,${used:-0},$apps"
    sleep 5
  done
) > "$PROBE_DIR/gpu/$(hostname).csv" 2>/dev/null &
SAMPLER=$!
echo "[actorprobe] sampling GPU memory on $(hostname) (pid $SAMPLER)"

# ---------------------------------------------------------------------------------------------
# 3. RUN THE REAL LAUNCH PATH
#
# `run_rl_phase.sh`, not a hand-rolled trainer invocation. That script is where the Ray
# cluster, the container binds, the PATH surgery and the four path re-anchorings live, and it
# is the one path production uses -- the production launch was broken in four ways precisely
# because every earlier smoke went around it. RLHEVO_PKG_DIR is exported for the same reason
# rl.launch exports it: submitted directly, SLURM runs a copy from /var/spool/slurmd and
# `dirname $0` cannot find the package.
# ---------------------------------------------------------------------------------------------
export RLHEVO_PKG_DIR=$PKG
# THE STUB REWARD REACHES verl THROUGH THIS, NOT THROUGH verl.yaml. run_rl_phase.sh passes
# `reward.reward_manager.module.path` on the hydra command line, and a command-line override
# beats the config file -- so writing ProbeRewardManager into the probe's own verl.yaml was
# not enough, and jobs 959742/959743 died with `AttributeError: Object not found in module`
# after loading the whole 222 GB checkpoint.
export RLHEVO_REWARD_MODULE=$PKG/rlhevo/probe_stubs.py

# THE MEMORY NUMBERS THAT DECIDE EVERYTHING ARE LOGGED AT DEBUG, AND OFF BY DEFAULT.
#     `engine_workers.update_weights` calls `log_gpu_memory_usage` at "After update_weights"
#     and "After resume kv_cache" -- the two points that bracket the `wake_up(["kv_cache"])`
#     which OOMs at util 0.75 (job 959836). `log_gpu_memory_usage` defaults to
#     `level=logging.DEBUG` and every verl logger is `os.getenv("VERL_LOGGING_LEVEL", "WARN")`,
#     so those lines never appear and the OOM has to be guessed at instead of read.
#
#     `VLLM_LOGGING_LEVEL` likewise: verl pins it to WARN in `PPO_RAY_RUNTIME_ENV`, which
#     hides vLLM's periodic stats line -- and that line carries **prefix cache hit rate**, the
#     single number that makes the rollout-throughput collapse self-evident.
#     `get_ppo_ray_runtime_env` POPS any key already present in `os.environ`
#     (`constants_ppo.py:115-117`), so exporting it here wins over verl's default.
export VERL_LOGGING_LEVEL=${VERL_LOGGING_LEVEL:-DEBUG}
export VLLM_LOGGING_LEVEL=${VLLM_LOGGING_LEVEL:-INFO}
echo "[actorprobe] logging: VERL=$VERL_LOGGING_LEVEL VLLM=$VLLM_LOGGING_LEVEL"
echo "[actorprobe] ===== handing off to run_rl_phase.sh"
bash "$PKG/verl_config/run_rl_phase.sh" "$PROBE_DIR"
TRAIN_RC=$?
echo "[actorprobe] run_rl_phase.sh exited $TRAIN_RC"

kill "$SAMPLER" 2>/dev/null

# ---------------------------------------------------------------------------------------------
# 4. AN EXPLICIT VERDICT
#
# A probe that can lose its own verdict is worse than no probe -- one in this tree already
# returned 0 without finishing, because an inserted helper left the final check unreachable
# after a `return`. So the verdict is a separate process with its own exit code, and it runs
# whether or not the trainer succeeded.
# ---------------------------------------------------------------------------------------------
$APPTAINER exec "${BIND[@]}" "${ENVS[@]}" "$CONTAINER" \
  python3 -u "$PKG/cluster/probe_actor_step.py" verdict "$PROBE_DIR"
VERDICT_RC=$?

echo "[actorprobe] train exit=$TRAIN_RC  verdict exit=$VERDICT_RC  dir=$PROBE_DIR"
exit $VERDICT_RC
