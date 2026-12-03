#!/bin/bash
# Run one epoch's RL phase.
#
#   bash run_rl_phase.sh <RUN_DIR>
#
# <RUN_DIR> is `<run_root>/epoch_NN/rl`, already populated by `rlhevo.rl.prepare`:
#
#   verl.yaml       the epoch's verl config
#   agent.yaml      the agent-loop registry: lean_harness -> LeanHarnessAgentLoop
#   env.sh          what the agent loop and the reward manager read
#   harness.py      the epoch's harness, read-only
#   train.parquet   the problems
#   gold/gold.jsonl the references, which the CONTAINER never sees
#
# Submitted with `sbatch --wait` by `rlhevo.rl.launch`, or run directly for a local test.
#
# WHY THE ENVIRONMENT COMES FROM A FILE
#     A job resubmitted by hand three days later must run with the environment the loop
#     intended, not with whatever the submitting shell happened to have. `env.sh` is written
#     once, beside the config it belongs to, and both are inside the epoch's directory.
set -uo pipefail

RUN_DIR=${1:?usage: run_rl_phase.sh <RUN_DIR>}
RUN_DIR=$(cd "$RUN_DIR" && pwd) || exit 2
# WHERE THE PACKAGE IS -- AND WHY `dirname $0` CANNOT ANSWER IT.
#     When sbatch is given this script directly (which is exactly what `rl.launch` does),
#     SLURM runs a COPY at /var/spool/slurmd/job*/slurm_script. `${BASH_SOURCE[0]}` is
#     therefore that copy, and `$HERE/..` resolved to `/var/spool/slurmd`, so the machine env
#     file was looked for at `/var/spool/slurmd/cluster/clustera.env` and $PKG_DIR -- which
#     `env.sh` anchors RLHEVO_CONFIG and PYTHONPATH to -- pointed at nothing.
#
#     Every startup smoke missed this because its wrapper invokes `bash <real path>`, which
#     keeps BASH_SOURCE honest. The production path was the one path never exercised.
#
#     So: trust `$RLHEVO_PKG_DIR` when the launcher sets it, then a location that actually
#     looks like this package, and fail loudly rather than guess.
_looks_like_pkg() { [ -d "$1/cluster" ] && [ -d "$1/rlhevo" ] && [ -d "$1/verl_config" ]; }
PKG=""
# SLURM remembers the path it was given, even though the shell does not. `scontrol show job`
# reports `Command=<the submitted script>`, which is the REAL path -- so a job submitted
# before RLHEVO_PKG_DIR existed (one was already queued when this was written) still finds
# its package instead of dying after a ~30 h wait.
_pkg_from_scontrol() {
  [ -n "${SLURM_JOB_ID:-}" ] || return 1
  local cmd
  cmd=$(scontrol show job "$SLURM_JOB_ID" 2>/dev/null \
        | sed -n 's/^ *Command=\([^ ]*\).*/\1/p' | head -1)
  [ -n "$cmd" ] || return 1
  (cd "$(dirname "$cmd")/.." 2>/dev/null && pwd)
}
for cand in "${RLHEVO_PKG_DIR:-}" \
            "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." 2>/dev/null && pwd)" \
            "$(_pkg_from_scontrol || true)" \
            "${SLURM_SUBMIT_DIR:-}" "${SLURM_SUBMIT_DIR:-}/.." ; do
  [ -n "$cand" ] || continue
  cand=$(cd "$cand" 2>/dev/null && pwd) || continue
  if _looks_like_pkg "$cand"; then PKG=$cand; break; fi
done
[ -n "$PKG" ] || {
  echo "FATAL: cannot locate the rlhevo package. Pass RLHEVO_PKG_DIR, or submit from it."
  echo "       tried RLHEVO_PKG_DIR='${RLHEVO_PKG_DIR:-}' BASH_SOURCE='${BASH_SOURCE[0]}'"
  echo "       SLURM_SUBMIT_DIR='${SLURM_SUBMIT_DIR:-}'"; exit 3; }
HERE=$PKG/verl_config
echo "package : $PKG"

# $PKG_DIR is the staged package root; env.sh anchors PYTHONPATH and the config to it so the
# same file works on the VM and on a compute node.
# shellcheck source=/dev/null
PKG_DIR=$PKG
export PKG_DIR RUN_DIR
source "$RUN_DIR/env.sh"
export PYTHONPATH="$PKG:${PYTHONPATH:-}"

# ---------------------------------------------------------------------------------------------
# apptainer, and the PATH entry that must NOT bring its stand-in along
#
# The agent runs a Lean LSP through lean-lsp-mcp, and `lean_local_search` is a ripgrep wrapper.
# Without `rg` on PATH that tool is dead -- which the harness's prompt does not know, and a
# harness whose advertised tools do not work is strictly worse than its prompt claims. That is
# why `$HOME/.local/hevo-bin` was prepended.
#
# BUT THAT DIRECTORY ALSO CONTAINS `apptainer`, symlinked to
# harness_evolution/tools/apptainer-local, whose own docstring reads "There is NO ISOLATION."
# `runner.py` resolves the binary with `shutil.which("apptainer")`, so prepending that
# directory silently replaced containment for every rollout. In harness evolution the adversary
# is a proposer LLM and provenance catches tampering after the fact. HERE the adversary is the
# policy being trained by gradient descent on the reward that `gold/gold.jsonl` decides, and
# there is no provenance check on the RL path at all. An uncontained agent can read the gold.
#
# So: `rg` is exposed through a directory containing ONLY `rg`, and the real apptainer is
# required. Refusing to start is correct -- the alternative is a run whose numbers cannot be
# trusted and which looks completely normal.
set +u
module load hpc-apptainer 2>/dev/null || true
set -u
# `set +u` is not decoration: apptainer's bash-completion reads BASH_COMPLETION_DEBUG unset,
# and under `set -u` a non-interactive shell exits instantly. That killed a ClusterA job in 9 s
# with an empty .out and one cryptic .err line (see leanstral_clustera_vllm.slurm FIX 4).

# WHERE rg COMES FROM IS PER-CLUSTER, because it is a compiled binary: ClusterB's is
# x86_64 and ClusterA needs an aarch64 build. `$AGENT_RG` comes from `cluster.rl_env_by_system`
# like every other machine path; the old `$HOME/.local/hevo-bin/rg` is kept as the fallback
# because that is where ClusterB's has always lived.
RG_ONLY="${RLHEVO_RG_DIR:-$RUN_DIR/.rgbin}"
mkdir -p "$RG_ONLY"
if [ ! -e "$RG_ONLY/rg" ]; then
  for cand in "${AGENT_RG:-}" "$HOME/.local/hevo-bin/rg" "$(command -v rg 2>/dev/null || true)"; do
    [ -n "$cand" ] && [ -x "$cand" ] && { ln -sf "$cand" "$RG_ONLY/rg"; break; }
  done
fi
export PATH="$RG_ONLY:$PATH"

command -v rg >/dev/null || {
  echo "FATAL: ripgrep is not on PATH. lean_local_search is a ripgrep wrapper, so the agent"
  echo "       would advertise a tool that silently does nothing."; exit 3; }

APPTAINER_BIN=$(command -v apptainer 2>/dev/null || true)
[ -n "$APPTAINER_BIN" ] || {
  echo "FATAL: no apptainer on PATH. Every rollout would fail to start a container, and"
  echo "       runner.py records that as compiles=False -- a well-formed 0.00 that resume"
  echo "       skips forever."; exit 3; }
REAL_APPTAINER=$(readlink -f "$APPTAINER_BIN")
case "$REAL_APPTAINER" in
  *apptainer-local*)
    # NO-ISOLATION execution is PERMITTED, but only on the condition that made it dangerous
    # being false. The agent here is the policy being trained against a reward gold.jsonl
    # decides; uncontained it runs as this user and can read any file it goes looking for.
    #
    # There is no harness container in this project -- none has ever existed, and all 15
    # rounds of harness evolution ran this way -- so refusing outright does not buy isolation,
    # it just blocks the RL phase entirely. Instead the REAL risk is removed: `gold` travels
    # in the batch, and LeanRewardManager writes the file only between the last rollout and
    # the grader, deleting it in a `finally`. So the condition to enforce is that no gold file
    # exists now, while agents are about to run.
    STALE_GOLD=$(find "$RUN_DIR" -name gold.jsonl -type f 2>/dev/null | head -5)
    if [ -n "$STALE_GOLD" ]; then
      echo "FATAL: apptainer resolves to $REAL_APPTAINER (NO ISOLATION) AND gold is on disk:"
      echo "$STALE_GOLD" | sed 's/^/         /'
      echo "       Uncontained, the policy being trained can read its own answer key. Gold is"
      echo "       supposed to exist only between the last rollout and the grader; a file here"
      echo "       means a previous step died before its cleanup ran. Remove it and resubmit."
      exit 3
    fi
    echo "apptainer: NO ISOLATION ($REAL_APPTAINER), permitted -- no gold on disk"
    ;;
esac
echo "apptainer: $APPTAINER_BIN -> $REAL_APPTAINER"
echo "ripgrep  : $(command -v rg)"

echo "=== rlhevo RL phase"
echo "run dir : $RUN_DIR"
echo "harness : $RLHEVO_HARNESS"
echo "epoch   : $RLHEVO_EPOCH"
echo "host    : $(hostname)"
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

# Every step gets its own directory, and `RLHEVO_STEP_DIR` points at the current one. verl
# does not expose a per-step hook to rotate it, so the agent loop and the reward manager share
# one directory per PHASE and the reward manager writes `scores.jsonl` / `summary.json` into
# a per-step subdirectory keyed by verl's global step.
mkdir -p "$RLHEVO_STEP_DIR"

cd "$RUN_DIR" || exit 2

# THE TRAINER RUNS INSIDE THE CONTAINER, NOT ON THE HOST PYTHON.
#
# verl is not installed system-wide anywhere: `cluster/install_verl.slurm` builds it into
# $VERLENV, an OVERLAY that only means anything when bound into $CONTAINER and put ahead of
# the container's site-packages on PYTHONPATH. Running `python3 -m verl.trainer.main_ppo` on
# the host picks up /opt/apps/python and dies with `No module named 'verl'` -- which is
# exactly how the first allocated run failed, after the node was already held.
#
# $RUN_DIR and the model live on /scratch and /work, so both are bound; /tmp is the node-local
# workspace root the rollouts use.
# SOURCE THE MACHINE ENV FILE OURSELVES, because the launcher does not.
#     `rl.launch` submits THIS SCRIPT directly with sbatch and passes only
#     --partition/--account/--nodes/--time/--job-name/--output. Nothing sources
#     `cluster/<machine>.env`, so CONTAINER and VERLENV were unset and the `:?` guards below
#     would have killed the job in seconds -- after its ~30 h in the queue. The startup
#     smokes never caught it because their wrapper sbatch sources the env file first, so the
#     one path that is actually used in production was the one path never exercised.
#
#     The file is the one `RLHEVO_ENV` names, else `cluster/site.env` (from `site.env.example`),
#     else the original run's `clustera.env` or `clusterb.env`, chosen by HPC_SYSTEM.
if [ -z "${CONTAINER:-}" ] || [ -z "${VERLENV:-}" ]; then
  ENV_DIR="$PKG/cluster"
  ENV_FILE="${RLHEVO_ENV:-}"
  if [ -z "$ENV_FILE" ]; then
    # site.env when the site provides one; otherwise the original run's machine, from HPC_SYSTEM.
    if [ -r "$ENV_DIR/site.env" ]; then ENV_FILE=site.env
    elif [ "${HPC_SYSTEM:-}" = clustera ]; then ENV_FILE=clustera.env
    else ENV_FILE=clusterb.env; fi
  fi
  if [ -r "$ENV_DIR/$ENV_FILE" ]; then
    echo "env     : sourcing $ENV_DIR/$ENV_FILE"
    # shellcheck source=/dev/null
    . "$ENV_DIR/$ENV_FILE"
  else
    echo "FATAL: no machine env file at $ENV_DIR/$ENV_FILE"; exit 3
  fi
fi
: "${CONTAINER:?run_rl_phase.sh needs CONTAINER from the machine env file}"
: "${VERLENV:?run_rl_phase.sh needs VERLENV from the machine env file}"
# No container started from here (or by srun on another node) sees the host $HOME or the
# submit directory; only the explicit binds below. Set here as well as in the env files,
# because env.sh may supply CONTAINER and VERLENV without one being sourced.
export APPTAINER_NO_MOUNT=${APPTAINER_NO_MOUNT:-home,cwd}
# TWO ARRAYS, NOT ONE WITH A SUFFIX STRIPPED.
#     `${RUNNER[@]%python3}` looks like "the same command without the interpreter" and is not:
#     array suffix-stripping rewrites EVERY element and turns the final `python3` into an
#     EMPTY STRING rather than removing it. `ray start` was therefore executed as
#     `apptainer exec ... <sif> "" ray start --head ...`, the head never came up, and all
#     four workers spent the reservation timing out against a GCS that did not exist.
# GIT, WHICH THE CONTAINER DOES NOT HAVE AND THE SEMANTIC GRADER CANNOT RUN WITHOUT.
#
# `grade_semantic_equivalence.py` builds a `LeanREPLConfig`, and `lean_interact` prepares its
# REPL checkout through GitPython -- `config.py:234` does a bare `from git import Repo`, which
# fails at IMPORT time when no git binary is on PATH:
#
#     ImportError: Failed to initialize: Bad git executable.
#
# so every semantic pass exits 1, every certificate stays `pending`, and the step is failed by
# `_grade`'s `semantic_ok` guard -- correctly, because otherwise every rollout would score as
# if it had merely compiled and the reward would be capped for the whole run. Measured, job
# 955116; probed in isolation, job 955160: `which git` inside the image returns nothing.
#
# This never came up before because the semantic pass has only ever run on the VM, where git
# is on PATH. The RL phase is the first thing to run it inside the container.
#
# Two binds, not one: `git --version` needs only the binary, but `clone`/`fetch`/`checkout`
# dispatch to helpers in `--exec-path`, which is /usr/libexec/git-core on both clusters.
# Conditional, so a host without git degrades to today's behaviour instead of failing every
# `apptainer exec` with a bad bind.
GIT_BINDS=()
if HOST_GIT=$(command -v git 2>/dev/null); then
  GIT_BINDS+=(--bind "$HOST_GIT:/usr/bin/git" --env GIT_PYTHON_GIT_EXECUTABLE=/usr/bin/git)
  GIT_EXEC_PATH=$(git --exec-path 2>/dev/null || true)
  if [ -n "$GIT_EXEC_PATH" ] && [ -d "$GIT_EXEC_PATH" ]; then
    GIT_BINDS+=(--bind "$GIT_EXEC_PATH:$GIT_EXEC_PATH" --env GIT_EXEC_PATH="$GIT_EXEC_PATH")
  fi
  echo "run_rl_phase: binding host git $HOST_GIT (exec-path ${GIT_EXEC_PATH:-none}) into the container"
else
  echo "run_rl_phase: WARNING no git on PATH; the semantic grader will fail and the step with it"
fi

# ELAN / LAKE, for the same reason and one layer further in.
#
# With git bound in, `lean_interact` gets past cloning the REPL and then tries to BUILD it:
#
#     RuntimeError: Lean 4 build system executable not found at `lake`
#
# (job 955162). The toolchain itself is already visible -- it lives under /work, which is
# bound -- so nothing needs copying; `lake` simply is not on the container's PATH.
#
# The container's PATH is QUERIED rather than assumed. Writing `--env PATH=...` with a
# hardcoded suffix would silently drop /usr/local/nvidia/bin and /usr/local/cuda/bin, and the
# failure would show up much later as a missing CUDA tool rather than as a bad PATH.
ELAN_BINDS=()
ELAN_ROOT="${AGENT_ELAN:-${AGENT_ELAN_HOST:-}}"
if [ -n "$ELAN_ROOT" ] && [ -x "$ELAN_ROOT/bin/lake" ]; then
  CONTAINER_PATH=$("$APPTAINER_BIN" exec "$CONTAINER" printenv PATH 2>/dev/null || true)
  if [ -n "$CONTAINER_PATH" ]; then
    ELAN_BINDS+=(--env PATH="$ELAN_ROOT/bin:$CONTAINER_PATH" --env ELAN_HOME="$ELAN_ROOT")
    # THE TOOLCHAIN IS PINNED EXPLICITLY, AND IT COMES FROM THE PROJECT.
    #
    # `elan`'s `lake` is a shim that resolves a toolchain from, in order: a `lean-toolchain`
    # file at or above the cwd, $ELAN_TOOLCHAIN, then elan's default. `lean_interact` sanity-
    # checks the build system by running bare `lake --version` from an arbitrary cwd
    # (`utils.py:95`), and neither cluster has an elan default set (`elan show` -> "no active
    # toolchain"), so the shim resolves nothing and exits 1:
    #
    #     RuntimeError: Lean 4 build system (`lake`) failed with exit code 1.   (job 955208)
    #
    # Read from the Mathlib checkout's own `lean-toolchain` rather than written here, so the
    # RL phase can only ever grade with the toolchain that tree was built against -- the same
    # one harness evolution measured every recorded fitness with. A literal in this file would
    # be one more place for the two to drift apart silently.
    LEAN_TC_FILE="${BEQ_MATHLIB_ROOT:-${AGENT_MATHLIB:-}}/lean-toolchain"
    if [ -r "$LEAN_TC_FILE" ]; then
      LEAN_TC=$(tr -d '[:space:]' < "$LEAN_TC_FILE")
      ELAN_BINDS+=(--env ELAN_TOOLCHAIN="$LEAN_TC")
      echo "run_rl_phase: pinning ELAN_TOOLCHAIN=$LEAN_TC (from $LEAN_TC_FILE)"
    else
      echo "run_rl_phase: WARNING no lean-toolchain at '$LEAN_TC_FILE'; bare \`lake\` cannot"
      echo "              resolve a toolchain and the semantic grader will fail."
    fi
    echo "run_rl_phase: putting lean toolchain $ELAN_ROOT/bin on the container PATH"
  else
    echo "run_rl_phase: WARNING could not read the container PATH; leaving it alone. The"
    echo "              semantic grader will fail with \`lake\` not found."
  fi
else
  echo "run_rl_phase: WARNING no elan at '${ELAN_ROOT:-unset}'/bin/lake; the semantic grader"
  echo "              cannot build its Lean REPL and every step will fail its semantic guard."
fi

CONTAINER_EXEC=("$APPTAINER_BIN" exec --nv
        --bind "$VERLENV":/verlenv
        --bind "${RAYENV:-$VERLENV}":/rayenv
        --bind /scratch --bind /work --bind /tmp
        "${GIT_BINDS[@]}"
        "${ELAN_BINDS[@]}"
        --env PYTHONPATH="/verlenv:/rayenv:${PYTHONPATH:-}"
        # EXPLICIT, not merely inherited. apptainer does pass the host environment through,
        # but this one decides whether Ray kills the workers while the FUSED checkpoint's
        # mmap'd pages are being faulted in -- 202 GiB of a 212.75 GiB node, all of it clean
        # page cache the kernel can reclaim (job 955931). Losing it silently costs a
        # reservation, so it is stated here as well as in `cluster.rl_env`.
        --env RAY_memory_monitor_refresh_ms="${RAY_memory_monitor_refresh_ms:-0}"
        --env CC="${CONTAINER_CC:-/usr/bin/gcc}" --env CXX="${CONTAINER_CXX:-/usr/bin/g++}"
        "$CONTAINER")
RUNNER=("${CONTAINER_EXEC[@]}" python3)

# EVERY PATH IN hevo_config.yaml IS THE SUBMITTING HOST'S, exactly like verl.yaml below.
# `evolution.write_config` runs on the VM, so the file names `/home/USER/...` for the repo,
# the run root, Mathlib, elan and the split pool -- none of which resolve on a compute node,
# where `/home/USER` is read-only if it is mounted at all. The reward manager loads this file
# on EVERY rollout to read the epoch's rung table, and job 954976 died on it every time:
#
#     HevoError: `task_set.uuid_pool` /home/USER/.../splits/harness_dev.uuids.txt does not exist
#
# Rewritten HERE rather than on the VM because the substitution needs both sides and only this
# node knows its own -- the same reason `verl.yaml` is re-anchored on the command line below.
# Run through $RUNNER because it needs the container's PyYAML, and placed straight after
# $RUNNER exists so the job fails on a bad rewrite BEFORE Ray starts, not in a worker an hour
# in. Nothing reads hevo_config.yaml before this point.
"${RUNNER[@]}" "$PKG/cluster/reanchor_hevo_config.py" "$RUN_DIR" "$PKG" || exit 4
echo "trainer : ${RUNNER[*]}"

# STARTUP-ONLY MODE. `RLHEVO_STARTUP_ONLY=1` runs everything above -- env.sh, the isolation
# and ripgrep guards, the container, the binds -- and then exercises the trainer's IMPORT and
# CONFIG COMPOSITION without training. That is precisely the span where the last three
# allocations died (`No module named verl`, `/home/USER` unwritable, a run dir one level too
# deep), and it costs ~2 minutes in a 20-minute slot that backfills, instead of a full-length
# h100 reservation that requeues ~30 h on failure.
# ---------------------------------------------------------------------------------------------
# MULTI-NODE IS RAY'S JOB, AND verl ALREADY KNOWS HOW TO USE IT.
#
# verl calls `ray.init(**ray_kwargs.ray_init)` and allocates
# `RayResourcePool(process_on_nodes=[n_gpus_per_node] * nnodes)`. Placement, sharding and the
# collectives are all verl's; the only thing missing on a SLURM allocation is a Ray cluster
# that actually spans the nodes, because `ray.init()` on its own would start a private,
# single-node instance on the batch node and verl would then ask it for GPUs on machines it
# cannot see.
#
# So: start a head on the first node, a worker on each of the others, point RAY_ADDRESS at
# the head, and let verl do the rest. Nothing here decides a topology -- `verl.yaml` carries
# `trainer.nnodes` / `n_gpus_per_node` from `rl.clusters.<system>`.
#
# STRICTLY INERT FOR A SINGLE NODE. ClusterB runs 1 node x 4 GPUs and takes none of this
# path, so the single-node behaviour that is already verified cannot be changed by it.
NNODES=$(awk '/^  nnodes:/ {print $2; exit}' "$RUN_DIR/verl.yaml" 2>/dev/null)
NNODES=${NNODES:-1}
GPUS=$(awk '/^  n_gpus_per_node:/ {print $2; exit}' "$RUN_DIR/verl.yaml" 2>/dev/null)
GPUS=${GPUS:-1}
echo "nodes   : nnodes=$NNODES n_gpus_per_node=$GPUS"

if [ "$NNODES" -gt 1 ]; then
  if [ -z "${SLURM_JOB_NODELIST:-}" ]; then
    echo "run_rl_phase: nnodes=$NNODES but there is no SLURM allocation to spread over."
    exit 9
  fi
  mapfile -t NODES < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
  if [ "${#NODES[@]}" -lt "$NNODES" ]; then
    echo "run_rl_phase: verl.yaml asks for $NNODES nodes, the allocation has ${#NODES[@]}."
    exit 9
  fi
  HEAD=${NODES[0]}
  # `hostname -I` ON THE HEAD, first IPv4. `getent hosts <node>` returns the IPv6 link-local
  # (fe80::...) here, which Ray cannot use; both of the node's real addresses -- 203.0.113.x
  # (eno1) and 192.168.x (InfiniBand) -- were measured reachable between compute nodes.
  HEAD_IP=$(srun --nodes=1 --ntasks=1 -w "$HEAD" hostname -I | awk '{print $1; exit}')
  [ -n "$HEAD_IP" ] || { echo "run_rl_phase: could not resolve an IPv4 for $HEAD"; exit 9; }
  # PER JOB, NOT FIXED. Job 999495 died with "the Ray head never began listening on
  # 203.0.113.0:6379" after 2 min, having printed NOTHING from the head itself. A fixed port and
  # Ray's default /tmp/ray session directory are per-NODE state shared with every other job that
  # ever ran there -- including this run's own cancelled ones, whose nodes this allocation reused.
  # Deriving both from the job id makes a collision impossible; the cost is nothing.
  RAY_PORT=${RAY_PORT:-$(( 6400 + ${SLURM_JOB_ID:-0} % 200 ))}
  RAY_TMP=${RAY_TMP:-/tmp/ray_${SLURM_JOB_ID:-0}}
  echo "ray     : head $HEAD ($HEAD_IP:$RAY_PORT), ${#NODES[@]} node(s)"

  # `--num-cpus` is fixed rather than autodetected: verl's own config comment says to do this
  # under SLURM, and on these nodes autodetection reads a cgroup that does not match the
  # allocation. `--num-gpus` must match `n_gpus_per_node` or the resource pool never fills.
  # `python3 -m ray.scripts.scripts`, NOT `ray`. The overlay was built with
  # `pip install --target`, which installs packages but NOT console scripts, so there is no
  # `ray` binary anywhere on PATH inside the container -- `verlenv/bin` holds only what
  # lean_interact put there. `ray.scripts.scripts:main` is the exact entry point the `ray`
  # command wraps, so this is ray's own CLI, reached by the path that exists.
# RAY'S OBJECT STORE IS A /dev/shm MMAP, AND THAT IS WHAT WAS RAISING SIGBUS.
#
# Ray reserves ~30% of node RAM for the plasma store by default -- about 64 GiB of a 212.75 GiB
# gh node -- and it lives in /dev/shm, i.e. tmpfs. tmpfs pages are ANONYMOUS: the kernel cannot
# reclaim them, and touching a mapped tmpfs page that cannot be backed raises precisely SIGBUS.
# Ray's own tracker says so: "if the memory mapped file that plasma holds for the objects is too
# large for the file system (e.g. /dev/shm), the client will get a SIGBUS signal" (ray#5543), and
# "sometimes when there is a huge memory pressure, plasma store uses more memory than
# object_store_memory, which causes the SIGBUS" (ray#14182).
#
# That is the missing piece in this run's history. Disabling the OOM monitor did not fix the
# crash, it CHANGED it -- from a Ray kill at 203/212.75 GB to a SIGBUS on 6 of 8 nodes (jobs
# 955931, 955972). Both are the same underlying squeeze: 64 GiB of unreclaimable tmpfs on a node
# that also has to stream a 222.4 GiB checkpoint through its page cache.
#
# 8 GiB is ample. The object store carries this loop's DataProto batches between Ray actors --
# token ids and short strings, megabytes -- not model weights, which travel by NCCL. Capping it
# returns ~56 GiB of reclaimable headroom per node.
OBJ_STORE_BYTES=${OBJ_STORE_BYTES:-8000000000}

  # THE COMMENT ABOVE USED TO SIT BETWEEN THIS `srun` AND ITS COMMAND, AND THAT BROKE IT.
  #     A `\` continuation followed by a `#` line does not continue anything: the comment
  #     swallows the rest of the logical line, so this ran as a bare
  #     `srun --nodes=1 --ntasks=1 -w $HEAD` and SLURM answered
  #     "srun: fatal: No command given to execute." The head then started anyway -- as a
  #     PLAIN background process on the batch node, because the next statement is a complete
  #     command on its own -- and the run looked healthy only because SLURM makes the batch
  #     node NODES[0], i.e. $HEAD. So the head was never a job step (no accounting, no
  #     cleanup) and the whole thing rested on a coincidence. Visible in sacct as 7 apptainer
  #     steps for an 8-node job, and in the log as that fatal line right before "head is up".
  # ITS OUTPUT GOES TO A FILE. Backgrounded through srun, the head's stdout/stderr reached the job
  # log only when it felt like it -- job 999495 failed with not one line from it, so there was
  # nothing to diagnose and the next attempt costs another queue wait.
  srun --nodes=1 --ntasks=1 -w "$HEAD" \
    "${RUNNER[@]}" -m ray.scripts.scripts start --head --node-ip-address="$HEAD_IP" \
      --port="$RAY_PORT" --num-gpus="$GPUS" --num-cpus="${SLURM_CPUS_ON_NODE:-16}" \
      --temp-dir="$RAY_TMP" \
      --object-store-memory="$OBJ_STORE_BYTES" --block > "$RUN_DIR/ray_head.log" 2>&1 &

  # POLL, do not sleep a guess: the head takes a variable time to bind, and a worker that
  # starts too early fails permanently rather than retrying.
  for _ in $(seq 1 60); do
    timeout 2 bash -c "</dev/tcp/$HEAD_IP/$RAY_PORT" 2>/dev/null && break
    sleep 2
  done
  timeout 2 bash -c "</dev/tcp/$HEAD_IP/$RAY_PORT" 2>/dev/null || {
    echo "run_rl_phase: the Ray head never began listening on $HEAD_IP:$RAY_PORT"
    echo "--- $RUN_DIR/ray_head.log (last 40 lines) ---"
    tail -n 40 "$RUN_DIR/ray_head.log" 2>/dev/null || echo "(the head wrote nothing at all)"
    exit 9; }
  echo "ray     : head is up"

  for n in "${NODES[@]:1:$((NNODES-1))}"; do
    srun --nodes=1 --ntasks=1 -w "$n" \
      "${RUNNER[@]}" -m ray.scripts.scripts start --address="$HEAD_IP:$RAY_PORT" \
        --num-gpus="$GPUS" --num-cpus="${SLURM_CPUS_ON_NODE:-16}" \
        --temp-dir="$RAY_TMP" \
        --object-store-memory="$OBJ_STORE_BYTES" --block > "$RUN_DIR/ray_worker_$n.log" 2>&1 &
  done
  sleep 25

  export RAY_ADDRESS="$HEAD_IP:$RAY_PORT"
  echo "ray     : RAY_ADDRESS=$RAY_ADDRESS; cluster as Ray sees it:"
  # WAIT FOR EVERY GPU, do not just check that ray.init() succeeds. A cluster with 5 of 8
  # workers joined answers `ray.init` perfectly happily; verl then blocks forever inside
  # `RayResourcePool` placement-group creation, with no error and no checkpoint, until the
  # 24 h wall. Poll for the full count instead, and fail loudly if it never arrives.
  "${RUNNER[@]}" - <<PYRAY || { echo "run_rl_phase: the Ray cluster did not reach $NNODES x $GPUS GPUs; refusing to train"; exit 9; }
import ray, sys, time
want = $NNODES * $GPUS
ray.init(address="auto")
for _ in range(120):                       # up to ~10 minutes
    got = ray.cluster_resources().get("GPU", 0)
    if got >= want:
        print(f"    ray cluster ready: {got} GPU(s), {want} wanted"); sys.exit(0)
    time.sleep(5)
print(f"    ray cluster NEVER filled: {ray.cluster_resources().get('GPU', 0)} of {want} GPUs")
sys.exit(1)
PYRAY
fi


export RLHEVO_NNODES=$NNODES
export RLHEVO_GPUS_PER_NODE=$GPUS
if [ "${RLHEVO_STARTUP_ONLY:-0}" = "1" ]; then
  echo "=== STARTUP-ONLY: not training"
  "${RUNNER[@]}" - <<'PYCHK'
import os, sys
print("  python      ", sys.version.split()[0])
import verl, torch, transformers
print("  verl        ", verl.__version__)
print("  torch       ", torch.__version__, "cuda", torch.cuda.is_available(),
      torch.cuda.device_count(), "device(s)")
print("  transformers", transformers.__version__)
sys.path.insert(0, os.environ["PYTHONPATH"].split(":")[-1])
# The three env.sh paths that must resolve ON THIS NODE. Absolute VM paths passed all the
# local checks and only failed here, so they are asserted where they are actually used.
for k in ("RLHEVO_CONFIG", "RLHEVO_HARNESS", "RLHEVO_HEVO_CONFIG"):
    v = os.environ.get(k, "")
    print(f"  {k:20s} {'OK  ' if os.path.exists(v) else 'MISSING '}{v}")
    assert os.path.exists(v), f"{k} does not exist on this node: {v}"
d = os.environ["RLHEVO_STEP_DIR"]; os.makedirs(d, exist_ok=True)
open(os.path.join(d, ".writetest"), "w").close(); os.remove(os.path.join(d, ".writetest"))
print("  step dir writable   OK", d)
import rlhevo.agent_loop, rlhevo.reward_manager, rlhevo.prefix_token_builder
print("  rlhevo imports      OK")
from transformers import AutoConfig
mp = os.environ.get("BASE_MODEL", "")
print("  model config        ", AutoConfig.from_pretrained(mp).model_type, mp)
import os as _os
if int(_os.environ.get("RLHEVO_NNODES", "1")) > 1:
    import ray
    ray.init(address="auto")
    r = ray.cluster_resources()
    print(f"  ray cluster         GPUs={r.get('GPU')} CPUs={r.get('CPU')} "
          f"nodes={len([k for k in r if k.startswith('node:')])}")
    # NNODES x GPUS_PER_NODE, not NNODES. This compared a GPU COUNT against a NODE COUNT,
    # which is correct only when there is exactly one GPU per node -- true on ClusterA (8x1) by
    # coincidence, and false on ClusterB (1x4), where the probe would pass with ONE of four
    # GPUs visible and verl would then block forever waiting for a placement group that can
    # never be filled.
    want = int(_os.environ["RLHEVO_NNODES"]) * int(_os.environ.get("RLHEVO_GPUS_PER_NODE", 1))
    assert r.get("GPU", 0) >= want, (
        f"ray sees {r.get('GPU', 0)} GPU(s), need {want} "
        f"({_os.environ['RLHEVO_NNODES']} nodes x {_os.environ.get('RLHEVO_GPUS_PER_NODE')})")
print("=== STARTUP-ONLY: ALL OK")
PYCHK
  rc=$?
  echo "=== startup-only exit=$rc"
  exit $rc
fi

# `RLHEVO_REWARD_MODULE` EXISTS BECAUSE THESE OVERRIDES BEAT verl.yaml.
#     The reward module path is passed on the command line, so it wins over whatever the
#     config file says -- which is right for production (the epoch's yaml is rendered on the
#     VM and its paths are the VM's) and was silently fatal for `cluster/probe_actor_step.py`,
#     whose whole point is to swap in a stub reward. The probe wrote `ProbeRewardManager` into
#     its own verl.yaml, this line pointed hydra at `reward_manager.py` anyway, and verl died
#     with `AttributeError: Object not found in module` (jobs 959742/959743) AFTER loading the
#     222 GB checkpoint. The default is unchanged, so production is byte-identical.
#
# EVERY ABSOLUTE PATH IN verl.yaml IS THE SUBMITTING HOST'S, NOT THIS NODE'S.
# `rl.render_config` runs on the VM and writes `/home/USER/rlhevo_run/...`; `rl.launch`
# rsyncs that file here verbatim, and on a compute node `/home/USER` does not exist -- $HOME
# is `/home1/$ACCT/$USER`. env.sh was already made machine-independent this way after a
# reservation died on it; verl.yaml was not, and its `train_files` would fail the same way.
# Re-anchoring on $RUN_DIR/$PKG costs nothing when they already agree, as they do locally.
# OBSERVABILITY, exported so verl defers to it.
#     `get_ppo_ray_runtime_env` POPS any key already present in os.environ
#     (`trainer/constants_ppo.py:115-117`), so these win over verl's WARN defaults. INFO on
#     the vLLM side is what emits "Prefix cache hit rate" -- together with
#     `rollout.disable_log_stats=false` from render_config, that is the metric which would
#     have made job 958695's 36x prefill amplification a one-line read instead of a day.
export VLLM_LOGGING_LEVEL=${VLLM_LOGGING_LEVEL:-INFO}
export VERL_LOGGING_LEVEL=${VERL_LOGGING_LEVEL:-INFO}
echo "logging : VLLM=$VLLM_LOGGING_LEVEL VERL=$VERL_LOGGING_LEVEL"

"${RUNNER[@]}" -m verl.trainer.main_ppo \
  --config-path "$RUN_DIR" \
  --config-name verl \
  actor_rollout_ref.rollout.agent.agent_loop_config_path="$RUN_DIR/agent.yaml" \
  reward.reward_manager.module.path="${RLHEVO_REWARD_MODULE:-$PKG/rlhevo/reward_manager.py}" \
  data.train_files="$RUN_DIR/train.parquet" \
  data.val_files="$RUN_DIR/train.parquet" \
  trainer.default_local_dir="$RUN_DIR/checkpoints" \
  2>&1 | tee "$RUN_DIR/train.log"

RC=${PIPESTATUS[0]}

# ---------------------------------------------------------------------------------------------
# EXPORT THE PEFT ADAPTER. Nothing else in the pipeline does, and without it the loop cannot
# advance past RL at all: `rl._latest_adapter` finds the newest directory containing an
# `adapter_model.safetensors`, verl's FSDP checkpoint manager never writes one (its `hf_model`
# path reconstructs a FULL base model from config and saves that, not an adapter), so `collect`
# returns `adapter=None`, `RLResult.ok` is False, and every epoch reports "the policy did not
# move" while the weights sit on disk. Job 999719 trained two real steps and produced exactly
# this: `lora_train_meta.json` and 238 GB of FSDP shards, no adapter.
#
# `cluster/export_lora_adapter.py`, NOT `python -m verl.model_merger merge`. The documented
# command cannot run on this model: `merge_and_save` assembles the sharded state dict (cheap,
# and all we want) and then hands it to `save_hf_model_and_tokenizer`, which does
# `from_config(...).to_empty(device="cpu")` -- a FULL 119B bf16 model, ~238 GB, on nodes that
# report 122.87 GiB of RAM -- and then writes another ~222 GB base model with `save_pretrained`.
# The adapter is written as a side effect one line BEFORE the part that OOMs
# (`base_model_merger.py:419`). Our script calls verl's tested shard-merging and then
# `save_lora_adapter` directly, so peak memory is the size of the LoRA tensors.
#
# THIS RUNS HERE, NOT ON THE VM, for two reasons: the VM has no torch, and apptainer is
# compute-node-only. It runs even when training exited non-zero -- a reservation that was
# killed by the wall clock still leaves usable steps, and the adapter is what makes them
# usable -- but it never changes $RC, because a failed export must not turn a failed phase
# into a passing one, nor the reverse.
# ---------------------------------------------------------------------------------------------
LAST_CKPT=$(ls -1d "$RUN_DIR"/checkpoints/global_step_*/actor 2>/dev/null |
            sed 's#.*global_step_\([0-9]\+\)/actor#\1 &#' | sort -n | tail -1 | cut -d" " -f2-)
if [ -n "$LAST_CKPT" ] && [ -d "$LAST_CKPT" ]; then
  ADAPTER_OUT="$LAST_CKPT/lora_adapter"
  echo "=== exporting the PEFT adapter from $LAST_CKPT -> $ADAPTER_OUT"
  "${RUNNER[@]}" "$PKG/cluster/export_lora_adapter.py" "$LAST_CKPT" "$LAST_CKPT" \
      2>&1 | tee "$RUN_DIR/adapter_export.log"
  if [ -f "$ADAPTER_OUT/adapter_model.safetensors" ]; then
    echo "=== adapter exported: $(du -sh "$ADAPTER_OUT" | cut -f1)"
  else
    # LOUD, because the symptom downstream is silent: the loop would serve the BASE model and
    # label it this epoch's policy.
    echo "=== WARNING: no adapter_model.safetensors under $ADAPTER_OUT."
    echo "===          collect will report adapter=None and the epoch will read as"
    echo "===          'the policy did not move'. See $RUN_DIR/adapter_export.log"
  fi
else
  echo "=== no checkpoint to export an adapter from (trained 0 steps?)"
fi

echo "=== rlhevo RL phase exited $RC"
exit "$RC"
