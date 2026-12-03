#!/bin/bash
#SBATCH -J rlhevo_epochcfg
#SBATCH -o /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -e /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -p h100
#SBATCH -A ALLOCATION_A
#SBATCH -N 1
#SBATCH -t 00:20:00
#
# Validate THE EPOCH'S OWN verl.yaml -- the file the trainer actually loads -- and the token
# builder the agent loop will really encode with. See cluster/check_epoch_config.py for why
# neither is covered by verify_verl_api.slurm.
#
# A 20-minute reservation BACKFILLS, so this answers in minutes what a full-length allocation
# waits a day in the queue to ask. That is the same reason smoke_startup.sbatch exists.
set -uo pipefail
set +u; module load hpc-apptainer; set -u
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")}/${RLHEVO_ENV:-clusterb.env}"

PKG=/scratch/PROJECT/USER/rlhevo
RUN_DIR=${RUN_DIR:-/scratch/PROJECT/USER/rlhevo_run/epoch_00/rl}
COMPOSED=/tmp/epoch_composed.$$.yaml
echo "[epochcfg] host=$(hostname)  run_dir=$RUN_DIR"

# THE PACKAGE AT ITS REAL PATH, NOT BOUND TO /pkg.
#     `config.py` computes `REPO = Path(__file__).resolve().parents[3]`, so the package has to
#     sit at its mirrored depth for that to mean anything. Bound to `/pkg` it is only two
#     levels deep and the import dies with `IndexError: 3` -- which is what this probe did on
#     its first run, testing a layout `run_rl_phase.sh` never uses. /scratch and /work are
#     bound, so the real path resolves and `.resolve()` follows the package symlink.
BIND=(--bind "$VERLENV":/verlenv --bind "$RAYENV":/rayenv
      --bind /scratch --bind /work --bind /tmp)
ENVS=(--env PYTHONPATH=/verlenv:/rayenv:$PKG --env HF_HUB_OFFLINE=1
      --env TRANSFORMERS_OFFLINE=1 --env CC=$CONTAINER_CC --env CXX=$CONTAINER_CXX
      --env BASE_MODEL="$BASE_MODEL")

# The overrides are run_rl_phase.sh's, verbatim: the composed config is only the one the run
# gets if this list matches the trainer invocation there.
echo "[epochcfg] ===== 1. hydra composes the epoch config, with run_rl_phase.sh's overrides"
$APPTAINER exec "${BIND[@]}" "${ENVS[@]}" "$CONTAINER" \
  python3 -m verl.trainer.main_ppo \
    --config-path "$RUN_DIR" --config-name verl --cfg job \
    actor_rollout_ref.rollout.agent.agent_loop_config_path="$RUN_DIR/agent.yaml" \
    reward.reward_manager.module.path="$PKG/rlhevo/reward_manager.py" \
    data.train_files="$RUN_DIR/train.parquet" \
    data.val_files="$RUN_DIR/train.parquet" \
    trainer.default_local_dir="$RUN_DIR/checkpoints" \
    > "$COMPOSED" 2>"$COMPOSED.err"
RC=$?
if [ $RC -ne 0 ]; then
  echo "  HYDRA REJECTED THE EPOCH CONFIG (this is the check working):"
  tail -30 "$COMPOSED.err"
  RC1=$RC
else
  echo "  composed OK: $(wc -l < "$COMPOSED") lines"
  $APPTAINER exec "${BIND[@]}" "${ENVS[@]}" "$CONTAINER" \
    python3 -u $PKG/cluster/check_epoch_config.py "$COMPOSED"
  RC1=$?
fi

# Composing is not validating: verl's assertions live in the structured configs'
# `__post_init__`, which `--cfg job` never runs.
echo "[epochcfg] ===== 1b. the config INSTANTIATES, not just composes"
$APPTAINER exec "${BIND[@]}" "${ENVS[@]}" "$CONTAINER" \
  python3 -u $PKG/cluster/check_epoch_instantiate.py "$RUN_DIR" "$PKG"
RC1B=$?

echo "[epochcfg] ===== 2. the token builder the agent loop will really encode with"
$APPTAINER exec "${BIND[@]}" "${ENVS[@]}" "$CONTAINER" \
  python3 -u $PKG/cluster/check_epoch_builder.py
RC2=$?

# env.sh is what the reward manager and the agent loop read at run time, so the grading check
# has to run with it sourced -- not with this script's environment.
echo "[epochcfg] ===== 3. the grading environment, from inside the trainer's container"
( set -a; PKG_DIR=$PKG; export PKG_DIR RUN_DIR; . "$RUN_DIR/env.sh"; set +a
  $APPTAINER exec "${BIND[@]}" "${ENVS[@]}" \
    --env RLHEVO_CONFIG=$PKG/config.yaml \
    --env AGENT_ELAN="$AGENT_ELAN" --env AGENT_MATHLIB="$AGENT_MATHLIB" \
    --env BEQ_MATHLIB_ROOT="$BEQ_MATHLIB_ROOT" \
    --env AGENT_VIBE_HOST="$AGENT_VIBE_HOST" --env AGENT_MCP_HOST="$AGENT_MCP_HOST" \
    "$CONTAINER" python3 -u $PKG/cluster/check_grading_env.py )
RC3=$?

rm -f "$COMPOSED" "$COMPOSED.err"
echo "[epochcfg] config exit=$RC1  instantiate exit=$RC1B  builder exit=$RC2  grading-env exit=$RC3"
exit $(( RC1 || RC1B || RC2 || RC3 ))
