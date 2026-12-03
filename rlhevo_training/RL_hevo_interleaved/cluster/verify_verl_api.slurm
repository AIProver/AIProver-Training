#!/bin/bash
#SBATCH -p gh-dev
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -t 00:30:00
#SBATCH -J rlhevo_verlapi
#SBATCH -A ALLOCATION_A
#SBATCH -o /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -e /scratch/PROJECT/USER/joblogs/%x_%j.err
#
# Validate this package's verl integration against the INSTALLED verl, not against docs.
#
# Two checks, and the second is the one that matters:
#
#   1. SYMBOLS.  Every verl class, attribute and function this package imports or duck-types.
#      A missing one is an AttributeError on the first rollout of the run.
#
#   2. CONFIG KEYS, via hydra.  `main_ppo --cfg job` composes our grpo.yaml onto verl's own
#      ppo_trainer schema and prints the result. A key we invented, or nested one level wrong,
#      fails HERE -- for free -- instead of after a queue wait and a 90-second model load. This
#      is what makes guessing at key names unnecessary: the library validates them.
#
# No GPU is used; gh-dev is just where apptainer is available.
set -uo pipefail
set +u; module load hpc-apptainer; set -u
# WHICH MACHINE. Defaults to clustera for backwards compatibility; the ClusterB trainer
# passes RLHEVO_ENV=clusterb.env. Hardcoding clustera.env here is what made this script
# silently unusable on the machine the RL phase actually trains on.
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")}/${RLHEVO_ENV:-clustera.env}"

PKG=/scratch/PROJECT/USER/rlhevo
echo "[verlapi] host=$(hostname)"

BIND=(--bind "$PKG":/pkg --bind "$VERLENV":/verlenv --bind "$RAYENV":/rayenv)
ENVS=(--env PYTHONPATH=/verlenv:/rayenv:/pkg --env HF_HUB_OFFLINE=1
      --env TRANSFORMERS_OFFLINE=1 --env CC=$CONTAINER_CC --env CXX=$CONTAINER_CXX)

echo "[verlapi] ===== 1. symbols this package assumes"
$APPTAINER exec "${BIND[@]}" "${ENVS[@]}" "$CONTAINER" python3 /pkg/cluster/check_verl_api.py
RC1=$?

echo "[verlapi] ===== 2. every config key, validated by hydra against verl's own schema"
$APPTAINER exec "${BIND[@]}" "${ENVS[@]}" "$CONTAINER" bash -lc '
  cd /pkg/verl_config &&
  python3 -m verl.trainer.main_ppo --config-path /pkg/verl_config --config-name grpo --cfg job \
    > /tmp/composed.yaml 2>/tmp/compose.err
  rc=$?
  if [ $rc -ne 0 ]; then
    echo "  HYDRA REJECTED THE CONFIG (this is the check working):"
    tail -30 /tmp/compose.err
    exit $rc
  fi
  echo "  composed OK: $(wc -l < /tmp/composed.yaml) lines"
  echo "  --- the keys we set, as verl sees them ---"
  python3 - <<PY
import yaml
d = yaml.safe_load(open("/tmp/composed.yaml"))
def get(path):
    cur = d
    for p in path.split("."):
        if not isinstance(cur, dict) or p not in cur: return "<ABSENT>"
        cur = cur[p]
    return cur
for k in ("algorithm.adv_estimator", "actor_rollout_ref.model.lora_rank",
          "actor_rollout_ref.model.target_modules", "actor_rollout_ref.actor.strategy",
          "actor_rollout_ref.actor.use_kl_loss", "actor_rollout_ref.actor.kl_loss_coef",
          "actor_rollout_ref.actor.entropy_coeff", "actor_rollout_ref.rollout.mode",
          "actor_rollout_ref.rollout.max_model_len", "actor_rollout_ref.rollout.n",
          "actor_rollout_ref.rollout.tensor_model_parallel_size",
          "actor_rollout_ref.rollout.agent.agent_loop_config_path",
          "actor_rollout_ref.rollout.agent.num_workers",
          "reward.reward_manager.source", "reward.reward_manager.name",
          "trainer.nnodes", "trainer.n_gpus_per_node", "trainer.save_freq",
          "trainer.resume_mode", "trainer.total_epochs"):
    print(f"    {k:56s} {get(k)!r}")
PY
'
RC2=$?
echo "[verlapi] symbols exit=$RC1  config exit=$RC2"
exit $(( RC1 || RC2 ))
