#!/bin/bash
#SBATCH -J rlhevo_startup
#SBATCH -o /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -e /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -p h100
#SBATCH -A ALLOCATION_A
#SBATCH -N 1
#SBATCH -t 00:20:00
#
# Exercise the RL phase's STARTUP path on a real GPU node, and nothing else.
#
# WHY: three consecutive full-length allocations died in the first 60 seconds -- a run dir
# staged one level too deep, then `No module named verl` from running the trainer on the host
# python, then `/home/USER` unwritable from VM paths in env.sh. Each cost a ~30 h requeue to
# learn a fact a 2-minute job could have told us. A 20-minute reservation also BACKFILLS,
# so it starts in minutes rather than sitting behind full-length jobs.
#
# It runs the real run_rl_phase.sh, so the guards, the container, the binds and env.sh are
# the actual ones -- only the trainer call is replaced by an import/config/paths check.
set -uo pipefail
export RLHEVO_STARTUP_ONLY=1
export RLHEVO_ENV=clusterb.env
source ${RLHEVO_REMOTE:?set RLHEVO_REMOTE}/cluster/clusterb.env
exec bash ${RLHEVO_REMOTE:?set RLHEVO_REMOTE}/verl_config/run_rl_phase.sh \
     "${1:?usage: smoke_startup.sbatch <prepared epoch rl dir>}"
