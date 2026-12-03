#!/bin/bash
#SBATCH -J rlhevo_vstartup
#SBATCH -o /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -e /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -p gh-dev
#SBATCH -A ALLOCATION_A
#SBATCH -N 4
#SBATCH --ntasks-per-node=1
#SBATCH -t 00:25:00
#
# Exercise the MULTI-NODE startup path on ClusterA, and nothing else.
#
# WHY: `trainer.nnodes: 4` has never run. The part that is genuinely new is not verl -- it
# sizes its own resource pool and shards the policy itself -- but the Ray cluster underneath
# it, because `ray.init()` alone would start a private single-node instance on the batch node
# and verl would then ask it for GPUs on machines it cannot see.
#
# So this runs the REAL run_rl_phase.sh with RLHEVO_STARTUP_ONLY=1: the same guards, the same
# container, the same binds, the same Ray bring-up -- and stops before the trainer, reporting
# what Ray actually assembled. A 25-minute reservation on gh-dev backfills in minutes.
set -uo pipefail
export RLHEVO_STARTUP_ONLY=1
export RLHEVO_ENV=clustera.env
source /scratch/PROJECT/USER/rlhevo/cluster/clustera.env
exec bash /scratch/PROJECT/USER/rlhevo/verl_config/run_rl_phase.sh \
     /scratch/PROJECT/USER/rlhevo_run/epoch_00/rl
