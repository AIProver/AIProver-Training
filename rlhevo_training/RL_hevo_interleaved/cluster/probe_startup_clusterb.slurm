#!/bin/bash
#SBATCH -J rlhevo_probe1h
#SBATCH -o /scratch/PROJECT/USER/rlhevo_run/epoch_02/rl/probe_%j.out
#SBATCH -e /scratch/PROJECT/USER/rlhevo_run/epoch_02/rl/probe_%j.out
#SBATCH -p h100
#SBATCH -A ALLOCATION_A
#SBATCH -N 4
#SBATCH --ntasks-per-node=1
#SBATCH -t 01:00:00
#
# A ONE-HOUR DEBUG RESERVATION, run OUTSIDE the driver.
#
# The h100 partition is saturated (22 of 24 allocated) and a 24 h 4-node request sits behind
# every PENDING job with no estimated start. A ONE-HOUR request BACKFILLS -- SLURM will slot
# it into a gap that the long job cannot fit. Everything still unproven happens in the first
# fifteen minutes:
#
#     ~8 min   weights load               (proven once, job 3450637)
#     ~3 min   vLLM rollout server wakes  <- where 3450637 died: cumem_allocator OOM
#     then     rollouts begin
#
# So an hour is enough to answer the open question and, if it is wrong, to be wrong CHEAPLY
# and iterate -- instead of discovering it after a multi-hour queue and losing the whole
# allocation. The 24 h job goes in only once this comes back clean.
#
# It reuses the run directory the driver already staged, so it exercises exactly the artifacts
# the real run will use. It is deliberately NOT launched through `rl.launch`: the chain guard
# would read "advanced no step" as a failure and burn an epoch, when the wall is expected.
set -uo pipefail
exec bash /scratch/PROJECT/USER/rlhevo/verl_config/run_rl_phase.sh \
     /scratch/PROJECT/USER/rlhevo_run/epoch_02/rl
