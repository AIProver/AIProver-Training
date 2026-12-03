#!/bin/bash
#SBATCH -p gh-dev
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -t 00:20:00
#SBATCH -J rlhevo_fp8chk
#SBATCH -A ALLOCATION_A
#SBATCH -o /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -e /scratch/PROJECT/USER/joblogs/%x_%j.err
#
# Settle the fp8 dequantization by inspection rather than by another 90-second model load:
# is the scale a multiplier or a divisor, did the conversion actually apply it, and is the
# fused-expert half order (gate first) what ended up on disk?
#
# Needs a compute node only because mmapping a 20 GB shard exceeds the login node's cgroup.
set -uo pipefail
set +u; module load hpc-apptainer; set -u
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")}/clustera.env"

ORIG=${ORIG:-/work/PROJECT/USER/clusterb/leanstral_training/model}
CONV=${CONV:-/work/PROJECT/USER/clustera/leanstral_hf_bf16}
PKG=/scratch/PROJECT/USER/rlhevo/leanstral_hf

echo "[fp8] host=$(hostname)"
$APPTAINER exec --bind "$ORIG":/orig:ro --bind "$CONV":/conv:ro --bind "$PKG":/pkg \
    "$CONTAINER" python3 /pkg/check_fp8_scale.py /orig /conv
echo "[fp8] scale check exit=$?"

# The remaining suspect after the scale and fusion order were proven correct: per-head layout
# inside q_b_proj / kv_b_proj. Same shapes, different ordering, silent if wrong.
$APPTAINER exec --bind "$ORIG":/orig:ro --bind "$PKG":/pkg \
    "$CONTAINER" python3 /pkg/check_head_layout.py /orig
echo "[fp8] head layout exit=$?"
