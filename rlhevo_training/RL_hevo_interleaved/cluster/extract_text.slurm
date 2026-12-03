#!/bin/bash
#SBATCH -p gh-dev
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -t 01:00:00
#SBATCH -J rlhevo_textonly
#SBATCH -A ALLOCATION_A
#SBATCH -o /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -e /scratch/PROJECT/USER/joblogs/%x_%j.err
#
# Strip the vision tower off the official conversion, so verl's AutoModelForCausalLM can load
# it and the pipeline deals only with text -> text. A pure rename + copy, streamed one shard at
# a time, so it runs on any node (unlike the official converter, which needs 370 GB).
set -uo pipefail
set +u; module load hpc-apptainer; set -u
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")}/clustera.env"

SRC=${SRC:-/work/PROJECT/USER/clustera/leanstral_hf_official}
# /work is at 878/1024 GB (86%) with three 222 GB checkpoints already on it, so this goes to
# /scratch, which has no quota. NOTE: HPC purges /scratch after a period of inactivity -- move
# this to /work once the obsolete `leanstral_hf_bf16` (my superseded conversion) is deleted.
DST=${DST:-/scratch/PROJECT/USER/leanstral_hf_text}
PKG=/scratch/PROJECT/USER/rlhevo/leanstral_hf

mkdir -p "$DST"
echo "[text] host=$(hostname) src=$SRC dst=$DST"
df -h /work/PROJECT/USER | tail -1

$APPTAINER exec --bind "$SRC":/src:ro --bind "$DST":/dst --bind "$PKG":/pkg \
    "$CONTAINER" python3 /pkg/extract_text_only.py /src /dst
RC=$?
echo "[text] extract exit=$RC"
ls -la "$DST" | head -20
du -sh "$DST"
exit $RC
