#!/bin/bash
#SBATCH -J stage_ckpt
#SBATCH -o /scratch/PROJECT/USER/joblogs/stage_ckpt.%j.out
#SBATCH -e /scratch/PROJECT/USER/joblogs/stage_ckpt.%j.out
#SBATCH -p gh-dev
#SBATCH -A ALLOCATION_A
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 02:00:00
#
# Stage the trainable checkpoint from ClusterA's LOCAL /scratch onto SHARED /work.
#
# WHY THIS EXISTS: the RL phase trains on ClusterB, which cannot see ClusterA's /scratch.
# /work (storage) is the only filesystem both mount. 222 GB is far too much I/O for a
# login node -- HPC kills those -- so it runs as a job.
#
# `rsync` and not `cp`: it is resumable. A 222 GB copy that dies at 90% should not restart
# from zero, and this job may well outlive its own time limit on a busy Lustre.
set -euo pipefail

SRC=/scratch/PROJECT/USER/leanstral_hf_text
DST=/work/PROJECT/USER/clustera/leanstral_hf_text

echo "[stage] $(date) $SRC -> $DST"
df -h /work | tail -1
lfs quota -h -u USER /work | tail -3

mkdir -p "$DST"
# --partial keeps a half-written shard for the next attempt; -c would re-read 222 GB and is
# not worth it when the size+mtime check already catches a truncated transfer.
rsync -a --partial --info=progress2 "$SRC"/ "$DST"/

echo "[stage] verifying"
n_src=$(ls "$SRC"/*.safetensors | wc -l)
n_dst=$(ls "$DST"/*.safetensors | wc -l)
echo "  shards: src=$n_src dst=$n_dst"
[ "$n_src" = "$n_dst" ] || { echo "FATAL: shard count differs"; exit 1; }

# Byte-exact size comparison per file. A short shard loads without error and produces
# garbage logits, so this is the check that matters.
fail=0
for f in "$SRC"/*; do
  b=$(basename "$f")
  s=$(stat -c %s "$f"); d=$(stat -c %s "$DST/$b" 2>/dev/null || echo -1)
  [ "$s" = "$d" ] || { echo "  MISMATCH $b: src=$s dst=$d"; fail=1; }
done
[ "$fail" = 0 ] || { echo "FATAL: size mismatch"; exit 1; }

echo "[stage] OK $(date)"
du -sh "$DST"
lfs quota -h -u USER /work | tail -3
