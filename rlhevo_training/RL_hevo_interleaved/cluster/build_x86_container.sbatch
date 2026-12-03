#!/bin/bash
#SBATCH -J rlhevo_x86ctr
#SBATCH -o /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -e /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -p spr
#SBATCH -A ALLOCATION_A
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 03:00:00
#
# Build the x86_64 vLLM container ClusterB needs. ClusterA's is aarch64 and CANNOT be copied:
# `uname -m` is x86_64 here and aarch64 there, and that covers the .sif, the verlenv overlay
# and every compiled wheel inside them.
#
# WHY THIS BLOCKS THE RL PHASE ENTIRELY: cluster/install_verl.slurm installs verl into an
# OVERLAY resolved against a container's own site-packages, pruning anything the container
# already provides. With no x86 container there is nothing to resolve against, so there is no
# x86 verl -- and the trainer cannot start.
#
# `spr` (CPU) not `h100`: this is a download and an unpack. Spending a GPU node on it would
# queue longer and burn SUs for nothing.
set -euo pipefail

OUT=/scratch/PROJECT/USER/containers
mkdir -p "$OUT"
# Node-local: apptainer's build cache is many GB of layer tarballs and Lustre handles that
# badly. $SCRATCH would work but /tmp is faster and the cache is disposable.
export APPTAINER_CACHEDIR=/tmp/apptainer_cache
export APPTAINER_TMPDIR=/tmp/apptainer_tmp
mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"

set +u; module load hpc-apptainer; set -u
echo "[x86ctr] host=$(hostname) arch=$(uname -m)"
[ "$(uname -m)" = "x86_64" ] || { echo "FATAL: not x86_64"; exit 1; }

# Pin the version to ClusterA's, so the two sides of the project run the same vLLM and any
# behavioural difference is the ARCH and not the release.
TAG=v0.27.1
SIF="$OUT/vllm-x86_64-$TAG.sif"

if [ -f "$SIF" ]; then echo "[x86ctr] already built: $SIF"; else
  echo "[x86ctr] building $SIF from docker://vllm/vllm-openai:$TAG"
  apptainer build "$SIF" "docker://vllm/vllm-openai:$TAG"
fi

echo "[x86ctr] === verifying the toolchain the overlay will be resolved against"
apptainer exec "$SIF" python3 -c "
import torch, vllm, transformers, sys
print('  python      ', sys.version.split()[0])
print('  torch       ', torch.__version__)
print('  cuda        ', torch.version.cuda)
print('  vllm        ', vllm.__version__)
print('  transformers', transformers.__version__)
import transformers.models.mistral4 as m
print('  mistral4    ', 'PRESENT')
"
ls -la "$SIF"
echo "[x86ctr] OK. Next: install_verl.slurm with CONTAINER=$SIF"
