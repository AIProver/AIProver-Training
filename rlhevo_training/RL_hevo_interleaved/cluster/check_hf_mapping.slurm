#!/bin/bash
#SBATCH -p gh-dev
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -t 00:30:00
#SBATCH -J rlhevo_hfmap
#SBATCH -A ALLOCATION_A
#SBATCH -o /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -e /scratch/PROJECT/USER/joblogs/%x_%j.err
#
# Can transformers represent Leanstral? Structure only -- no GPU, no weights loaded, header
# reads only, so this costs ~2 minutes and settles the question the whole RL half rests on.
#
# It reads safetensors HEADERS for shapes (safe_open + get_slice().get_shape() never pulls the
# tensor data off Lustre) and instantiates DeepseekV3ForCausalLM on the META device, so 119B
# parameters are allocated as metadata and nothing touches HBM.
#
# What a PASS means: the architecture, the 128-expert MoE, the MLA ranks and the head split
# are all correct. What it does NOT mean: that the maths agrees -- params.json asks for a
# `llama_4_scaling` RoPE that DeepseekV3 does not implement. Only logit parity against the
# live vLLM server can settle that, and that is the next job, not this one.
set -uo pipefail
set +u; module load hpc-apptainer; set -u
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")}/clustera.env"

MODEL=${MODEL:-/work/PROJECT/USER/clusterb/leanstral_training/model}
PKG=/scratch/PROJECT/USER/rlhevo/leanstral_hf

echo "[hfmap] host=$(hostname) job=${SLURM_JOB_ID:-none}"
echo "[hfmap] model=$MODEL"

for TF in container verlenv; do
  echo "[hfmap] ============================================================"
  echo "[hfmap] transformers from: $TF"
  BIND=(--bind "$MODEL":/model --bind "$PKG":/pkg)
  ENVS=()
  if [ "$TF" = verlenv ]; then
    BIND+=(--bind "$VERLENV":/verlenv)
    ENVS+=(--env PYTHONPATH=/verlenv)
  fi
  $APPTAINER exec "${BIND[@]}" "${ENVS[@]}" "$CONTAINER" python3 -c "
import transformers, importlib.util
print('  transformers', transformers.__version__)
print('  deepseek_v3 available:', importlib.util.find_spec('transformers.models.deepseek_v3') is not None)
"
  # The model dir is read-only to us in spirit; write the probe config to /pkg instead.
  $APPTAINER exec "${BIND[@]}" "${ENVS[@]}" "$CONTAINER" \
      python3 /pkg/convert.py shapes --model /model
  echo "[hfmap] exit=$?"
done
echo "[hfmap] done"
