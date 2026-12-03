#!/bin/bash
#SBATCH -p gh
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -t 03:00:00
#SBATCH -J rlhevo_convfull
#SBATCH -A ALLOCATION_A
#SBATCH -o /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -e /scratch/PROJECT/USER/joblogs/%x_%j.err
#
# Two cheap questions, answered before an hour of Lustre I/O is spent on the full 238 GB:
#   1. Can transformers produce a TOKENIZER for this model at all? It ships `tekken.json`, not
#      an HF `tokenizer.json`. verl needs encode/decode AND apply_chat_template, and the token
#      invariant in rlhevo/tokens.py is defined against whatever this returns.
#   2. Does the weight path actually work end to end -- fp8 dequantization, the 128-expert
#      fused stacking, sharding, the index -- and does `from_pretrained` then load it with NO
#      missing and NO unexpected keys? Two layers proves all of that in ~2 minutes.
set -uo pipefail
set +u; module load hpc-apptainer; set -u
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")}/clustera.env"

MODEL=${MODEL:-/work/PROJECT/USER/clusterb/leanstral_training/model}
SMOKE=${OUT:-/work/PROJECT/USER/clustera/leanstral_hf_bf16}
PKG=/scratch/PROJECT/USER/rlhevo/leanstral_hf

mkdir -p "$SMOKE"   # restartable: existing shards are skipped
BIND=(--bind "$MODEL":/model:ro --bind "$SMOKE":/out --bind "$PKG":/pkg)
ENVS=(--env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1)

echo "[smoke] host=$(hostname) job=${SLURM_JOB_ID:-none}"

echo "[smoke] ===== 1. tokenizer"
$APPTAINER exec "${BIND[@]}" "${ENVS[@]}" "$CONTAINER" python3 /pkg/tokenizer_probe.py /model

echo "[smoke] ===== 2. convert ALL 36 layers (238 GiB)"
$APPTAINER exec "${BIND[@]}" "${ENVS[@]}" "$CONTAINER" \
    python3 /pkg/convert.py weights --model /model --out /out
echo "[smoke] convert exit=$?"
ls -la "$SMOKE" | head

echo "[smoke] ===== 3. load those 2 layers with transformers"
$APPTAINER exec "${BIND[@]}" "${ENVS[@]}" "$CONTAINER" python3 /pkg/load_probe.py /out
echo "[smoke] load exit=$?"
echo "[smoke] done"
