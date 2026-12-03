#!/bin/bash
#SBATCH -p gh
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -t 03:00:00
#SBATCH -J rlhevo_convofficial
#SBATCH -A ALLOCATION_A
#SBATCH -o /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -e /scratch/PROJECT/USER/joblogs/%x_%j.err
#
# Convert with transformers' OWN script: src/transformers/models/mistral4/
# convert_mistral4_weight_to_hf.py. It ships in the GitHub repo but NOT in the installed wheel,
# which is why it took a search to find.
#
# It does everything my hand-rolled converter did, plus three things it did not:
#   * writes the processor AND tokenizer (so no hand-built tokenizer_config.json),
#   * fuses experts with a shared fp8 scale (max(w1_scale, w3_scale)) instead of dequantizing
#     each independently,
#   * knows that the TEXT tower needs no Q/K rope permutation (transformers' Mistral4 applies
#     interleaved rope via `rope_interleave: True`) while the VISION tower does.
#
# --output_format bf16 descales for training. fp8 is its default and is the right choice for
# serving, not for a backward pass.
set -uo pipefail
set +u; module load hpc-apptainer; set -u
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")}/clustera.env"

IN=${IN:-/work/PROJECT/USER/clusterb/leanstral_training/model}
OUT=${OUT:-/work/PROJECT/USER/clustera/leanstral_hf_official}
PKG=/scratch/PROJECT/USER/rlhevo/leanstral_hf

mkdir -p "$OUT"
echo "[official] host=$(hostname) in=$IN out=$OUT"
df -h /work/PROJECT/USER | tail -1

$APPTAINER exec --bind "$IN":/in:ro --bind "$OUT":/out --bind "$PKG":/pkg \
    --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 \
    "$CONTAINER" python3 /pkg/convert_mistral4_weight_to_hf.py /in /out --output_format bf16
RC=$?
echo "[official] convert exit=$RC"
ls -la "$OUT" | head -20
du -sh "$OUT"
exit $RC
