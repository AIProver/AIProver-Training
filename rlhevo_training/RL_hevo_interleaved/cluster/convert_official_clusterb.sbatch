#!/bin/bash
#SBATCH -p rtx-small
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -t 02:00:00
#SBATCH -J rlhevo_convoff
#SBATCH -A ALLOCATION_A
#SBATCH -o /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -e /scratch/PROJECT/USER/joblogs/%x_%j.err
#
# transformers' OWN converter, on a node with enough RAM to run it.
#
# WHY NOT CLUSTERA: the script accumulates `full_state_dict` and then does
# `model.load_state_dict(full_state_dict, assign=True); model.save_pretrained(...)`. It does not
# stream. In bf16 that is ~222 GB resident, and a ClusterA GH200 node has ~212 GB -- job 949042
# died with exit 137 (SIGKILL, OOM) after 5 minutes.
#
# rtx-small has 370 GB per node and idle capacity. `assign=True` means the model takes
# ownership of the state-dict tensors rather than copying them, so the peak stays near one copy.
# CPU-only work; the GPUs on this node are incidental.
#
# /work is shared between ClusterB and ClusterA, so the output is immediately visible to both.
set -uo pipefail

IN=${IN:-/work/PROJECT/USER/clusterb/leanstral_training/model}
OUT=${OUT:-/work/PROJECT/USER/clustera/leanstral_hf_official}
PKG=${PKG:-/work/PROJECT/USER/clustera/rlhevo_code/leanstral_hf}

mkdir -p "$OUT"
echo "[official] host=$(hostname) arch=$(uname -m)"
free -g | head -2
echo "[official] in=$IN"
echo "[official] out=$OUT"

source ~/lean_env/bin/activate
python3 -c "import torch, transformers; print('[official] torch', torch.__version__, 'transformers', transformers.__version__)"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

python3 "$PKG/convert_mistral4_weight_to_hf.py" "$IN" "$OUT" --output_format bf16
RC=$?
echo "[official] convert exit=$RC"
ls -la "$OUT" | head -25
du -sh "$OUT" 2>/dev/null
exit $RC
