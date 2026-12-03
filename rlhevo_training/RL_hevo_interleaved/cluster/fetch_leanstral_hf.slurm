#!/bin/bash
#SBATCH -J rlhevo_fetchleanstral
#SBATCH -o /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -e /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -t 04:00:00
#
# Fetch the community HF/BF16 conversion of Leanstral that vLLM can actually serve.
#
# WHY, in one line: our own conversion declares `mistral4` / `Mistral4ForCausalLM`, which
# transformers implements and vLLM DOES NOT -- and verl's rollout is vLLM.
#
#   our conversion      mistral4  / Mistral4ForCausalLM     FSDP: yes    vLLM: NO
#   this one            mistral3  / Mistral3ForConditionalGeneration     both: yes
#
# Three failure modes were measured before concluding this, all on the real checkpoint:
#   * model_impl=transformers, eager  -> loads, then 16384x512 @ 4096x4096. `base_model_tp_
#     plan` for mistral4 has no ATTENTION entries, so MLA cannot shard (ClusterA, TP=8).
#   * model_impl=transformers, compiled -> "RuntimeError when making fake tensor call"
#     (ClusterB, TP=4).
#   * hf_overrides -> DeepseekV3ForCausalLM -> architecture accepted, then
#     KeyError 'layers.0.mlp.experts.down_proj': our experts are FUSED 3-D tensors, vLLM's
#     DeepSeek loader wants per-expert.
#
# Mistral's own repo publishes NO HF format (consolidated-* only, no config.json), so a
# community conversion is the only route. BF16 rather than the 64 GiB NVFP4 because NVFP4 is
# `nvfp4-pack-quantized` -- an INFERENCE quantisation. verl's quantised handling lives in the
# rollout worker; the FSDP actor needs real dtypes to produce gradients.
#
# TO SCRATCH, not /work: scratch has no quota and 2.2 PB free, while /work is a 1 TB quota at
# 64%. Training only ever happens on ClusterB, and /scratch is per-machine, so this is the
# right filesystem. It IS purge-eligible -- re-run this job if that happens.
set -uo pipefail
set +u; module load hpc-apptainer; set -u
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")}/${RLHEVO_ENV:-clusterb.env}"

DEST=${LEANSTRAL_HF_DIR:-/scratch/PROJECT/USER/leanstral_hf_bf16}
REPO=${LEANSTRAL_HF_REPO:-sahilchachra/Leanstral-1.5-119B-A6B-BF16}
mkdir -p "$DEST"
echo "[fetch] host=$(hostname) repo=$REPO dest=$DEST"
df -h /scratch | tail -1 | awk '{print "[fetch] scratch avail: "$4}'

have=$(ls "$DEST"/*.safetensors 2>/dev/null | wc -l)
if [ "$have" -ge 13 ]; then echo "[fetch] already have $have shards"; exit 0; fi

$APPTAINER exec --bind /scratch --bind /work --bind /tmp \
  --env PYTHONPATH="$VERLENV" "$CONTAINER" python3 -u - "$REPO" "$DEST" <<'PY'
import sys
from huggingface_hub import snapshot_download
repo, dest = sys.argv[1], sys.argv[2]
p = snapshot_download(repo_id=repo, local_dir=dest, max_workers=8,
                      allow_patterns=["*.safetensors", "*.json", "*.jinja", "*.model", "*.txt"])
print("[fetch] ->", p)
PY
RC=$?
echo "[fetch] rc=$RC size=$(du -sh "$DEST" 2>/dev/null | cut -f1) shards=$(ls "$DEST"/*.safetensors 2>/dev/null | wc -l)"
$APPTAINER exec --bind /scratch "$CONTAINER" python3 -c "
import json,sys
c=json.load(open('$DEST/config.json'))
print('[fetch] model_type   :', c.get('model_type'))
print('[fetch] architectures:', c.get('architectures'))
" 2>/dev/null
exit $RC
