#!/bin/bash
#SBATCH -J rlhevo_fetchmodel
#SBATCH -o /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -e /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -t 01:30:00
#
# Fetch a SMALL Mistral-family model, so the whole loop can be exercised on a fast queue.
#
# WHY A SMALL MODEL AT ALL
#     Everything downstream of "load the weights" is model-agnostic: vLLM start-up, the agent
#     loop, the Lean harness, grading, `reward.py`, the checkpoint. None of it has ever run.
#     The real 119B policy can only be loaded on ClusterB (see `rl.clusters.clustera` for why),
#     and ClusterB's h100 partition is 24 nodes with a ~16 h wait even for a 20-minute job --
#     so "the real model" and "a fast turnaround" are mutually exclusive.
#
# WHY MIXTRAL SPECIFICALLY -- the closest stand-in for Leanstral
#     Leanstral is `model_type: mistral4` with `num_experts_per_tok: 4`: a Mistral-family
#     MIXTURE OF EXPERTS. Mixtral-8x7B is the same shape one size down -- Mistral family,
#     MoE routing, Mistral chat template -- so it exercises expert sharding in vLLM and FSDP
#     the way the real policy will. The dense alternatives (Mistral-7B, Ministral, Devstral,
#     `mistral3`) would leave every MoE path untested, and `mistral3` is multimodal besides.
#
#     verl registers NO ContinuousTokenBuilder family for `mixtral` any more than for
#     `mistral4`, so `agent_loop._continuous_token_builder` selects OUR override here for the
#     same reason it does in the real run -- the tokenisation path under test is the shipped
#     one. A Qwen model would take verl's own builder and leave that code untested.
#
#     THIS MODEL IS A TEST FIXTURE AND NOTHING ELSE. `config.yaml` still points `policy.path`
#     at Leanstral; the smoke selects this one through a SEPARATE overlay config, so nothing
#     that trains for real can pick it up by accident.
#
# Downloaded on a COMPUTE node: login nodes are not for pulling 14 GB, and compute nodes have
# outbound network (verified -- huggingface.co returns 200).
set -uo pipefail
set +u; module load hpc-apptainer; set -u
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")}/${RLHEVO_ENV:-clustera.env}"

DEST=${SMOKE_MODEL_DIR:-/work/PROJECT/USER/clustera/smoke_model}
REPO=${SMOKE_MODEL_REPO:-mistralai/Mixtral-8x7B-Instruct-v0.1}
mkdir -p "$DEST"
echo "[fetch] host=$(hostname) repo=$REPO dest=$DEST"

if [ -f "$DEST/config.json" ] && [ "$(ls "$DEST"/*.safetensors 2>/dev/null | wc -l)" -gt 0 ]; then
  echo "[fetch] already present: $(du -sh "$DEST" | cut -f1)"; exit 0
fi

$APPTAINER exec --bind /work --bind /scratch --bind /tmp \
  --env PYTHONPATH="$VERLENV" \
  "$CONTAINER" python3 - "$REPO" "$DEST" <<'PY'
import sys
from huggingface_hub import snapshot_download
repo, dest = sys.argv[1], sys.argv[2]
# Weights + tokenizer + config only. `consolidated.safetensors` is Mistral's single-file
# duplicate of the sharded weights; pulling it would double the download for nothing.
p = snapshot_download(
    repo_id=repo, local_dir=dest,
    allow_patterns=["*.safetensors", "*.json", "*.model", "*.txt"],
    ignore_patterns=["consolidated*", "*.pth", "*.bin"],
)
print("[fetch] ->", p)
PY
RC=$?
echo "[fetch] rc=$RC size=$(du -sh "$DEST" 2>/dev/null | cut -f1) shards=$(ls "$DEST"/*.safetensors 2>/dev/null | wc -l)"
exit $RC
