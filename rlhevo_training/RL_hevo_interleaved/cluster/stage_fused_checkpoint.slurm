#!/bin/bash
#SBATCH -J rlhevo_fused
#SBATCH -o /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -e /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -p gh
#SBATCH -A ALLOCATION_A
#SBATCH -N 1
#SBATCH -t 01:30:00
#
# THE FUSED CHECKPOINT ON SHARED /work -- transformers' NATIVE MoE layout.
#
# The per-expert checkpoint exists because vLLM's loader needs that layout. It turns out vLLM
# never needs to read the checkpoint at all: verl's `rollout.yaml` DEFAULTS to
# `load_format: dummy`, and `vllm_async_server.py:159` only overrides that outside HYBRID
# mode. In hybrid (colocated) mode the engine starts on random weights and receives the real
# ones from the actor through the `update_weights` sync that already runs at init.
#
# So the on-disk layout only has to satisfy TRANSFORMERS, and its native layout is FUSED.
# Handing it the per-expert form instead makes it re-pack 128 experts per layer on every
# load -- the MoE is ~116B of the 119B parameters, so that is ~232 GB of extra host memory
# PER RANK:
#
#     per-expert + re-pack   ~454 GB/rank ->  4 ranks/node = 1816 GB   OOM on a 1007 GB node
#     fused, no re-pack      ~223 GB/rank ->  4 ranks/node =  892 GB   fits
#                                             2 ranks/node =  446 GB   comfortable
#
# That single wrong setting (`load_format: safetensors`) is what forced the unpack, which
# forced the re-pack, which is why four separate topologies were tried this afternoon.
set -uo pipefail
set +u; module load hpc-apptainer; set -u
source /scratch/PROJECT/USER/rlhevo/cluster/clustera.env

SRC=${SRC:-/scratch/PROJECT/USER/leanstral_hf_bf16}
DST=${DST:-/work/PROJECT/USER/leanstral_hf_fused}

echo "[fused] $SRC -> $DST"
mkdir -p "$DST"
rsync -a --info=progress2 "$SRC"/ "$DST"/ || exit 1

"$APPTAINER" exec --bind /scratch --bind /work --bind /tmp --env PYTHONPATH="$VERLENV" \
  "$CONTAINER" python3 - "$DST" <<'PY'
import json, sys
from pathlib import Path
d = Path(sys.argv[1])
cfg = json.loads((d / "config.json").read_text())
tc = cfg["text_config"] if "text_config" in cfg else cfg

# The routing scheme, for the same reason as the unpacked build: transformers hardcodes it and
# omits it from config, while anything reading the config needs it stated.
tc.setdefault("topk_method", "noaux_tc")
tc.setdefault("scoring_func", "sigmoid")
# Duplicated for train_sam/sam/model.py:37, which reads `config.hidden_size` on a composite
# config that keeps it under text_config. Verified inert for vLLM (job 954000).
cfg["hidden_size"] = tc["hidden_size"]
(d / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

wm = json.loads((d / "model.safetensors.index.json").read_text())["weight_map"]
packed = [k for k in wm if k.endswith(("experts.gate_up_proj", "experts.down_proj"))]
per_expert = [k for k in wm if ".mlp.experts." in k and k not in packed]
print(f"[fused] arch          {cfg.get('architectures')}")
print(f"[fused] topk/scoring  {tc.get('topk_method')} / {tc.get('scoring_func')}")
print(f"[fused] hidden_size   {cfg.get('hidden_size')}")
print(f"[fused] packed expert tensors {len(packed)} (want 72)   per-expert {len(per_expert)} (want 0)")
PY
echo "[fused] exit=$?"
du -sh "$DST"
