#!/bin/bash
#SBATCH -J rlhevo_tfload
#SBATCH -o /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -e /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -p gh
#SBATCH -A ALLOCATION_A
#SBATCH -N 1
#SBATCH -t 00:30:00
#
# CAN *TRANSFORMERS* LOAD THE UNPACKED CHECKPOINT? -- the half that was never tested.
#
# vLLM was validated (job 953603) and transformers was not, because nothing loaded it with
# transformers until the trainer did, inside a reservation. It failed there (job 3450012):
#
#     Error: MergeModulelist on tensors destined for
#            model.language_model.layers.35.mlp.experts.gate_up_proj. Ckpt contains: 2
#     model.language_model.layers.{2...35}.mlp.experts.gate_up_proj | MISSING
#     RuntimeError: We encountered some issues during automatic conversion of the weights
#
# transformers RE-PACKS per-expert tensors on load, shard by shard, so a layer whose 128
# experts straddle a shard boundary merges only the few that happen to be in the shard.
#
# Reproduced here on the tiny model by forcing a shard size small enough to split a layer,
# which is what makes this a real regression test rather than a demonstration that the fixed
# version happens to work.
set -uo pipefail
set +u; module load hpc-apptainer; set -u
source /scratch/PROJECT/USER/rlhevo/cluster/clustera.env

SRC=${SRC:-/work/PROJECT/USER/leanstral_tiny}
BIND=(--bind /scratch --bind /work --bind /tmp)
RUN=("$APPTAINER" exec "${BIND[@]}" --bind "$VERLENV":/verlenv --env PYTHONPATH=/verlenv
     --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 "$CONTAINER")

# Re-shard the tiny model at 8 MB so a layer's experts CANNOT fit in one shard.
SPLIT=/tmp/tiny_split
"${RUN[@]}" python3 -u - "$SRC" "$SPLIT" <<'PY'
import json, os, shutil, sys
from pathlib import Path
import torch
from safetensors import safe_open
from safetensors.torch import save_file

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
shutil.rmtree(dst, ignore_errors=True); dst.mkdir(parents=True)
LIMIT = 8 * 1024**2                       # tiny on purpose: forces mid-layer splits

tensors = {}
with safe_open(str(src / "model.safetensors"), framework="pt", device="cpu") as f:
    for k in f.keys():
        tensors[k] = f.get_tensor(k)

wm, buf, n, nbytes = {}, {}, 0, 0
def flush():
    global buf, n, nbytes
    if not buf: return
    n += 1
    name = f"model-{n:05d}.safetensors"
    save_file(buf, str(dst / name), metadata={"format": "pt"})
    for k in buf: wm[k] = name
    buf, nbytes = {}, 0

for k, t in tensors.items():             # naive byte-threshold split -- the OLD behaviour
    buf[k] = t; nbytes += t.numel() * t.element_size()
    if nbytes >= LIMIT: flush()
flush()
(dst / "model.safetensors.index.json").write_text(json.dumps(
    {"metadata": {"total_size": sum(t.numel()*t.element_size() for t in tensors.values())},
     "weight_map": wm}, indent=2))
for f in ("config.json","tekken.json","params.json","chat_template.jinja","preprocessor_config.json"):
    if (src / f).is_file(): shutil.copy2(src / f, dst / f)
print(f"[tf] split into {n} shards at {LIMIT//2**20} MiB -- experts WILL straddle boundaries")
PY

echo
echo "########## A. byte-split shards -- transformers must FAIL ##########"
"${RUN[@]}" python3 -u -c "
import torch, transformers as tf
from transformers import AutoConfig
cfg = AutoConfig.from_pretrained('$SPLIT')
try:
    m = getattr(tf, cfg.architectures[0]).from_pretrained('$SPLIT', dtype=torch.bfloat16)
    print('[tf] LOADED (unexpected for a split checkpoint)')
except Exception as e:
    print(f'[tf] failed as expected: {type(e).__name__}: {str(e)[:140]}')
    raise SystemExit(7)
"
split_rc=$?
echo "exit=$split_rc"

echo
echo "########## B. the real layer-aligned checkpoint -- transformers must LOAD ##########"
"${RUN[@]}" python3 -u -c "
import torch, transformers as tf
from transformers import AutoConfig
cfg = AutoConfig.from_pretrained('$SRC')
m = getattr(tf, cfg.architectures[0]).from_pretrained('$SRC', dtype=torch.bfloat16)
n = sum(p.numel() for p in m.parameters())
print(f'[tf] transformers loaded the checkpoint: {n:,} params')
ids = torch.randint(0, 2048, (1, 8))
with torch.no_grad(): out = m(input_ids=ids)
print('[tf] forward ok, logits', tuple(out.logits.shape))
print('[tf] RESULT: transformers can load this layout')
"
good_rc=$?
echo "exit=$good_rc"

echo
echo "########## verdict ##########"
if [ "$split_rc" -eq 7 ] && [ "$good_rc" -eq 0 ]; then
  echo "PASS: byte-split fails, layer-aligned loads -- the regression is captured"; exit 0
fi
echo "FAIL: split_rc=$split_rc (want 7), good_rc=$good_rc (want 0)"; exit 1
