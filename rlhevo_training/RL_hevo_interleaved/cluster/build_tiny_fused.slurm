#!/bin/bash
#SBATCH -J rlhevo_tinyfuse
#SBATCH -o /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -e /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -p gh-dev
#SBATCH -A ALLOCATION_A
#SBATCH -N 1
#SBATCH -t 00:20:00
#
# A FUSED tiny checkpoint, so the production configuration can be rehearsed on the dev queue.
#
# Production now uses the fused layout with `rollout.load_format: dummy` -- vLLM starts on
# random weights and is handed the real ones by the actor. That is verl's own default for
# hybrid mode, but it has never run here, and its failure mode is the worst kind: a sync that
# silently does nothing leaves the engine generating from NOISE, which scores exactly like a
# bad policy. Rehearsing it on a 0.5 GB model costs a dev slot instead of an h100 reservation.
set -uo pipefail
set +u; module load hpc-apptainer; set -u
source /scratch/PROJECT/USER/rlhevo/cluster/clustera.env

SRC=${SRC:-/work/PROJECT/USER/leanstral_tiny}
DST=${DST:-/work/PROJECT/USER/leanstral_tiny_fused}
BIND=(--bind /scratch --bind /work --bind /tmp)
RUN=("$APPTAINER" exec "${BIND[@]}" --bind "$VERLENV":/verlenv --env PYTHONPATH=/verlenv "$CONTAINER")

"${RUN[@]}" python3 -u - "$SRC" "$DST" <<'PY'
import json, shutil, sys
from pathlib import Path
import torch
from safetensors import safe_open
from safetensors.torch import save_file

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
shutil.rmtree(dst, ignore_errors=True); dst.mkdir(parents=True)
cfg = json.loads((src / "config.json").read_text())
t = cfg["text_config"]; E, L = t["n_routed_experts"], t["num_hidden_layers"]

s = {}
with safe_open(str(src / "model.safetensors"), framework="pt", device="cpu") as f:
    for k in f.keys():
        s[k] = f.get_tensor(k)

out = {k: v for k, v in s.items() if ".mlp.experts." not in k}
P = "model.language_model"
for i in range(L):
    g = torch.stack([s[f"{P}.layers.{i}.mlp.experts.{e}.gate_proj.weight"] for e in range(E)])
    u = torch.stack([s[f"{P}.layers.{i}.mlp.experts.{e}.up_proj.weight"]   for e in range(E)])
    d = torch.stack([s[f"{P}.layers.{i}.mlp.experts.{e}.down_proj.weight"] for e in range(E)])
    out[f"{P}.layers.{i}.mlp.experts.gate_up_proj"] = torch.cat([g, u], dim=1).contiguous()
    out[f"{P}.layers.{i}.mlp.experts.down_proj"]    = d.contiguous()

save_file(out, str(dst / "model.safetensors"), metadata={"format": "pt"})
(dst / "model.safetensors.index.json").write_text(json.dumps(
    {"metadata": {"total_size": sum(v.numel()*v.element_size() for v in out.values())},
     "weight_map": {k: "model.safetensors" for k in out}}, indent=2))
for f in ("config.json", "tekken.json", "params.json", "chat_template.jinja",
          "preprocessor_config.json"):
    if (src / f).is_file():
        shutil.copy2(src / f, dst / f)
print(f"[tf] fused: {len(s)} tensors -> {len(out)}  (72-style packing, {L} layers x {E} experts)")
PY
echo "[tf] exit=$?"; du -sh "$DST"
