#!/bin/bash
#SBATCH -J rlhevo_trainable
#SBATCH -o /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -e /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -p gh-dev
#SBATCH -A ALLOCATION_A
#SBATCH -N 1
#SBATCH -t 00:25:00
#
# Can the FSDP ACTOR use this checkpoint? -- asked WITHOUT loading 238 GB.
#
# The rollout test answers whether vLLM serves it. This answers the other half, which is a
# different code path entirely: verl's `_build_module` calls
# `get_hf_auto_model_class(hf_config).from_pretrained(...)` under a meta-device init context.
# Everything that decides SUCCESS OR FAILURE there -- does the config resolve, which auto
# class is chosen, does the architecture instantiate, do the LoRA targets match any module --
# happens before a single weight is read. So it runs on one node in seconds.
#
# WHY IT MATTERS: swapping the checkpoint to fix the rollout would otherwise be discovered to
# break training ~10 minutes into a ClusterB reservation.
set -uo pipefail
set +u; module load hpc-apptainer; set -u
source /scratch/PROJECT/USER/rlhevo/cluster/clustera.env
MODEL=${CHECK_MODEL:-/scratch/PROJECT/USER/leanstral_hf_bf16}
echo "[trainable] model=$MODEL"
$APPTAINER exec --bind /scratch --bind /work --bind /tmp \
  --env PYTHONPATH="$VERLENV:/scratch/PROJECT/USER/rlhevo" \
  --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 \
  "$CONTAINER" python3 -u - "$MODEL" <<'PY' 2>&1 | grep -vE "^INFO|gocryptfs|Triton|^W[0-9]"
import sys, re, torch
from transformers import AutoConfig
from accelerate import init_empty_weights
path = sys.argv[1]
bad = 0
def chk(ok, label, detail=""):
    global bad
    bad += 0 if ok else 1
    print(f"  {'OK  ' if ok else 'FAIL'} {label:38s} {detail}", flush=True)

cfg = AutoConfig.from_pretrained(path, trust_remote_code=True)
chk(True, "config resolves", f"{cfg.model_type} / {getattr(cfg,'architectures',None)}")

# verl picks the auto class exactly this way.
from verl.utils.model import get_hf_auto_model_class
auto = get_hf_auto_model_class(hf_config=cfg)
chk(auto is not None, "verl picks an auto class", getattr(auto, "__name__", str(auto)))

# Build the graph on meta -- no weights, no RAM. This is where an unsupported architecture
# or a missing module raises.
try:
    with init_empty_weights():
        model = auto.from_config(cfg, trust_remote_code=True)
    n = sum(1 for _ in model.named_parameters())
    chk(True, "architecture instantiates (meta)", f"{n} parameter tensors")
except Exception as e:
    chk(False, "architecture instantiates (meta)", f"{type(e).__name__}: {str(e)[:110]}")
    raise SystemExit(1)

# And do the LoRA targets actually hit anything? A regex matching nothing trains nothing,
# silently -- it does not raise.
import yaml
pat = yaml.safe_load(open("/scratch/PROJECT/USER/rlhevo/config.yaml"))["policy"]["lora"]["target_modules"]
names = [n for n, _ in model.named_modules()]
hit = [n for n in names if re.fullmatch(pat, n)]
vis = [n for n in hit if "vision" in n]
chk(len(hit) > 0, "LoRA regex matches modules", f"{len(hit)} matched of {len(names)}")
chk(not vis, "LoRA excludes the vision tower", f"{len(vis)} vision modules matched")
print(f"[trainable] failures: {bad}")
raise SystemExit(1 if bad else 0)
PY
echo "[trainable] exit=$?"
