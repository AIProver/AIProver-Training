#!/bin/bash
#SBATCH -J rlhevo_fetchtest
#SBATCH -o /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -e /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -p gh
#SBATCH -A ALLOCATION_A
#SBATCH -N 4
#SBATCH --ntasks-per-node=1
#SBATCH -t 01:00:00
#
# Download the community HF/BF16 Leanstral AND immediately test whether vLLM serves it --
# in ONE job, because the two halves live on different machines otherwise.
#
#   ClusterB has the h100s but a ~10.5 h queue for even a 30-minute test.
#   ClusterA's `gh` starts in minutes but cannot see ClusterB's /scratch (per-machine).
#
# So: fetch onto ClusterA scratch (4.6 PB free, no quota) and test on the spot. If it passes we
# stage to ClusterB for the real run; if it fails we have lost minutes, not a reservation.
#
# WHAT IS BEING TESTED, precisely: our own conversion declares `mistral4`, which vLLM does
# not implement. This one wraps a `deepseek_v3` text backbone in
# `Mistral3ForConditionalGeneration` -- BOTH of which vLLM implements natively, with proper
# MLA sharding. Four measured failures led here; this is the first candidate that others
# actually serve.
set -uo pipefail
set +u; module load hpc-apptainer; set -u
source /scratch/PROJECT/USER/rlhevo/cluster/clustera.env

DEST=/scratch/PROJECT/USER/leanstral_hf_bf16
REPO=sahilchachra/Leanstral-1.5-119B-A6B-BF16
mkdir -p "$DEST"
echo "[ft] host=$(hostname) dest=$DEST"

BIND=(--bind /scratch --bind /work --bind /tmp)
DL=("$APPTAINER" exec "${BIND[@]}" --env PYTHONPATH="$VERLENV" "$CONTAINER")

if [ "$(ls "$DEST"/*.safetensors 2>/dev/null | wc -l)" -lt 13 ]; then
  echo "[ft] === downloading ==="
  "${DL[@]}" python3 -u - "$REPO" "$DEST" <<'PY'
import sys
from huggingface_hub import snapshot_download
print(snapshot_download(repo_id=sys.argv[1], local_dir=sys.argv[2], max_workers=8,
      allow_patterns=["*.safetensors","*.json","*.jinja","*.model","*.txt"]))
PY
fi
echo "[ft] downloaded: $(du -sh "$DEST" | cut -f1), $(ls "$DEST"/*.safetensors | wc -l) shards"

echo "[ft] === ray across $SLURM_JOB_NUM_NODES nodes ==="
mapfile -t NODES < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
HEAD=${NODES[0]}
HEAD_IP=$(srun --nodes=1 --ntasks=1 -w "$HEAD" hostname -I | awk '{print $1; exit}')
RUN=("$APPTAINER" exec --nv "${BIND[@]}" --bind "$VERLENV":/verlenv --bind "${RAYENV:-$VERLENV}":/rayenv
     --env PYTHONPATH=/verlenv:/rayenv --env VLLM_CACHE_ROOT=/tmp/vllmcache "$CONTAINER")
srun --nodes=1 --ntasks=1 -w "$HEAD" "${RUN[@]}" python3 -m ray.scripts.scripts start \
  --head --node-ip-address="$HEAD_IP" --port=6379 --num-gpus=1 --num-cpus=32 --block &
for _ in $(seq 1 60); do timeout 2 bash -c "</dev/tcp/$HEAD_IP/6379" 2>/dev/null && break; sleep 2; done
for n in "${NODES[@]:1}"; do
  srun --nodes=1 --ntasks=1 -w "$n" "${RUN[@]}" python3 -m ray.scripts.scripts start \
    --address="$HEAD_IP:6379" --num-gpus=1 --num-cpus=32 --block &
done
sleep 30

echo "[ft] === loading in vLLM: TP=4, native architecture ==="
"${RUN[@]}" python3 -u -c "
import os, time
os.environ['RAY_ADDRESS'] = '$HEAD_IP:6379'
from vllm import LLM, SamplingParams
t0=time.time()
# `tokenizer_mode='mistral'` IS NOT OPTIONAL HERE, and the published recipe says so.
#     The checkpoint declares `Mistral3ForConditionalGeneration`, so vLLM goes looking for an
#     image processor and dies with
#         OSError: Can't load image processor ... containing a preprocessor_config.json
#     That repo ships no such file -- its metadata is `params.json` + `tekken.json`, i.e.
#     MISTRAL-NATIVE. `tokenizer_mode='mistral'` reads those instead of the HF multimodal
#     machinery, which is exactly what the upstream `vllm serve` recipe passes.
llm = LLM(model='$DEST', tensor_parallel_size=4, distributed_executor_backend='ray',
          max_model_len=8192, gpu_memory_utilization=0.85,
          tokenizer_mode='mistral',
          # NO IMAGES, EVER. The checkpoint is a multimodal wrapper, so vLLM runs a dummy
          # '[IMG]' probe during profiling and fails:
          #   ValueError: Mismatch in `image` token count between text and `input_ids`
          # This loop sends Lean problems, never pixels. verl exposes the same knob as
          # `rollout.limit_images` -> engine_kwargs['limit_mm_per_prompt'].
          limit_mm_per_prompt={'image': 0},
          trust_remote_code=True, enforce_eager=True)
print(f'[ft] MODEL LOADED in {time.time()-t0:.0f}s')
o = llm.generate(['Write a Lean 4 theorem stating that addition on naturals is commutative:'],
                 SamplingParams(temperature=0.0, max_tokens=64))
print('[ft] GENERATED:', repr(o[0].outputs[0].text[:250]))
print('[ft] SUCCESS -- vLLM serves this checkpoint')
" 2>&1 | grep -vE "^INFO|gocryptfs|Triton|^W[0-9]"
RC=$?
echo "[ft] exit=$RC"
exit $RC
