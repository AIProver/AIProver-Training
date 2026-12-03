#!/bin/bash
#SBATCH -J rlhevo_native
#SBATCH -o /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -e /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -p gh
#SBATCH -A ALLOCATION_A
#SBATCH -N 4
#SBATCH --ntasks-per-node=1
#SBATCH -t 00:50:00
#
# THE DECISIVE TEST: vLLM's NATIVE path on the UNPACKED checkpoint.
#
# Everything before this failed for one of two reasons, both measured:
#   952909  native path, packed weights -> KeyError: layers.0.mlp.experts.down_proj
#   952944  transformers backend        -> loads, then no MLA and a 320-vs-decompressed
#                                          shape error in profile_run
# `unpack_experts.slurm` (952970) removed the first cause: 13,824 per-expert tensors, 0
# packed left. If the native path now loads AND generates, the serving half is solved and
# the MLA cache -- hence the 1M context -- is real.
#
# WHAT TO READ IN THE LOG, in order:
#   "Using FLASH_ATTN_MLA"     the MLA backend was selected (contrast: bare FLASH_ATTN)
#   "GPU KV cache size: N"     the ONLY honest input to any context-length claim
#   "[nat] sample:"            it actually generates Lean, i.e. the unpack was not transposed
#
# NOTE ON EXTRAPOLATION: 4 ClusterA nodes = 4 GH200 = 4 GPUs, so the weights are 56 GiB/GPU here.
# ClusterB gives 4 nodes x 4 H100 = 16 GPUs, i.e. ~14 GiB/GPU, leaving far more room for KV.
# ClusterA's cache number is a FLOOR for ClusterB, not an estimate of it.
set -uo pipefail
set +u; module load hpc-apptainer; set -u
source /scratch/PROJECT/USER/rlhevo/cluster/clustera.env

DEST=/scratch/PROJECT/USER/leanstral_hf_bf16_unpacked
BIND=(--bind /scratch --bind /work --bind /tmp)

mapfile -t NODES < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
HEAD=${NODES[0]}
HEAD_IP=$(srun --nodes=1 --ntasks=1 -w "$HEAD" hostname -I | awk '{print $1; exit}')
RUN=("$APPTAINER" exec --nv "${BIND[@]}" --bind "$VERLENV":/verlenv --bind "${RAYENV:-$VERLENV}":/rayenv
     --env PYTHONPATH=/verlenv:/rayenv --env VLLM_CACHE_ROOT=/tmp/vllmcache "$CONTAINER")

echo "[nat] === ray across $SLURM_JOB_NUM_NODES nodes ==="
srun --nodes=1 --ntasks=1 -w "$HEAD" "${RUN[@]}" python3 -m ray.scripts.scripts start \
  --head --node-ip-address="$HEAD_IP" --port=6379 --num-gpus=1 --num-cpus=32 --block &
for _ in $(seq 1 60); do timeout 2 bash -c "</dev/tcp/$HEAD_IP/6379" 2>/dev/null && break; sleep 2; done
for n in "${NODES[@]:1}"; do
  srun --nodes=1 --ntasks=1 -w "$n" "${RUN[@]}" python3 -m ray.scripts.scripts start \
    --address="$HEAD_IP:6379" --num-gpus=1 --num-cpus=32 --block &
done
sleep 30

echo "[nat] === native architecture, unpacked experts, TP=4 ==="
"${RUN[@]}" python3 -u -c "
import os, time, traceback
os.environ['RAY_ADDRESS'] = '$HEAD_IP:6379'
from vllm import LLM, SamplingParams
t0 = time.time()
try:
    llm = LLM(model='$DEST', tensor_parallel_size=4, distributed_executor_backend='ray',
              max_model_len=8192, gpu_memory_utilization=0.90,
              tokenizer_mode='mistral', trust_remote_code=True,
              limit_mm_per_prompt={'image': 0}, enforce_eager=True)
except Exception:
    traceback.print_exc(); print('[nat] RESULT: LOAD FAILED'); raise SystemExit(3)
mc = llm.llm_engine.vllm_config.model_config
print(f'[nat] loaded in {time.time()-t0:.0f}s  use_mla={getattr(mc, \"use_mla\", None)}')
out = llm.generate(
    ['theorem add_zero_eq (n : Nat) : n + 0 = n := by'],
    SamplingParams(temperature=0.0, max_tokens=40))
print('[nat] sample:', repr(out[0].outputs[0].text))
print('[nat] RESULT: LOADED AND GENERATED')
" 2>&1 | tee /tmp/nat.log
echo "[nat] exit=$?"

echo "[nat] === the numbers ==="
grep -iE "GPU KV cache size|maximum concurrency|Using .* attention backend|Using .* MLA|Model loading took" /tmp/nat.log || echo "[nat] (none -- see traceback above)"
