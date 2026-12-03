#!/bin/bash
#SBATCH -J rlhevo_backend
#SBATCH -o /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -e /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -p gh
#SBATCH -A ALLOCATION_A
#SBATCH -N 4
#SBATCH --ntasks-per-node=1
#SBATCH -t 00:45:00
#
# WHICH vLLM BACKEND CAN SERVE THIS CHECKPOINT, AND AT WHAT KV COST.
#
# Job 952909 established two things by running, which no amount of source-reading had:
#   * vLLM 0.27.1 DOES implement this architecture natively (Mistral3ForConditionalGeneration
#     wrapping a deepseek_v3 backbone) and selects FLASH_ATTN_MLA -- so the 576-dim latent
#     cache, and the 1M context that depends on it, are real ON THAT PATH.
#   * ...and that path CANNOT LOAD THESE WEIGHTS. The community repo was saved by
#     transformers 5.x, which packs each layer's 128 experts into ONE 3-D tensor
#     (`mlp.experts.down_proj`, [E, H, I]). vLLM 0.27.1's deepseek_v2 loader builds its
#     mapping with `make_expert_params_mapping(...)`, which only ever matches per-expert
#     names, so the packed name falls through to `params_dict[name]` -> KeyError.
#
# That leaves `model_impl=transformers`, which speaks the packed format natively because it
# IS the transformers code -- and which is ALSO what makes verl's per-step weight sync
# name-identical between the FSDP actor and the rollout engine. The open question is the one
# a reviewer raised and neither of us can settle from source: does that backend build an MLA
# cache, or does it cache the DECOMPRESSED 128-dim K/V (25x larger, ~175k tokens instead of
# 1M)?
#
# DO NOT ARGUE ABOUT THIS. vLLM PRINTS THE ANSWER: the "GPU KV cache size: N tokens" line,
# and the attention backend it selects. Two runs, one job, one number each.
set -uo pipefail
set +u; module load hpc-apptainer; set -u
source /scratch/PROJECT/USER/rlhevo/cluster/clustera.env

DEST=/scratch/PROJECT/USER/leanstral_hf_bf16
BIND=(--bind /scratch --bind /work --bind /tmp)

mapfile -t NODES < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
HEAD=${NODES[0]}
HEAD_IP=$(srun --nodes=1 --ntasks=1 -w "$HEAD" hostname -I | awk '{print $1; exit}')
RUN=("$APPTAINER" exec --nv "${BIND[@]}" --bind "$VERLENV":/verlenv --bind "${RAYENV:-$VERLENV}":/rayenv
     --env PYTHONPATH=/verlenv:/rayenv --env VLLM_CACHE_ROOT=/tmp/vllmcache "$CONTAINER")

echo "[bm] === ray across $SLURM_JOB_NUM_NODES nodes ==="
srun --nodes=1 --ntasks=1 -w "$HEAD" "${RUN[@]}" python3 -m ray.scripts.scripts start \
  --head --node-ip-address="$HEAD_IP" --port=6379 --num-gpus=1 --num-cpus=32 --block &
for _ in $(seq 1 60); do timeout 2 bash -c "</dev/tcp/$HEAD_IP/6379" 2>/dev/null && break; sleep 2; done
for n in "${NODES[@]:1}"; do
  srun --nodes=1 --ntasks=1 -w "$n" "${RUN[@]}" python3 -m ray.scripts.scripts start \
    --address="$HEAD_IP:6379" --num-gpus=1 --num-cpus=32 --block &
done
sleep 30

echo "[bm] === model_impl=transformers, TP=4 ==="
"${RUN[@]}" python3 -u -c "
import os, time, traceback
os.environ['RAY_ADDRESS'] = '$HEAD_IP:6379'
from vllm import LLM, SamplingParams
t0 = time.time()
try:
    llm = LLM(model='$DEST', tensor_parallel_size=4, distributed_executor_backend='ray',
              max_model_len=8192, gpu_memory_utilization=0.85,
              tokenizer_mode='mistral', trust_remote_code=True,
              limit_mm_per_prompt={'image': 0}, enforce_eager=True,
              model_impl='transformers')
except Exception:
    traceback.print_exc(); print('[bm] RESULT transformers-backend: LOAD FAILED'); raise SystemExit(3)
mc = llm.llm_engine.vllm_config.model_config
print(f'[bm] loaded in {time.time()-t0:.0f}s   use_mla={getattr(mc, \"use_mla\", None)}')
print(f'[bm] num_kv_heads={mc.get_num_kv_heads(llm.llm_engine.vllm_config.parallel_config)} head_size={mc.get_head_size()}')
out = llm.generate(['theorem foo (n : Nat) : n + 0 = n := by'],
                   SamplingParams(temperature=0.0, max_tokens=24))
print('[bm] sample:', repr(out[0].outputs[0].text))
print('[bm] RESULT transformers-backend: LOADED AND GENERATED')
" 2>&1 | tee /tmp/bm_tf.log
echo "[bm] transformers-backend exit=$?"

echo "[bm] === the number that decides 1M context ==="
grep -iE "GPU KV cache size|maximum concurrency|Using .* attention backend|Using .* MLA" /tmp/bm_tf.log || echo "[bm] (no cache line -- load failed)"
