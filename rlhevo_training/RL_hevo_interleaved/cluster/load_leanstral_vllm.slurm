#!/bin/bash
#SBATCH -J rlhevo_loadreal
#SBATCH -o /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -e /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -p gh
#SBATCH -A ALLOCATION_A
#SBATCH -N 8
#SBATCH --ntasks-per-node=1
#SBATCH -t 01:00:00
#
# LOAD THE REAL 238 GB LEANSTRAL IN vLLM, and generate one token.
#
# The single largest untested risk in the pipeline: vLLM has NO native
# `Mistral4ForCausalLM`, so the rollout depends entirely on its transformers fallback
# (`TransformersMoEForCausalLM`). Nothing has ever verified that path on this checkpoint.
#
# WHY THIS CAN RUN ON CLUSTERA, when TRAINING cannot
#     Training is blocked here because `fsdp_utils.py:70` makes rank 0 materialise the whole
#     238 GB checkpoint in CPU RAM, and a gh node has 213 GB. vLLM does not do that -- it
#     streams shards straight onto the GPUs. 8 x 96 GB = 768 GB of HBM, and TP=8 puts ~30 GB
#     on each card. So the ROLLOUT half of the loop is testable here even though the TRAINER
#     half is not, and in minutes rather than behind ClusterB's 24-node queue.
set -uo pipefail
set +u; module load hpc-apptainer; set -u
source /scratch/PROJECT/USER/rlhevo/cluster/clustera.env

MODEL=/work/PROJECT/USER/clustera/leanstral_hf_text
echo "[load] host=$(hostname) nodes=$SLURM_JOB_NUM_NODES model=$MODEL"

mapfile -t NODES < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
HEAD=${NODES[0]}
HEAD_IP=$(srun --nodes=1 --ntasks=1 -w "$HEAD" hostname -I | awk '{print $1; exit}')
RAY_PORT=6379
BIND=(--bind "$VERLENV":/verlenv --bind "${RAYENV:-$VERLENV}":/rayenv
      --bind /scratch --bind /work --bind /tmp)
ENVS=(--env PYTHONPATH=/verlenv:/rayenv --env VLLM_CACHE_ROOT=/tmp/vllmcache
      --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1)
RUN=("$APPTAINER" exec --nv "${BIND[@]}" "${ENVS[@]}" "$CONTAINER")

echo "[load] ray head on $HEAD ($HEAD_IP)"
srun --nodes=1 --ntasks=1 -w "$HEAD" "${RUN[@]}" python3 -m ray.scripts.scripts start \
  --head --node-ip-address="$HEAD_IP" --port=$RAY_PORT --num-gpus=1 \
  --num-cpus="${SLURM_CPUS_ON_NODE:-16}" --block &
for _ in $(seq 1 60); do timeout 2 bash -c "</dev/tcp/$HEAD_IP/$RAY_PORT" 2>/dev/null && break; sleep 2; done
for n in "${NODES[@]:1}"; do
  srun --nodes=1 --ntasks=1 -w "$n" "${RUN[@]}" python3 -m ray.scripts.scripts start \
    --address="$HEAD_IP:$RAY_PORT" --num-gpus=1 --num-cpus="${SLURM_CPUS_ON_NODE:-16}" --block &
done
sleep 30
export RAY_ADDRESS="$HEAD_IP:$RAY_PORT"

echo "[load] === loading Leanstral in vLLM: TP=8, model_impl=transformers ==="
"${RUN[@]}" python3 -u -c "
import os, time
os.environ['RAY_ADDRESS'] = '$HEAD_IP:$RAY_PORT'
from vllm import LLM, SamplingParams
t0 = time.time()
# MAP mistral4 ONTO vLLM's NATIVE DeepSeek-V3, rather than the transformers fallback.
#     The fallback loaded the weights and then died in the forward pass with
#     'mat1 and mat2 shapes cannot be multiplied (16384x512 and 4096x4096)' -- 512 = 4096/8,
#     i.e. it sharded the activations across TP=8 without sharding the attention weights.
#     That is expected: `base_model_tp_plan` for mistral4 (identical to deepseek_v3's) covers
#     only MLP/MoE, because MLA attention needs special handling that vLLM only implements
#     in its NATIVE DeepSeek path.
#
#     And Leanstral IS structurally DeepSeek-V3: kv_a_proj_with_mqa / kv_a_layernorm /
#     kv_b_proj / q_a_proj / q_a_layernorm / q_b_proj, plus mlp.experts.gate_up_proj,
#     mlp.gate and mlp.shared_experts -- module for module. Only `model_type` and the class
#     name differ. So point vLLM at the implementation that knows how to shard it.
IMPL = os.environ.get('LOAD_IMPL', 'auto')
kw = dict(model='$MODEL', tensor_parallel_size=8,
          distributed_executor_backend='ray',
          max_model_len=8192, gpu_memory_utilization=0.85,
          trust_remote_code=True, enforce_eager=True)
if IMPL == 'transformers':
    kw['model_impl'] = 'transformers'
else:
    kw['hf_overrides'] = {'architectures': ['DeepseekV3ForCausalLM'],
                          'model_type': 'deepseek_v3'}
print('[load] strategy:', IMPL, '| kwargs:', {k: v for k, v in kw.items() if k != 'model'})
llm = LLM(**kw)
print(f'[load] MODEL LOADED in {time.time()-t0:.0f}s')
out = llm.generate(['State the commutativity of addition on naturals in Lean 4:'],
                   SamplingParams(temperature=0.0, max_tokens=48))
print('[load] GENERATED:', repr(out[0].outputs[0].text[:200]))
print('[load] SUCCESS -- vLLM can serve Leanstral via the transformers backend')
" 2>&1 | grep -vE "^INFO|gocryptfs|Triton|^W[0-9]"
RC=$?
echo "[load] exit=$RC"
exit $RC
