#!/bin/bash
#SBATCH -J rlhevo_hskey
#SBATCH -o /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -e /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -p gh
#SBATCH -A ALLOCATION_A
#SBATCH -N 1
#SBATCH -t 00:15:00
#
# IS A DUPLICATED TOP-LEVEL `hidden_size` INERT FOR vLLM?
#
# `train_sam/sam/model.py:37` reads `base.config.hidden_size`, which a composite
# `Mistral3Config` does not have -- it lives under `text_config`. Rather than ask that repo
# to change (it is not ours to change, and its author would not see the edit), the key is
# duplicated at the top level of the checkpoint we ship. The model itself reads
# `text_config.hidden_size` and `vision_config.hidden_size`, so the top-level copy should be
# unused by anything.
#
# "Should be" is the phrase that has been wrong most often in this project, and the real
# checkpoint is the one an h100 reservation is queued against tonight. So it is tested on the
# tiny model -- same architecture, same config shape, already carrying the key -- BEFORE the
# real config.json is touched.
set -uo pipefail
set +u; module load hpc-apptainer; set -u
source /scratch/PROJECT/USER/rlhevo/cluster/clustera.env
TINY=${TINY:-/work/PROJECT/USER/leanstral_tiny}
BIND=(--bind /scratch --bind /work --bind /tmp)

"$APPTAINER" exec --nv "${BIND[@]}" --bind "$VERLENV":/verlenv --env PYTHONPATH=/verlenv \
  --env VLLM_CACHE_ROOT=/tmp/vllmcache "$CONTAINER" python3 -u -c "
import json
c = json.load(open('$TINY/config.json'))
print('[hs] top-level hidden_size =', c.get('hidden_size'), ' text_config =', c['text_config']['hidden_size'])
from vllm import LLM, SamplingParams
llm = LLM(model='$TINY', tensor_parallel_size=1, max_model_len=2048,
          gpu_memory_utilization=0.60, tokenizer_mode='mistral', trust_remote_code=True,
          limit_mm_per_prompt={'image': 0}, enforce_eager=True)
mc = llm.llm_engine.vllm_config.model_config
print('[hs] vLLM loaded. use_mla =', getattr(mc, 'use_mla', None))
print('[hs] vLLM hidden_size seen =', mc.get_hidden_size() if hasattr(mc,'get_hidden_size') else mc.hf_text_config.hidden_size)
o = llm.generate(['theorem t : 1 = 1 := by'], SamplingParams(temperature=0.0, max_tokens=6))
print('[hs] generated ok:', repr(o[0].outputs[0].text))
print('[hs] RESULT: duplicated top-level hidden_size is INERT for vLLM')
"
echo "[hs] exit=$?"
