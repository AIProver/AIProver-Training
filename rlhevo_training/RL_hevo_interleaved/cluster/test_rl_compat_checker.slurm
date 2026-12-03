#!/bin/bash
#SBATCH -J rlhevo_chk
#SBATCH -o /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -e /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -p gh
#SBATCH -A ALLOCATION_A
#SBATCH -N 1
#SBATCH -t 00:15:00
#
# Test `train_sam/check_rl_compat.py` itself -- BOTH directions.
#
# A checker that cannot fail is worse than no checker, so it is run against a checkpoint that
# SHOULD pass and against a deliberately broken copy that MUST fail. Shipping it untested is
# exactly the mistake it exists to prevent.
set -uo pipefail
set +u; module load hpc-apptainer; set -u
source /scratch/PROJECT/USER/rlhevo/cluster/clustera.env

SAMDIR=/scratch/PROJECT/USER/AIProver_code/rlhevo_training/train_sam
GOOD=/work/PROJECT/USER/leanstral_hf_unpacked
BAD=/tmp/bad_ckpt
BIND=(--bind /scratch --bind /work --bind /tmp)
RUN=("$APPTAINER" exec "${BIND[@]}" --bind "$VERLENV":/verlenv
     --env PYTHONPATH=/verlenv --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 "$CONTAINER")

echo "########## 1. the REAL checkpoint -- must exit 0 ##########"
"${RUN[@]}" python3 "$SAMDIR/check_rl_compat.py" "$GOOD"
good_rc=$?
echo "exit=$good_rc"

echo
echo "########## 2. a mistral4-style config -- must exit 1 ##########"
rm -rf "$BAD"; mkdir -p "$BAD"
cp "$GOOD"/tekken.json "$GOOD"/params.json "$BAD"/ 2>/dev/null || true
"${RUN[@]}" python3 -c "
import json
c = json.load(open('$GOOD/config.json'))
t = c['text_config']
# what convert_leanstral.py produces: a flat Mistral4ForCausalLM, no wrapper
bad = dict(t); bad['architectures'] = ['Mistral4ForCausalLM']; bad['model_type'] = 'mistral4'
bad.pop('topk_method', None); bad.pop('scoring_func', None)
json.dump(bad, open('$BAD/config.json','w'), indent=2)
print('  wrote a mistral4-style config')
"
"${RUN[@]}" python3 "$SAMDIR/check_rl_compat.py" "$BAD"
bad_rc=$?
echo "exit=$bad_rc"

echo
echo "########## verdict ##########"
if [ "$good_rc" -eq 0 ] && [ "$bad_rc" -ne 0 ]; then
  echo "PASS: the checker accepts the canonical checkpoint and REJECTS a mistral4 one"
  exit 0
fi
echo "FAIL: good_rc=$good_rc (want 0), bad_rc=$bad_rc (want non-zero)"
exit 1
