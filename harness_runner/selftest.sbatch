#!/bin/bash
#SBATCH -p icx
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 00:25:00
#SBATCH -J lh_selftest
#SBATCH -A ALLOCATION_B
#SBATCH -o /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -e /scratch/PROJECT/USER/joblogs/%x_%j.err
#
# Contract check for lean_harness.py, inside the real container. No model call, no API.
# Run after ANY edit to lean_harness.py.
#
# Also the first place `import vibe` happens inside the container, which is the thing most
# likely to break: vibe_env is bind-mounted read-only and its interpreter is the image's.
set -uo pipefail
# `set -u` + module load = silent death: apptainer's bash-completion references
# BASH_COMPLETION_DEBUG unset.
set +u; module load hpc-apptainer/1.4.1; set -u

H=/work/PROJECT/USER/clusterb/AIProver_code/harness_initial
MATHLIB=${AGENT_MATHLIB_HOST:-/work/PROJECT/USER/clusterb/autoformalization-lean/tmpFolder/8d9a729d-dec6-452d-bb90-d63be139ee52/TmpProjDir}
WS=${WS:-/scratch/PROJECT/USER/smoke_ws}

mkdir -p "$WS"
[ -s "$WS/problem.txt" ] || head -1 \
  /work/PROJECT/USER/clusterb/AIProver_code/ablations/common/dataset/devset771.jsonl \
  | python3 -c "import json,sys;print(json.loads(sys.stdin.read())['input_nl-thm-proof-pair'])" \
  > "$WS/problem.txt"
echo "workspace: $(ls "$WS" | tr '\n' ' ')"

before=$(find "$MATHLIB" -newermt '-2 minutes' -type f 2>/dev/null | wc -l)
apptainer exec --containall \
  --bind "$MATHLIB":/mathlib:ro \
  --bind "$HOME/.elan":/elan:ro \
  --bind /work/PROJECT/USER/clusterb/vibe_env:/vibe:ro \
  --bind /work/PROJECT/USER/clusterb/mcp_env:/mcp:ro \
  --bind "$H":/scripts:ro \
  --bind "$(dirname "$H")/harness_runner":/grading:ro \
  --bind "$WS":/work:rw \
  --env PYTHONPATH=/vibe/lib/python3.12/site-packages \
  --env AGENT_GRADER=/grading/grade_type_correctness.py \
  --env LEAN_MCP_BIN=/mcp/bin/lean-lsp-mcp \
  --pwd /work /scratch/PROJECT/USER/py312.sif \
  python3 /scripts/lean_harness.py selftest
rc=$?
after=$(find "$MATHLIB" -newermt '-2 minutes' -type f 2>/dev/null | wc -l)
echo "SELFTEST_EXIT=$rc"
echo "mathlib files touched: $((after - before))   (must be 0)"
exit $rc
