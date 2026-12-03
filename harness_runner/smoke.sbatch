#!/bin/bash
#SBATCH -p icx
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 00:50:00
#SBATCH -J lh_smoke
#SBATCH -A ALLOCATION_B
#SBATCH -o /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -e /scratch/PROJECT/USER/joblogs/%x_%j.err
#
# ONE problem, end to end, real model, real lean-lsp-mcp. This is the test that decides
# whether the vibe integration works at all: the contract selftest makes no model call, so
# until an agent takes a turn through this harness nothing about it is proven.
#
# Reports which tools the agent actually called -- specifically whether lean_goal returned a
# proof state, which is the whole reason for adopting their server.
set -uo pipefail
set +u; module load hpc-apptainer/1.4.1; set -u

R=/work/PROJECT/USER/clusterb/AIProver_code/harness_runner
HANDOFF=/scratch/PROJECT/USER/leanstral_server.txt
NODE=$(awk -F'[= ]' '/node=/{print $2}' "$HANDOFF" | cut -d. -f1)
PORT=$(awk -F'[= ]' '/port=/{print $4}' "$HANDOFF")
API="http://${NODE}:${PORT}/v1"
echo "server: $API"
curl -s --max-time 20 "$API/models" >/dev/null || { echo "server unreachable"; exit 1; }

PROBLEM=$(head -1 /work/PROJECT/USER/clusterb/AIProver_code/ablations/common/dataset/devset771.jsonl \
  | python3 -c "import json,sys;print(json.loads(sys.stdin.read())['input_nl-thm-proof-pair'])")

python3 "$R/runner.py" text --api-base "$API" -t "$PROBLEM" --timeout 2400
echo "SMOKE_EXIT=$?"

echo "########## what did the agent actually do? ##########"
python3 - <<'PY'
import glob, json, os
ws = sorted(glob.glob("/scratch/PROJECT/USER/agent_ws/adhoc/*"), key=os.path.getmtime)
if not ws:
    print("no adhoc workspace"); raise SystemExit
d = ws[-1]
print("workspace:", d)
print("files:", sorted(os.listdir(d)))
rj = os.path.join(d, "result.json")
if not os.path.exists(rj):
    print("NO result.json -- the agent did not finish"); raise SystemExit
r = json.load(open(rj))
print(f"compiles={r.get('compiles')} rejected={r.get('rejected_because')} "
      f"chars={r.get('solution_chars')} elapsed={r.get('elapsed_sec')}s")
tc = r.get("tool_calls") or {}
print("tool calls:", tc or "NONE")
for want in ("lean_goal", "lean_diagnostic_messages", "lean_multi_attempt",
             "lean_local_search", "write_file", "edit"):
    print(f"  {want:26s} {tc.get(want, 0)}")
ev = r.get("events") or []
print(f"events recorded: {len(ev)}")
reasoning = sum(1 for e in ev if e.get("reasoning") or e.get("reasoning_content"))
print(f"events carrying reasoning: {reasoning}")
PY
