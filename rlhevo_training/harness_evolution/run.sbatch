#!/bin/bash
#SBATCH -p gh
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 12:00:00
#SBATCH -J hevo
#SBATCH -A ALLOCATION_B
#SBATCH -o %x_%j.out
#SBATCH -e %x_%j.err
#
# ONE ROUND-CHAIN of harness evolution. Submit it, submit it again, submit it a third time --
# the loop is resumable, so a job that gets walled loses at most the phase it was in and the
# next submission picks up exactly there.
#
#     sbatch run.sbatch                        # advance as far as this allocation allows
#     sbatch --dependency=singleton run.sbatch # queue another behind it
#
# WHAT THIS SCRIPT IS FOR, AND WHY IT IS NOT OPTIONAL
#     `module` is unavailable in a non-login shell unless the profile is sourced, so a bare
#     `python3 evolve.py run` inside a batch job finds no `apptainer` and dies on problem 1 of
#     300. And the graders resolve Mathlib and elan at MODULE IMPORT time from AGENT_MATHLIB /
#     AGENT_ELAN, whose defaults are the CONTAINER mount points -- so the authoritative
#     re-grade raises AFTER the arm unless the environment is right before python starts.
#     Both are set up here.
#
# BEFORE THE FIRST SUBMISSION
#     1. Fill in the CLUSTER block below and the `cluster.env` section of config.yaml.
#     2. `python3 evolve.py verify` on a login node. Do not submit until it says READY.
#        It checks every path in this file, compiles a Lean canary, and probes the endpoint.
#     3. `python3 evolve.py init && python3 evolve.py controls`  (controls cost no GPU, and
#        `run` refuses without them.)
set -uo pipefail

# ===========================================================================
# CLUSTER  -- the only part of this file that changes between machines.
# On a different architecture (ClusterA is aarch64, ClusterB is x86) the SIF, the Mathlib oleans
# and the vibe/mcp venvs must all be REBUILT. They cannot be copied across.
# ===========================================================================
HEVO=${HEVO:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
VENV=${VENV:-$HOME/lean_env}                 # the interpreter that must import lean_interact
APPTAINER_MODULE=${APPTAINER_MODULE:-hpc-apptainer/1.4.1}

# Where the vLLM server publishes itself. The server job writes `node=... port=... job=...`;
# reading it here means the loop follows the server across restarts instead of being pinned to
# a hostname that was true yesterday.
HANDOFF=${HANDOFF:-$SCRATCH/leanstral_server.txt}

# ===========================================================================
# ENVIRONMENT -- must be complete before python starts
# ===========================================================================
set +u; module load "$APPTAINER_MODULE" 2>/dev/null || true; set -u
if [ -f "$VENV/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "$VENV/bin/activate"
else
  echo "WARNING: no venv at $VENV -- lean_interact must be importable by \`python3\`" >&2
fi

# Everything else comes from config.yaml's `cluster.env`, which evolve.py exports as its first
# action. Exporting here as well is harmless (it uses setdefault, so an explicit value wins)
# and is the escape hatch for a one-off override without editing the config:
#   AGENT_SIF=/path/to/other.sif sbatch run.sbatch
export AGENT_SIF="${AGENT_SIF:-}"
export AGENT_MATHLIB_HOST="${AGENT_MATHLIB_HOST:-}"
export AGENT_ELAN_HOST="${AGENT_ELAN_HOST:-}"
export AGENT_VIBE_HOST="${AGENT_VIBE_HOST:-}"
export AGENT_MCP_HOST="${AGENT_MCP_HOST:-}"
export AGENT_WS_ROOT="${AGENT_WS_ROOT:-}"
# Drop the empties so `setdefault` in evolve.py can supply the configured value.
for v in AGENT_SIF AGENT_MATHLIB_HOST AGENT_ELAN_HOST AGENT_VIBE_HOST AGENT_MCP_HOST \
         AGENT_WS_ROOT; do
  [ -z "${!v}" ] && unset "$v"
done

cd "$HEVO" || { echo "no such directory: $HEVO" >&2; exit 1; }

# ===========================================================================
# THE ENDPOINT
# ===========================================================================
API="${API_BASE:-}"
if [ -z "$API" ] && [ -f "$HANDOFF" ]; then
  NODE=$(awk -F'[= ]' '/node=/{print $2}' "$HANDOFF" | head -1 | cut -d. -f1)
  PORT=$(awk -F'[= ]' '/port=/{print $4}' "$HANDOFF" | head -1)
  [ -n "$NODE" ] && [ -n "$PORT" ] && API="http://${NODE}:${PORT}/v1"
fi
if [ -z "$API" ]; then
  echo "no model endpoint: set API_BASE, or point HANDOFF at the server's handoff file" >&2
  exit 1
fi
echo "[run.sbatch] endpoint: $API"
# Fail fast rather than dispatching 300 containers at a dead server.
curl -s --max-time 30 "$API/models" >/dev/null || {
  echo "[run.sbatch] $API did not answer /models -- is the vLLM server up?" >&2; exit 1; }

# ===========================================================================
# READINESS, then the loop
# ===========================================================================
echo "[run.sbatch] host=$(hostname) job=${SLURM_JOB_ID:-none} $(date -Is)"
python3 evolve.py verify --api-base "$API" || {
  echo "[run.sbatch] NOT READY -- see the FAIL lines above. Nothing was dispatched." >&2
  exit 2; }

python3 evolve.py init
python3 evolve.py controls          # idempotent; costs nothing once the file exists

# `run` with no --round advances every remaining round, and every phase is re-entrant, so a
# wall in the middle of an arm costs the arm's remaining problems and nothing else.
python3 evolve.py run --api-base "$API"
RC=$?

echo "[run.sbatch] loop exited $RC"
python3 evolve.py status

# rc 3 means a phase declined to advance (an outstanding rollout tail, a pass needing a re-run).
# That is a "call me again", not a failure -- resubmit.
if [ "$RC" = "3" ]; then
  echo "[run.sbatch] work remains; resubmit to continue:  sbatch $HEVO/run.sbatch"
fi
exit "$RC"
