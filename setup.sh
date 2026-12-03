#!/bin/bash
# Installs everything the pipelines need, from the repository root:
#   ./setup.sh            submodules, Python environment, Lean 4.23.0 with Mathlib
#   ./setup.sh distill    additionally, the distillation environment (Pantograph)
#   ./setup.sh agents     additionally, the agent environments of the AIProver harness
#   ./setup.sh train      additionally, SAM and RLSF (verl, vLLM) and the rollout agent's two
#                         Python 3.12 environments in envs/, for a Linux host with NVIDIA GPUs
# Requires git-lfs, Python 3.12, and curl.
set -euo pipefail
cd "$(dirname "$0")"

git lfs install --local
git submodule update --init --recursive

python3.12 -m venv .venv
. .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

command -v elan >/dev/null || \
  (curl -sSf https://elan.lean-lang.org/elan-init.sh | sh -s -- -y)
export PATH="$HOME/.elan/bin:$PATH"
elan default leanprover/lean4:v4.23.0
bash lean_interaction/setupFolders_beforeLEANtypecheck.sh
(cd lean_interaction && python testSingleLeanCode.py)

case "${1:-}" in
  distill) make -C distillation lean env check ;;
  agents)  (cd vendor/AIProver-Harness/AIProver_plugin && ./setup.sh deps) ;;
  train)
    pip install -r requirements-train.txt
    # The harness's agent (mistral-vibe) and its Lean tools (lean-lsp-mcp) run from their own
    # pinned environments, which config.yaml names through AGENT_VIBE_ENV and AGENT_MCP_ENV.
    for e in vibe mcp; do
      python3.12 -m venv "envs/$e"
      "envs/$e/bin/pip" install -r "rlhevo_training/RL_hevo_interleaved/cluster/envs/${e}_env.requirements.txt"
    done
    echo "export AGENT_VIBE_ENV=$PWD/envs/vibe AGENT_MCP_ENV=$PWD/envs/mcp" ;;
esac
