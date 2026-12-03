#!/bin/bash
# Installs everything the pipelines need, from the repository root:
#   ./setup.sh            submodules, Python environment, Lean 4.23.0 with Mathlib
#   ./setup.sh distill    additionally, the distillation environment (Pantograph)
#   ./setup.sh agents     additionally, the agent environments of the AIProver harness
# Requires git-lfs, Python 3.11, and curl.
set -euo pipefail
cd "$(dirname "$0")"

git lfs install --local
git submodule update --init --recursive

python3.11 -m venv .venv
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
esac
