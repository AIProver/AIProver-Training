#!/bin/bash
# Builds the Lean 4.23.0 + Mathlib project used for type-checking (about 10 GB, several
# minutes). Run once from the repository root with the Python environment active.
# By default the project is built under ./tmpFolder. Setting LEAN_PROJECT_HOME moves it to
# ${LEAN_PROJECT_HOME}/tmpFolder, which checkLEAN.py finds through ../autoformalization-lean
# when LEAN_PROJECT_HOME is that sibling directory.
set -euo pipefail
cd "$(dirname "$0")/.."

python lean_interaction/checkLEAN.py

if [ -n "${LEAN_PROJECT_HOME:-}" ] && [ ! -d "${LEAN_PROJECT_HOME}/tmpFolder" ]; then
  mkdir -p "${LEAN_PROJECT_HOME}"
  mv tmpFolder "${LEAN_PROJECT_HOME}/"
fi
