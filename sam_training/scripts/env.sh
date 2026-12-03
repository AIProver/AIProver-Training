# Sourced by every sbatch script. Machine-specific settings live here and in .env.
#
#   .env (repo root, chmod 600):  HF_API_KEY, WANDB_API_KEY, WANDB_ENTITY, CLAUDE_CODE_OAUTH_TOKEN
#   SAM_MODEL          the base model's checkpoint dir on shared storage (the fused
#                      Mistral3 Leanstral checkpoint by default)
#   SAM_LEAN_PROJECT   built Lean v4.23.0 project (staged node-local by the graders)
#   SAM_RUN_ROOT       where runs are written
#   SAM_STAGE=0        skip node-local weight staging (e.g. weights already local)
set -o pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
REPO=$(cd "$HERE/.." && pwd)
cd "$HERE"
mkdir -p logs

[ -f "$REPO/.env" ] && set -a && . "$REPO/.env" && set +a
[ -f "$REPO/.venv/bin/activate" ] && . "$REPO/.venv/bin/activate"
export AGENT_ELAN="${AGENT_ELAN:-$HOME/.elan}"                    # the graders' toolchain; per-architecture
export PATH="$HOME/.local/bin:$AGENT_ELAN/bin:$PATH"           # claude CLI, lean/lake
export HF_TOKEN="${HF_TOKEN:-${HF_API_KEY:-}}"
SCRATCH="${SCRATCH:-$HOME/scratch}"                                  
export HF_HOME="${HF_HOME:-$SCRATCH/hf_cache}"
export SAM_RUN_ROOT="${SAM_RUN_ROOT:-$SCRATCH/sam_runs}"
export SAM_LEAN_PROJECT="${SAM_LEAN_PROJECT:-$SCRATCH/lean_project}"
export SAM_MODEL="${SAM_MODEL:-$SCRATCH/leanstral-bf16}"
export WANDB_ENTITY="${WANDB_ENTITY:-}"                             # set in .env
export TOKENIZERS_PARALLELISM=false
# On nodes without outbound internet set WANDB_MODE=offline and later run
# `wandb sync <run>/wandb/offline-run-*`. Logging never blocks a job either way.
export WANDB_MODE="${WANDB_MODE:-online}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_DEBUG=WARN                    # transport errors reach the .err; INFO is too chatty
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

# Weights are staged to node-local disk; parallel copies are much faster than shared-storage reads.
stage_weights() {
  [ "${SAM_STAGE:-1}" = "0" ] && return 0
  local src="$SAM_MODEL" dst="${TMPDIR:-/tmp}/$(basename "$SAM_MODEL")"
  export SAM_MODEL_SRC="$SAM_MODEL"                 # recorded in the run manifest
  if [ ! -f "$dst/config.json" ] || [ "$(ls "$src" | wc -l)" != "$(ls "$dst" | wc -l)" ]; then
    echo "[stage] $src -> $dst"
    mkdir -p "$dst"
    ls "$src" | xargs -P 8 -I{} cp -n "$src/{}" "$dst/{}"
  fi
  export SAM_MODEL="$dst"
}

echo "[env] host=$(hostname) job=${SLURM_JOB_ID:-none} model=$SAM_MODEL lean=$SAM_LEAN_PROJECT runs=$SAM_RUN_ROOT"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader 2>/dev/null || true
