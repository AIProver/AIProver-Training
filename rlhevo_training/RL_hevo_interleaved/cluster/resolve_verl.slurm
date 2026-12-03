#!/bin/bash
#SBATCH -p gh-dev
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -t 00:30:00
#SBATCH -J rlhevo_resolve
#SBATCH -A ALLOCATION_A
#SBATCH -o /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -e /scratch/PROJECT/USER/joblogs/%x_%j.err
#
# Work out EXACTLY which distributions verl needs that the container does not already have.
#
# WHY A RESOLVE STEP AT ALL
#     `pip install --target` cannot see the container's site-packages, so it treats every
#     dependency as missing and would download torch, vllm and the whole CUDA stack again --
#     several GB, and the PyPI aarch64 torch wheel is not the container's +cu130 build, so the
#     overlay would SHADOW a working torch with a subtly different one.
#
#     `pip install --dry-run` run INSIDE the container without --target does see them. Its
#     --report is therefore the precise missing closure, and install_verl.slurm installs that
#     list with --no-deps. This is the same discipline that made rayenv work
#     (leanstral_clustera_vllm.slurm FIX 5), done by resolution instead of by hand.
#
# It also settles the one real version conflict on the record rather than by guessing: verl
# 0.9.0 declares transformers<5.11 and the container ships 5.15.0. If pip's report contains
# transformers, the resolver wants to DOWNGRADE it, and that decision needs a human.
set -uo pipefail
set +u; module load hpc-apptainer; set -u
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")}/${RLHEVO_ENV:-clustera.env}"

OUT=$RLHEVO_REMOTE/resolve
PIPCACHE=${PIPCACHE:-$RLHEVO_REMOTE/pipcache}
mkdir -p "$OUT" "$PIPCACHE"
echo "[resolve] host=$(hostname) job=${SLURM_JOB_ID:-none} container=$CONTAINER"

# --no-mount home,cwd: the container never sees $HOME or the submit directory, so no step
# running inside it can delete them, as the overlay prune of install_verl once did.
BIND=(--no-mount home,cwd --bind "$OUT":/out --bind "$PIPCACHE":/pipcache)
ENVS=(--env PIP_CACHE_DIR=/pipcache --env PIP_DISABLE_PIP_VERSION_CHECK=1)

# The freeze is the ground truth for the prune step later, and for the record.
echo "[resolve] --- container freeze -> container-freeze.txt"
$APPTAINER exec "${BIND[@]}" "${ENVS[@]}" "$CONTAINER" \
  python3 -m pip freeze > "$OUT/container-freeze.txt" 2>/dev/null
wc -l < "$OUT/container-freeze.txt" | xargs echo "[resolve] container distributions:"

# Resolve twice, because the two answers mean different things:
#   AS-DECLARED  honours transformers<5.11 and will list a downgrade if it needs one.
#   NO-TF-PIN    what is missing if we keep the container's transformers 5.15.0.
# The difference between the two lists IS the decision to be made.
for mode in as-declared keep-transformers; do
  echo "[resolve] ============================================================"
  echo "[resolve] MODE: $mode"
  ARGS=(python3 -m pip install --dry-run --ignore-installed=false
        --report "/out/report-$mode.json" 'verl[vllm]==0.9.0')
  if [ "$mode" = keep-transformers ]; then
    # Pin transformers to what is installed so the resolver may not move it. If verl is
    # genuinely incompatible, pip says so here, for free, instead of at hour three of a run.
    echo "transformers==5.15.0" > "$OUT/keep.txt"
    ARGS=(python3 -m pip install --dry-run --report "/out/report-$mode.json"
          --constraint /out/keep.txt 'verl[vllm]==0.9.0')
  fi
  $APPTAINER exec "${BIND[@]}" "${ENVS[@]}" "$CONTAINER" "${ARGS[@]}" \
    > "$OUT/pip-$mode.log" 2>&1
  RC=$?
  echo "[resolve] pip exit=$RC  (tail of its output)"
  tail -25 "$OUT/pip-$mode.log"
  if [ -f "$OUT/report-$mode.json" ]; then
    echo "[resolve] --- would install:"
    $APPTAINER exec "${BIND[@]}" "$CONTAINER" python3 - "/out/report-$mode.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
rows = []
for item in r.get("install", []):
    md = item.get("metadata", {})
    rows.append((md.get("name", "?"), md.get("version", "?")))
for n, v in sorted(rows):
    print(f"    {n:32s} {v}")
print(f"    ({len(rows)} distributions)")
PY
  fi
done
echo "[resolve] done"
