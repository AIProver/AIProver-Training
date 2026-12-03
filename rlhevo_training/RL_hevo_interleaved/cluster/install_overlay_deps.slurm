#!/bin/bash
#SBATCH -J rlhevo_overlaydeps
#SBATCH -o /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -e /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -t 01:00:00
#
# Put the distributions $VERLENV is missing into it.
#
#   lean-interact   the semantic grader's Lean REPL driver -- without it the REWARD cannot be
#                   computed (see below)
#   TransferQueue   a hard dependency of verl's V1 trainer. `trainer.use_v1` defaults to TRUE
#                   in verl 0.9.0 and `TaskRunnerV1.run` does an unconditional
#                   `import transfer_queue as tq`, so a run dies with ModuleNotFoundError
#                   AFTER Ray is up and the config has validated. It is a separate
#                   distribution on PyPI, not part of the verl wheel, and
#                   `pip install verl[vllm]` did not pull it into our resolution.
#                   The alternative -- `trainer.use_v1=false` -- selects `main_ppo_v0`, which
#                   verl itself logs as "deprecated, and will be removed in v0.9.0". Taking a
#                   removed code path to avoid installing a package is the wrong trade.
#
# WHY THIS IS NEEDED AT ALL
#     `reward.py` itself imports nothing but `dataclasses` -- it is the pure outcome -> scalar
#     map. The verdict it scores comes from `grade_semantic_equivalence.py`, which
#     `evaluate.run_semantic` launches as a subprocess with `sys.executable`. Inside the
#     trainer that interpreter is the CONTAINER's python, and $VERLENV holds only `ray` and
#     `verl`. So the BEq+ pass exits non-zero, every certificate stays `pending`, `classify`
#     reads that as "compiled, not equivalent", and the whole run trains against a reward
#     that tops out at the `compiles` rung with a completely plausible-looking mean.
#
#     `reward_manager` now fails the step when the pass could not run, so this is loud rather
#     than silent -- but loud still means the phase cannot proceed until this job has run.
#
# THE METHOD IS install_verl.slurm's, and for the same reason
#     `pip install --target` cannot see the container's site-packages, so it treats torch and
#     the CUDA stack as missing and would shadow a working torch with a PyPI build. So:
#     RESOLVE inside the container (a --dry-run report names exactly the missing closure),
#     INSTALL that list with --no-deps into the overlay, then PRUNE anything that duplicates
#     a container distribution. The prune is what keeps this from quietly downgrading verl's
#     dependencies -- pydantic in particular is shared.
#
# The CPU queue, not h100: this is pip resolution, it needs no GPU, and `spr` schedules in
# minutes where h100 is currently estimating a day.
set -uo pipefail
set +u; module load hpc-apptainer; set -u
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")}/${RLHEVO_ENV:-clusterb.env}"

OUT=$RLHEVO_REMOTE/resolve_overlay
PIPCACHE=${PIPCACHE:-$RLHEVO_REMOTE/pipcache}
mkdir -p "$OUT" "$VERLENV" "$PIPCACHE"
echo "[overlay-deps] host=$(hostname) job=${SLURM_JOB_ID:-none}"
echo "[overlay-deps] overlay: $VERLENV"

# --no-mount home,cwd: the container never sees $HOME or the submit directory, so no step
# running inside it can delete them, as the overlay prune of install_verl once did.
BIND=(--no-mount home,cwd --bind "$OUT":/out --bind "$VERLENV":/verlenv
      --bind "$PIPCACHE":/pipcache --bind /scratch --bind /work)
ENVS=(--env PIP_CACHE_DIR=/pipcache --env PIP_DISABLE_PIP_VERSION_CHECK=1
      --env PYTHONPATH=/verlenv)
RUN=($APPTAINER exec "${BIND[@]}" "${ENVS[@]}" "$CONTAINER")

# What to install, and the module each one provides. Override with PKGS/MODS to add more.
PKGS_LIST=${PKGS:-"lean-interact TransferQueue"}
MODS_LIST=${MODS:-"lean_interact transfer_queue"}
echo "[overlay-deps] === 0. what is already importable?"
MISSING=""
i=0
for m in $MODS_LIST; do
  i=$((i+1))
  p=$(echo "$PKGS_LIST" | cut -d" " -f$i)
  if "${RUN[@]}" python3 -c "import $m" 2>/dev/null; then
    echo "  OK      $m (from $p)"
  else
    echo "  MISSING $m -> will install $p"
    MISSING="$MISSING $p"
  fi
done
MISSING=$(echo "$MISSING" | xargs || true)
if [ -z "$MISSING" ]; then echo "[overlay-deps] nothing to do"; exit 0; fi
echo "[overlay-deps] installing: $MISSING"

echo "[overlay-deps] === 1. what the container already provides"
"${RUN[@]}" python3 -m pip freeze > "$OUT/container-freeze.txt" 2>/dev/null
# The overlay shadows the container, so a distribution present in EITHER must not be
# reinstalled -- that is what would downgrade transformers back under verl's pin.
"${RUN[@]}" python3 -c '
import importlib.metadata as m, sys
print("\n".join(sorted({d.metadata["Name"].lower() for d in m.distributions()
                        if d.metadata.get("Name")})))' > "$OUT/have.txt" 2>/dev/null
echo "[overlay-deps] visible distributions: $(wc -l < "$OUT/have.txt")"

echo "[overlay-deps] === 2. resolve the missing closure"
"${RUN[@]}" python3 -m pip install --dry-run --report /out/report.json \
    $MISSING > "$OUT/pip-resolve.log" 2>&1
RC=$?
if [ $RC -ne 0 ]; then
  echo "[overlay-deps] RESOLUTION FAILED (rc=$RC):"; tail -30 "$OUT/pip-resolve.log"; exit $RC
fi

"${RUN[@]}" python3 - <<'PY' > "$OUT/to-install.txt"
import json
report = json.load(open("/out/report.json"))
have = {l.strip() for l in open("/out/have.txt") if l.strip()}
for item in report.get("install", []):
    md = item.get("metadata", {})
    name, ver = md.get("name", "").lower(), md.get("version", "")
    # Already visible => the container or the overlay supplies it. Reinstalling would pin a
    # different version underneath verl, which is the failure install_verl.slurm documents.
    print(f"{name}=={ver}" if name not in have else f"#SKIP {name}=={ver}")
PY
echo "[overlay-deps] to install:"; grep -v '^#SKIP' "$OUT/to-install.txt" | sed 's/^/    /'
echo "[overlay-deps] already present, skipped:"; grep '^#SKIP' "$OUT/to-install.txt" | sed 's/^/    /' | head -20

mapfile -t PKGS < <(grep -v '^#SKIP' "$OUT/to-install.txt")
if [ ${#PKGS[@]} -eq 0 ]; then
  echo "[overlay-deps] nothing missing; the import must be failing for another reason"; exit 1
fi

echo "[overlay-deps] === 3. install into the overlay, --no-deps"
"${RUN[@]}" python3 -m pip install --no-deps --target /verlenv --upgrade "${PKGS[@]}" \
    > "$OUT/pip-install.log" 2>&1
RC=$?
if [ $RC -ne 0 ]; then
  echo "[overlay-deps] INSTALL FAILED (rc=$RC):"; tail -30 "$OUT/pip-install.log"; exit $RC
fi

echo "[overlay-deps] === 4. verify every import the run actually makes"
"${RUN[@]}" python3 - <<'PY'
import sys
ok = True
for mod, sub in (("transfer_queue", "__doc__"),
                 ("lean_interact", "Command"),
                 ("lean_interact.interface", "CommandResponse"),
                 ("lean_interact.utils", "clean_last_theorem_string"),
                 ("lean_interact.project", "LocalProject")):
    try:
        m = __import__(mod, fromlist=[sub])
        getattr(m, sub)
        print(f"  OK   from {mod} import {sub}")
    except Exception as e:
        ok = False
        print(f"  FAIL from {mod} import {sub}: {type(e).__name__}: {e}")
# AutoLeanServer is what actually holds Mathlib open for the whole batch.
try:
    from lean_interact import AutoLeanServer, LeanREPLConfig      # noqa: F401
    print("  OK   AutoLeanServer, LeanREPLConfig")
except Exception as e:
    ok = False
    print(f"  FAIL AutoLeanServer/LeanREPLConfig: {type(e).__name__}: {e}")
sys.exit(0 if ok else 1)
PY
RC=$?
echo "[overlay-deps] verify exit=$RC"
exit $RC
