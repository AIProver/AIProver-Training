#!/bin/bash
#SBATCH -p gh-dev
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -t 01:00:00
#SBATCH -J rlhevo_verlinst
#SBATCH -A ALLOCATION_A
#SBATCH -o /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -e /scratch/PROJECT/USER/joblogs/%x_%j.err
#
# Build $VERLENV: verl 0.9.0 and exactly the distributions the vLLM container lacks.
#
# THE METHOD, and why it is not `pip install verl`
#     `pip install --target` cannot see the container's site-packages, so it treats torch,
#     vllm and the whole CUDA stack as missing. It would download several GB and, worse, the
#     PyPI aarch64 torch wheel is NOT this container's 2.13.0+cu130 build -- so the overlay
#     would shadow a working torch with a different one, and every kernel in the job would be
#     running against weights loaded by the other.
#
#     So: RESOLVE inside the container (pip --dry-run sees what is installed, so its report is
#     precisely the missing closure), then INSTALL that exact list with --no-deps into the
#     overlay, then PRUNE anything that duplicates a container distribution.
#
# THE ONE DELIBERATE SHADOW: transformers.
#     verl 0.9.0 requires transformers>=5.5.3,!=5.6.0,<5.11. The container ships 5.15.0, and
#     job 948392 proved pip calls that combination ResolutionImpossible -- this is a real
#     incompatibility, not a stale pin. vLLM 0.27.1 declares only `transformers>=5.5.3` with
#     NO upper bound, so 5.10.x satisfies both. transformers (and tokenizers, if it moves with
#     it) are therefore installed into the overlay ON PURPOSE and must survive the prune.
#
#     This shadow applies ONLY to jobs that bind $VERLENV. The serving job does not bind it,
#     so plain inference keeps the container's 5.15.0 exactly as it is today.
#
# PRUNE_DRY_RUN=1 prints what the prune would delete and deletes nothing.
set -uo pipefail
set +u; module load hpc-apptainer; set -u
# WHICH MACHINE. Defaults to clustera for backwards compatibility; the ClusterB trainer
# passes RLHEVO_ENV=clusterb.env. Hardcoding clustera.env here is what made this script
# silently unusable on the machine the RL phase actually trains on.
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")}/${RLHEVO_ENV:-clustera.env}"

OUT=$RLHEVO_REMOTE/resolve
PIPCACHE=${PIPCACHE:-$RLHEVO_REMOTE/pipcache}
mkdir -p "$OUT" "$VERLENV" "$PIPCACHE"
echo "[verl] host=$(hostname) job=${SLURM_JOB_ID:-none}"
echo "[verl] overlay: $VERLENV"

# The container sees only these binds: never the host $HOME or the current directory.
BIND=(--no-mount home,cwd --bind "$OUT":/out --bind "$VERLENV":/verlenv
      --bind "$PIPCACHE":/pipcache)
ENVS=(--env PIP_CACHE_DIR=/pipcache --env PIP_DISABLE_PIP_VERSION_CHECK=1
      --env PRUNE_DRY_RUN="${PRUNE_DRY_RUN:-0}")
RUN=($APPTAINER exec "${BIND[@]}" "${ENVS[@]}" "$CONTAINER")

# ---------------------------------------------------------------- 1. freeze + resolve
echo "[verl] === 1. container freeze"
"${RUN[@]}" python3 -m pip freeze > "$OUT/container-freeze.txt"
echo "[verl] container has $(wc -l < "$OUT/container-freeze.txt") distributions"

echo "[verl] === 2. resolve the missing closure (transformers held below 5.11)"
printf 'transformers>=5.5.3,!=5.6.0,<5.11\n' > "$OUT/verl-constraints.txt"
"${RUN[@]}" python3 -m pip install --dry-run --report /out/report.json \
    --constraint /out/verl-constraints.txt 'verl[vllm]==0.9.0' \
    > "$OUT/pip-resolve.log" 2>&1
RC=$?
if [ $RC -ne 0 ] || [ ! -f "$OUT/report.json" ]; then
  echo "[verl] FATAL: resolution failed (rc=$RC). verl cannot be installed against this"
  echo "[verl] container without a decision. Full pip output:"
  tail -60 "$OUT/pip-resolve.log"
  exit 1
fi

# The report is the contract for the rest of this script: a pinned list, one per line.
"${RUN[@]}" python3 - <<'PY' > "$OUT/to-install.txt"
import json
r = json.load(open("/out/report.json"))
for it in r.get("install", []):
    md = it["metadata"]
    print(f'{md["name"]}=={md["version"]}')
PY
echo "[verl] will install $(wc -l < "$OUT/to-install.txt") distributions:"
sed 's/^/    /' "$OUT/to-install.txt"

# ---------------------------------------------------------------- 3. install, no deps
echo "[verl] === 3. install into the overlay with --no-deps"
"${RUN[@]}" python3 -m pip install --no-deps --target /verlenv --upgrade \
    -r /out/to-install.txt > "$OUT/pip-install.log" 2>&1
RC=$?
tail -15 "$OUT/pip-install.log"
[ $RC -eq 0 ] || { echo "[verl] FATAL: install failed rc=$RC"; exit 1; }

# ---------------------------------------------------------------- 4. prune
# Anything the container already provides is removed, so PYTHONPATH cannot shadow it. This is
# the step whose absence broke rayenv the first time: a plain --target install brought
# protobuf 7.36.0, which silently replaced the container's 6.33.6 for the whole job.
echo "[verl] === 4. prune distributions the container already provides"
"${RUN[@]}" python3 - <<'PY'
import os, re, shutil, sys
from pathlib import Path

KEEP_SHADOW = {"transformers", "tokenizers"}   # deliberate: see the header
DRY = os.environ.get("PRUNE_DRY_RUN") == "1"

def norm(n): return re.sub(r"[-_.]+", "-", n).lower()

container = set()
for line in Path("/out/container-freeze.txt").read_text().splitlines():
    line = line.strip()
    if not line or line.startswith("#"):
        continue
    name = re.split(r"[=<>!~ @]", line, 1)[0]
    if name:
        container.add(norm(name))

overlay = Path("/verlenv")
root = overlay.resolve()
pruned, kept, shadowed = [], [], []
for info in sorted(overlay.glob("*.dist-info")):
    meta = info / "METADATA"
    name = None
    if meta.is_file():
        for line in meta.read_text(errors="replace").splitlines():
            if line.lower().startswith("name:"):
                name = line.split(":", 1)[1].strip()
                break
    name = name or info.name.split("-")[0]
    n = norm(name)
    if n in KEEP_SHADOW:
        shadowed.append(name)
        continue
    if n not in container:
        kept.append(name)
        continue
    # Remove exactly the files its RECORD lists, and only those inside the overlay. RECORD
    # holds paths such as `../../bin/<script>`, so each is resolved before it is trusted.
    rec = info / "RECORD"
    for row in rec.read_text(errors="replace").splitlines() if rec.is_file() else []:
        p = (overlay / row.split(",")[0].strip()).resolve()
        if root in p.parents and p.is_file():
            print(f"  would unlink {p}") if DRY else p.unlink()
    if not DRY:
        shutil.rmtree(info, ignore_errors=True)
    pruned.append(name)

print(f"  PRUNED   ({len(pruned)}): {' '.join(sorted(pruned)) or '-'}")
print(f"  SHADOWED ({len(shadowed)}): {' '.join(sorted(shadowed)) or '-'}")
print(f"  KEPT     ({len(kept)}): {' '.join(sorted(kept)) or '-'}")
PY

# ---------------------------------------------------------------- 5. verify
# The only verification that counts: import verl AND vllm in ONE interpreter with the overlay
# on PYTHONPATH, and check that the container's torch is still the torch that answers.
echo "[verl] === 5. verify"
$APPTAINER exec "${BIND[@]}" --env PYTHONPATH=/verlenv:/rayenv \
    --bind "$RAYENV":/rayenv --env CC=$CONTAINER_CC --env CXX=$CONTAINER_CXX \
    "$CONTAINER" python3 - <<'PY'
import importlib.metadata as md
ok = True
def v(n):
    try: return md.version(n)
    except Exception: return None
print("  torch        ", v("torch"), "  <-- MUST be 2.13.0+cu130")
print("  vllm         ", v("vllm"),  "  <-- MUST be 0.27.1")
print("  transformers ", v("transformers"), "  <-- the deliberate shadow, must be <5.11")
print("  protobuf     ", v("protobuf"), "  <-- MUST still be 6.33.6")
print("  verl         ", v("verl"))
print("  ray          ", v("ray"))
print("  tensordict   ", v("tensordict"))
for mod in ("torch", "verl", "vllm", "ray", "tensordict", "peft", "hydra", "omegaconf"):
    try:
        __import__(mod)
        print(f"  import {mod:14s} OK")
    except Exception as e:
        ok = False
        print(f"  import {mod:14s} FAIL: {type(e).__name__}: {e}")
import torch
print("  torch.__version__", torch.__version__)
raise SystemExit(0 if ok else 1)
PY
RC=$?
echo "[verl] verify exit=$RC"
echo "[verl] done"
exit $RC
