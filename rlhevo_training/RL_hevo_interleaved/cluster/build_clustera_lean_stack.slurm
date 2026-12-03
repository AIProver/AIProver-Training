#!/bin/bash
#SBATCH -J rlhevo_clusteralean
#SBATCH -o /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -e /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH -t 08:00:00
#
# Build the Lean + harness stack on CLUSTERA (aarch64), so the RL phase can produce rollouts
# there and not only on ClusterB.
#
# WHY BUILD RATHER THAN COPY
#     /work is mounted on both machines, so ClusterB's tree is RIGHT THERE and every
#     `.olean`, venv and compiled wheel in it is x86_64. Copying produces paths that exist,
#     import, and then fail on a node -- which `check_grading_env.py` now refuses precisely
#     because a bare `os.path.exists` called it green.
#
# WHAT IS REPRODUCED, and from where
#     Lean toolchain   leanprover/lean4:v4.23.0        `lean-toolchain` on ClusterB
#     mathlib4         v4.23.0                          `lakefile.lean`
#     REPL             2f8073af0a5e...                  `lakefile.lean`
#     vibe_env         94 pins                          cluster/envs/vibe_env.requirements.txt
#     mcp_env          43 pins                          cluster/envs/mcp_env.requirements.txt
#     problem sources  TmpProjDir/*.lean                copied -- .lean text is arch-neutral
#
# IDEMPOTENT. Every step checks for its own output first, so a job that hits the wall during
# the Mathlib build can simply be resubmitted and will resume from lake's own build cache.
set -uo pipefail

CLUSTERA_ROOT=/work/PROJECT/USER/clustera
ELAN_ROOT=$CLUSTERA_ROOT/.elan
PROJ=$CLUSTERA_ROOT/autoformalization-lean/TmpProjDir
SRC=/work/PROJECT/USER/clusterb/autoformalization-lean/tmpFolder/8d9a729d-dec6-452d-bb90-d63be139ee52/TmpProjDir
REQ=/scratch/PROJECT/USER/rlhevo/cluster/envs

# PARALLELISM: `nproc` REPORTS 1 HERE AND THE PROCESS STILL HAS ALL 72 CORES.
#     Measured on ClusterA (job 952017): `SLURM_CPUS_ON_NODE=72`, the affinity mask is `0-71`
#     and `cpuset.cpus.effective` is `0-71` -- but `nproc` says 1, and so do
#     `taskset -c 0-71 nproc` and `srun --cpu-bind=none nproc`. The cause is not binding at
#     all: HPC sets `OMP_NUM_THREADS=1`, and GNU `nproc` honours it.
#
#     So anything that sizes a thread pool from `nproc` silently goes single-threaded on a
#     72-core node -- which for ~7,000 Mathlib modules is the difference between an hour and
#     a weekend. Take the count from SLURM and pass it explicitly.
JOBS=${SLURM_CPUS_PER_TASK:-${SLURM_CPUS_ON_NODE:-$(nproc --all)}}
# LAKE 5.0.0 HAS NO `-j` / `--jobs` OPTION AT ALL -- `lake build -j 72` dies with
# "unknown short option '-j'". It sizes its job pool from the CPU count it detects, i.e. from
# `nproc`, and `nproc` returns 1 here purely because HPC exports OMP_NUM_THREADS=1 (measured:
# `OMP_NUM_THREADS=8 nproc` -> 8, `nproc --all` -> 144). So the knob that actually controls
# Mathlib's build parallelism on this machine is this one line.
export OMP_NUM_THREADS=$JOBS
echo "[clustera-lean] host=$(hostname) arch=$(uname -m) job=${SLURM_JOB_ID:-none}"
echo "[clustera-lean] OMP_NUM_THREADS=$OMP_NUM_THREADS -> nproc=$(nproc) (was 1); nproc --all=$(nproc --all)"
[ "$(uname -m)" = "aarch64" ] || { echo "[clustera-lean] NOT aarch64 -- wrong machine"; exit 2; }

# ---------------------------------------------------------------- 1. elan + Lean toolchain
export ELAN_HOME=$ELAN_ROOT
export PATH=$ELAN_ROOT/bin:$PATH
if [ ! -x "$ELAN_ROOT/bin/lake" ]; then
  echo "[clustera-lean] === 1. installing elan into $ELAN_ROOT"
  mkdir -p "$ELAN_ROOT"
  # -y: no prompt. --default-toolchain none: the project's `lean-toolchain` decides, so this
  # never pins a version the lakefile disagrees with.
  curl -sSfL https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh \
    | sh -s -- -y --no-modify-path --default-toolchain none
  RC=$?
  [ $RC -eq 0 ] || { echo "[clustera-lean] elan install failed rc=$RC"; exit $RC; }
else
  echo "[clustera-lean] === 1. elan already present"
fi
"$ELAN_ROOT/bin/elan" --version || exit 3

# ---------------------------------------------------------------- 2. the project skeleton
echo "[clustera-lean] === 2. project skeleton at $PROJ"
mkdir -p "$PROJ"
for f in lean-toolchain lakefile.lean lakefile.toml lake-manifest.json Main.lean TmpProjDir.lean; do
  [ -f "$SRC/$f" ] && cp -n "$SRC/$f" "$PROJ/$f" 2>/dev/null
done
echo "[clustera-lean] toolchain: $(cat "$PROJ/lean-toolchain" 2>/dev/null)"
cd "$PROJ" || exit 4
# Installs the toolchain named by lean-toolchain, for THIS architecture.
"$ELAN_ROOT/bin/lake" --version || exit 5

# ---------------------------------------------------------------- 3. mathlib
# `lake exe cache get` downloads PREBUILT oleans -- which Mathlib publishes for x86_64 only.
# It is tried anyway because when it works it turns hours into minutes, and its failure is
# free. A miss falls through to a real build.
# COMPLETENESS IS A COUNT, NOT AN EXISTENCE CHECK. The first version of this guard skipped
# the whole build after finding ONE olean, on a tree that had 11 of the ~7,220 ClusterB has.
# A partial Mathlib is the worst outcome: it imports far enough to look installed and fails
# on whichever file the run happens to need.
HAVE=$(find "$PROJ/.lake" -name '*.olean' 2>/dev/null | wc -l)
EXPECT=${EXPECT_OLEANS:-6000}
if [ "$HAVE" -ge "$EXPECT" ]; then
  echo "[clustera-lean] === 3. mathlib already built ($HAVE oleans >= $EXPECT); skipping"
else
  echo "[clustera-lean] === 3. mathlib: have $HAVE oleans, need >= $EXPECT -- building"
  if [ -d "$PROJ/.lake/packages/mathlib" ]; then
    echo "[clustera-lean] dependencies already resolved ($(du -sh "$PROJ/.lake" | cut -f1))"
  else
    echo "[clustera-lean] resolving dependencies"
    "$ELAN_ROOT/bin/lake" update -R 2>&1 | tail -20
  fi
  # THE PREBUILT CACHE IS TIME-BOXED, because its failure mode is SLOW, not loud.
  #     On ClusterA every one of its 7,199 downloads fails with
  #         OpenSSL/3.0.8: error:16000069:STORE routines::unregistered scheme
  #     -- from a curl bundled in the toolchain, NOT the system one (OpenSSL 3.5.1, which
  #     reaches the cache host fine). `cache get` retries all 7,199 anyway, which burned
  #     ~25 minutes of a reservation to arrive at the build it was always going to do.
  #     A miss must cost seconds, so it is bounded and its failure is ignored.
  echo "[clustera-lean] trying the prebuilt cache, time-boxed (it fails on this machine)"
  timeout 120 "$ELAN_ROOT/bin/lake" exe cache get 2>&1 | tail -4
  echo "[clustera-lean] cache attempt done; proceeding to build"
  # `lake build` WITH NO TARGET BUILDS THE DEFAULT TARGET, WHICH IS NOT MATHLIB.
  #     The package's `@[default_target]` is `lean_lib TmpProjDir`, whose root imports only
  #     `TmpProjDir.Basic`. So a bare `lake build` finished "successfully" in 4 jobs, built
  #     two local modules, touched no dependency, and left 13 oleans on disk -- a green exit
  #     code for a Mathlib that does not exist. The dependency has to be named.
  echo "[clustera-lean] building Mathlib -- this is the long step (~7,200 modules)"
  "$ELAN_ROOT/bin/lake" build Mathlib 2>&1 | tail -30
  RC=${PIPESTATUS[0]}
  echo "[clustera-lean] lake build Mathlib rc=$RC  oleans=$(find "$PROJ/.lake" -name '*.olean' 2>/dev/null | wc -l)"
  # REPL is what `lean_interact` drives; it is a separate dependency and equally unbuilt by
  # the default target.
  echo "[clustera-lean] building REPL"
  "$ELAN_ROOT/bin/lake" build REPL 2>&1 | tail -8
  echo "[clustera-lean] building the local library"
  "$ELAN_ROOT/bin/lake" build 2>&1 | tail -8
fi
OLEANS=$(find "$PROJ/.lake" -name '*.olean' 2>/dev/null | wc -l)
echo "[clustera-lean] oleans built: $OLEANS"

# ---------------------------------------------------------------- 4. the harness venvs
echo "[clustera-lean] === 4. host venvs (aarch64 wheels, same pins)"
# PYTHON 3.12 IS REQUIRED, AND CLUSTERA'S NEWEST MODULE IS 3.11.8.
#     `mistral-vibe==2.24.2` -- the agent runtime the whole harness is built on -- declares
#     `Requires-Python >=3.12`, so pip on 3.11 rejects EVERY published version and ends with
#     "No matching distribution found for mistral-vibe". ClusterB has 3.12.11 from
#     /opt/apps; ClusterA's Lmod tops out at 3.11.8, so the interpreter has to be brought in.
#
#     A prebuilt standalone CPython is used rather than compiling one: it is a single tarball
#     with no toolchain dependency, and it is the same family of build `uv` ships. Installed
#     under /work so both the login and compute nodes see it.
#
#     ClusterA lands on 3.12.14 against ClusterB's 3.12.11. Same minor version, so every pin in
#     the requirements files resolves identically; the patch difference is not something any
#     of these packages distinguishes.
PY312_ROOT=$CLUSTERA_ROOT/python3.12
find_py312() {
  for c in "$PY312_ROOT/bin/python3" /opt/apps/gcc14/cuda12/python3/3.12*/bin/python3 \
           "$(command -v python3.12 || true)"; do
    [ -x "$c" ] || continue
    case "$("$c" -V 2>&1)" in *3.12*|*3.13*) echo "$c"; return 0;; esac
  done
  return 1
}
PY=$(find_py312 || true)
if [ -z "${PY:-}" ]; then
  echo "[clustera-lean] no python >= 3.12 on this machine; fetching a standalone build"
  URL=$(curl -sS "https://api.github.com/repos/astral-sh/python-build-standalone/releases?per_page=5" \
        | grep -oE "https://[^\"]*cpython-3\.12\.[0-9]+[^\"]*aarch64-unknown-linux-gnu-install_only\.tar\.gz" \
        | head -1)
  if [ -z "$URL" ]; then echo "[clustera-lean] could not resolve a CPython 3.12 asset"; exit 8; fi
  echo "[clustera-lean] $URL"
  mkdir -p "$PY312_ROOT"
  curl -sSL "$URL" | tar -xz -C "$PY312_ROOT" --strip-components=1
  PY=$(find_py312 || true)
  [ -n "${PY:-}" ] || { echo "[clustera-lean] standalone python did not install"; exit 8; }
fi
echo "[clustera-lean] building venvs with $PY ($("$PY" -V 2>&1))"
case "$("$PY" -V 2>&1)" in
  *3.12*|*3.13*) ;;
  *) echo "[clustera-lean] REFUSING: $PY is $("$PY" -V 2>&1); mistral-vibe needs >= 3.12"; exit 6;;
esac
for e in vibe_env mcp_env; do
  T=$CLUSTERA_ROOT/$e
  # "Exists" is not "usable". The first attempt built both of these with /usr/bin/python3
  # (3.9) and installed NOTHING, and a plain existence check would keep them forever --
  # the same class of mistake as skipping the Mathlib build after finding one olean.
  if [ -x "$T/bin/python3" ]; then
    HAVE_V=$("$T/bin/python3" -V 2>&1)
    HAVE_N=$("$T/bin/python3" -m pip freeze 2>/dev/null | wc -l)
    WANT_N=$(grep -c . "$REQ/$e.requirements.txt" 2>/dev/null || echo 0)
    case "$HAVE_V" in
      *3.12*|*3.13*) if [ "$HAVE_N" -ge "$WANT_N" ]; then
                    echo "[clustera-lean] $e OK ($HAVE_V, $HAVE_N packages)"; continue
                  fi;;
    esac
    echo "[clustera-lean] $e is unusable ($HAVE_V, $HAVE_N/$WANT_N packages) -- rebuilding"
    rm -rf "$T"
  fi
  "$PY" -m venv "$T" || { echo "[clustera-lean] venv $e failed"; continue; }
  "$T/bin/python3" -m pip install -q --upgrade pip
  # Exact pins. A rebuild that resolves different versions is a DIFFERENT harness, and the
  # harness is the variable under study -- so a pin that cannot be met is reported, not relaxed.
  "$T/bin/python3" -m pip install -r "$REQ/$e.requirements.txt" > "$CLUSTERA_ROOT/$e.pip.log" 2>&1
  RC=$?
  if [ $RC -ne 0 ]; then
    echo "[clustera-lean] $e: pip rc=$RC -- pins that could not be met on aarch64:"
    grep -iE "^ERROR: (No matching|Could not|Cannot)" "$CLUSTERA_ROOT/$e.pip.log" | head -8
  fi
  echo "[clustera-lean] $e: $("$T/bin/python3" -m pip freeze 2>/dev/null | wc -l) packages"
done

# ---------------------------------------------------------------- 5. the problem sources
# `.lean` text is architecture-neutral, so these are copied rather than regenerated.
echo "[clustera-lean] === 5. problem sources"
if [ -d "$SRC/TmpProjDir" ]; then
  mkdir -p "$PROJ/TmpProjDir"
  cp -rn "$SRC/TmpProjDir/." "$PROJ/TmpProjDir/" 2>/dev/null
  echo "[clustera-lean] problem files: $(ls -1 "$PROJ/TmpProjDir" 2>/dev/null | wc -l)"
fi

# ---------------------------------------------------------------- 6. the canary
echo "[clustera-lean] === 6. does Lean actually compile here?"
FINAL=$(find "$PROJ/.lake" -name '*.olean' 2>/dev/null | wc -l)
if [ "$FINAL" -lt "$EXPECT" ]; then
  echo "[clustera-lean] SKIPPING the canary: only $FINAL oleans (need >= $EXPECT), so Mathlib"
  echo "[clustera-lean] did not build. The canary would fail for that reason and say nothing."
  exit 7
fi
cat > /tmp/canary.lean <<'LEAN'
import Mathlib
theorem canary_add_comm (a b : Nat) : a + b = b + a := by omega
LEAN
cd "$PROJ" && timeout 900 "$ELAN_ROOT/bin/lake" env "$ELAN_ROOT/bin/lean" /tmp/canary.lean
RC=$?
echo "[clustera-lean] canary rc=$RC  ($([ $RC -eq 0 ] && echo 'Mathlib compiles on aarch64' || echo 'NOT USABLE YET'))"
echo "[clustera-lean] done"
exit $RC
