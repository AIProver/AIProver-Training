#!/usr/bin/env python3
"""Can the reward manager actually GRADE, from inside the trainer's container?

The reward manager runs in the trainer process, which runs under apptainer. Both graders it
drives are subprocesses launched with `sys.executable` -- so they inherit the CONTAINER's
interpreter, not the login shell's, and `lean_env` on the host is irrelevant to them.

This is the shape of failure that check exists for: a semantic pass that cannot import
`lean_interact` exits non-zero, every BEq+ certificate stays `pending`, and `classify` reads
that as "compiled, not equivalent". The mean reward looks plausible and the run trains on a
ceiling. `reward_manager` now fails the step on it; this says so BEFORE the reservation.
"""
import importlib.util
import os
import platform
import shutil
import socket
import sys

# The package is on PYTHONPATH at its real, mirrored path -- NOT bound to /pkg, because
# `config.REPO` is `parents[3]` and only resolves at the right depth.


def main() -> int:
    bad = 0

    def check(ok: bool, label: str, detail: str, note: str = "") -> None:
        nonlocal bad
        bad += 0 if ok else 1
        suffix = "" if ok else (f"   <- {note}" if note else "")
        print(f"    {'OK  ' if ok else 'FAIL'} {label:34s} {detail}{suffix}", flush=True)

    print(f"    sys.executable = {sys.executable}")

    # The semantic grader's one hard dependency. Nothing else in this list can substitute.
    check(importlib.util.find_spec("lean_interact") is not None,
          "import lean_interact", "verlenv + container site-packages",
          "the semantic pass exits non-zero and every rollout tops out at `compiles`")

    # apptainer mounts $HOME by default, so elan usually survives without an explicit bind --
    # but the trainer binds only /verlenv /rayenv /scratch /work /tmp, so it is worth saying.
    elan = os.environ.get("AGENT_ELAN") or os.path.expanduser("~/.elan")
    check(os.path.isdir(elan), "elan toolchain visible", elan,
          "the Lean canary cannot compile and grade_scattered raises on every step")
    lean_bin = shutil.which("lean") or os.path.join(elan, "bin", "lean")
    check(os.path.exists(lean_bin), "lean binary", lean_bin, "no type verdict is possible")

    # EXISTENCE IS NOT ENOUGH WHEN /work IS SHARED AND THE CLUSTERS ARE DIFFERENT ARCHES.
    #
    # storage is mounted on BOTH machines, so `/work/PROJECT/USER/clusterb/...` resolves
    # perfectly from ClusterA -- and every .olean, venv and compiled wheel under it is x86_64,
    # which an aarch64 node cannot load. A bare `os.path.exists` therefore reports OK for a
    # tree that cannot possibly run, which is the most expensive kind of green.
    #
    # The machine's own name is the cheap, reliable discriminator: these paths are
    # per-cluster by construction (`cluster.rl_env`), so one naming another cluster means
    # the wrong overlay was applied, whatever `uname -m` says.
    machine = _machine()
    # An unrecognised machine accuses nobody: the check exists to catch a KNOWN other
    # cluster's tree, not to fail whenever the identifier moves.
    others = ({"clusterb", "clustera"} - {machine}) if machine != "unknown" else set()
    print(f"    machine = {machine} ({platform.machine()})")
    for var in ("AGENT_MATHLIB", "BEQ_MATHLIB_ROOT", "AGENT_VIBE_HOST", "AGENT_MCP_HOST"):
        v = os.environ.get(var, "")
        if not v or not os.path.exists(v):
            check(False, var, v or "<unset>", "not visible in here")
            continue
        foreign = sorted(o for o in others if f"/{o}/" in v or v.endswith(f"/{o}"))
        # The note is built ONLY when there is something to report. Formatting it eagerly
        # indexed `foreign[0]` on the passing path and raised IndexError -- so the check
        # crashed precisely when the configuration was CORRECT, and took the rest of the
        # report with it.
        note = (f"this is {foreign[0]}'s tree, read over shared /work -- it is built for "
                f"that architecture and cannot run here") if foreign else ""
        check(not foreign, var, v, note)



    # BaseException, not Exception: this step loads the whole config, which pulls in
    # `hevo_link`. When that died the report simply STOPPED after the previous line and the
    # job still reported exit 0 -- a probe that can lose its own verdict is not a probe.
    try:
        from rlhevo.config import Config
        cfg = Config.load(os.environ["RLHEVO_CONFIG"])
        g = cfg.paths.semantic_grader
        check(os.path.exists(g), "semantic_grader script", str(g), "cannot be launched")
    except BaseException as e:                                      # noqa: BLE001
        check(False, "rlhevo config loads", f"{type(e).__name__}: {e}")

    print(f"[epochcfg] grading-env failures: {bad}")
    return 1 if bad else 0


def _machine() -> str:
    """Which cluster this is.

    `HPC_SYSTEM` FIRST, because the compute nodes are not named after their cluster:
    ClusterA's are `c642-061`, which contains neither "clustera" nor "clusterb". Reading
    `SLURMD_NODENAME` therefore matched nothing, and every path was reported as belonging to
    some other machine -- flagging ClusterA's own freshly built Mathlib as foreign. A check that
    cries wolf on the correct configuration is worse than no check.

    The FQDN (`c642-082.clustera.example.org`) is the fallback; the bare node name is last
    and is only ever a "don't know", which is treated as "do not accuse".
    """
    for candidate in (os.environ.get("HPC_SYSTEM", ""),
                      socket.getfqdn(),
                      os.environ.get("SLURMD_NODENAME", "")):
        low = (candidate or "").lower()
        for name in ("clusterb", "clustera"):
            if name in low:
                return name
    return "unknown"


if __name__ == "__main__":
    sys.exit(main())
