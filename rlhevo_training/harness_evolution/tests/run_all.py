#!/usr/bin/env python3
"""Run everything that does not need a cluster.

    python3 tests/run_all.py

Two suites, and they check different things:

  test_units.py   the classification edge cases, the config invariants, validation, selection,
                  memory and the host-regrade overlay. Every rung case in there is a way the
                  metric could silently lie.
  e2e.py          a whole synthetic run: build a memory, score six rounds, render the mutator
                  prompt each time. This is what catches an unfilled template placeholder, a
                  report section that went empty after a rename, a prompt that has grown to
                  40 kB, or a selection rule that picks one parent every round -- none of
                  which any unit test would notice.

Neither touches SLURM, apptainer, a GPU or a Lean toolchain, so both run on a laptop and in CI.
The parts that DO need those -- the rollouts, the host re-grade's `lean` calls, the semantic
REPL -- are exercised by `evolve.py controls` and the smoke phase on the cluster.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> int:
    rc = 0
    for label, cmd in (("unit tests", [sys.executable, str(HERE / "test_units.py")]),
                       ("end-to-end dry run", [sys.executable, str(HERE / "e2e.py")])):
        print(f"\n{'=' * 78}\n{label}\n{'=' * 78}", flush=True)
        r = subprocess.run(cmd, cwd=str(HERE.parent)).returncode
        rc = rc or r
        print(f"-> {label}: {'PASS' if r == 0 else f'FAIL (rc={r})'}")
    print(f"\n{'ALL SUITES PASS' if rc == 0 else 'FAILURES ABOVE'}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
