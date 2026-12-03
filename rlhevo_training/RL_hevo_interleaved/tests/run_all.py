#!/usr/bin/env python3
"""Every suite that runs without a cluster. Do this first, and after any change.

    python3 tests/run_all.py

What it does NOT cover is stated in `test_units.py`'s docstring and in README's "Before the
first real epoch": the encoding (needs the real tokenizer -> `interleave.py verify --parity`)
and the verdicts (need Lean -> `harness_evolution/tests/run_all.py`, which owns them).
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SUITES = [("unit tests", [sys.executable, str(HERE / "test_units.py")])]


def main() -> int:
    failed = []
    for name, cmd in SUITES:
        print(f"\n{'=' * 70}\n== {name}\n{'=' * 70}")
        if subprocess.call(cmd, cwd=str(HERE.parent)) != 0:
            failed.append(name)
        print(f"-> {name}: {'FAIL' if name in failed else 'PASS'}")
    print("\n" + ("SUITES FAILED: " + ", ".join(failed) if failed else "ALL SUITES PASS"))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
