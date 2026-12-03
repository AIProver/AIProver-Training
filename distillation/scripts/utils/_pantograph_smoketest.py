#!/usr/bin/env python3
"""Smoke test for Pantograph startup. Run with the project venv:

    .venv/bin/python scripts/utils/_pantograph_smoketest.py

Checks, in order, printing PASS/FAIL for each:

  1. toolchain match      -> the installed pantograph REPL and repos/mathlib4 agree on Lean version
  2. server init          -> Server boots with Mathlib imported and emits its ready signal
  3. trivial proof        -> a proof that should compile is reported valid
  4. broken proof         -> a proof that should not compile is reported invalid
  5. backend used         -> the checks above went through Pantograph, not the subprocess fallback

Mathlib dir comes from $MATHLIB4_DIR (falls back to repos/mathlib4).
Startup budget comes from $MOME_PANTOGRAPH_STARTUP_TIMEOUT (default 600s).
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from utils.verifier import (  # noqa: E402
    PANTOGRAPH_PIN,
    PantographVerifier,
    check_toolchain_match,
)

MATHLIB4_DIR = Path(os.environ.get("MATHLIB4_DIR", ROOT / "repos" / "mathlib4"))

GOOD = """theorem mome_smoketest_good (n : Nat) : n + 0 = n := by simp"""
BAD = """theorem mome_smoketest_bad (n : Nat) : n + 1 = n := by simp"""

failures = 0


def report(name: str, ok: bool, detail: str = "") -> None:
    global failures
    if not ok:
        failures += 1
    print(f"[{'PASS' if ok else 'FAIL'}] {name}{f' — {detail}' if detail else ''}", flush=True)


def main() -> int:
    print(f"mathlib4: {MATHLIB4_DIR}", flush=True)

    compatible, pg_tc, project_tc = check_toolchain_match(MATHLIB4_DIR)
    report(
        "toolchain match",
        compatible,
        f"pantograph=Lean {pg_tc or '?'} project=Lean {project_tc or '?'}"
        + ("" if compatible else f'; fix: pip install --force-reinstall --no-deps "pantograph @ {PANTOGRAPH_PIN}"'),
    )
    if not compatible:
        print("\nToolchain mismatch — skipping the remaining checks.", flush=True)
        return 1

    verifier = PantographVerifier(MATHLIB4_DIR)
    t0 = time.perf_counter()
    try:
        verifier.ensure_server(timeout=120)
        report("server init", True, f"ready in {time.perf_counter() - t0:.1f}s")
    except Exception as e:
        report("server init", False, str(e))
        return 1

    good = verifier.verify_formal_proof(GOOD, timeout=120)
    report("trivial proof valid", good["pass1"] and good["valid"],
           f"{good['lean_error_type']} in {good['elapsed']:.2f}s {good['output'][:120]}")

    bad = verifier.verify_formal_proof(BAD, timeout=120)
    report("broken proof rejected", not bad["pass1"],
           f"{bad['lean_error_type']} in {bad['elapsed']:.2f}s")

    # A silent fall back to the lean subprocess still returns correct verdicts,
    # just ~10x slower — so assert the fast path was actually the one used.
    report("no subprocess fallback", not verifier._server_failed)

    print(f"\n{'ALL CHECKS PASSED' if failures == 0 else f'{failures} CHECK(S) FAILED'}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
