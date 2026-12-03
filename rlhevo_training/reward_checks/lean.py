#!/usr/bin/env python3
"""ACTUALLY RUN LEAN. The gathering half of checks 1 and 2.

WHY THIS IS SEPARATE FROM THE CHECKS. `typecheck.check()` and `completeness.check()` SCORE
evidence; this PRODUCES it. Keeping them apart is what lets the scoring layer be tested over
396 recorded attempts in a second, and it is also what the production path needs: in RL and in
harness evolution the pipeline already runs Lean ONCE PER BATCH (`regrade` for type-correctness
and the axiom gate, `grade_semantic_equivalence` for BEq+) and the checks consume that. A Lean
REPL per rollout would OOM the node -- Mathlib alone is ~4.3 GB resident, and `scoring.py`'s
docstring is explicit that this is why grading is batched.

SO WHAT IS THIS FOR.
    * Validating the checks against REAL Lean rather than against recorded labels, which is
      the only way to know the evidence adapter reads what Lean actually emits.
    * A standalone path for anything that is not inside the batched pipeline.
    Measured: ~11 s per file against a built Mathlib. That is the number that makes the
    per-rollout design impossible, and it is why this is not on the RL hot path.

ONE COMPILE ANSWERS BOTH QUESTIONS, the same trick `regrade.axiom_check` uses: `#print axioms`
is appended after the file, so a single invocation yields the elaboration verdict AND the axiom
set of every declaration.
"""
from __future__ import annotations

import os
import re
import subprocess
import tempfile
from pathlib import Path

# NO HARDCODED HOST PATHS. `env.py` resolves these from the explicit argument, then the
# environment, then the pipeline config -- and RAISES if none answers. A default baked in from
# the machine this was written on is the bug that only appears on the compute node.
TIMEOUT = int(os.environ.get("LEAN_TIMEOUT", "600"))

# `theorem foo`, `lemma foo`, and the namespaces still open at the end of the file, so
# `#print axioms` is given a name it can resolve. Same reasoning as `regrade._open_namespaces`:
# the probe is appended AFTER any `end MyNs`, so an unqualified name fails to resolve.
_DECL_RE = re.compile(r"^\s*(?:private\s+|protected\s+|noncomputable\s+)*(?:theorem|lemma)\s+"
                      r"([A-Za-z_][A-Za-z0-9_'.]*)", re.M)
_NS_OPEN = re.compile(r"^\s*namespace\s+([A-Za-z_][A-Za-z0-9_'.]*)", re.M)
_NS_END = re.compile(r"^\s*end\s+([A-Za-z_][A-Za-z0-9_'.]*)", re.M)
_AXIOMS_RE = re.compile(r"'([^']+)'\s+depends on axioms:\s*\[([^\]]*)\]")
_NO_AXIOMS_RE = re.compile(r"'([^']+)'\s+does not depend on any axioms")


def _open_namespaces(text: str) -> list[str]:
    stack: list[str] = []
    for line in (text or "").splitlines():
        m = _NS_OPEN.match(line)
        if m:
            stack.append(m.group(1))
            continue
        m = _NS_END.match(line)
        if m and stack and stack[-1] == m.group(1):
            stack.pop()
    return stack


def run(lean_src: str, *, project: Path | None = None,
        with_axioms: bool = True) -> dict:
    """Compile `lean_src` and, optionally, probe its axioms. -> evidence for checks 1 and 2.

    Returns {elaborated, errors, axioms, probe_ok}. `axioms` is None when no declaration name
    could be extracted or the probe itself failed -- NOT an empty list, because "no axioms
    found" and "we could not look" are different facts and only one of them is reassuring.
    """
    from .env import lake_bin, mathlib_project
    project = Path(project) if project else mathlib_project()
    lake = lake_bin()
    names = _DECL_RE.findall(lean_src or "")
    probe = ""
    if with_axioms and names:
        prefix = ".".join(_open_namespaces(lean_src)) 
        prefix = prefix + "." if prefix else ""
        probe = "\n" + "\n".join(f"#print axioms {prefix}{n}" for n in names) + "\n"

    with tempfile.NamedTemporaryFile("w", suffix=".lean", dir=project, delete=False) as fh:
        fh.write((lean_src or "") + probe)
        path = Path(fh.name)
    try:
        r = subprocess.run([lake, "env", "lean", str(path)], cwd=project,
                           capture_output=True, text=True, timeout=TIMEOUT)
        out = (r.stdout or "") + "\n" + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return {"elaborated": None, "errors": f"Lean timed out after {TIMEOUT}s",
                "axioms": None, "probe_ok": False}
    finally:
        path.unlink(missing_ok=True)

    axioms: list[str] | None = None
    if probe:
        found: list[str] = []
        for _decl, axs in _AXIOMS_RE.findall(out):
            for a in (x.strip() for x in axs.split(",")):
                if a and a not in found:
                    found.append(a)
        if found or _NO_AXIOMS_RE.search(out):
            axioms = found

    # `#print axioms` writes to stdout as `info:`; a real failure is a non-zero exit with an
    # `error:` line. The probe lines are stripped so they cannot be mistaken for diagnostics.
    errors = "\n".join(l for l in out.splitlines()
                       if "depends on axioms" not in l
                       and "does not depend on any axioms" not in l
                       and "lakefile.lean and lakefile.toml" not in l).strip()
    # THE TEMP PATH OUT OF THE DIAGNOSTICS, line:col kept. Lean prefixes every message with the
    # file it compiled, which here is a randomly-named scratch file inside the project. Left in,
    # it does two bad things: the certificate stops being reproducible (the name changes every
    # call, so two identical rollouts produce different text), and a host path leaks into the
    # words the harness mutator reads and could learn to imitate.
    errors = errors.replace(str(path), "<answer>").replace(path.name, "<answer>")
    return {"elaborated": r.returncode == 0, "errors": errors,
            "axioms": axioms, "probe_ok": axioms is not None}
