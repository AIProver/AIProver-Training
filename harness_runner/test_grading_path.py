#!/usr/bin/env python3
"""Regression tests for the grading path: the selftest canary, and thread safety.

    TREE=<dir with grader.py and lean_harness.py>  python3 verify_fixes.py

Must FAIL against HEAD's copies and PASS against the fixed ones -- otherwise the test proves
nothing about the fix.
"""
import ast, os, sys, subprocess, tempfile, threading, importlib.util
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

TREE = Path(os.environ.get("TREE", Path(__file__).resolve().parent))
TMP = Path(tempfile.mkdtemp(prefix="grading_path_test_"))
# The grader resolves these at IMPORT time, so they must be set before the import below.
os.environ["AGENT_ELAN"] = str(Path.home() / ".elan")
os.environ["AGENT_GRADER"] = str(TREE / "grade_type_correctness.py")
sys.path.insert(0, str(TREE))

fails = 0
def check(name, ok, detail=""):
    global fails
    print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    if detail: print(f"        {detail}")
    if not ok: fails += 1


# ---------------------------------------------------------------- BUG 1
print("\nBUG 1: selftest() reads a bare global CANARY that lives in the grader module")
HARNESS = Path(os.environ.get("HARNESS",
    Path(__file__).resolve().parents[1] / "harness" / "lean_harness.py"))
hsrc = HARNESS.read_text()
tree = ast.parse(hsrc)

# Real globals of the harness module (comments and docstrings excluded by construction).
assigned = set()
for n in tree.body:
    if isinstance(n, (ast.Assign, ast.AnnAssign)):
        for t in ([n.target] if isinstance(n, ast.AnnAssign) else n.targets):
            if isinstance(t, ast.Name): assigned.add(t.id)
    elif isinstance(n, (ast.FunctionDef, ast.ClassDef)): assigned.add(n.name)
    elif isinstance(n, (ast.Import, ast.ImportFrom)):
        for al in n.names: assigned.add((al.asname or al.name).split(".")[0])

# Does any function READ a name the module never defines? That is the NameError, statically.
undefined = []
for fn in [x for x in ast.walk(tree) if isinstance(x, ast.FunctionDef)]:
    local = {a.arg for a in fn.args.args} | {a.arg for a in fn.args.kwonlyargs}
    for nd in ast.walk(fn):
        if isinstance(nd, ast.Assign):
            for t in nd.targets:
                if isinstance(t, ast.Name): local.add(t.id)
        elif isinstance(nd, (ast.For, ast.comprehension)):
            tgt = nd.target
            if isinstance(tgt, ast.Name): local.add(tgt.id)
        elif isinstance(nd, ast.withitem) and isinstance(nd.optional_vars, ast.Name):
            local.add(nd.optional_vars.id)
    for nd in ast.walk(fn):
        if (isinstance(nd, ast.Name) and isinstance(nd.ctx, ast.Load)
                and nd.id in ("CANARY", "DECL", "CLOSERS", "CONSTS",
                              "VACUOUS_GOAL", "FALSE_HYP")
                and nd.id not in assigned and nd.id not in local
                and nd.id not in dir(__builtins__)):
            undefined.append(f"{nd.id} read in {fn.name}() at line {nd.lineno}")
check("no function reads a grader-only name as a bare global",
      not undefined, "; ".join(undefined) or "clean")

# And the expression selftest actually evaluates must work at runtime.
spec = importlib.util.spec_from_file_location("lh_under_test", HARNESS)
lh = importlib.util.module_from_spec(spec); spec.loader.exec_module(lh)
try:
    val = lh._grader().CANARY
    check("selftest's canary expression resolves", isinstance(val, str) and "theorem" in val)
except Exception as e:
    check("selftest's canary expression resolves", False, f"{type(e).__name__}: {e}")


# ---------------------------------------------------------------- BUG 2
print("\nBUG 2: regrade_workspace mutated module globals under a 20-thread pool")
import grade_type_correctness as grader

N = 8
seen, lock = [], threading.Lock()
real_run = subprocess.run

def fake_run(argv, **kw):
    with lock:
        seen.append({"scratch": argv[-1], "cwd": kw.get("cwd"),
                     "lean_path": kw.get("env", {}).get("LEAN_PATH", "")})
    class R: returncode = 0; stdout = ""; stderr = ""
    return R()

wss = []
for i in range(N):
    ws = TMP / f"ws{i}"; (ws / "proj").mkdir(parents=True, exist_ok=True)
    (ws / "proj" / "lean-toolchain").write_text("leanprover/lean4:v4.23.0\n")
    (ws / "proj" / "Work.lean").write_text(
        f"import Mathlib\ntheorem t{i} (n : Nat) : n + {i} = {i} + n := by ring\n")
    wss.append(ws)

before = (grader.WORK, grader.PROJECT, grader.SOLUTION)
grader.subprocess.run = fake_run
# Stubbed so the project each call was given is VISIBLE in the recorded LEAN_PATH.
grader.lean_path = lambda project=None: f"OLEAN::{project}"
errs = []
try:
    with ThreadPoolExecutor(max_workers=N) as ex:
        for f in [ex.submit(grader.regrade_workspace, w) for w in wss]:
            try: f.result()
            except Exception as e: errs.append(f"{type(e).__name__}: {e}")
finally:
    grader.subprocess.run = real_run

check("no regrade raised", not errs, "; ".join(errs[:2]))
after = (grader.WORK, grader.PROJECT, grader.SOLUTION)
check("module globals unchanged by concurrent regrades", before == after,
      f"before={before[0]}  after={after[0]}")

crossed = [s for s in seen
           if Path(s["scratch"]).parent != Path(s["cwd"])
           or s["lean_path"] != f"OLEAN::{Path(s['cwd'])}/proj"]
check("every compile used its own workspace + project", not crossed,
      f"{len(crossed)} of {len(seen)} calls crossed workspaces")

owners = {Path(s["cwd"]).name for s in seen}
check("all N workspaces represented", owners == {w.name for w in wss}, f"saw {sorted(owners)}")

scratches = [s["scratch"] for s in seen]
check("scratch filenames all distinct (no shared _grade.lean)",
      len(set(scratches)) == len(scratches),
      f"{len(scratches)} calls -> {len(set(scratches))} distinct paths")
check("no leftover scratch files", not [p for w in wss for p in w.glob("_grade.*")])

print(f"\n{'ALL PASS' if not fails else f'{fails} FAILURE(S)'}")
sys.exit(1 if fails else 0)

import shutil; shutil.rmtree(TMP, ignore_errors=True)
