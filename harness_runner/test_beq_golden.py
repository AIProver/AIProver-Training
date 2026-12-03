#!/usr/bin/env python3
"""Behavioural lock for the BEq wrapper. Run BEFORE and AFTER any refactor; diff the output.

    python3 test_beq_golden.py --write golden.json      # capture current behaviour
    python3 test_beq_golden.py --check golden.json      # assert nothing moved

WHY THIS EXISTS
    The statement-comparison helpers are about to move (out of harness_runner/grade_semantic_equivalence.py, into
    lean_interaction next to the metric they wrap). A refactor that silently changes a verdict
    is worse than no refactor: every number the evolution loop produces would shift for a
    reason nobody recorded. So behaviour is pinned here first, mechanically, rather than
    re-argued afterwards.

    The pure-Python half (splitting, context merging) runs over the REAL LoCoLib corpus and
    needs no Lean, so it is cheap enough to be the primary net -- 18,757 rows is far better
    coverage than any hand-written fixture set. The Lean half pins the verdicts that actually
    matter, including the known false positive, on a handful of pairs with known answers.

    `--check` compares against the recorded file and exits non-zero on ANY difference.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPO / "lean_interaction"))

CORPUS = [
    "data/locobench/train/train_algebraic_structures.jsonl",
    "data/locobench/train/train_foundations_logic.jsonl",
    "data/locobench/train/train_number_theory.jsonl",
]

H = "import Mathlib\n\n"
# (name, gold, generated, what we believe today)
PAIRS = [
    ("identical",
     H + "theorem g (a b : Nat) : a + b = b + a := by ring",
     H + "theorem q (a b : Nat) : a + b = b + a := by ring"),
    ("commuted",
     H + "theorem g (a b : Nat) : a + b = b + a := by ring",
     H + "theorem q (a b : Nat) : b + a = a + b := by ring"),
    ("renamed binders",
     H + "theorem g (x y : Nat) : x * y = y * x := by ring",
     H + "theorem q (m n : Nat) : m * n = n * m := by ring"),
    ("weakened forall->instance (known false positive)",
     H + "theorem g (n : Nat) : n + 0 = n := by simp",
     H + "theorem q : (0:Nat) + 0 = 0 := by simp"),
    ("unrelated",
     H + "theorem g (a b : Nat) : a + b = b + a := by ring",
     H + "theorem q (a b : Nat) : a * b = b * a := by ring"),
    ("generated strictly stronger",
     H + "theorem g (n : Nat) : n <= n + 1 := by omega",
     H + "theorem q (n m : Nat) : n <= n + m := by omega"),
    ("gold does not elaborate",
     H + "theorem g (n : Nat) : Totally.Fake.Thing n = 0 := by rfl",
     H + "theorem q (n : Nat) : n + 0 = n := by simp"),
    ("generated is sorry (statement still right)",
     H + "theorem g (a b : Nat) : a + b = b + a := by ring",
     H + "theorem q (a b : Nat) : a + b = b + a := by sorry"),
]


def load_corpus() -> list[dict]:
    rows = []
    for f in CORPUS:
        p = REPO / f
        if not p.is_file():
            continue
        for line in p.read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows


def pure_python_snapshot(mod) -> dict:
    """Splitting + context merging over the whole corpus. No Lean, fully deterministic."""
    rows = load_corpus()
    n = dangling = no_decl = attached = 0
    # A stable digest over every (ctx, decl) pair: catches ANY change in splitting, not just
    # the properties we thought to assert.
    h_ctx = hashlib.sha256()
    h_decl = hashlib.sha256()
    h_merge = hashlib.sha256()
    for r in rows:
        gold = (r.get("output_lean-thm-proof-pair") or r.get("formal_proof") or "")
        if not gold.strip():
            continue
        n += 1
        ctx, decl = mod.split_lean(gold)
        h_ctx.update(ctx.encode()); h_ctx.update(b"\0")
        h_decl.update(decl.encode()); h_decl.update(b"\0")
        if not decl:
            no_decl += 1
            continue
        last = ctx.splitlines()[-1].strip() if ctx.splitlines() else ""
        if last.endswith(" in") or last == "in":
            dangling += 1
        d0 = decl.splitlines()[0].strip()
        if d0.endswith(" in") or d0.startswith("@[") or d0.endswith("-/"):
            attached += 1
        # merge with itself: the identity case, which is where universe duplication bit
        h_merge.update(mod.merge_contexts(ctx, ctx).encode()); h_merge.update(b"\0")
    return {
        "rows": n,
        "no_decl": no_decl,
        "context_ends_dangling": dangling,
        "decl_starts_with_modifier": attached,
        "sha_contexts": h_ctx.hexdigest()[:32],
        "sha_decls": h_decl.hexdigest()[:32],
        "sha_self_merged": h_merge.hexdigest()[:32],
    }


def lean_snapshot(mod, mathlib: str) -> dict:
    """Verdicts on the known-answer pairs. Needs a built Mathlib project."""
    from lean_interact import AutoLeanServer, Command, LeanREPLConfig
    from lean_interact.project import LocalProject

    cfg = LeanREPLConfig(project=LocalProject(directory=mathlib, auto_build=False),
                         cache_dir=str(Path.home() / ".cache/lean_interact"), verbose=False)
    server = AutoLeanServer(config=cfg, max_total_memory=1.5, max_process_memory=None)
    base = getattr(server.run(Command(cmd=mod.BASE_IMPORT), timeout=900,
                              add_to_session_cache=True), "env", None)
    if base is None:
        raise SystemExit("could not import Mathlib")

    cache = {"": base}

    def get_env(ctx):
        if ctx in cache:
            return cache[ctx]
        o = server.run(Command(cmd=ctx, env=base), timeout=600, add_to_session_cache=True)
        e = getattr(o, "env", None)
        if e is None:
            return None
        if [m for m in (getattr(o, "messages", None) or [])
                if getattr(m, "severity", None) == "error"]:
            return None
        cache[ctx] = e
        return e

    out = {}
    for name, gold, gen in PAIRS:
        c = mod.score_one(gen, gold, server, get_env, 60)
        # Only the fields that constitute the VERDICT. Timings and free text are excluded so
        # the lock does not fail on noise.
        out[name] = {k: c.get(k) for k in (
            "status", "beql", "beq_plus", "beq_plus_fwd", "beq_plus_bwd", "bwd_attempted",
            "closed_by_fwd", "closed_by_bwd", "direction_failure",
            "beq_plus_trustworthy", "trivially_provable")}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", type=Path)
    ap.add_argument("--check", type=Path)
    ap.add_argument("--module", default="grade_semantic_equivalence",
                    help="module providing split_lean/merge_contexts/score_one "
                         "(use the new location after the refactor)")
    ap.add_argument("--mathlib-root", default=None,
                    help="built Lean project; omit to run the pure-Python half only")
    a = ap.parse_args()
    if not (a.write or a.check):
        ap.error("--write or --check required")

    mod = __import__(a.module)
    snap = {"module": a.module, "pure_python": pure_python_snapshot(mod)}
    if a.mathlib_root:
        snap["lean"] = lean_snapshot(mod, a.mathlib_root)

    if a.write:
        a.write.write_text(json.dumps(snap, indent=1, sort_keys=True) + "\n")
        print(json.dumps(snap, indent=1, sort_keys=True))
        print(f"\nwrote {a.write}")
        return 0

    want = json.loads(a.check.read_text())
    bad: list[str] = []
    skipped: list[str] = []
    for section in ("pure_python", "lean"):
        if section not in want:
            continue
        if section not in snap:
            # Not a failure: the pure-Python half is the cheap gate you run while iterating,
            # and it must be usable without a Mathlib project. But it is announced loudly,
            # because "the check passed" must never be mistaken for "everything was checked".
            skipped.append(section)
            continue
        for k, v in want[section].items():
            got = snap[section].get(k)
            if got != v:
                bad.append(f"{section}.{k}: was {v!r}, now {got!r}")
    if bad:
        print("BEHAVIOUR CHANGED:")
        for b in bad:
            print(f"  {b}")
        return 1
    checked = [s for s in ("pure_python", "lean") if s in want and s not in skipped]
    print(f"OK: {', '.join(checked) or 'nothing'} identical to {a.check}")
    if skipped:
        print(f"!! NOT CHECKED: {', '.join(skipped)} -- rerun with --mathlib-root before "
              f"trusting this as a full verification.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
