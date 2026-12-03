#!/usr/bin/env python3
"""Is the generated STATEMENT closed by the solver tactics alone, with nothing else in scope?

WHY THIS PASS EXISTS -- IT IS WHAT LETS THE LADDER HAVE A REAL GRADIENT

    Every rung below `solved` is reachable without the statement being verified equivalent to
    the gold. So `rungs.compiles` is, by construction, the ceiling of a harness whose policy is
    "emit a trivially true theorem and prove it" -- and that policy is nearly free: the vacuity
    gate in `grade_type_correctness` rejects `True` goals, `False` hypotheses and files that
    declare nothing, but `theorem t (n : Nat) : n = n := rfl` passes all three and compiles
    clean.

    That put the whole design in a bind. Keeping `compiles` low (0.10) bounded the exploit but
    squeezed the bottom of the ladder into 0.02 / 0.05 / 0.10, so the largest available
    improvement -- getting the ~46% of the corpus that produces no type-correct Lean to compile
    at all -- was worth about three standard errors, and the two smaller moves were worth less
    than one. A metric that cannot see progress is not a gradient.

    The way out is not to pick a better number, it is to CLOSE THE EXPLOIT so a bigger number
    is safe. A statement that `tauto` / `simp_all_arith!` / `noncomm_ring` can discharge with
    nothing in scope has not formalized anything, whatever `lean` said about the file. Gate the
    `compiles` rung on that and the trivial-theorem policy stops earning it, which is what makes
    `compiles` worth three times as much as before.

WHAT IT DOES NOT CLOSE, STATED PLAINLY
    A harness that gets the model to state and prove some OTHER real, non-trivial theorem still
    earns `compiles` without being faithful -- the "retrieval" failure. That is not free (it is
    most of the Lean competence the real task needs) and it is highly visible: `solved` stays
    flat while `compiles` climbs, `looks_like_retrieval` spikes, and `fitness.erosion_flags()`
    fires. It is bounded, not eliminated.

THE CHECK IS NOT REIMPLEMENTED HERE
    `independently_provable`, `split_lean` and `normalize_decl` are imported from
    `grade_semantic_equivalence.py` by absolute path, so this pass and the semantic grader's own
    triviality guard cannot disagree about what "trivially provable" means. Its contract is
    already careful in the way this needs: it returns True / False / **None**, where None means
    the check could not be run -- a parse failure, a dead REPL, a timeout -- and is never
    silently a False.

COST
    One `import Mathlib` plus one REPL command per candidate instance, and only for instances
    that COMPILED and were not already verified equivalent -- normally a small minority. In the
    pathological case (a harness that compiles everything) it is 300 commands, which is exactly
    the case worth paying to detect.
"""
from __future__ import annotations

import importlib.util
import time
from pathlib import Path

from . import dataset
from .config import Config
from .io_utils import HevoError, iter_jsonl, read_jsonl, write_jsonl
from .memory import Node

ID = dataset.ID

# Written into each rollout record, so `build_records` and the classifier can read it.
FIELD = "statement_triviality"

# Reasons the check was not attempted. Distinguished from "could not be run" so the report can
# tell "we did not need to ask" from "we asked and the machinery failed".
NOT_NEEDED = "not_needed"


def load_semantic_grader(cfg: Config):
    """Import `grade_semantic_equivalence.py` BY ABSOLUTE PATH, never by module name.

    Same reasoning as `regrade.load_grader`: a file of that name anywhere on `sys.path` would
    otherwise shadow it. It also needs `lean_interaction/` importable, because it imports the
    vendored BEq implementation from there.
    """
    import sys

    path = cfg.paths.semantic_grader
    if not path.is_file():
        raise HevoError(f"semantic grader missing at {path}")
    lean_interaction = path.resolve().parents[2] / "lean_interaction"
    if lean_interaction.is_dir() and str(lean_interaction) not in sys.path:
        sys.path.insert(0, str(lean_interaction))
    spec = importlib.util.spec_from_file_location("_hevo_semantic_grader", path)
    if spec is None or spec.loader is None:
        raise HevoError(f"could not load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def needs_check(cfg: Config, rollout: dict) -> bool:
    """Only instances that would land on a rung guarded by triviality need asking: a finished
    proof not verified equivalent (`compiles`, `compiles_half`), or an elaborating unfinished
    one that matches the gold in one direction (`incomplete_half`), since any trivially weak
    statement follows from the gold in that direction.

    THE SKIP CONDITION MUST BE THE REAL EQUIVALENCE PREDICATE, not `status == "ok" and
    beq_plus`. Those are not the same set, and the difference is exactly the case this gate
    exists for: `beq_plus=True, beql=False, trustworthy=False` is the BEq+ false-positive band
    -- the measured `forall n, n + 0 = n` vs `0 + 0 = 0` case -- where the grader is telling us
    the equivalence may be vacuous. Skipping it credited the instance at the `compiles` rung
    *without* the triviality audit, and it also parked it in `n_triv_unknown` forever, where no
    number of re-runs could clear it and the round became permanently INVALID.

    So this defers to `fitness.classify_semantic`: skip only when the statement is genuinely
    verified equivalent, because then it is at `incomplete_faithful` or `solved` and triviality
    is irrelevant -- a statement equivalent to the gold is as non-trivial as the gold is.
    """
    from .fitness import SEM_PASS, classify_semantic, half_match

    tc = rollout.get("type_correctness")
    if not isinstance(tc, dict) or tc.get("disqualified_because"):
        return False
    if not tc.get("compiles") and not (tc.get("exit_ok") and half_match(rollout)):
        return False
    status, _equiv, _why = classify_semantic(cfg, rollout, elaborates=True, wrote_answer=True)
    if status == SEM_PASS:
        return False
    return bool((rollout.get("solution_lean") or "").strip())


def _settled(rollout: dict) -> bool:
    v = rollout.get(FIELD)
    return isinstance(v, dict) and v.get("trivially_provable") is not None


def run_pass(cfg: Config, node: Node, *, force: bool = False) -> dict:
    """Score triviality for every candidate instance and write it into the rollout record.

    Idempotent: an instance whose check already produced a verdict is skipped, so a re-run after
    a kill only pays for what is still open, and a fully-scored arm costs nothing (the REPL is
    never even started).
    """
    if not cfg.fitness.require_nontrivial_statement:
        return {"skipped": "fitness.require_nontrivial_statement is false"}
    if not node.raw_rollouts.is_file():
        raise HevoError(f"{node.raw_rollouts} does not exist; run the rollouts and regrade "
                        f"phases first")

    rows = read_jsonl(node.raw_rollouts)
    todo: list[tuple[int, int]] = []
    n_candidates = 0
    for i, row in enumerate(rows):
        for j, rl in enumerate(row.get("rollouts") or []):
            if not needs_check(cfg, rl):
                rl[FIELD] = {"trivially_provable": None, "reason": NOT_NEEDED}
                continue
            n_candidates += 1
            if force or not _settled(rl):
                todo.append((i, j))

    print(f"[triviality] {n_candidates} instance(s) reached a rung guarded by triviality; "
          f"{len(todo)} still need checking", flush=True)
    if not todo:
        write_jsonl(node.raw_rollouts, rows)
        return _tally(rows, n_candidates, passes=0)

    grader = load_semantic_grader(cfg)
    server, base_env = _start_repl(cfg, grader)

    env_cache: dict[str, int] = {"": base_env}

    def env_for(context: str) -> int | None:
        """Elaborate the generated file's own context on top of Mathlib.

        Only the GENERATED context, never merged with the gold's: this question is about our
        statement standing alone, and putting the gold's declarations in scope would let the
        solver tactics reach them.
        """
        if context in env_cache:
            return env_cache[context]
        from lean_interact import Command
        try:
            out = server.run(Command(cmd=context, env=base_env),
                             timeout=cfg.rollout.triviality_env_timeout,
                             add_to_session_cache=True)
        except Exception:                                      # noqa: BLE001
            return None
        env = getattr(out, "env", None)
        if env is None:
            return None
        # A CommandResponse always carries `env`, even when every message in it is an error, so
        # the errors have to be inspected explicitly or a broken context yields an env missing
        # exactly the names the statement needs.
        try:
            if [m for m in (getattr(out, "messages", None) or [])
                    if getattr(m, "severity", None) == "error"]:
                return None
        except Exception:                                      # noqa: BLE001
            return None
        env_cache[context] = env
        return env

    # FLUSH AS WE GO. Writing once after the loop meant any exception -- a dead REPL, the
    # AutoLeanServer memory governor, a SLURM wall -- discarded every verdict computed so far,
    # up to 300 x 60s of Lean time, and the re-run started from zero. The docstring promised
    # idempotence that a single terminal write cannot provide. The semantic grader flushes every
    # 25 pairs for exactly this reason.
    WRITE_EVERY = 20
    t0 = time.time()
    try:
        for k, (i, j) in enumerate(todo, 1):
            rl = rows[i]["rollouts"][j]
            text = rl.get("solution_lean") or ""
            try:
                ctx, decl = grader.split_lean(text)
            except Exception as e:                             # noqa: BLE001
                rl[FIELD] = {"trivially_provable": None,
                             "reason": f"could not split the file: {type(e).__name__}"}
                continue
            if not decl.strip():
                # No declaration to ask about. `fitness.declares_a_theorem` already caps this
                # instance below `compiles`, so the answer here is irrelevant.
                rl[FIELD] = {"trivially_provable": None, "reason": "no theorem declaration"}
                continue
            env = env_for(ctx)
            if env is None:
                rl[FIELD] = {"trivially_provable": None,
                             "reason": "the file's own context did not elaborate"}
                continue
            verdict = grader.independently_provable(decl, server, env,
                                                    cfg.rollout.triviality_timeout)
            rl[FIELD] = {"trivially_provable": verdict,
                         "reason": None if verdict is not None else "the check could not be run",
                         "tactics": list(getattr(grader, "GUARD_TACTICS", []))}
            if k % WRITE_EVERY == 0:
                write_jsonl(node.raw_rollouts, rows)
                print(f"[triviality] {k}/{len(todo)} checked, flushed "
                      f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    finally:
        # Whatever was computed is durable, on the success path and on every failure path.
        write_jsonl(node.raw_rollouts, rows)

    return _tally(rows, n_candidates, passes=1)


def _start_repl(cfg: Config, grader):
    """A Mathlib-loaded REPL, configured exactly as the semantic grader configures its own."""
    from lean_interact import AutoLeanServer, Command, LeanREPLConfig
    from lean_interact.project import LocalProject

    root = cfg.paths.mathlib_root
    if not root:
        import os
        root = Path(os.environ.get("BEQ_MATHLIB_ROOT")
                    or os.environ.get("AGENT_MATHLIB") or "/mathlib")
    config = LeanREPLConfig(project=LocalProject(directory=str(root), auto_build=False),
                            verbose=False)
    # max_total_memory=1.5 disables AutoLeanServer's system-wide memory governor, which
    # otherwise kills and replays the REPL whenever the node crosses 80% -- routine on a node
    # that has just finished holding a container fleet. Same value the semantic grader uses.
    server = AutoLeanServer(config=config, max_total_memory=1.5, max_process_memory=None)
    print("[triviality] importing Mathlib (slow, once) ...", flush=True)
    out = server.run(Command(cmd=grader.BASE_IMPORT),
                     timeout=cfg.rollout.triviality_env_timeout, add_to_session_cache=True)
    env = getattr(out, "env", None)
    if env is None:
        raise HevoError(f"could not import Mathlib for the triviality pass: {out}")
    return server, env


def _tally(rows: list[dict], n_candidates: int, *, passes: int) -> dict:
    trivial = nontrivial = unknown = 0
    for row in rows:
        for rl in row.get("rollouts") or []:
            v = rl.get(FIELD) or {}
            if v.get("reason") == NOT_NEEDED:
                continue
            tp = v.get("trivially_provable")
            if tp is True:
                trivial += 1
            elif tp is False:
                nontrivial += 1
            else:
                unknown += 1
    stats = {"candidates": n_candidates, "trivial": trivial, "nontrivial": nontrivial,
             "unknown": unknown, "passes": passes}
    print(f"[triviality] {stats}", flush=True)
    if trivial:
        print(f"[triviality] WARNING: {trivial} instance(s) compiled a statement that the "
              f"solver tactics close on their own. Those do NOT earn the `compiles` rung -- "
              f"they have not formalized anything. A large number here is the signature of a "
              f"harness steering the model toward trivially true theorems.", flush=True)
    return stats
