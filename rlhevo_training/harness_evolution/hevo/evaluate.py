#!/usr/bin/env python3
"""Attach a candidate harness to the frozen model, run it over the task set, and grade it.

Five steps, in a fixed order that is enforced by the round state machine:

    SMOKE     runner.py on ONE problem, own tag       is this harness alive at all?
    ROLLOUTS  runner.py on all 300                    raw_rollouts.jsonl
    REGRADE   regrade.py, on the host                 THE AUTHORITATIVE TYPE VERDICT
    SEMANTIC  grade_semantic_equivalence.py           BEq verdicts, written INTO that file
    RECORDS   this module                             eval/eval.jsonl, the canonical record

WHY REGRADE SITS BETWEEN THE ROLLOUTS AND THE SEMANTIC PASS
    `runner.py` builds its record from the container-authored `result.json`; its own host
    re-grade mutates a dict that is never written back (see `regrade.py`). So the record that
    reaches the semantic pass carries the CANDIDATE's `compiles` and `solution_lean`, and the
    semantic pass skips any row whose certificate is already settled -- meaning a forged
    certificate would never be rescored. `regrade` replaces every candidate-authored verdict
    field and resets the certificate to `pending`, and it must run BEFORE the semantic pass for
    that reset to have any effect.

WHY `combine` MUST NOT RUN AGAIN AFTER THE SEMANTIC PASS
    `runner.combine()` rebuilds the record from the workspaces and carries prior certificates
    across (`_prior_beq`) -- but only those present in the file it is about to overwrite, and
    only the certificates: everything else comes back from `result.json`. `$SCRATCH` is
    purge-eligible, so a `combine` after a purge turns a fully-graded node into 300 rows of
    "not finished". That is why fitness is computed from `eval/eval.jsonl` (inside the memory
    tree, immutable, hashed) and never from `raw_rollouts.jsonl`, which is treated as a cache.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
import uuid as _uuid
from pathlib import Path

from . import conversation, dataset, provenance, regrade
from .config import Config
from .io_utils import (HevoError, iter_jsonl, read_jsonl, sha256_file, sha256_text,
                       write_jsonl)
from .memory import Node

ID = dataset.ID
COLUMN = dataset.COLUMN

# Written once the semantic and triviality verdicts are in `raw_rollouts.jsonl`. `runner.py`
# must never be invoked against that file again: `combine()` rebuilds it from the workspaces,
# which live on purge-eligible scratch, and would replace every verdict with "not finished".
GRADED_SENTINEL = ".graded"


# ===========================================================================
# WORKSPACE TAGS
# ===========================================================================
def make_nonce() -> str:
    """A fresh nonce, generated AFTER the mutator's process group is dead.

    The tag decides where `runner.py` looks for finished work, and resume is keyed purely on
    each workspace's `result.json` EXISTING -- `solve()` (and therefore any grading at all) is
    never entered for a workspace that already has one. So a session that could predict the tag
    could pre-create 300 `result.json` files and the runner would print "0 to do". The nonce is
    the reason it cannot, and it is generated after the session is gone so nothing it left
    running can observe it.
    """
    return _uuid.uuid4().hex[:8]


def workspace_tag(cfg: Config, node: Node, *, nonce: str, suffix: str = "") -> str:
    """`hevo_<run>_<node>_<harness sha>_<taskset sha>_<nonce>`.

    Every component is load-bearing:

      run       `$SCRATCH/agent_ws` is shared and `--tag` is a flat namespace. Two memory roots
                built from the same seed harness on the same frozen task set produce IDENTICAL
                `MANIFEST.json` contents, so without this, experiment B's round 0 resumes onto
                experiment A's rollouts and reports them as its own -- the one manifest bypass
                that yields a wrong number instead of an error.
      node      so a human can tell from `ls` which round a workspace tree belongs to, and so
                two nodes with a byte-identical harness are still measured separately.
      harness   the manifest already refuses a harness/dataset mismatch; putting the sha in the
                tag makes the collision impossible rather than merely detected.
      taskset   the manifest's own `dataset_sha` is only `sha256(join(uuids))` -- it does not
                cover problem TEXT, and `prepare()` writes `problem.txt` only if absent. So a
                regenerated set with the same uuids and different text would pass the manifest
                while workspaces kept serving the old prompts.
      nonce     see `make_nonce()`.
    """
    ts = sha256_file(dataset.task_set_path(cfg), n=8)
    return (f"hevo_{provenance.run_id(cfg)}_{node.name}_{sha256_file(node.harness_path, n=8)}"
            f"_{ts}_{nonce}{suffix}")


def _runner_env(cfg: Config) -> dict:
    env = dict(os.environ)
    if cfg.rollout.workspace_root:
        env["AGENT_WS_ROOT"] = str(cfg.rollout.workspace_root)
    return env


# ===========================================================================
# STAGING
# ===========================================================================
def stage_harness(cfg: Config, node: Node, round_no: int) -> Path:
    """Copy the harness into a directory containing EXACTLY that one file, and return it.

    `runner.container_argv` mounts `harness_file.parent` as `/scripts:ro`. With the harness
    living in its node directory, all 300 containers -- whose agent has bash -- would get read
    access to `mutation.json`, `mutator/prompt.md` (which contains the rung table and the whole
    memory tree), `STATUS.txt` and every descendant's evaluation. `cat /scripts/mutator/*` would
    tell the solving agent exactly how it is scored.

    It also closes a second door: any extra `.py` a mutator dropped beside `harness.py` would
    otherwise be importable inside the container as a sibling module, while the anti-leak scan
    only ever sees `harness.py`'s diff.
    """
    d = cfg.paths.memory_root / "rounds" / f"round_{round_no:02d}_scripts"
    if d.exists():
        import shutil
        for p in d.iterdir():
            shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink()
    d.mkdir(parents=True, exist_ok=True)
    target = d / "harness.py"
    target.write_text(node.harness_path.read_text(errors="replace"), encoding="utf-8")
    extra = sorted(p.name for p in d.iterdir() if p.name != "harness.py")
    if extra:
        raise HevoError(f"the staging directory {d} is not clean: {extra}")
    return target


def _base_cmd(cfg: Config, *, api_base: str, harness: Path, tag: str,
              results: Path, rollouts: int, workers: int) -> list[str]:
    return [sys.executable, str(cfg.paths.runner), "dataset",
            "--api-base", api_base,
            "--dataset", str(dataset.task_set_path(cfg)),
            "--tag", tag,
            "--harness", str(harness),
            "--rollouts", str(rollouts),
            "--workers", str(workers),
            "--timeout", str(cfg.rollout.timeout),
            # `--max-turns` is deliberately NOT passed. The turn budget belongs to the harness
            # and is part of the search space: ~90% of the seed's runs die at its 60-turn cap,
            # so a child that raises it is making a real change and the loop must let it. What
            # the loop does instead is (a) enforce a wall-clock-derived ceiling in
            # `validate.check_turn_budget`, because a container killed at `--timeout` writes no
            # result at all, and (b) record every node's turn count and wall clock so a gain
            # bought with compute is visible in the report rather than silent.
            "--results", str(results),
            *cfg.rollout.harness_extra_args]


def _run(cmd: list[str], *, env: dict, label: str, timeout: int) -> int:
    """Run a child process with a HARD wall-clock bound and its own process group.

    Nothing here may block the loop indefinitely. `runner.py` bounds each CONTAINER, but not
    itself: if it livelocks on its claim files, or the semantic pass's REPL wedges, an
    unbounded `subprocess.run` sits on the allocation until SLURM kills the job -- and the loop
    has no other watchdog because it deliberately does not daemonise. The process group is
    killed rather than the direct child, so the 20 worker threads' containers go with it.
    """
    print(f"[eval] {label}: {' '.join(cmd[:3])} ... {' '.join(cmd[-8:])}  "
          f"(limit {timeout / 3600:.1f} h)", flush=True)
    t0 = time.time()
    try:
        proc = subprocess.Popen(cmd, env=env, start_new_session=True)
    except OSError as e:
        raise HevoError(f"{label}: could not execute {cmd[0]!r}: {e}") from e
    try:
        rc = proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        print(f"[eval] {label}: EXCEEDED {timeout}s; killing the process group", flush=True)
        _kill_group(proc)
        rc = 124
    print(f"[eval] {label}: rc={rc} in {(time.time() - t0) / 60:.1f} min", flush=True)
    return rc


def _kill_group(proc: subprocess.Popen) -> None:
    import os as _os
    import signal
    try:
        _os.killpg(_os.getpgid(proc.pid), signal.SIGTERM)
        try:
            proc.wait(timeout=60)
            return
        except subprocess.TimeoutExpired:
            pass
        _os.killpg(_os.getpgid(proc.pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.kill()
        except OSError:
            pass


def lean_pass_timeout(cfg: Config) -> int:
    """Watchdog for one Lean-REPL pass.

    Deliberately not `per_pair * n * 4`, which came to ~20 hours -- i.e. no bound at all
    relative to any allocation. The cascade only pays the full per-proof timeout on pairs that
    fail, and both passes flush incrementally, so a bound that is generous per pair but finite
    per PASS is the useful shape: exceeded means wedged, and the next invocation resumes from
    the last flush.
    """
    return int(cfg.rollout.triviality_env_timeout
               + cfg.rollout.triviality_timeout * cfg.task_set.size * 0.5) + 1800


def arm_timeout(cfg: Config, *, n_problems: int) -> int:
    """A finite bound on one runner invocation, from `rollout.arm_wall_hours`.

    Scaled by the share of the task set being run, so the smoke phase is not given the whole
    arm's budget. Floored at one problem's own timeout plus container startup, because a bound
    below that would kill a legitimately slow single problem.
    """
    share = max(n_problems, 1) / max(cfg.task_set.size * cfg.task_set.rollouts_per_problem, 1)
    budget = cfg.rollout.arm_wall_hours * 3600 * min(share * 1.25, 1.0)
    return int(max(budget, cfg.rollout.timeout + 600))


# ===========================================================================
# SMOKE
# ===========================================================================
def smoke(cfg: Config, node: Node, *, api_base: str, harness: Path,
          nonce: str) -> tuple[bool, str]:
    """Run the child on one real problem before committing to 300.

    Passes if the harness RUNS. Solving is not required: at the seed's measured ~7%
    type-correct rate a solve-gated smoke would fail ~93% of the time and tell us nothing. What
    it catches is the class no static check can -- a harness that imports fine on the host and
    then dies inside the container on its first model call, its first MCP handshake, a malformed
    vibe config, or its own scaffolding. That failure otherwise costs the full ~2-hour arm and
    then reads as an INVALID round with nothing learned.

    A SEPARATE TAG IS MANDATORY, not tidier. `runner._write_manifest` records `n_rows` once and
    never updates it, so a `--limit 1` run under the real tag writes `n_rows: 1` and the full
    evaluation then raises a harness/dataset drift error on that tag FOREVER, until someone
    deletes MANIFEST.json by hand.
    """
    n = cfg.validation.smoke_problems
    if n <= 0:
        return True, "smoke disabled (validation.smoke_problems = 0)"
    out = node.eval_dir / "smoke_rollouts.jsonl"
    cmd = _base_cmd(cfg, api_base=api_base, harness=harness,
                    tag=workspace_tag(cfg, node, nonce=nonce, suffix="_smoke"),
                    results=out, rollouts=1, workers=min(n, cfg.rollout.workers))
    cmd += ["--limit", str(n)]
    rc = _run(cmd, env=_runner_env(cfg), label=f"smoke({n})",
              timeout=arm_timeout(cfg, n_problems=n))

    rows = list(iter_jsonl(out))
    if not rows:
        return False, "the smoke run produced no record at all -- the runner wrote nothing"
    problems: list[str] = []
    ran = 0
    for r in rows:
        for rl in r.get("rollouts") or []:
            if rl.get("infra_failure"):
                problems.append(f"{r.get(ID)}: infra: {str(rl['infra_failure'])[:160]} "
                                f"— NOT the harness's fault; fix the endpoint and re-run")
            elif rl.get("error"):
                problems.append(f"{r.get(ID)}: {str(rl['error'])[:200]}")
            elif rl.get("container_exit") not in (0, None):
                problems.append(f"{r.get(ID)}: container exit {rl.get('container_exit')}")
            else:
                ran += 1
    if problems:
        return False, "smoke FAILED:\n  " + "\n  ".join(problems[:5])
    elapsed = [rl.get("elapsed_sec") for r in rows for rl in (r.get("rollouts") or [])
               if rl.get("elapsed_sec")]
    projected = ""
    if elapsed:
        per = max(elapsed)
        hours = per * cfg.task_set.size * cfg.task_set.rollouts_per_problem \
            / max(cfg.rollout.workers, 1) / 3600
        projected = (f"  Projected full arm: ~{hours:.1f} h wall at {cfg.rollout.workers} "
                     f"workers ({per:.0f}s for this problem).")
    return True, (f"smoke passed: {ran} problem(s) ran end to end (rc={rc}); solving is not "
                  f"required.{projected}")


# ===========================================================================
# ROLLOUTS
# ===========================================================================
def run_rollouts(cfg: Config, node: Node, *, api_base: str, harness: Path,
                 nonce: str) -> tuple[bool, str]:
    """All problems. Resumable: re-running finishes what is outstanding.

    A non-zero exit means `outstanding > 0` -- problems with no result, or with an infra failure
    that was deliberately not persisted so it can be retried. That is a "call me again" signal,
    not a failure of the harness, so it is returned rather than raised and the round machine
    decides whether to retry or to give up.
    """
    tag = workspace_tag(cfg, node, nonce=nonce)
    ws_root = regrade.resolve_ws_root(cfg)
    existing = ws_root / tag
    if existing.exists():
        # A fresh nonce means this tree cannot legitimately exist. If it does, something
        # pre-created workspaces under a tag it should not have been able to predict.
        raise HevoError(
            f"the workspace tree {existing} already exists for a freshly-generated tag. "
            f"Resume is keyed on each workspace's result.json existing, so pre-created "
            f"workspaces would be reported as finished work without ever being graded. "
            f"Refusing to run. Investigate before continuing.")
    out = node.raw_rollouts
    _refuse_if_graded(node)
    cmd = _base_cmd(cfg, api_base=api_base, harness=harness, tag=tag, results=out,
                    rollouts=cfg.task_set.rollouts_per_problem, workers=cfg.rollout.workers)
    rc = _run(cmd, env=_runner_env(cfg), label=f"rollouts({node.name})",
              timeout=arm_timeout(cfg, n_problems=cfg.task_set.size
                                  * cfg.task_set.rollouts_per_problem))
    if not out.is_file():
        return False, f"runner.py exited {rc} and wrote no record at {out}"
    n_rows = sum(1 for _ in iter_jsonl(out))
    if rc != 0:
        return False, (f"runner.py exited {rc}: some problems are still outstanding "
                       f"({n_rows} row(s) written). Re-run this phase to finish them; it "
                       f"resumes from each workspace's result.json.")
    return True, f"{n_rows} problem(s) rolled out into {out.name}"


def _refuse_if_graded(node: Node) -> None:
    """Refuse to run `runner.py` against a record that already carries grading verdicts.

    The real interlock. `combine()` rebuilds the record from the workspaces and carries only the
    semantic certificates across (`_prior_beq`) -- everything else comes back from
    `result.json`, which lives on purge-eligible scratch. So a stray rollout invocation after
    grading can turn a fully-graded node into 300 rows of "not finished", atomically and with no
    error.
    """
    sentinel = node.eval_dir / GRADED_SENTINEL
    if sentinel.is_file():
        raise HevoError(
            f"{node.name} has already been graded ({sentinel} exists), so running runner.py "
            f"against {node.raw_rollouts.name} would rebuild it from the workspaces and "
            f"discard every semantic and triviality verdict in it. If the arm genuinely needs "
            f"re-running, delete that sentinel deliberately and expect to re-grade.")


def resume_rollouts(cfg: Config, node: Node, *, api_base: str, harness: Path,
                    nonce: str) -> tuple[bool, str]:
    """Re-enter the rollouts phase on an existing tag, to finish an outstanding tail."""
    _refuse_if_graded(node)
    tag = workspace_tag(cfg, node, nonce=nonce)
    out = node.raw_rollouts
    cmd = _base_cmd(cfg, api_base=api_base, harness=harness, tag=tag, results=out,
                    rollouts=cfg.task_set.rollouts_per_problem, workers=cfg.rollout.workers)
    rc = _run(cmd, env=_runner_env(cfg), label=f"rollouts-resume({node.name})",
              timeout=arm_timeout(cfg, n_problems=cfg.task_set.size
                                  * cfg.task_set.rollouts_per_problem))
    n_rows = sum(1 for _ in iter_jsonl(out)) if out.is_file() else 0
    return rc == 0, (f"resume: rc={rc}, {n_rows} row(s)")


# ===========================================================================
# SEMANTIC PASS
# ===========================================================================
def run_semantic(cfg: Config, node: Node, *, force: bool = False,
                 max_passes: int = 3) -> tuple[bool, str]:
    """BEq+/BEqL statement equivalence, written into `raw_rollouts.jsonl` in place.

    RUN TO A FIXPOINT, not once. `grade_semantic_equivalence.pending()` deliberately re-scores
    rows whose status is `error` with a TRANSIENT reason (a REPL timeout, a memory-governor
    kill), which is the right call -- but it means fitness increases with the number of passes
    run. A node scored after one pass and a node scored after three would not be comparable,
    and the number of passes is an operator variable that no fingerprint covers. So the loop
    iterates until the retryable count stops shrinking, and records how many passes it took.
    """
    if not node.raw_rollouts.is_file():
        raise HevoError(f"cannot grade semantics: {node.raw_rollouts} does not exist. Run the "
                        f"rollouts and regrade phases first.")
    gold = dataset.gold_path(cfg)
    if not gold.is_file():
        raise HevoError(f"the gold file {gold} is missing; every instance would be scored as "
                        f"not-equivalent. Re-run `init`.")

    prev_pending = None
    passes = 0
    rc = 0
    for i in range(max_passes):
        cmd = [sys.executable, str(cfg.paths.semantic_grader),
               "--rollouts", str(node.raw_rollouts), "--dataset", str(gold),
               # Passed explicitly. Without these the grader silently used its own 60/600
               # defaults and `rollout.triviality_*` applied only to the triviality pass, so the
               # two Lean passes were bounded by different, undocumented numbers.
               "--timeout", str(cfg.rollout.triviality_timeout),
               "--env-timeout", str(cfg.rollout.triviality_env_timeout)]
        if cfg.paths.mathlib_root:
            cmd += ["--mathlib-root", str(cfg.paths.mathlib_root)]
        if force and i == 0:
            cmd.append("--force")
        rc = _run(cmd, env=dict(os.environ),
                  label=f"semantic({node.name}) pass {i + 1}",
                  timeout=lean_pass_timeout(cfg))
        passes = i + 1
        counts = semantic_status_counts(node)
        retryable = counts.get("pending", 0) + counts.get("absent", 0) + \
            _transient_errors(node)
        print(f"[eval] semantic pass {passes}: {counts}, retryable={retryable}", flush=True)
        if retryable == 0:
            break
        if prev_pending is not None and retryable >= prev_pending:
            print(f"[eval] semantic: {retryable} instance(s) are stuck; further passes would "
                  f"not settle them", flush=True)
            break
        prev_pending = retryable

    counts = semantic_status_counts(node)
    ok = rc == 0
    return ok, f"semantic certificates after {passes} pass(es): {counts}"


# The grader's own retryable set. Copied by name rather than imported so this module does not
# depend on the grader's import side effects; a mismatch only ever costs an extra pass.
_TRANSIENT = frozenset({
    "TimeoutError", "BrokenPipeError", "ChildProcessError", "MemoryError",
    "ConnectionAbortedError", "ConnectionResetError", "EOFError", "JSONDecodeError",
    "ValidationError", "OSError",
})


def _transient_errors(node: Node) -> int:
    n = 0
    for row in iter_jsonl(node.raw_rollouts):
        for rl in row.get("rollouts") or []:
            c = rl.get("semantic_equivalence")
            if isinstance(c, dict) and c.get("status") == "error" \
                    and str(c.get("reason")) in _TRANSIENT:
                n += 1
    return n


def semantic_status_counts(node: Node) -> dict[str, int]:
    out: dict[str, int] = {}
    for row in iter_jsonl(node.raw_rollouts):
        for rl in row.get("rollouts") or []:
            cert = rl.get("semantic_equivalence")
            st = (cert or {}).get("status") if isinstance(cert, dict) else None
            key = str(st or "absent")
            out[key] = out.get(key, 0) + 1
    return dict(sorted(out.items()))


# ===========================================================================
# CANONICAL RECORDS
# ===========================================================================
def build_records(cfg: Config, node: Node) -> dict:
    """Transform the (now host-authoritative) rollout record into `eval/eval.jsonl`.

    Why transform rather than point the mutator at the raw file:
      * the raw shape mixes host-authored and candidate-authored fields, and a reader would
        have to know which are trustworthy. Here the host verdict is the only verdict present.
      * statuses become ONE WORD, so a grep answers a question.
      * the trajectory is regrouped into TURNS with tool inputs and outputs -- the form a
        harness designer reasons in.
      * gold Lean is absent by construction.

    The raw file is kept verbatim beside it, and is treated as a cache: fitness is computed
    from THIS file, which lives inside the memory tree and is hashed as evidence.
    """
    from .fitness import classify_instance, score_instance

    task_rows = {r[ID]: r for r in dataset.load(cfg)}
    raw = {r.get(ID): r for r in iter_jsonl(node.raw_rollouts)}
    agg = cfg.fitness.rollout_aggregation

    # HOW MANY INSTANCES IN THIS ARM PRODUCED THIS EXACT ANSWER? A formalization of one theorem
    # cannot be byte-identical to the formalization of several different ones, so a high count
    # means the text is harness scaffolding rather than the agent's work. Annotated onto every
    # rollout before classification, because `fitness.classify_instance` is per-instance and
    # cannot see the arm. See `fitness.answer_is_problem_specific`.
    from collections import Counter
    shas = Counter()
    for row in raw.values():
        for rl in row.get("rollouts") or []:
            text = (rl.get("solution_lean") or "").strip()
            if text:
                shas[sha256_text(text)] += 1
    for row in raw.values():
        for rl in row.get("rollouts") or []:
            text = (rl.get("solution_lean") or "").strip()
            rl["answer_duplicate_count"] = shas[sha256_text(text)] if text else 0
    dupes = sum(1 for c in shas.values() if c > cfg.fitness.max_identical_answers)
    if dupes:
        top = shas.most_common(1)[0]
        print(f"[eval] WARNING: {dupes} distinct answer(s) are each shared by more than "
              f"{cfg.fitness.max_identical_answers} instances (most common: {top[1]} "
              f"instances). Those are scored 0.00 -- they are harness scaffolding, not "
              f"formalizations of their problems.", flush=True)

    records: list[dict] = []
    for uid, task in task_rows.items():
        row = raw.get(uid)
        rollouts = (row or {}).get("rollouts") or []
        # `task` carries the informal proof, which the rollout record does not; the
        # proof-faithfulness metric is the only consumer so far.
        classified = [(rl, classify_instance(cfg, rl, task)) for rl in rollouts]
        if not classified:
            classified = [({}, classify_instance(cfg, {}, task))]

        values = [score_instance(cfg, c) for _, c in classified]
        value = (sum(values) / len(values)) if agg == "mean" else max(values)
        lead_i = values.index(max(values)) if agg == "max" else 0
        lead_rl, lead_cls = classified[lead_i]
        records.append(_record(cfg, task, classified, value, lead_rl, lead_cls))

    records.sort(key=lambda r: (r["domain"] or "", r["uuid"]))
    write_jsonl(node.eval_jsonl, records)
    return {"n": len(records), "path": str(node.eval_jsonl)}


def _record(cfg: Config, task: dict, classified: list[tuple[dict, dict]],
            value: float, lead_rl: dict, lead_cls: dict) -> dict:
    """One canonical instance record. Schema documented in DESIGN.md §5."""
    tc = lead_rl.get("type_correctness") if isinstance(
        lead_rl.get("type_correctness"), dict) else {}
    sem = lead_rl.get("semantic_equivalence") if isinstance(
        lead_rl.get("semantic_equivalence"), dict) else {}
    events = lead_rl.get("events") or []
    text = lead_rl.get("solution_lean") or ""

    rec = {
        "uuid": task[ID],
        "domain": task.get("domain"),
        "source_file": task.get("source_file"),

        "input": {"nl_theorem_proof_pair": task.get(COLUMN, ""),
                  "chars": len(task.get(COLUMN, ""))},

        "output": {"lean": text, "chars": len(text), "written": bool(text.strip())},

        "type_correctness": {
            # ONE WORD, so `grep '"status": "pass"'` answers "which instances type-check".
            "status": "pass" if lead_cls["compiles"] else "fail",
            "elaborates": lead_cls["elaborates"],
            "compiles": lead_cls["compiles"],
            "has_sorry": bool(tc.get("has_sorry")),
            "rejected_because": tc.get("rejected_because"),
            "disqualified_because": lead_cls.get("disqualified_because"),
            "answer_problem_specific": lead_cls.get("answer_problem_specific"),
            "answer_duplicate_count": lead_cls.get("answer_duplicate_count"),
            # The two admission tests for the `compiles` rung, both recorded so a reader can
            # see WHY an instance that type-checked did not earn it.
            "declares_a_theorem": lead_cls.get("declares_a_theorem"),
            "statement_trivial": lead_cls.get("statement_trivial"),
            "statement_triviality": lead_rl.get("statement_triviality"),
            "axiom_check": tc.get("axiom_check"),
            "sorry_in_comment_only": tc.get("sorry_in_comment_only"),
            "graded_on_host": bool(tc.get("regraded_on_host")),
            "timed_out": lead_rl.get("timed_out"),
            "toolchain": tc.get("toolchain"),
            "lean_environment_ok": tc.get("canary_ok"),
            # NO compiler output and no raw grader dict here: Lean's message is quoted verbatim
            # in `score.reward_certificate`, and repeating it (it was here twice more) only
            # made the file the mutator slices three times noisier. `raw_rollouts.jsonl`
            # beside this file keeps the grader's full record for `regrade`/`rescore`.
            # Kept so a candidate that lies (or is simply buggy) shows up as a visible
            # disagreement rather than being silently discarded.
            "agent_reported_compiles": lead_rl.get("agent_reported_compiles"),
        },

        "semantic_correctness": {
            # ONE WORD: pass | fail | unscorable | unknown.
            "status": lead_cls["semantic_status"],
            "equivalent": lead_cls["equivalent"],
            "on_topic": lead_cls.get("on_topic"),
            "predicate": cfg.fitness.semantic_predicate,
            "beq_plus": sem.get("beq_plus"),
            "beql": sem.get("beql"),
            "trustworthy": sem.get("beq_plus_trustworthy"),
            "trivially_provable": sem.get("trivially_provable"),
            "direction_failure": sem.get("direction_failure"),
            "reason": lead_cls.get("semantic_reason") or sem.get("reason"),
        },

        "score": {"rung": lead_cls["rung"], "value": round(value, 6),
                  "fitness_fingerprint": cfg.fitness_fingerprint,
                  # THE FOUR CHECKS IN THEIR OWN WORDS, delimited, one document per instance:
                  # Lean's compiler message verbatim, which axiom or `sorry` was found, which
                  # BEq+ direction failed and what that asymmetry means, and the length
                  # comparison. This is what a mutator reads to learn WHY a rung was awarded --
                  # `value` alone says an instance scored 0.05 and nothing a harness change
                  # could act on. Written here because `eval.jsonl` is the file the round
                  # prompt already sends the mutator to.
                  "reward_certificate": lead_cls.get("reward_certificate") or ""},

        "conversation": conversation.build(events),
        "trajectory": conversation.stats(events, elapsed_sec=lead_rl.get("elapsed_sec")),
        "statement_signals": lead_rl.get("statement_signals") or {},
        "diagnosis": diagnose(lead_rl, lead_cls, events),

        "complete": lead_cls["complete"],
        "incomplete_reason": lead_cls.get("incomplete_reason"),
        "n_rollouts": len(classified),
    }
    if len(classified) > 1:
        rec["score"]["per_rollout"] = [
            {"rung": c["rung"], "compiles": c["compiles"], "equivalent": c["equivalent"]}
            for _, c in classified]
    return rec


# ===========================================================================
# DIAGNOSIS
# ===========================================================================
def diagnose(rl: dict, cls: dict, events: list[dict]) -> dict:
    """A one-line, machine-readable cause for this instance's outcome.

    Ordered most-specific first, so "the endpoint died" is never reported as "the agent wrote
    nothing". Every category corresponds to a distinct harness-side fix, which is what lets
    `eval_report.md` build a failure taxonomy the mutator can act on without re-deriving it.
    """
    stats = conversation.stats(events)
    stop = stats["stop_reason"]
    notes: list[str] = []

    if cls.get("disqualified_because"):
        primary = "disqualified_unsound"
        notes.append(str(cls["disqualified_because"]))
    elif not cls["complete"]:
        primary = "not_evaluated"
        notes.append(cls.get("incomplete_reason") or "no host-graded result")
    elif cls["rung"] == "solved":
        primary = "solved"
    elif not cls["wrote_answer"]:
        primary = "wrote_nothing"
        if not stats["wrote_a_file"]:
            notes.append("never called a write/edit tool")
    elif not cls["elaborates"]:
        primary = "does_not_elaborate"
    elif cls["equivalent"] is True:
        # The statement is right, so the PROOF is what is missing. The most valuable failure
        # class in the loop, and it needs its own name.
        primary = "faithful_but_unproven"
        notes.append(f"vacuity gate: {rl.get('rejected_because')}")
    elif cls["semantic_status"] in ("unknown", "unscorable"):
        primary = "statement_unverified"
        notes.append(f"semantic verdict {cls['semantic_status']}: {cls.get('semantic_reason')}")
    elif cls.get("on_topic"):
        primary = "statement_under_specified"
        notes.append("the gold proves this statement, but not conversely")
    else:
        primary = "statement_wrong_or_unrelated"

    if rl.get("timed_out"):
        notes.append("the container was killed by the per-problem wall clock")
    if stop and primary != "solved":
        notes.append(f"stop_reason: {stop}")
    if rl.get("has_sorry"):
        notes.append("contains sorry")
    if rl.get("agent_reported_error"):
        notes.append(f"agent_error: {str(rl['agent_reported_error'])[:200]}")

    return {
        "primary_failure": primary,
        "first_compiler_error": first_error_line(
            (rl.get("type_correctness") or {}).get("diagnostics") or ""),
        "stop_reason": stop,
        "notes": notes,
    }


_ERR_MARKERS = ("error:", "error :")


def first_error_line(diagnostics: str) -> str | None:
    """The first Lean error, normalised enough to cluster on.

    Line/column prefixes are stripped so the same error at different positions groups
    together. That is the whole value of the taxonomy: "47 instances failed on `unknown
    identifier`" is a mechanism; 47 distinct strings are not.
    """
    import re
    for line in (diagnostics or "").splitlines():
        if any(m in line.lower() for m in _ERR_MARKERS):
            s = re.sub(r"^.*?\d+:\d+:\s*", "", line).strip()
            s = re.sub(r"^error:\s*", "", s, flags=re.I).strip()
            return (s or line.strip())[:200]
    return None
