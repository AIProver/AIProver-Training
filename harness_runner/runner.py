#!/usr/bin/env python3
"""Attach the harness to the model on the vLLM server and drive it over a dataset.

    ../harness/lean_harness.py   the agent. Runs INSIDE a container, one problem at a time.
    runner.py                    this. Runs OUTSIDE: workspaces, containers, concurrency,
                                 and the one record file everything downstream reads.

    ./runner.py dataset --api-base http://c561-002:8041/v1 --rollouts 4
    ./runner.py text    --api-base ... -t "<informal_theorem>...</informal_theorem>"
    ./runner.py combine --rollouts 4          rebuild the record from the workspaces

ONE ABSTRACTION
    A workspace is a directory holding exactly `problem.txt`. Solving it means running one
    container over it, after which it also holds `proj/Work.lean`, `solution.lean` and
    `result.json`. A dataset is N workspaces; a single string is a batch of one -- so the
    hosted-server path and the 3,084-run evaluation share all their code.

THE WORKSPACES ARE THE SOURCE OF TRUTH
    Every output file is a pure function of them, so any of it can be rebuilt at any time and
    a killed job loses nothing. $SCRATCH is purge-eligible, which is why the record is written
    into the condition folder rather than left there.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import random
import shutil
import socket
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[0]
HARNESS = REPO / "harness_initial"
sys.path.insert(0, str(HARNESS))

# Which harness file runs inside the container. Overridable with --harness so a generated
# candidate can be evaluated: before this existed every "candidate" arm silently ran the
# parent, which would have produced a paired comparison of a harness against itself.
HARNESS_FILE = HARNESS / "lean_harness.py"

COLUMN = "input_nl-thm-proof-pair"      # the NL theorem+proof pair, verbatim
ID = "uuid"
SCRATCH = Path(os.environ.get("SCRATCH", "/scratch/PROJECT/USER"))
WS_ROOT = Path(os.environ.get("AGENT_WS_ROOT", str(SCRATCH / "agent_ws")))
DEFAULT_DATASET = REPO / "ablations/common/dataset/devset771.jsonl"
SHUFFLE_SEED = 20260819                 # fixed: chained links must agree on the order


class RunnerError(RuntimeError):
    pass


# ===========================================================================
# 1. WORKSPACES
# ===========================================================================
def load_rows(dataset: Path) -> list[dict]:
    rows = []
    for i, line in enumerate(dataset.open(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as e:
            raise RunnerError(f"{dataset}:{i}: not valid JSON: {e}") from e
    if not rows:
        raise RunnerError(f"{dataset} has no rows")

    ids = [r.get(ID) for r in rows]
    if not all(ids):
        raise RunnerError(f"{sum(1 for i in ids if not i)} row(s) have no '{ID}'")
    if len(set(ids)) != len(ids):
        dup = sorted({i for i in ids if ids.count(i) > 1})
        raise RunnerError(f"duplicate {ID}s would collide in one directory: {dup[:5]}")
    bad = [i for i in ids if "/" in i or i.startswith(".")]
    if bad:
        raise RunnerError(f"{ID} unusable as a directory name: {bad[:5]}")
    empty = [r[ID] for r in rows if not (r.get(COLUMN) or "").strip()]
    if empty:
        raise RunnerError(f"{len(empty)} row(s) have an empty '{COLUMN}', e.g. {empty[:3]} -- "
                          f"the agent would receive a blank task")

    # Deterministic shuffle. The dataset is grouped by domain, so file order meant the first
    # 49 completed problems were all one domain, whose rate was then quoted run-wide.
    random.Random(SHUFFLE_SEED).shuffle(rows)
    return rows


def prepare(rows: list[dict], tag: str, rollout: int) -> list[Path]:
    base = WS_ROOT / tag / f"rollout{rollout}"
    base.mkdir(parents=True, exist_ok=True)
    out = []
    for r in rows:
        ws = base / r[ID]
        ws.mkdir(parents=True, exist_ok=True)
        p = ws / "problem.txt"
        if not p.is_file():
            p.write_text(r[COLUMN], encoding="utf-8")
        out.append(ws)
    return out


# ===========================================================================
# 2. CLAIMS
#
# Two runners may overlap -- a chained link starting while the previous drains, or a stray
# process. Both would otherwise pick the same workspace and race on its files. A claim
# directory makes the choice atomic (mkdir is atomic on Lustre); the owner record makes an
# abandoned claim attributable instead of a mystery.
#
# Claimed at DISPATCH, never up front: claiming all 771 immediately marked every workspace
# in-flight while only `workers` ran, so a killed job left hundreds of permanent claims and
# the next link skipped them -- the run finished silently incomplete.
# ===========================================================================
def claim(ws: Path, timeout: int) -> bool:
    c = ws / ".claim"
    try:
        c.mkdir()
    except FileExistsError:
        age = time.time() - c.stat().st_mtime
        if age <= timeout + 600:
            return False
        # Atomic reclaim: exactly one racer wins the rename; the loser gets FileNotFoundError.
        try:
            c.rename(ws / f".claim.stale.{uuid.uuid4().hex[:8]}")
        except OSError:
            return False
        print(f"[runner] {ws.name}: reclaimed stale claim ({age / 60:.0f} min old)", flush=True)
        try:
            c.mkdir()
        except FileExistsError:
            return False
    # job= is what makes an abandoned claim provably abandoned: a cancelled or walled job
    # leaves claims that are indistinguishable from live ones by age alone, so the age gate
    # below has to wait out the full timeout before anything can be retried.
    (c / "owner").write_text(f"{socket.gethostname()} pid={os.getpid()} "
                             f"job={os.environ.get('SLURM_JOB_ID', '')} "
                             f"{time.strftime('%Y-%m-%dT%H:%M:%S')}\n")
    return True


def release(ws: Path) -> None:
    c = ws / ".claim"
    try:
        (c / "owner").unlink(missing_ok=True)
        c.rmdir()
    except OSError:
        pass


def _live_jobs() -> set[str] | None:
    """Job ids currently known to the scheduler, or None if that cannot be established.

    None is the important case: squeue being unavailable must degrade to age-gating rather
    than to declaring every claim dead, which would hand one workspace to two containers.
    """
    try:
        out = subprocess.run(["squeue", "-h", "-u", os.environ.get("USER", ""), "-o", "%i"],
                             capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    ids = {ln.strip().split("_")[0] for ln in out.stdout.splitlines() if ln.strip()}
    return ids or None


def _claim_job(c: Path) -> str | None:
    try:
        for tok in (c / "owner").read_text().split():
            if tok.startswith("job="):
                return tok[4:] or None
    except OSError:
        pass
    return None


def clear_stale_claims(tag: str, timeout: int) -> int:
    """Drop claims that are provably ABANDONED, never merely unfinished.

    Two independent tests, in order: the owning job is no longer known to the scheduler
    (immediate -- nothing will finish it), or the claim is older than a live worker could
    plausibly have held it. The second is the fallback for claims written before job ids were
    recorded, and for nodes where squeue cannot be reached.

    Clearing every claim without a result would be correct only if one
    job ever ran at a time -- and it does not: a 2h skx-dev link chain and a long icx job can
    overlap, which is the whole point of the run being resumable. Clearing a live job's
    in-flight claims would put two containers on one workspace, racing on the same
    `Work.lean` and the same fixed-name scratch files.

    The age bound is the same one `claim()` uses to reclaim, so the two agree by construction.
    """
    n = 0
    cutoff = time.time() - (timeout + 600)
    live = _live_jobs()
    me = os.environ.get("SLURM_JOB_ID", "")
    for c in (WS_ROOT / tag).glob("rollout*/*/.claim"):
        if (c.parent / "result.json").is_file():
            continue
        owner = _claim_job(c)
        # A claim whose job the scheduler no longer lists is abandoned no matter how fresh it
        # is: nothing is going to finish it. This is what makes a relaunch after scancel
        # immediate instead of waiting out timeout+600s on every workspace the dead job held.
        dead = live is not None and owner not in (None, "", me) and owner not in live
        if not dead:
            try:
                if c.stat().st_mtime > cutoff:
                    continue                   # a live worker probably holds this
            except OSError:
                continue
        shutil.rmtree(c, ignore_errors=True)
        n += 1
    for s in (WS_ROOT / tag).glob("rollout*/*/.claim.stale.*"):
        shutil.rmtree(s, ignore_errors=True)
    return n


# ===========================================================================
# 3. RUN
# ===========================================================================
def container_argv(ws: Path, api_base: str, extra: list[str], harness_file: Path) -> list[str]:
    """The apptainer command line, built HERE from a fixed template.

    Deliberately not `candidate.container_cmd(...)`. Harness evolution means `harness_file` is
    generated Python, and the previous arrangement imported it in this process and executed
    whatever argv it returned -- so a candidate could drop `--containall`, rebind the shared
    6 GB Mathlib tree read-write, mount the git tree, or run something other than apptainer,
    all with the submitting user's credentials. The mounts, the SIF and the isolation flags
    are therefore taken from the trusted parent harness, and the ONLY thing a candidate
    controls is which script runs inside the container.

    The candidate's own `container_cmd` still exists for standalone use; it is not consulted
    on this path.
    """
    import lean_harness as parent          # tracked in git, not proposer-writable

    if not harness_file.is_file():
        raise RunnerError(f"harness file does not exist: {harness_file}")
    # subprocess reports a missing argv[0] as a bare FileNotFoundError(2), which is
    # indistinguishable from a missing workspace file and was recorded as `compiles=False` for
    # every problem -- an environment failure masquerading as 300 agent failures. Checked here
    # so the message names the actual cause.
    exe = shutil.which("apptainer")
    if not exe:
        raise RunnerError(
            "apptainer is not on PATH. Run `module load hpc-apptainer/1.4.1` first; note "
            "that `module` is unavailable in a non-login shell unless the profile is sourced.")
    return [
        exe, "exec", "--containall",
        "--bind", f"{parent.HOST_MATHLIB}:/mathlib:ro",
        "--bind", f"{parent.HOST_ELAN}:/elan:ro",
        "--bind", f"{parent.HOST_VIBE}:/vibe:ro",
        "--bind", f"{parent.HOST_MCP}:/mcp:ro",
        "--bind", f"{harness_file.parent}:/scripts:ro",
        # The GRADER, mounted separately and read-only. It lives here, next to the runner,
        # precisely so it is NOT inside the candidate's directory: the harness may be rewritten
        # in full by the proposer, but the code that judges it arrives from a path the proposer
        # never controls. The harness loads it by absolute path (`/grading/grade_type_correctness.py`), not by
        # module name, so a file called `grade_type_correctness.py` dropped beside a candidate cannot shadow it
        # via sys.path[0].
        "--bind", f"{HERE}:/grading:ro",
        "--bind", f"{ws}:/work:rw",          # the ONLY writable mount
        "--env", "PYTHONPATH=/vibe/lib/python3.12/site-packages",
        "--env", "AGENT_GRADER=/grading/grade_type_correctness.py",
        "--env", "LEAN_MCP_SITE=/mcp/lib/python3.12/site-packages",
        "--env", "VIBE_LOCAL_API_KEY=EMPTY",
        "--env", f"AGENT_API_BASE={api_base}",
        "--pwd", "/work",
        parent.SIF, "python3", f"/scripts/{harness_file.name}", "agent",
        "--api-base", api_base, *(extra or []),
    ]


_TYPECHECKER = None


def _load_typechecker():
    """The grader, loaded BY ABSOLUTE PATH -- never by module name.

    `import grade_type_correctness` was shadowable and therefore not authoritative. This module
    puts `harness_initial/` on sys.path[0] (see the top of this file, so the trusted
    parent harness can be imported for the mount template), which sits AHEAD of this script's
    own directory -- so a file of that name dropped next to a candidate harness is imported
    instead of the real grader, and it can simply return {"compiles": True}. Verified: the
    decoy won.

    lean_harness.py already loaded it by absolute path for exactly this reason; the host side,
    which is the side that actually decides the score, did not. Cached so the 20-thread pool
    pays the load once.
    """
    global _TYPECHECKER
    if _TYPECHECKER is None:
        import importlib.util
        path = HERE / "grade_type_correctness.py"
        if not path.is_file():
            raise RunnerError(f"grader missing at {path}; refusing to grade")
        spec = importlib.util.spec_from_file_location("_runner_typechecker", path)
        if spec is None or spec.loader is None:
            raise RunnerError(f"could not load grader from {path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _TYPECHECKER = mod
    return _TYPECHECKER


def solve(ws: Path, api_base: str, timeout: int, extra: list[str],
          harness_file: Path | None = None) -> dict:
    """One container over one workspace."""
    # A workspace with no result.json but leftover artifacts is a killed run being retried.
    # Its stale files would let this run be graded on the previous one's work.
    for stale in ("solution.lean", "result.json", "failed.json"):
        (ws / stale).unlink(missing_ok=True)
    shutil.rmtree(ws / "proj", ignore_errors=True)

    cmd = container_argv(ws, api_base, extra, harness_file or HARNESS_FILE)
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        log, rc = (p.stdout or "") + (p.stderr or ""), p.returncode
    except subprocess.TimeoutExpired:
        log, rc = f"container exceeded {timeout}s and was killed", 124
    (ws / "agent.log").write_text(log[:200_000])

    res_file = ws / "result.json"
    if res_file.is_file():
        try:
            res = json.loads(res_file.read_text())
        except json.JSONDecodeError:
            # DELETED, not merely reported. Resume keys on this file EXISTING, so a corrupt one
            # is a permanent dead end: the runner never re-runs the problem (the file is there)
            # and the equivalence pass never settles it (there is no certificate and no Lean),
            # so the row stays "pending" for the rest of the experiment and quietly shrinks the
            # denominator. Removing it makes the next pass treat the problem as unstarted.
            res_file.unlink(missing_ok=True)
            res = {"error": "result.json corrupt (deleted; will retry)", "compiles": False}
            print(f"[runner] {ws.name}: result.json corrupt, deleted for retry", flush=True)
    else:
        # No result.json means killed or crashed. Left absent so a later link retries it.
        res = {"error": f"container exit {rc}, no result written", "compiles": False}
    res["container_exit"] = rc

    # ---- AUTHORITATIVE RE-GRADE, ON THE HOST ----------------------------------
    # The candidate wrote the result.json we just read, and the candidate is arbitrary
    # generated Python. Its verdict is therefore advisory only: the score comes from
    # recompiling the artefact here, outside the container, with the pinned toolchain. This is
    # what lets the proposer rewrite the whole harness without being able to grade itself.
    # `agent_reported_compiles` is kept so a candidate that lies (or is simply buggy) is
    # visible as a disagreement rather than silently discarded.
    try:
        typecheck = _load_typechecker()
        cert = typecheck.regrade_workspace(ws)
        res["agent_reported_compiles"] = res.get("compiles")
        res["type_correctness"] = cert
        res["compiles"] = cert["compiles"]
        res["compiles_raw"] = cert["exit_ok"]
        res["rejected_because"] = cert["rejected_because"]
        res["has_sorry"] = cert["has_sorry"]
        if res["agent_reported_compiles"] != cert["compiles"]:
            print(f"[runner] {ws.name}: GRADE DISAGREEMENT -- agent reported "
                  f"{res['agent_reported_compiles']}, host regrade says {cert['compiles']}",
                  flush=True)

        # ---- WHITELIST, NOT BLACKLIST -------------------------------------------
        # Overwriting `compiles` is not enough, because it is not the only thing the metrics
        # read. Every field below was candidate-authored and never recomputed, and each one on
        # its own lets a candidate win a round without doing better work:
        #
        #   solution_lean      is what the EQUIVALENCE pass scores, while type-correctness
        #                      scores proj/Work.lean -- two different artefacts, nothing
        #                      comparing them. Re-read here from the file, so both metrics
        #                      judge the same bytes.
        #   statement_signals  is the only statement-erosion signal that exists today, and
        #                      report() prints whatever the candidate said.
        #   host_graded        replaces `history_entries` as the "this rollout counts" gate.
        #                      `history_entries` is a trajectory fact the host cannot recompute,
        #                      and outcomes()/arm_summary() skipped any row lacking it -- so
        #                      omitting it for exactly the failures deleted them from the
        #                      DENOMINATOR. That turns a null candidate into a 100% arm.
        #   semantic_equivalence / faithful  are reset to the pending sentinel. The equivalence
        #                      pass skips any row whose status is already settled, so a forged
        #                      certificate is never rescored and the Goodhart row reads zero.
        text = cert.get("graded_text")
        if text is None:                       # older cert shape; fall back to reading the file
            answer = ws / "proj" / typecheck.ANSWER_NAME
            text = answer.read_text(errors="replace") if answer.is_file() else ""
        res["solution_lean"] = text
        res["solution_chars"] = len(text)
        res["statement_signals"] = typecheck.statement_signals(text)
        res["host_graded"] = True
        res["semantic_equivalence"] = {"status": "pending",
                                       "metric": typecheck.SEMANTIC_METRIC_DESC}
        res["faithful"] = "not_evaluated"

        # OUTAGE DETECTION RE-RUN ON THE HOST, with the trusted pattern. The container also
        # computes this, but through the candidate's own grade(), which may simply not call it
        # -- and an outage that is persisted as a real zero is the worst failure this loop has:
        # `outstanding` stays 0, the arm exits rc=0, record_arm caches it, and a whole block of
        # false negatives is frozen into the baseline for the life of the experiment.
        host_infra = typecheck.infra_failure(res.get("agent_error"),
                                             cert.get("diagnostics", "") or "")
        if host_infra and not res.get("infra_failure"):
            res["infra_failure"] = host_infra
    except Exception as e:                         # noqa: BLE001
        # FAIL CLOSED. If the host re-grade could not run, the container's own `compiles` is
        # the only value left in `res` -- and the container is arbitrary generated Python, so
        # trusting it here would hand a candidate the score. Worse, a candidate can FORCE this
        # path: `type_correctness` reads `proj/lean-toolchain`, which is inside its writable
        # mount, so naming an uninstalled toolchain makes lean_bin() raise for every problem.
        # So the verdict is overwritten with False and the row is dropped for retry.
        #
        # `setdefault` was also wrong: a candidate writing `"infra_failure": null` satisfies it
        # (the key exists) and the drop below never fires. Assigned unconditionally.
        res["compiles"] = False
        res["compiles_raw"] = False
        res["regrade_error"] = f"{type(e).__name__}: {e}"
        res["infra_failure"] = f"host regrade failed: {type(e).__name__}: {e}"
        print(f"[runner] {ws.name}: host regrade FAILED: {e}", flush=True)

    # AN OUTAGE IS NOT A RESULT. Resume is keyed purely on result.json existing, so persisting
    # a row whose agent never reached the model would freeze a false negative for that problem
    # permanently -- and because such a row is otherwise well-formed (compiles=False, no
    # `error` key), the run would also report itself complete. Deleting the file is what makes
    # "restart after the vLLM server comes back" actually re-run the affected problems.
    if res.get("infra_failure"):
        res_file.unlink(missing_ok=True)
        res["error"] = f"infra: {res['infra_failure']}"
        print(f"[runner] {ws.name}: infra failure, NOT persisted (will retry): "
              f"{str(res['infra_failure'])[:120]}", flush=True)
    return res


def _sha(path_or_text) -> str:
    data = (path_or_text.read_bytes() if isinstance(path_or_text, Path)
            else str(path_or_text).encode())
    return hashlib.sha256(data).hexdigest()[:16]


def _write_manifest(tag: str, harness_file: Path, rows: list[dict]) -> None:
    """Bind a workspace tree to the exact (harness, dataset) that created it, and refuse to
    resume onto a mismatch.

    Resume is keyed only on `result.json` existing. Without this, running a candidate arm
    under a tag a previous arm already used means every workspace is found complete, all 300
    problems are skipped, and `combine()` emits a byte-identical file -- a paired comparison
    of a harness against itself, reported as a real result. The same trap catches resubmitting
    a fixed candidate under its old tag: you would resume onto the buggy version's rollouts.
    """
    root = WS_ROOT / tag
    root.mkdir(parents=True, exist_ok=True)
    mf = root / "MANIFEST.json"
    now = {"harness": harness_file.name, "harness_sha": _sha(harness_file),
           "dataset_sha": _sha("\n".join(r[ID] for r in rows)), "n_rows": len(rows)}
    if mf.is_file():
        was = json.loads(mf.read_text())
        drift = {k: (was.get(k), now[k]) for k in now if was.get(k) != now[k]}
        if drift:
            raise RunnerError(
                f"workspace tag {tag!r} was built by a different harness/dataset: {drift}. "
                f"Use a new --tag (include the harness sha) rather than resuming onto it.")
    else:
        mf.write_text(json.dumps(now, indent=1))


def solve_dataset(rows: list[dict], *, api_base: str, tag: str, rollouts: int,
                  workers: int, timeout: int, out_path: Path, extra: list[str],
                  harness_file: Path | None = None) -> dict:
    harness_file = harness_file or HARNESS_FILE
    _write_manifest(tag, harness_file, rows)
    freed = clear_stale_claims(tag, timeout)
    if freed:
        print(f"[runner] cleared {freed} stale claim(s) before starting", flush=True)

    for k in range(1, rollouts + 1):
        spaces = prepare(rows, tag, k)
        todo = [w for w in spaces if not (w / "result.json").is_file()]
        print(f"[runner] {tag}/rollout{k}: {len(spaces)} problems, {len(todo)} to do, "
              f"{workers} workers", flush=True)
        if not todo:
            continue
        done = ok = 0
        t0 = time.time()

        def work(ws: Path) -> dict | None:
            if (ws / "result.json").is_file() or not claim(ws, timeout):
                return None
            try:
                return solve(ws, api_base, timeout, extra, harness_file)
            finally:
                release(ws)

        with cf.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(work, w): w for w in todo}
            for fut in cf.as_completed(futs):
                ws = futs[fut]
                try:
                    r = fut.result()
                except Exception as e:                     # noqa: BLE001
                    print(f"[runner] {ws.name}: runner error {e!r}", flush=True)
                    r = {"compiles": False}
                if r is None:
                    continue
                done += 1
                ok += bool(r.get("compiles"))
                rate = done / max(time.time() - t0, 1e-9) * 3600
                print(f"[runner] r{k} {done}/{len(todo)} {ws.name} "
                      f"compiles={bool(r.get('compiles'))} ({rate:.0f}/h, {ok} passed)",
                      flush=True)
                # Refreshed periodically, not every completion: the record embeds every
                # trajectory, so rewriting it is megabytes. Progress itself is durable in
                # each workspace's result.json regardless.
                if done % 50 == 0 or done == len(todo):
                    combine(rows, tag, rollouts, out_path)
    return combine(rows, tag, rollouts, out_path)


def solve_dataset_by_instance(rows: list[dict], *, api_base: str, tag: str, rollouts: int,
                              workers: int, timeout: int, out_path: Path, extra: list[str],
                              harness_file: Path | None = None, retries: int = 5,
                              retry_wait: int = 120, reverse: bool = False) -> dict:
    """Same work and workspaces as solve_dataset, scheduled INSTANCE-wise with in-pass retry.

    solve_dataset sweeps all problems for rollout 1, then all for rollout 2, ... and a rollout
    that ends without a result.json (infra error, crash, kill) waits for the NEXT pass, i.e.
    until every other rollout of every problem has run. Here each free worker takes the
    lowest (problem, rollout) still outstanding, so a problem's K rollouts finish together and
    problems complete in dataset order (--reverse: highest problem first, so a second runner can
    work the same tag from the other end; claims keep the two off each other's workspaces). A
    rollout that ends with no result.json goes straight
    back into the queue, after retry_wait * attempt seconds (an endpoint outage must not
    become a tight loop), at most `retries` times per pass; beyond that it is left for the
    next resume pass, exactly as before. A real compiles=False result is never retried.
    """
    harness_file = harness_file or HARNESS_FILE
    _write_manifest(tag, harness_file, rows)
    freed = clear_stale_claims(tag, timeout)
    if freed:
        print(f"[runner] cleared {freed} stale claim(s) before starting", flush=True)

    spaces = {k: prepare(rows, tag, k) for k in range(1, rollouts + 1)}
    has = lambda i, k: (spaces[k][i] / "result.json").is_file()        # noqa: E731
    queue = [(i, k, 0.0, 0) for i in range(len(rows)) for k in range(1, rollouts + 1)
             if not has(i, k)]
    total = len(queue)
    finished = {i for i in range(len(rows)) if all(has(i, k) for k in spaces)}
    complete = len(finished)
    print(f"[runner] {tag}: {len(rows)} problems x {rollouts} rollouts, {total} to do, "
          f"{complete} problems already complete, {workers} workers, INSTANCE order, "
          f"up to {retries} in-pass retries{', REVERSE' if reverse else ''}", flush=True)
    if not queue:
        return combine(rows, tag, rollouts, out_path)

    cond = threading.Condition()
    st = {"inflight": 0, "done": 0, "ok": 0, "retried": 0, "left": 0, "complete": complete}
    t0 = time.time()

    def take():
        with cond:
            while True:
                now = time.time()
                ready = [e for e in queue if e[2] <= now]
                if ready:
                    e = min(ready, key=lambda e: (-e[0], e[1])) if reverse else min(ready)
                    queue.remove(e)
                    st["inflight"] += 1
                    return e
                if not queue and st["inflight"] == 0:
                    return None
                wake = min((e[2] for e in queue), default=now + 30) - now
                cond.wait(min(max(wake, 1.0), 30.0))

    def worker():
        while True:
            e = take()
            if e is None:
                return
            i, k, _, tries = e
            ws = spaces[k][i]
            r = None
            try:
                if not has(i, k) and claim(ws, timeout):
                    try:
                        r = solve(ws, api_base, timeout, extra, harness_file)
                    finally:
                        release(ws)
            except Exception as ex:                       # noqa: BLE001
                print(f"[runner] {ws.name} r{k}: runner error {ex!r}", flush=True)
                r = {"compiles": False}
            refresh = False
            with cond:
                st["inflight"] -= 1
                if r is not None:
                    if has(i, k):
                        st["done"] += 1
                        st["ok"] += bool(r.get("compiles"))
                        if i not in finished and all(has(i, kk) for kk in spaces):
                            finished.add(i)       # a set: two rollouts can finish at once
                            st["complete"] += 1
                        refresh = st["done"] % 50 == 0
                        rate = st["done"] / max(time.time() - t0, 1e-9) * 3600
                        print(f"[runner] p{i + 1} r{k} {st['done']}/{total} {ws.name} "
                              f"compiles={bool(r.get('compiles'))} ({rate:.0f}/h, "
                              f"{st['ok']} passed, {st['complete']}/{len(rows)} problems "
                              f"complete)", flush=True)
                    elif tries < retries:
                        wait = retry_wait * (tries + 1)
                        queue.append((i, k, time.time() + wait, tries + 1))
                        st["retried"] += 1
                        print(f"[runner] p{i + 1} r{k} {ws.name}: no result -> retry "
                              f"{tries + 1}/{retries} in {wait}s", flush=True)
                    else:
                        st["left"] += 1
                        print(f"[runner] p{i + 1} r{k} {ws.name}: no result after "
                              f"{retries} retries -> left for the next pass", flush=True)
                cond.notify_all()
            if refresh:
                combine(rows, tag, rollouts, out_path)

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print(f"[runner] pass done: {st['done']} results, {st['retried']} retries, "
          f"{st['left']} left for the next pass", flush=True)
    return combine(rows, tag, rollouts, out_path)


# ===========================================================================
# 4. THE RECORD
#
# One row per problem, one nested entry per rollout. pass@K is a per-problem question -- did
# ANY of the K independent runs succeed -- so the K runs belong in the same row. JSONL rather
# than one JSON array so fat rows stream instead of parsing whole.
# ===========================================================================
def _prior_beq(out_path: Path, rollouts: int) -> dict[tuple[str, int], dict]:
    """Certificates that exist ONLY in the combined jsonl, keyed by (uuid, rollout).

    `grade_semantic_equivalence.py` scores statement equivalence out of band, after an arm finishes, and writes its
    verdicts into the combined record -- there is nowhere else to put them, because the
    workspaces' `result.json` was written inside the container before any gold was consulted.
    But `combine()` rebuilds this file FROM those `result.json`s, so without carrying the
    certificates across, any later resume, any `runner.py combine`, and even the periodic
    refresh mid-run would silently erase a completed BEq pass (hours of Lean time) and leave
    every row back at `"pending"`.
    """
    prior: dict[tuple[str, int], dict] = {}
    if not out_path.is_file():
        return prior
    try:
        for line in out_path.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            uid = row.get(ID)
            for rl in (row.get("rollouts") or []):
                cert = rl.get("semantic_equivalence")
                if not isinstance(cert, dict) or cert.get("status") in (None, "pending"):
                    continue
                k = rl.get("rollout")
                if uid and isinstance(k, int):
                    prior[(uid, k)] = {"semantic_equivalence": cert,
                                       "faithful": rl.get("faithful", "not_evaluated")}
    except (OSError, json.JSONDecodeError):
        return {}          # unreadable/partial previous file: carry nothing, lose nothing new
    return prior


def combine(rows: list[dict], tag: str, rollouts: int, out_path: Path) -> dict:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    prior = _prior_beq(out_path, rollouts)
    n = any_ok = outstanding = carried = 0
    with tmp.open("w") as f:
        for src in rows:
            u = src[ID]
            per = []
            for k in range(1, rollouts + 1):
                ws = WS_ROOT / tag / f"rollout{k}" / u
                res: dict = {"rollout": k}
                rj = ws / "result.json"
                if rj.is_file():
                    try:
                        res.update(json.loads(rj.read_text()))
                    except json.JSONDecodeError:
                        res["error"] = "result.json corrupt"
                else:
                    res["error"] = "not finished"
                # RE-ASSERTED after the update. `res.update(result.json)` merges a
                # candidate-authored dict, so a `"rollout"` key in it would overwrite the true
                # index -- and _prior_beq keys its carry-over cache on this value, so a forged
                # or stale one re-attaches a certificate to a DIFFERENT rollout on the next
                # rebuild. Inert at --rollouts 1; live on the 4-rollout eval path.
                res["rollout"] = k
                keep = prior.get((u, k))
                if keep:
                    res.update(keep)          # re-attach the out-of-band BEq verdict
                    carried += 1
                per.append(res)
            n_ok = sum(1 for r in per if r.get("compiles"))
            any_ok += bool(n_ok)
            # `infra_failure` counts as OUTSTANDING, not as a result. A vLLM outage makes the
            # agent fail on connect, and the harness still writes a perfectly well-formed
            # result.json with compiles=False -- which carries no `error` key, so the old
            # condition reported the run COMPLETE (exit 0) while every problem in flight had
            # been frozen as a false negative that resume would then skip forever.
            outstanding += any(r.get("error") or r.get("infra_failure") for r in per)
            n += 1
            f.write(json.dumps({
                ID: u,
                # Embedded so a row is self-contained: reading a trajectory should not require
                # joining against the devset.
                "problem": src.get(COLUMN, ""),
                "domain": src.get("domain"),
                "source": src.get("source_name"),
                "n_rollouts": rollouts,
                "n_compiling": n_ok,          # the pass@K input
                "any_compiles": bool(n_ok),
                "rollouts": per,
            }) + "\n")
    tmp.replace(out_path)
    stats = {"problems": n, "any_compiles": any_ok, "outstanding": outstanding,
             "mb": round(out_path.stat().st_size / 1e6, 1)}
    print(f"[runner] -> {out_path}: {stats}", flush=True)
    return stats


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["dataset", "text", "combine"])
    ap.add_argument("--api-base", default=os.environ.get("API_BASE", ""))
    ap.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    ap.add_argument("--tag", default="locolib_val")
    ap.add_argument("--rollouts", type=int, default=4, help="K, for pass@K")
    ap.add_argument("--workers", type=int, default=8,
                    help="each container holds a Lean LSP (~2-4 GB), so memory caps this")
    ap.add_argument("--timeout", type=int, default=3600, help="per-problem seconds")
    ap.add_argument("--results", type=Path)
    ap.add_argument("-t", "--text", help="one problem, for the hosted-server path")
    ap.add_argument("--no-mcp", action="store_true", help="ablate the LSP tools")
    ap.add_argument("--max-turns", type=int)
    ap.add_argument("--harness", type=Path, default=HARNESS_FILE,
                    help="harness file to run inside the container (a candidate, or the parent)")
    ap.add_argument("--limit", type=int, help="first N problems only, for a smoke run")
    ap.add_argument("--order", choices=["pass", "instance"], default="pass",
                    help="pass: all problems for rollout 1, then rollout 2, ... (default); "
                         "instance: finish every rollout of a problem before the next, and "
                         "retry a rollout that left no result.json within the same pass")
    ap.add_argument("--reverse", action="store_true",
                    help="--order instance: take the HIGHEST problem first (a second runner on the "
                         "same tag working from the end)")
    ap.add_argument("--retries", type=int, default=5,
                    help="--order instance: in-pass retries of a rollout with no result.json")
    a = ap.parse_args()

    if a.mode != "combine" and not a.api_base:
        ap.error("--api-base is required (or set API_BASE)")

    extra = (["--no-mcp"] if a.no_mcp else []) + \
            (["--max-turns", str(a.max_turns)] if a.max_turns else [])
    out = a.results or (REPO / "ablations" / "B_seed_harness_vibe_mcp" /
                        "results" / f"{a.tag}_all_rollouts.jsonl")

    if a.mode == "text":
        if not a.text:
            ap.error("--text is required for text mode")
        ws = WS_ROOT / "adhoc" / uuid.uuid4().hex[:12]
        ws.mkdir(parents=True, exist_ok=True)
        (ws / "problem.txt").write_text(a.text, encoding="utf-8")
        res = solve(ws, a.api_base, a.timeout, extra)
        print(json.dumps({k: v for k, v in res.items()
                          if k not in ("events", "solution_lean", "compiler_output")},
                         indent=1))
        print((ws / "solution.lean").read_text() if (ws / "solution.lean").is_file()
              else "(no solution written)")
        return 0 if res.get("compiles") else 1

    rows = load_rows(a.dataset)
    if a.limit:
        # After the shuffle, so a smoke run spans domains instead of sampling one.
        rows = rows[:a.limit]
        print(f"[runner] limited to {len(rows)} problems", flush=True)
    if a.mode == "combine":
        combine(rows, a.tag, a.rollouts, out)
        return 0

    if a.order == "instance":
        stats = solve_dataset_by_instance(rows, api_base=a.api_base, tag=a.tag,
                                          rollouts=a.rollouts, workers=a.workers,
                                          timeout=a.timeout, out_path=out, extra=extra,
                                          harness_file=a.harness, retries=a.retries,
                                          reverse=a.reverse)
    else:
        stats = solve_dataset(rows, api_base=a.api_base, tag=a.tag, rollouts=a.rollouts,
                              workers=a.workers, timeout=a.timeout, out_path=out,
                              extra=extra, harness_file=a.harness)
    return 0 if stats["outstanding"] == 0 else 3


if __name__ == "__main__":
    sys.exit(main())
