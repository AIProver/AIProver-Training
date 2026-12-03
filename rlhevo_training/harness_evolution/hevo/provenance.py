#!/usr/bin/env python3
"""Provenance, integrity and mutual exclusion — everything that answers "is this run still
measuring the same thing it started measuring?"

Four jobs:

  RUN IDENTITY      a stable id for this memory root, so two experiments sharing a scratch
                    filesystem can never resume onto each other's workspaces.
  GRADING IDENTITY  a fingerprint over the CODE that decides verdicts, not just the config
                    that weights them. `fitness_fingerprint` covers the rung table; it does
                    not cover `grade_type_correctness.py`, `grade_semantic_equivalence.py`,
                    `run_beq_plus.py`, `runner.py`, the pinned toolchain, or the
                    `lean_interact` version -- and `clean_last_theorem_string` behaviour is
                    version-dependent and DECIDES VERDICTS. Meanwhile the mutator runs with
                    Bash and write access to all of them.
  INTEGRITY         the baseline lives OUTSIDE the memory root. Storing hashes inside the tree
                    they protect is self-referential: rewriting an ancestor's `harness.py` and
                    regenerating the index passes trivially.
  MUTUAL EXCLUSION  a lock on the memory root. `step` is meant to be run by a human from a
                    login node while `run` may be inside an allocation, and two concurrent
                    rollout phases put 40 containers (each holding a 2-4 GB Lean LSP) on one
                    node. The discipline is copied from `runner.claim()`, which has already
                    been debugged: atomic mkdir, an owner file carrying host/pid/job, and
                    staleness decided by job death first and age second.

WHAT THIS CANNOT DO, STATED PLAINLY
    The mutator runs as the same user with Bash and no sandbox. Hashes DETECT tampering; they
    do not PREVENT it. The structural fix is to run the mutator inside apptainer with the
    memory root bound read-only and only the child node directory writable -- the machinery
    exists in this repo. Until that is wired up, these checks plus `mutator.isolate_settings`
    plus keeping the gold outside the memory root are the defence, and the residual risk is
    real. See README "Hardening".
"""
from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from .config import Config
from .io_utils import HevoError, read_json, sha256_file, sha256_obj, sha256_text, write_json

STATE_DIRNAME = ".hevo-state"           # sibling of the memory root, never inside it


def state_dir(cfg: Config) -> Path:
    """Where the integrity baseline lives: beside the memory root, not in it."""
    d = cfg.paths.memory_root.parent / f"{cfg.paths.memory_root.name}{STATE_DIRNAME}"
    d.mkdir(parents=True, exist_ok=True)
    return d


# ===========================================================================
# RUN IDENTITY
# ===========================================================================
def run_id(cfg: Config) -> str:
    """A stable identifier for this experiment, persisted on first use.

    Goes into every workspace tag. `runner.py`'s `--tag` namespace is FLAT under a shared
    `$SCRATCH/agent_ws`, and its `MANIFEST.json` compares only the harness name, harness sha,
    a uuid-derived dataset sha and the row count. Two memory roots built from the same seed
    harness on the same frozen task set therefore produce IDENTICAL manifests -- so without a
    run id, experiment B's round 0 would resume onto experiment A's rollouts and report them
    as its own. That is the one manifest bypass that yields a wrong number instead of an error.
    """
    p = state_dir(cfg) / "run_id.txt"
    if p.is_file():
        return p.read_text().strip()
    rid = sha256_text(f"{cfg.paths.memory_root.resolve()}|{cfg.task_set_fingerprint}|"
                      f"{sha256_file(cfg.paths.seed_harness)}|{time.time()}", n=8)
    p.write_text(rid + "\n")
    return rid


# ===========================================================================
# GRADING IDENTITY
# ===========================================================================
def _lean_interact_version() -> str | None:
    try:
        import importlib.metadata as md
        return md.version("lean-interact")
    except Exception:                                          # noqa: BLE001
        return None


def _git_state(repo: Path) -> dict:
    def run(*args: str) -> str:
        try:
            return subprocess.run(["git", "-C", str(repo), *args], capture_output=True,
                                  text=True, timeout=30).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""
    return {"head": run("rev-parse", "HEAD"),
            # A dirty tree means the recorded commit does not describe the code that ran.
            "dirty": bool(run("status", "--porcelain"))}


def grading_provenance(cfg: Config) -> dict:
    """Everything outside `config.yaml` that can change a verdict."""
    from .config import REPO
    beq = cfg.paths.semantic_grader.resolve().parents[2] / "lean_interaction" / "run_beq_plus.py"
    files = {
        "type_grader": cfg.paths.type_grader,
        "semantic_grader": cfg.paths.semantic_grader,
        "runner": cfg.paths.runner,
        "run_beq_plus": beq,
        "seed_harness": cfg.paths.seed_harness,
    }
    shas = {k: sha256_file(v) for k, v in files.items()}
    toolchain = cfg.rollout.expected_toolchain
    if not toolchain and cfg.paths.mathlib_root:
        f = cfg.paths.mathlib_root / "lean-toolchain"
        toolchain = f.read_text(errors="replace").strip() if f.is_file() else ""
    # `lean_interact` is deliberately NOT in the fingerprinted payload. The phases run on
    # different machines by design -- `init` on a login node, the Lean passes inside an
    # allocation -- and the login node's interpreter usually cannot import it. Including it made
    # the first in-allocation command raise GRADING CODE HAS CHANGED and halt the whole run.
    # Recorded alongside, so a real version change is still visible in the round record.
    payload = {"code_sha256": shas, "toolchain": toolchain}
    return {**payload, "lean_interact": _lean_interact_version(),
            "grading_fingerprint": sha256_obj(payload),
            "paths": {k: str(v) for k, v in files.items()},
            "git": _git_state(REPO),
            "python": sys.version.split()[0],
            "host": socket.gethostname(),
            "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S")}


def check_grading_drift(cfg: Config, *, strict: bool = True) -> list[str]:
    """Compare the grading code against the baseline recorded at `init`.

    Every node's fitness was produced by a specific version of the two graders and the metric
    implementation. A silent edit -- accidental, or by a mutator that has Bash and has read
    that the graders decide its score -- makes every earlier fitness incomparable, with no
    symptom.
    """
    base = read_json(state_dir(cfg) / "grading_baseline.json", None)
    if base is None:
        return []
    now = grading_provenance(cfg)
    problems = []
    for k, was in (base.get("code_sha256") or {}).items():
        is_now = (now.get("code_sha256") or {}).get(k, "absent")
        if is_now != was:
            problems.append(f"{k}: sha {was} -> {is_now} ({(base.get('paths') or {}).get(k)})")
    if base.get("toolchain") and base["toolchain"] != now.get("toolchain"):
        problems.append(f"toolchain: {base['toolchain']!r} -> {now.get('toolchain')!r}")
    # `lean_interact` is reported, never gated -- see `grading_provenance`.
    if base.get("lean_interact") and now.get("lean_interact") \
            and base["lean_interact"] != now["lean_interact"]:
        print(f"[provenance] NOTE: lean_interact {base['lean_interact']} -> "
              f"{now['lean_interact']}. Its statement-extraction helpers decide verdicts, so "
              f"treat nodes either side of this as measured by different code.")
    if problems and strict:
        raise HevoError(
            "GRADING CODE HAS CHANGED since this memory was initialised:\n  "
            + "\n  ".join(problems) +
            "\nEvery fitness already in the tree was produced by the previous version, so the "
            "accept rule would now compare numbers from two different metrics. Restore the "
            "code, or start a new memory root. To accept the change deliberately, delete "
            f"{state_dir(cfg) / 'grading_baseline.json'} and record why.")
    return problems


def save_grading_baseline(cfg: Config) -> Path:
    return write_json(state_dir(cfg) / "grading_baseline.json", grading_provenance(cfg))


# ===========================================================================
# INTEGRITY  (the memory tree)
# ===========================================================================
def integrity_path(cfg: Config) -> Path:
    return state_dir(cfg) / "integrity.json"


def save_integrity(cfg: Config, mem) -> Path:
    from .memory import integrity_snapshot
    return write_json(integrity_path(cfg), integrity_snapshot(mem))


def verify_integrity(cfg: Config, mem, *, strict: bool = True) -> list[str]:
    """Compare the tree against the baseline stored OUTSIDE it.

    New nodes are not violations -- the baseline is a floor, not an exact match -- so this
    catches modification and deletion of decided evidence while letting the run grow.
    """
    from .memory import integrity_snapshot
    saved = read_json(integrity_path(cfg), None)
    if saved is None:
        return []
    now = integrity_snapshot(mem)
    bad = [f"{k}: was {was}, now {now.get(k, 'absent')}"
           for k, was in saved.items() if now.get(k, "absent") != was]
    if bad and strict:
        raise HevoError(
            f"MEMORY INTEGRITY VIOLATION -- {len(bad)} guarded file(s) changed since they "
            f"were decided:\n  " + "\n  ".join(bad[:15]) +
            f"\nDecided nodes are immutable: parent selection and the accept bar both read "
            f"these files, so continuing would mean searching against evidence that is no "
            f"longer what produced it. Restore from backup, or delete "
            f"{integrity_path(cfg)} to accept the tree as it now stands (and record why).")
    return bad


def node_file_manifest(node_dir: Path) -> dict[str, str]:
    """Every file in a node directory, EXCLUDING nested child nodes. Used to detect extra
    files a mutator dropped beside `harness.py`.

    This matters because `runner.container_argv` mounts `harness_file.parent` as `/scripts:ro`
    -- so any extra file in the node directory is readable by the solving agent inside all 300
    containers and importable as a sibling module, while the anti-leak scan only ever sees
    `harness.py`'s diff. The loop stages the harness into a clean directory for that reason;
    this manifest is the second line of defence.
    """
    out: dict[str, str] = {}
    for p in sorted(node_dir.rglob("*")):
        if p.is_dir():
            continue
        rel = p.relative_to(node_dir)
        # Skip anything under a nested node directory.
        from .memory import NODE_DIR_RE
        if any(NODE_DIR_RE.match(part) for part in rel.parts[:-1]):
            continue
        out[str(rel)] = sha256_file(p)
    return out


# ===========================================================================
# THE MODEL ENDPOINT
# ===========================================================================
def probe_endpoint(api_base: str, *, timeout: int = 30) -> dict:
    """Ask the vLLM server what it is serving, and record the answer.

    Fitness is compared across all rounds, i.e. across days and almost certainly across
    several vLLM allocations. A server relaunched with a different dtype, tensor-parallel
    degree or model directory shifts the output distribution while every fingerprint stays
    identical -- and `f(child) > max f(memory)` silently becomes a comparison across
    measurement conditions. Recording the served model id per round is what makes that
    detectable; halting on a change is what makes it safe.
    """
    url = api_base.rstrip("/") + "/models"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:      # noqa: S310
            body = json.loads(r.read().decode("utf-8", errors="replace"))
    except (urllib.error.URLError, OSError, json.JSONDecodeError, TimeoutError) as e:
        raise HevoError(
            f"the model endpoint at {api_base} did not answer /models ({type(e).__name__}: "
            f"{e}). Dispatching 300 containers against a dead endpoint produces nothing and "
            f"burns the allocation, so the phase is refusing to start. Check the server job "
            f"and the handoff file.") from e
    ids = sorted({str(m.get("id")) for m in (body.get("data") or []) if m.get("id")})
    return {"api_base": api_base, "served_models": ids,
            "probed_at": time.strftime("%Y-%m-%dT%H:%M:%S")}


def endpoint_identity(cfg: Config, probe: dict) -> dict:
    """WHO is answering, as far as this memory is concerned: the served names, plus policy_id.

    The served name alone is not the model. A server relaunched from different WEIGHTS under
    the same `--served-model-name` is indistinguishable through `/models`, and that is not a
    hypothetical: it is exactly what an RL-updated policy looks like. `rollout.policy_id` names
    the checkpoint, so a memory root built against one policy refuses to accept rounds measured
    against another.

    Empty `policy_id` (the default, and every standalone run) reproduces the previous
    behaviour byte for byte: identity is the served names and nothing else.
    """
    identity = {"served_models": probe.get("served_models")}
    if cfg.rollout.policy_id:
        identity["policy_id"] = cfg.rollout.policy_id
    return identity


def check_endpoint_stable(cfg: Config, probe: dict, *, strict: bool = True) -> list[str]:
    p = state_dir(cfg) / "endpoint_baseline.json"
    base = read_json(p, None)
    now = endpoint_identity(cfg, probe)
    if base is None:
        write_json(p, {**probe, "identity": now})
        return []
    was = base.get("identity") or {"served_models": base.get("served_models")}
    if was != now:
        msg = (f"the model endpoint is now {now} but this memory's earlier rounds were "
               f"measured against {was}. The model is the experiment's fixed point; comparing "
               f"fitnesses across two models is not a comparison.")
        if strict:
            raise HevoError(msg + f"\nTo accept this deliberately, delete {p}.")
        return [msg]
    return []


# ===========================================================================
# THE LOCK
# ===========================================================================
@dataclass
class Lock:
    path: Path
    acquired: bool

    def release(self) -> None:
        if not self.acquired:
            return
        try:
            (self.path / "owner").unlink(missing_ok=True)
            self.path.rmdir()
        except OSError:
            pass
        self.acquired = False

    def __enter__(self) -> "Lock":
        return self

    def __exit__(self, *exc) -> None:
        self.release()


def _live_slurm_jobs() -> set[str] | None:
    """Job ids the scheduler currently knows about, or None if that cannot be established.

    None is the important case: `squeue` being unavailable must degrade to age-gating rather
    than to declaring every lock dead. Both `%i` (which prints `1234_5` for an array element)
    and `%A` (the array job id) are collected, because comparing an array task's own
    `SLURM_JOB_ID` against only the array id declares live siblings dead.
    """
    try:
        out = subprocess.run(["squeue", "-h", "-u", os.environ.get("USER", ""),
                              "-o", "%i %A"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    ids: set[str] = set()
    for line in out.stdout.splitlines():
        for tok in line.split():
            tok = tok.strip()
            if tok:
                ids.add(tok)
                ids.add(tok.split("_")[0].split("+")[0])
    return ids or None


LOCK_STALE_SEC = 6 * 3600


def acquire(cfg: Config, *, what: str, wait: int = 0) -> Lock:
    """Take the memory-root lock, or explain exactly who holds it."""
    d = state_dir(cfg) / "lock"
    deadline = time.time() + max(wait, 0)
    while True:
        try:
            d.mkdir()
            (d / "owner").write_text(
                f"host={socket.gethostname()} pid={os.getpid()} "
                f"job={os.environ.get('SLURM_JOB_ID', '')} "
                f"arrayjob={os.environ.get('SLURM_ARRAY_JOB_ID', '')} "
                f"what={what} at={time.strftime('%Y-%m-%dT%H:%M:%S')}\n")
            return Lock(path=d, acquired=True)
        except FileExistsError:
            owner = ""
            try:
                owner = (d / "owner").read_text(errors="replace").strip()
            except OSError:
                pass
            job = next((t[4:] for t in owner.split() if t.startswith("job=") and len(t) > 4), "")
            live = _live_slurm_jobs()
            age = time.time() - d.stat().st_mtime if d.exists() else 0
            dead_job = live is not None and job and job not in live
            if dead_job or age > LOCK_STALE_SEC:
                why = "its job is no longer known to the scheduler" if dead_job \
                    else f"it is {age / 3600:.1f} h old"
                print(f"[lock] clearing an abandoned lock ({why}): {owner}", flush=True)
                shutil.rmtree(d, ignore_errors=True)
                continue
            if time.time() >= deadline:
                raise HevoError(
                    f"another process holds the lock on {cfg.paths.memory_root}:\n  {owner}\n"
                    f"Two concurrent phases would run two mutator sessions into one node "
                    f"directory, or 2x{cfg.rollout.workers} containers on one node. Wait for "
                    f"it, or remove {d} if you are certain it is dead.")
            time.sleep(5)
