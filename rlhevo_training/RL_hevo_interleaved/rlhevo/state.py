#!/usr/bin/env python3
"""The epoch phase machine. All state on disk; every phase re-entrant; nothing daemonises.

```
PENDING -> RL_RUNNING -> RL_DONE -> EVOLVING -> EVOLVED -> GATED -> DECIDED
                |                       |
           RL_FAILED              EVOLVE_FAILED        (terminal; the evidence is kept)
```

Same discipline as `harness_evolution/hevo/roundstate.py`, and for the same reason: the RL
phase needs GPUs, the evolution phase needs the internet for the mutator, and the semantic
pass needs a Mathlib-loaded REPL. On this cluster those are not the same machine, so the loop
has to be resumable at a phase boundary rather than only at an epoch boundary.

TWO RULES, BOTH LEARNED SOMEWHERE ELSE FIRST

  `advance()` never moves backwards. A phase that re-ran and wrote an earlier value would make
  a finished epoch look unstarted, and the next command would redo hours of work.

  `fail()` refuses a happy-path phase. Harness evolution had exactly this bug: a failed smoke
  recorded `phase: SMOKED`, which is indistinguishable from a smoke that PASSED, so the next
  invocation skipped the check and started a full arm on a harness already known to be dead.
  The check that exists to save GPU-hours was disarmed by its own failure mode.
"""
from __future__ import annotations

import json
import os
import socket
import time
import uuid as _uuid
from dataclasses import dataclass, field
from pathlib import Path

PENDING = "PENDING"
RL_RUNNING = "RL_RUNNING"
RL_DONE = "RL_DONE"
EVOLVING = "EVOLVING"
EVOLVED = "EVOLVED"
GATED = "GATED"
DECIDED = "DECIDED"

RL_FAILED = "RL_FAILED"
EVOLVE_FAILED = "EVOLVE_FAILED"

# Rank decides what "already done" means; only the happy path is ordered.
ORDER = (PENDING, RL_RUNNING, RL_DONE, EVOLVING, EVOLVED, GATED, DECIDED)
TERMINAL_FAILURES = (RL_FAILED, EVOLVE_FAILED)


def rank(phase: str) -> int:
    return ORDER.index(phase) if phase in ORDER else -1


class StateError(RuntimeError):
    pass


@dataclass
class Epoch:
    """One epoch's state, backed by `<run_root>/epochs/epoch_NN.json`."""

    number: int
    path: Path
    phase: str = PENDING
    data: dict = field(default_factory=dict)

    # -- load / save ---------------------------------------------------------
    @staticmethod
    def open(run_root: Path, number: int) -> "Epoch":
        p = run_root / "epochs" / f"epoch_{number:02d}.json"
        if p.is_file():
            d = json.loads(p.read_text())
            return Epoch(number=number, path=p, phase=d.get("phase", PENDING),
                         data=d.get("data", {}))
        return Epoch(number=number, path=p)

    def save(self) -> None:
        """Write this epoch's state, MERGING with whatever is on disk.

        WHY A MERGE AND NOT AN OVERWRITE
            `advance()`'s "never move backwards" guard compares against `self.phase`, which is
            a snapshot taken at `Epoch.open()`. A process that opened the run root before
            another process advanced it holds a stale view -- and both `cmd_run` and `cmd_step`
            call `Ctx.open()` BEFORE taking the lock, so a stale view is reachable on the happy
            path. A blind overwrite then rewinds the phase AND deletes every key the other
            process recorded: the adapter path, the champion, the gate fitness. The next epoch
            reads the seed levers, silently restarts from the base model, and RUN_LOG still
            says the epoch finished.

            So the on-disk state is re-read here and it wins where it is ahead:
              * phase        the MAXIMUM of ours and the file's -- never backwards
              * data         the file's keys, then ours on top; ours never REMOVES a key
            A merge cannot lose a sibling's work, which is the only property that matters.
        """
        self.path.parent.mkdir(parents=True, exist_ok=True)
        disk_phase, disk_data = self._read()
        if disk_phase and disk_phase not in TERMINAL_FAILURES and rank(disk_phase) > rank(
                self.phase):
            self.phase = disk_phase
        merged = dict(disk_data)
        merged.update(self.data)
        self.data = merged
        payload = {"epoch": self.number, "phase": self.phase, "data": self.data,
                   "updated": time.strftime("%Y-%m-%dT%H:%M:%S"),
                   "host": socket.gethostname(), "pid": os.getpid()}
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2) + "\n")
        # fsync before the rename: on Lustre a node failure can make the rename durable and the
        # bytes not, which leaves a zero-length state file -- unrecoverable, and it takes every
        # command down with a JSONDecodeError including `status`.
        with open(tmp if tmp.exists() else self.path, "rb") as fh:
            os.fsync(fh.fileno())
        tmp.replace(self.path)                 # atomic: a torn state file is unrecoverable

    def _read(self) -> tuple[str, dict]:
        """(phase, data) as they are on disk right now, or ("", {}) if there is no file."""
        try:
            d = json.loads(self.path.read_text())
        except (OSError, ValueError):
            return "", {}
        return str(d.get("phase") or ""), dict(d.get("data") or {})

    # -- transitions ---------------------------------------------------------
    def advance(self, phase: str, **fields) -> "Epoch":
        """Move forward to `phase`, never backwards. Fields are merged, never replaced."""
        if phase not in ORDER:
            raise StateError(f"{phase!r} is not a happy-path phase; use fail()")
        if self.failed:
            raise StateError(f"epoch {self.number} is terminal at {self.phase}; it cannot "
                             f"advance to {phase}")
        if rank(phase) > rank(self.phase):
            self.phase = phase
        self.data.update(fields)
        self.save()
        return self

    def fail(self, phase: str, reason: str, **fields) -> "Epoch":
        """Record a terminal failure. Refuses to be handed a happy-path phase -- see above."""
        if phase not in TERMINAL_FAILURES:
            raise StateError(
                f"fail() was given {phase!r}, which is a HAPPY-PATH phase. Recording a "
                f"failure under a success phase makes the failure indistinguishable from the "
                f"success, and the next command will skip the check that was supposed to "
                f"catch it. Use one of {TERMINAL_FAILURES}.")
        # A terminal phase must survive `save()`'s merge, which otherwise prefers the
        # higher-ranked on-disk phase and would quietly un-fail the epoch.
        disk_phase, _ = self._read()
        if disk_phase in TERMINAL_FAILURES and disk_phase != phase:
            raise StateError(f"epoch {self.number} is already terminal at {disk_phase}; "
                             f"refusing to overwrite it with {phase}")
        self.data.update(fields)
        self.data["failure_reason"] = reason
        self.save()                     # merges data, then the phase is forced below
        self.phase = phase
        payload = json.loads(self.path.read_text())
        payload["phase"] = phase
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2) + "\n")
        tmp.replace(self.path)
        return self

    # -- predicates ----------------------------------------------------------
    @property
    def failed(self) -> bool:
        return self.phase in TERMINAL_FAILURES

    @property
    def done(self) -> bool:
        return self.phase == DECIDED

    def at_least(self, phase: str) -> bool:
        """Has this epoch already got past `phase`? The re-entrancy predicate."""
        return rank(self.phase) >= rank(phase)

    def next_action(self) -> str:
        if self.failed:
            return f"terminal: {self.phase} ({self.data.get('failure_reason')})"
        return {
            PENDING: "rl", RL_RUNNING: "rl (resume)", RL_DONE: "evolve",
            EVOLVING: "evolve (resume)", EVOLVED: "gate", GATED: "decide",
            DECIDED: "next epoch",
        }[self.phase]


# ===========================================================================
# THE RUN
# ===========================================================================
@dataclass
class Run:
    """Every epoch of one interleaving run, plus the lock that serialises phases."""

    root: Path
    epochs: list[Epoch]

    @staticmethod
    def open(run_root: Path, n_epochs: int) -> "Run":
        return Run(root=run_root,
                   epochs=[Epoch.open(run_root, i) for i in range(n_epochs)])

    def current(self) -> Epoch | None:
        """The first epoch that is neither finished nor terminally failed."""
        for e in self.epochs:
            if not e.done and not e.failed:
                return e
        return None

    def last_decided(self) -> Epoch | None:
        out = None
        for e in self.epochs:
            if e.done:
                out = e
        return out

    def summary(self) -> list[dict]:
        return [{"epoch": e.number, "phase": e.phase,
                 "fitness": e.data.get("harness_fitness"),
                 "gate": e.data.get("gate_delta"),
                 "accepted": e.data.get("accepted")} for e in self.epochs]


# ===========================================================================
# THE LOCK
# ===========================================================================
class Lock:
    """Mutual exclusion on the run root, by atomic `mkdir`.

    Two concurrent phases would run two mutator sessions into one node directory, or put two
    container fleets on one host, or -- worst -- let a stale reader overwrite a finished epoch
    (see `Epoch.save`). The discipline (atomic mkdir, an owner file, staleness by process death
    then age) is `runner.claim()`'s, which this project has already proved out.

    THREE THINGS THAT WERE WRONG, each of which made the lock non-exclusive:

      1. CHECK-THEN-ACT.  `mkdir()` is atomic, but `owner.json` was written after it. In that
         window `_owner()` returned {} and `_stale({})` was unconditionally True, so a second
         process would "break a stale lock held by {}" and both would believe they held it.
         Fixed by treating an owner-less lock as YOUNG until the directory itself is older than
         `orphan_grace`: a fresh mkdir with no owner file means a live process mid-acquire.

      2. RELEASE WITHOUT OWNERSHIP.  `release()` unlinked and rmdir'd whatever was there, so a
         process that had lost the lock (or never had it) still deleted the holder's. Fixed with
         a per-acquire token: release only removes a lock whose token is ours.

      3. STALENESS BELOW THE PHASE LENGTH.  `stale_after` defaulted to 12 h while the docstring
         itself named "a legitimate 20-hour RL phase" as the reason age alone is insufficient --
         and `rl.cluster.time_limit` is 24 h. A live remote phase was broken into at 13 h.
         The default now EXCEEDS the longest phase, and `touch()` lets a long phase refresh it
         so age is measured from the last sign of life rather than from acquisition.
    """

    # Longer than any single phase can legitimately run. `rl.cluster.time_limit` is 24 h and the
    # gate's derived wall limit is ~19.7 h, so 30 h leaves margin without being unbounded.
    DEFAULT_STALE_AFTER = 30 * 3600
    # How long an owner-less lock directory may exist before it is treated as an orphan. Long
    # enough to cover a slow filesystem between mkdir and the owner write, short enough that a
    # process killed in that window does not block the run for hours.
    ORPHAN_GRACE = 120

    def __init__(self, root: Path, *, stale_after: int | None = None,
                 orphan_grace: int | None = None):
        self.dir = Path(root) / ".lock"
        self.stale_after = int(stale_after if stale_after is not None
                               else self.DEFAULT_STALE_AFTER)
        self.orphan_grace = int(orphan_grace if orphan_grace is not None
                                else self.ORPHAN_GRACE)
        # Identifies THIS acquisition, so release cannot remove someone else's lock even on the
        # same host and pid (a re-acquire after a break would otherwise look identical).
        self.token = _uuid.uuid4().hex
        self.held = False

    def __enter__(self) -> "Lock":
        self.acquire()
        return self

    def __exit__(self, *exc) -> None:
        self.release()

    def acquire(self) -> None:
        self.dir.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.dir.mkdir()
        except FileExistsError:
            owner = self._owner()
            if not self._stale(owner):
                raise StateError(
                    f"another phase holds {self.dir}: {owner or 'being acquired right now'}. "
                    f"Wait for it, or remove the directory if you are certain that process is "
                    f"gone.") from None
            print(f"[state] breaking a stale lock held by {owner or '{}'}", flush=True)
        self._write_owner()
        self.held = True

    def touch(self) -> None:
        """Refresh the heartbeat. A phase that runs for hours should call this periodically so
        its age is measured from the last sign of life, not from acquisition."""
        if self.held:
            self._write_owner()

    def release(self) -> None:
        if not self.held:
            return
        owner = self._owner()
        if owner and owner.get("token") not in (None, self.token):
            # We no longer hold it: someone broke our lock and took it. Removing it now would
            # delete THEIR lock and let a third process in.
            print(f"[state] NOT releasing {self.dir}: it is now held by {owner}", flush=True)
            self.held = False
            return
        try:
            (self.dir / "owner.json").unlink(missing_ok=True)
            self.dir.rmdir()
        except OSError:
            pass
        self.held = False

    # -- internals -----------------------------------------------------------
    def _write_owner(self) -> None:
        f = self.dir / "owner.json"
        tmp = f.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({
            "host": socket.gethostname(), "pid": os.getpid(), "token": self.token,
            "job": os.environ.get("SLURM_JOB_ID"), "at": time.time()}))
        tmp.replace(f)               # atomic, so a reader never sees a half-written owner

    def _owner(self) -> dict:
        try:
            return json.loads((self.dir / "owner.json").read_text())
        except (OSError, ValueError):
            return {}

    def _age(self, owner: dict) -> float:
        """Seconds since the last sign of life. Prefers the file's mtime over the recorded
        timestamp, so `touch()` counts even if the payload is unchanged."""
        try:
            return time.time() - (self.dir / "owner.json").stat().st_mtime
        except OSError:
            return time.time() - float(owner.get("at") or 0)

    def _stale(self, owner: dict) -> bool:
        """Dead if the process is gone on THIS host, or if there has been no sign of life for
        longer than `stale_after`. Both, in that order -- age alone would break into a live
        20-hour phase, and liveness alone says nothing about an owner on another host.
        """
        if not owner:
            # No owner file. Either a process is between mkdir and the owner write (live), or
            # it died in that window (orphan). Age of the DIRECTORY is the only evidence.
            try:
                return (time.time() - self.dir.stat().st_mtime) > self.orphan_grace
            except OSError:
                return True
        if owner.get("host") == socket.gethostname() and owner.get("pid"):
            try:
                os.kill(int(owner["pid"]), 0)
                return False
            except ProcessLookupError:
                return True
            except PermissionError:
                return False
        return self._age(owner) > self.stale_after
