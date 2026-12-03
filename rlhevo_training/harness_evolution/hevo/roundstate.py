#!/usr/bin/env python3
"""One round's state machine, persisted to `<memory_root>/rounds/round_NN.json`.

WHY A STATE MACHINE AND NOT A SCRIPT
    A round is a ~2-hour, multi-host process: the mutation needs the internet, the rollouts
    need GPUs and an apptainer runtime, and the semantic pass needs a Mathlib-loaded Lean
    REPL. On this cluster those are not always the same machine, and SLURM will wall a job
    mid-way. So a round has to be resumable at a phase boundary by a DIFFERENT process on a
    DIFFERENT host, which means the phase has to be a fact on disk rather than a program
    counter.

THE INVARIANT EVERY PHASE OBEYS
    Re-running a phase that already completed is a no-op; re-running one that was interrupted
    resumes it. Nothing here is allowed to be "run exactly once" -- that is a property no
    scheduler can give us.

    The one ordering constraint that is NOT optional: SEMANTIC GRADING MUST NOT BE RE-RUN
    AFTER `runner.combine()` HAS BEEN RE-RUN WITHOUT IT. `grade_semantic_equivalence.py`
    writes its verdicts into the combined rollouts file, and `runner.combine()` rebuilds that
    file from the workspaces -- it carries prior certificates across (`_prior_beq`), but only
    those it can find in the file it is about to overwrite. So the phase order
    ROLLOUTS -> GRADED -> SCORED is a hard sequence, and re-entering ROLLOUTS after GRADED is
    only safe because `_prior_beq` exists. `require()` below encodes the order so a caller
    cannot get it wrong by hand.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

from .io_utils import HevoError, read_json, write_json

# ---- phases, in order ----------------------------------------------------
PENDING = "PENDING"                 # nothing done yet
SELECTED = "SELECTED"               # a parent has been chosen (and recorded, with its scoreboard)
MUTATED = "MUTATED"                 # the mutator produced harness.py + mutation.json
VALIDATED = "VALIDATED"             # cheap checks passed; the child is worth GPU time
SMOKED = "SMOKED"                   # the child ran end-to-end on one real problem
ROLLOUTS_DONE = "ROLLOUTS_DONE"     # all task-set rollouts finished and combined
GRADED = "GRADED"                   # the semantic-equivalence pass has settled every instance
SCORED = "SCORED"                   # eval.jsonl + summary + report + fitness written
DECIDED = "DECIDED"                 # STATUS.txt written; the round is closed

# Terminal failure states. Distinguished because they mean different things to the NEXT round:
# a mutation failure says nothing about the search space, an invalid measurement says the
# round must be repeated, and both must be visible rather than looking like a bad fitness.
MUTATION_FAILED = "MUTATION_FAILED"   # no admissible child; no GPU spent
SMOKE_FAILED = "SMOKE_FAILED"         # the child does not run; the full arm was NOT started
INVALID = "INVALID"                   # the arm ran but its measurement failed its gates

FAILURE_PHASES = (MUTATION_FAILED, SMOKE_FAILED, INVALID)

ORDER = (PENDING, SELECTED, MUTATED, VALIDATED, SMOKED, ROLLOUTS_DONE, GRADED, SCORED, DECIDED)
TERMINAL = (DECIDED, MUTATION_FAILED, SMOKE_FAILED, INVALID)


def rank(phase: str) -> int:
    if phase in ORDER:
        return ORDER.index(phase)
    if phase in FAILURE_PHASES:
        return len(ORDER)                 # closed, off the happy path
    raise HevoError(f"unknown phase {phase!r}")


@dataclass
class RoundState:
    round: int
    path: Path
    phase: str = PENDING
    parent: str | None = None
    child: str | None = None
    slug: str | None = None
    fitness: float | None = None
    status: str | None = None                    # the node's ACCEPT/REJECT, once decided
    best_at_selection: float | None = None
    stagnation: int = 0
    scoreboard: list[dict] = field(default_factory=list)
    mutation_attempts: list[dict] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    timings: dict = field(default_factory=dict)
    artifacts: dict = field(default_factory=dict)
    fitness_fingerprint: str | None = None
    task_set_fingerprint: str | None = None

    # ---- persistence -------------------------------------------------
    @staticmethod
    def load(rounds_dir: Path, round_no: int) -> "RoundState":
        p = rounds_dir / f"round_{round_no:02d}.json"
        d = read_json(p, None)
        if d is None:
            return RoundState(round=round_no, path=p)
        known = {f for f in RoundState.__dataclass_fields__ if f != "path"}
        return RoundState(path=p, **{k: v for k, v in d.items() if k in known})

    def save(self) -> Path:
        d = {k: getattr(self, k) for k in RoundState.__dataclass_fields__ if k != "path"}
        return write_json(self.path, d)

    # ---- transitions -------------------------------------------------
    def advance(self, phase: str, **fields) -> "RoundState":
        """Move forward. NEVER backwards.

        A phase that re-runs and tries to set an EARLIER phase would make the round appear
        unstarted and the next `step` would redo work -- in the rollout case, two hours of it.
        Setting the same phase again is allowed and is how an idempotent re-run reports "still
        here".
        """
        if rank(phase) < rank(self.phase):
            raise HevoError(f"round {self.round}: refusing to move backwards from "
                            f"{self.phase} to {phase}. If that is really what you want, "
                            f"delete {self.path} deliberately.")
        for k, v in fields.items():
            if k not in RoundState.__dataclass_fields__:
                raise HevoError(f"RoundState has no field {k!r}")
            setattr(self, k, v)
        if phase != self.phase:
            self.timings[phase] = time.strftime("%Y-%m-%dT%H:%M:%S")
            self.phase = phase
        self.save()
        return self

    def fail(self, phase: str, message: str) -> "RoundState":
        """Close the round in a FAILURE phase.

        It must be one of `FAILURE_PHASES`. Passing a happy-path phase here was a real bug: a
        failed smoke recorded `phase: "SMOKED"`, which is indistinguishable from a smoke that
        PASSED -- so the next `run --round N` saw `rank(SMOKED) >= rank(SMOKED)`, skipped the
        smoke phase entirely, and started the full 300-problem arm on a harness already known
        to be dead. The check that exists to save two GPU-hours was disarmed by its own
        failure, and the "re-run to continue" message actively invited it.
        """
        if phase not in FAILURE_PHASES:
            raise HevoError(
                f"RoundState.fail was called with {phase!r}, which is a happy-path phase. "
                f"Recording a failure as a phase that PASSED makes the next run skip that "
                f"phase. Use one of {FAILURE_PHASES}.")
        self.errors.append(f"[{time.strftime('%H:%M:%S')}] {phase}: {message}")
        self.phase = phase
        self.timings[phase] = time.strftime("%Y-%m-%dT%H:%M:%S")
        self.save()
        return self

    def note(self, message: str) -> "RoundState":
        self.notes.append(f"[{time.strftime('%H:%M:%S')}] {message}")
        self.save()
        return self

    def require(self, phase: str) -> None:
        """Assert a prerequisite phase is complete. This is where the hard ordering
        constraint in the module docstring is enforced."""
        if rank(self.phase) < rank(phase):
            raise HevoError(f"round {self.round} is at phase {self.phase}; {phase} must "
                            f"complete first. Run `evolve.py step` to advance in order.")

    @property
    def done(self) -> bool:
        return self.phase in TERMINAL

    @property
    def next_phase(self) -> str | None:
        if self.done:
            return None
        i = rank(self.phase)
        return ORDER[i + 1] if i + 1 < len(ORDER) else None

    def describe(self) -> str:
        bits = [f"round {self.round:02d}  phase={self.phase}"]
        if self.parent:
            bits.append(f"parent={self.parent}")
        if self.child:
            bits.append(f"child={self.child}")
        if self.fitness is not None:
            bits.append(f"fitness={self.fitness:.4f}")
        if self.status:
            bits.append(f"verdict={self.status}")
        if self.errors:
            bits.append(f"errors={len(self.errors)}")
        return "  ".join(bits)


def all_rounds(rounds_dir: Path) -> list[RoundState]:
    if not rounds_dir.is_dir():
        return []
    out = []
    for p in sorted(rounds_dir.glob("round_*.json")):
        try:
            n = int(p.stem.split("_")[1])
        except (IndexError, ValueError):
            continue
        out.append(RoundState.load(rounds_dir, n))
    return out


def stagnation(rounds: list[RoundState]) -> int:
    """Consecutive completed rounds since the last ACCEPT.

    Drives the exploration boost in selection and the focused-vs-structural instruction to the
    mutator. Rounds that never produced a measurement (MUTATION_FAILED) do NOT count: they are
    evidence about the mutator, not about the search space saturating, and letting them inflate
    the stagnation counter would push the search into a wide restart because a JSON file was
    malformed.
    """
    n = 0
    for r in sorted(rounds, key=lambda r: r.round, reverse=True):
        if r.phase in (MUTATION_FAILED, SMOKE_FAILED):
            # Evidence about the mutator, not about the search space saturating. Letting these
            # inflate the stagnation counter would widen the search because a JSON file was
            # malformed or a harness failed to start.
            continue
        if not r.done and r.phase != INVALID:
            continue                    # still in flight
        if r.status == "ACCEPT":
            break
        n += 1
    return n
