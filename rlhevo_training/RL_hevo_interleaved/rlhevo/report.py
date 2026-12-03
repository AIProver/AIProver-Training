#!/usr/bin/env python3
"""The run log: one line per phase, and the status a human reads.

Two files, both append-only, both in the run root:

    RUN_LOG.jsonl   machine-readable; one object per phase, never rewritten
    RUN_LOG.md      the same thing as a table

WHAT THE LOG LEADS WITH, AND WHY IT IS NOT THE REWARD
    `mean_reward` moves very little even when a mechanism works. At this corpus's measured
    outcome distribution `solved` is 62-70% of rollouts and carries ~91% of the mean (measured;
    of the mean, so eliminating the single largest failure mode moves the scalar by ~+0.004 --
    inside the noise of a 300-problem arm. The OUTCOME HISTOGRAM is what shows the mechanism
    worked, so every line carries it in counts.

    For an RL step there is a second number that decides whether anything happened at all:
    `gradient_fraction`, the share of groups whose K rollouts did not all score the same. GRPO
    normalises within a group, so a group with no spread contributes exactly zero gradient. A
    step with a tiny gradient fraction trained on a fraction of its nominal batch, and no loss
    curve will tell you that.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from .config import Config
from .state import Run

LOG_JSONL = "RUN_LOG.jsonl"
LOG_MD = "RUN_LOG.md"


def log(cfg: Config, epoch: int, phase: str, payload: dict) -> None:
    """Append one line. Idempotence is NOT attempted: a re-run of a phase is a real event.

    A phase that ran twice (a resumed epoch, a re-grade) genuinely happened twice, and
    collapsing the two would hide the fact that a number was produced on the second attempt.
    The reader is the tree and the step records; this is the narrative.
    """
    cfg.run_root.mkdir(parents=True, exist_ok=True)
    entry = {"at": time.strftime("%Y-%m-%dT%H:%M:%S"), "epoch": epoch, "phase": phase,
             **_flatten(payload)}
    with (cfg.run_root / LOG_JSONL).open("a") as fh:
        fh.write(json.dumps(entry) + "\n")
    with (cfg.run_root / LOG_MD).open("a") as fh:
        fh.write(_line(entry) + "\n")


def _flatten(d: dict) -> dict:
    """One level of nesting, so a jsonl line stays greppable. Deeper values are kept as JSON."""
    out: dict[str, Any] = {}
    for k, v in d.items():
        if isinstance(v, dict) and k in ("metrics",):
            out.update({f"{k}.{a}": b for a, b in v.items()})
        else:
            out[k] = v
    return out


def _line(e: dict) -> str:
    parts = [f"- `e{e['epoch']:02d}` **{e['phase']}**"]
    for key, label in (("mean_reward", "reward"), ("metrics.mean_reward", "reward"),
                       ("fitness", "fitness"), ("delta", "delta"),
                       ("metrics.gradient_fraction", "grad"), ("steps", "steps"),
                       ("accepted", "accepted"), ("passed", "passed")):
        if e.get(key) is not None:
            v = e[key]
            parts.append(f"{label}={v:.4f}" if isinstance(v, float) else f"{label}={v}")
    hist = e.get("histogram") or e.get("metrics.histogram")
    if hist:
        parts.append("· " + " ".join(f"{k}:{v}" for k, v in hist.items() if v))
    if e.get("why"):
        parts.append(f"— {e['why']}")
    return "  ".join(parts)


# ===========================================================================
# RENDERING
# ===========================================================================
def render_status(cfg: Config, run: Run) -> str:
    """Where the run is, what each epoch produced, and the exact next command."""
    lines = [f"run root: {cfg.run_root}",
             f"config:   {cfg.source}  fingerprint={cfg.fingerprint}",
             "",
             f"{'epoch':>5}  {'phase':<14} {'harness f':>10} {'gate d':>8}  {'policy':<24} kept",
             f"{'-' * 5}  {'-' * 14} {'-' * 10} {'-' * 8}  {'-' * 24} ----"]
    for e in run.epochs:
        after = e.data.get("levers_after") or {}
        lines.append(
            f"{e.number:>5}  {e.phase:<14} {_f(e.data.get('harness_fitness')):>10} "
            f"{_f(e.data.get('gate_delta')):>8}  {str(after.get('policy_id', '')):<24} "
            f"{'yes' if e.data.get('accepted') else ('no' if e.done else '')}")

    cur = run.current()
    lines += ["", ]
    if cur is None:
        lines.append("every epoch is decided. Next: interleave.py report")
    elif cur.failed:
        lines.append(f"epoch {cur.number} is TERMINAL at {cur.phase}: "
                     f"{cur.data.get('failure_reason')}")
        lines.append("The evidence is on disk. Fix the cause, then re-run the phase.")
    else:
        lines.append(f"epoch {cur.number} is at {cur.phase}; next: {cur.next_action()}")
        lines.append(f"  interleave.py step        # advance one phase")
        lines.append(f"  interleave.py run         # drive every remaining epoch")
    return "\n".join(lines)


def render_log(cfg: Config) -> str:
    p = cfg.run_root / LOG_MD
    return p.read_text() if p.is_file() else "(no phases have run yet)"


def _f(v: Any) -> str:
    return "" if v is None else (f"{v:+.4f}" if isinstance(v, float) else str(v))
