#!/usr/bin/env python3
"""The live state of an interleaved run, as one JSON-able dict.

Two sources, and they answer different questions:

    DISK   `<run_root>` -- the phase machine, the per-step reward summaries, the lock.
           Authoritative for everything the loop itself decided.
    SLURM  squeue/sacct on the cluster -- whether the reservation is queued or running,
           how much wall clock is left, and when SLURM currently thinks it will start.
           Nothing on disk knows this, and it is most of what "how is it going" means
           while a job is still PENDING.

The SLURM half is CACHED. A browser polling every few seconds must not open an ssh
round-trip per request: the ControlMaster is shared with the driver process, and hammering
it is how a socket ends up unusable. See `vm-drives-hpc-over-ssh-sockets`.
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from rlhevo import state as state_mod                                    # noqa: E402
from rlhevo.config import Config                                         # noqa: E402

_SLURM_TTL = 20.0
_slurm_cache: dict = {"at": 0.0, "value": None}


# ---------------------------------------------------------------------------------------
# disk
# ---------------------------------------------------------------------------------------
def _epochs(cfg: Config) -> list[dict]:
    run = state_mod.Run.open(cfg.paths.run_root, cfg.epochs)
    return run.summary()


def _steps(run_dir: Path) -> list[dict]:
    """Every finished RL step's reward summary, oldest first.

    These are written by the reward manager once a step's whole batch is graded, so their
    COUNT is the honest measure of RL progress on the VM side -- but it can be one ahead of
    anything durable, which is why the reservation chain keys off verl's checkpoints instead.
    """
    out = []
    for p in sorted((run_dir / "steps").glob("*/summary.json")):
        if p.parent.name == "current":
            continue
        try:
            d = json.loads(p.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        d["step"] = d.get("step") or _int(p.parent.name)
        out.append(d)
    return sorted(out, key=lambda d: d.get("step") or 0)


def _int(s: str) -> int | None:
    m = re.search(r"(\d+)", str(s))
    return int(m.group(1)) if m else None


def _lock(cfg: Config) -> dict | None:
    f = Path(cfg.paths.run_root) / ".lock" / "owner.json"
    if not f.is_file():
        return None
    try:
        owner = json.loads(f.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    owner["age_s"] = time.time() - float(owner.get("at") or 0)
    owner["alive"] = _pid_alive(owner.get("pid"))
    return owner


def _pid_alive(pid) -> bool:
    """Whether the driver is still there. A stale lock and a live one look identical on disk,
    and the difference is the whole question of whether anything is still driving the run."""
    try:
        Path(f"/proc/{int(pid)}").stat()
        return True
    except (TypeError, ValueError, OSError):
        return False


# ---------------------------------------------------------------------------------------
# slurm
# ---------------------------------------------------------------------------------------
def _slurm(cfg: Config) -> dict:
    now = time.time()
    if _slurm_cache["value"] is not None and now - _slurm_cache["at"] < _SLURM_TTL:
        return _slurm_cache["value"]

    value = {"ok": False, "jobs": [], "error": None, "at": now}
    try:
        from rlhevo import remote as remote_mod
        cluster = str(cfg.rl.cluster.get("system", "")).lower()
        c = remote_mod.clusterb() if cluster.startswith("clusterb") else remote_mod.clustera()
        if not c.alive():
            value["error"] = (f"the {c.name} ControlMaster socket is down; re-run "
                              f"`ssh -fNM -S {c.sock} {c.host}` by hand (HPC needs MFA)")
        else:
            # %L is TIME_LEFT and %S the scheduler's current start estimate -- the two fields
            # that answer "how long" for a RUNNING and a PENDING job respectively.
            rc, out = c.sh('squeue -u $USER -h -o "%i|%j|%T|%M|%L|%S|%R"', timeout=45)
            if rc == 0:
                for line in out.splitlines():
                    f = line.split("|")
                    if len(f) < 7:
                        continue
                    value["jobs"].append({
                        "id": f[0].strip(), "name": f[1].strip(), "state": f[2].strip(),
                        "elapsed": f[3].strip(), "left": f[4].strip(),
                        "start": f[5].strip(), "reason": f[6].strip()})
                value["ok"] = True
            else:
                value["error"] = f"squeue rc={rc}: {out[:200]}"
    except Exception as e:                                              # noqa: BLE001
        value["error"] = f"{type(e).__name__}: {e}"

    _slurm_cache.update(at=now, value=value)
    return value


def _checkpoint_step(cfg: Config, epoch: int) -> int | None:
    """verl's newest checkpointed step, which is what a resumed reservation starts from.

    Read from the CLUSTER, because that is the copy `resume_mode: auto` will see -- the VM's
    mirror is only as fresh as the last `rl.launch` pull.
    """
    s = _slurm(cfg)
    if not s.get("ok"):
        return None
    try:
        from rlhevo import remote as remote_mod, rl as rl_mod
        cluster = str(cfg.rl.cluster.get("system", "")).lower()
        c = remote_mod.clusterb() if cluster.startswith("clusterb") else remote_mod.clustera()
        return rl_mod._remote_global_step(c, f"{c.scratch}/rlhevo_run/epoch_{epoch:02d}/rl")
    except Exception:                                                   # noqa: BLE001
        return None


def _activity(phase: str, job: dict | None) -> dict:
    """WHAT IS ACTUALLY HAPPENING -- which is not what `phase` says.

    `RL_RUNNING` is the PHASE MACHINE's word. It is written the moment `interleave.py step`
    enters the RL phase and stays there until the phase finishes, so it is true for the ~30
    hours the reservation spends in the queue, during which nothing whatsoever is running.
    Printing that enum on a dashboard reads as "RL is running" and is the single most
    misleading thing this view could say, so the phase is demoted to a secondary label and
    this is what the page leads with.

    The distinction is only visible by crossing the two sources: the phase comes from disk,
    the job state from SLURM, and neither alone can tell you that a phase is "in progress"
    with nothing executing.
    """
    state = (job or {}).get("state", "")
    if phase in state_mod.TERMINAL_FAILURES:
        return {"key": "failed", "label": "failed", "tone": "critical",
                "detail": "the phase stopped; see the run log"}
    if phase == state_mod.RL_RUNNING:
        if not job:
            return {"key": "not_submitted", "label": "not submitted", "tone": "serious",
                    "detail": "the RL phase is open but no job is in the queue"}
        if state == "PENDING":
            start = (job.get("start") or "").replace("T", " ")
            return {"key": "queued", "label": "queued \u2014 not started", "tone": "warning",
                    "detail": (f"SLURM estimates it starts {start}" if start
                               else "waiting for the scheduler")}
        if state == "RUNNING":
            return {"key": "training", "label": "training", "tone": "good",
                    "detail": f"{job.get('left', '?')} left in this reservation"}
        return {"key": "between", "label": f"reservation {state.lower()}", "tone": "serious",
                "detail": "the phase is open; the next reservation has not started"}
    if phase == state_mod.EVOLVING:
        return {"key": "evolving", "label": "evolving the harness", "tone": "good",
                "detail": "running on the VM; the policy is frozen"}
    if phase == state_mod.GATED:
        return {"key": "gating", "label": "gating", "tone": "good",
                "detail": "scoring the pair on joint_dev"}
    if phase == state_mod.PENDING:
        return {"key": "idle", "label": "not started", "tone": "muted",
                "detail": "this epoch has not begun"}
    return {"key": "between", "label": phase.lower().replace("_", " "), "tone": "muted",
            "detail": "between phases"}


def _projection(cfg: Config, steps: list[dict], done: int) -> dict:
    """How long the rest of the phase should take, and ON WHAT BASIS.

    Two very different numbers wear the same units here, so the basis travels with the
    estimate and the page prints it. MEASURED means seconds between this run's own finished
    steps. ESTIMATED means the ClusterA smoke's 1351 s/problem extrapolated over
    `max_concurrent_rollouts` -- an extrapolation from a different machine that has never
    been checked against a training step. Presenting the second as if it were the first is
    how a schedule becomes fiction.
    """
    target = cfg.rl.steps_per_epoch
    remaining = max(0, target - done)

    per_step, basis = None, "estimated"
    stamps = [float(s["finished"]) for s in steps if s.get("finished")]
    if len(stamps) >= 2:
        stamps.sort()
        per_step, basis = (stamps[-1] - stamps[0]) / (len(stamps) - 1), "measured"
    else:
        # 1351 s/problem at the smoke's concurrency, spread over this config's.
        conc = max(1, int(cfg.rl.max_concurrent_rollouts))
        rollouts = cfg.rl.problems_per_step * cfg.rl.rollouts_per_problem
        per_step = 1351.0 * rollouts / conc

    limit = _hms(str(cfg.rl.cluster.get("time_limit", "24:00:00")))
    return {
        "per_step_s": per_step,
        "basis": basis,
        "remaining_steps": remaining,
        "remaining_s": remaining * per_step,
        "steps_per_reservation": (limit / per_step) if per_step else None,
        "reservations_needed": (remaining * per_step / limit) if limit else None,
        "max_reservations": int(cfg.rl.cluster.get("max_reservations", 4)),
    }


def _hms(text: str) -> float:
    """SLURM's `[D-]HH:MM:SS` in seconds."""
    days, _, rest = text.partition("-")
    if not rest:
        days, rest = "0", text
    parts = [float(x) for x in rest.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0.0)
    return float(days) * 86400 + parts[0] * 3600 + parts[1] * 60 + parts[2]


# ---------------------------------------------------------------------------------------
def collect(cfg: Config) -> dict:
    epochs = _epochs(cfg)
    current = next((e for e in epochs if e["phase"] not in
                    (state_mod.PENDING, state_mod.DECIDED)), None)
    if current is None:
        current = next((e for e in epochs if e["phase"] == state_mod.PENDING), epochs[-1])

    n = int(current["epoch"])
    run_dir = Path(cfg.paths.run_root) / f"epoch_{n:02d}" / "rl"
    steps = _steps(run_dir)
    slurm = _slurm(cfg)

    job_file = run_dir / "slurm_job.txt"
    owned = job_file.read_text().strip() if job_file.is_file() else ""
    job = next((j for j in slurm["jobs"] if j["id"] == owned), None)
    if job is None:
        job = next((j for j in slurm["jobs"] if j["name"].startswith("rlhevo_epoch")), None)

    return {
        "generated": time.time(),
        "activity": _activity(current["phase"], job),
        "run_root": str(cfg.paths.run_root),
        "epochs": epochs,
        "n_epochs": cfg.epochs,
        "current_epoch": n,
        "phase": current["phase"],
        "phase_order": list(state_mod.ORDER),
        "failed": current["phase"] in state_mod.TERMINAL_FAILURES,
        "rl": {
            "steps_done": len(steps),
            "steps_target": cfg.rl.steps_per_epoch,
            "checkpoint_step": _checkpoint_step(cfg, n),
            "save_every": cfg.rl.save_every_steps,
            "rollouts_per_step": cfg.rl.problems_per_step * cfg.rl.rollouts_per_problem,
            "max_reservations": int(cfg.rl.cluster.get("max_reservations", 4)),
            "time_limit": str(cfg.rl.cluster.get("time_limit", "24:00:00")),
            "series": [{"step": s.get("step"),
                        "reward": s.get("mean_reward", s.get("reward")),
                        "solved": s.get("solved"),
                        "kept": s.get("kept_fraction")} for s in steps],
        },
        "projection": _projection(cfg, steps, len(steps)),
        "job": job,
        "jobs": slurm["jobs"],
        "slurm_ok": slurm["ok"],
        "slurm_error": slurm["error"],
        "lock": _lock(cfg),
    }


if __name__ == "__main__":
    cfg_path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "config.yaml"
    print(json.dumps(collect(Config.load(cfg_path)), indent=2, default=str))
