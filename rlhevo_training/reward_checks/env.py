#!/usr/bin/env python3
"""WHERE LEAN IS. One resolver, no hardcoded host paths, and it fails loudly.

THIS FILE EXISTS BECAUSE ABSOLUTE PATHS ARE THIS PROJECT'S MOST EXPENSIVE BUG CLASS. The reward
runs in three places with three different filesystems -- the VM that drives the loop, a ClusterA
compute node inside an apptainer container, and whatever a future consumer is -- and a default
baked in from the machine the code was written on is a failure that appears only in the third
hour of a reservation. `run_rl_phase.sh` already carries a comment saying exactly this about
`verl.yaml`, and `reanchor_hevo_config.py` exists to undo it.

THE RULE: resolve from explicit argument, then environment, then the pipeline config. If none
answers, RAISE. Never fall back to a path that happens to exist on one machine, because a
resolver that guesses right on the author's laptop and wrong on the node is worse than one that
refuses -- the refusal is a stack trace on line 1, the guess is a silent non-verdict on every
rollout.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path


class LeanEnvError(RuntimeError):
    """No Lean toolchain or Mathlib project could be resolved. Says where it looked."""


def _from_config() -> dict:
    """`reward.semantic` out of the pipeline config, if one is reachable. Never raises."""
    try:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "RL_hevo_interleaved"))
        from rlhevo.config import load_raw      # expands ${VAR:-default} and `extends:`
    except Exception:                                             # noqa: BLE001
        return {}
    for cand in (os.environ.get("RLHEVO_CONFIG"),
                 Path(__file__).resolve().parents[1] / "RL_hevo_interleaved" / "config.yaml"):
        if not cand:
            continue
        p = Path(cand)
        if not p.is_file():
            continue
        try:
            doc = load_raw(p) or {}
            return dict(((doc.get("reward") or {}).get("semantic")) or {})
        except Exception:                                         # noqa: BLE001
            continue
    return {}


def lake_bin() -> str:
    """The `lake` executable. PATH first -- inside the container that is the right one."""
    env = os.environ.get("LEAN_LAKE")
    if env:
        if not Path(env).exists():
            raise LeanEnvError(f"LEAN_LAKE={env} does not exist")
        return env
    found = shutil.which("lake")
    if found:
        return found
    elan = Path.home() / ".elan" / "bin" / "lake"
    if elan.exists():
        return str(elan)
    raise LeanEnvError(
        "no `lake` on PATH, no LEAN_LAKE, and none under ~/.elan/bin. The reward cannot "
        "type-check without one; set LEAN_LAKE or put the toolchain on PATH.")


def mathlib_project(explicit: str | Path | None = None) -> Path:
    """The Lean PROJECT that depends on Mathlib -- not the mathlib package itself.

    That distinction is not pedantic: pointing a REPL at the mathlib checkout gives a server
    where `Finset` is an unknown identifier, so every candidate reads as "did not elaborate"
    and every statement scores as not-matching. Measured on this VM before it was fixed.
    """
    for src, val in (("argument", explicit),
                     ("LEAN_PROJECT", os.environ.get("LEAN_PROJECT")),
                     ("MATHLIB_ROOT", os.environ.get("MATHLIB_ROOT")),
                     ("config reward.semantic.mathlib_root", _from_config().get("mathlib_root"))):
        if not val:
            continue
        p = Path(val)
        if not p.is_dir():
            raise LeanEnvError(f"{src} = {val!r} is not a directory")
        if not any((p / f).exists() for f in ("lakefile.lean", "lakefile.toml")):
            raise LeanEnvError(f"{src} = {val!r} has no lakefile; it is not a Lean project")
        return p
    raise LeanEnvError(
        "no Mathlib project resolved. Looked at: the explicit argument, $LEAN_PROJECT, "
        "$MATHLIB_ROOT, and `reward.semantic.mathlib_root` in the pipeline config. Set one. "
        "It must be the PROJECT that depends on Mathlib, not the mathlib checkout.")


def describe() -> dict:
    """What would be used, without raising. For `verify` and for the step record."""
    out: dict = {}
    for name, fn in (("lake", lake_bin), ("project", mathlib_project)):
        try:
            out[name] = str(fn())
        except LeanEnvError as e:
            out[name] = f"UNRESOLVED: {e}"
    return out
