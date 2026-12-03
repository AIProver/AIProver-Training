#!/usr/bin/env python3
"""The ONE place that reaches into `rlhevo_training/harness_evolution`.

Harness evolution is not vendored, forked or reimplemented here: it is imported. This module
is the single seam, so "what does the interleaving depend on over there" is answerable by
reading one file, and a change upstream breaks in one place instead of nine.

WHY A SHIM AND NOT A PLAIN IMPORT
    `harness_evolution` is a directory of scripts, not an installed package: `hevo/` uses
    relative imports (`from .config import Config`) and its CLI (`evolve.py`) sits beside it
    rather than inside it. So `import hevo` works only once its PARENT is on `sys.path`, and
    the parent is a path this package must be told about rather than one it can assume --
    `paths.harness_evolution` in config.yaml, because a checkout can live anywhere.

WHAT THIS PACKAGE USES FROM OVER THERE, AND WHY EACH
    config      Config.load / the fingerprints  -- an epoch's memory root is a real hevo
                memory root, built by hevo's own loader, so a config this package generates
                is validated by the same code that validates a hand-written one.
    dataset     build / verify the frozen 300   -- the leakage and tag-normalisation
                assertions live there and must not be duplicated with a second opinion.
    memory      the node tree                   -- to read an epoch's champion back out.
    fitness     read_signals / score_records    -- THE score. See `scoring.py`: this package
                computes no verdict of its own.
    regrade     regrade_one                     -- the authoritative host-side type verdict.
    evaluate    workspace_tag / run_rollouts    -- so RL rollouts and evolution rollouts land
                in workspaces with the same shape and the same resume semantics.
    loop        run_round                       -- the evolution phase IS hevo's own loop.

NOT USED, DELIBERATELY
    hevo.selection / mutator / prompt_round / report. Those are the evolution algorithm, and
    the evolution phase runs them through `loop.py` rather than around it.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType

_ROOT: Path | None = None


class HevoLinkError(RuntimeError):
    """The harness-evolution checkout could not be reached. Always fatal, never guessed."""


def bind(harness_evolution_dir: Path) -> None:
    """Point this process at a `harness_evolution` checkout. Idempotent; conflicting is fatal.

    Called once, from `Config.load`, before anything imports `hevo`. Binding twice to
    DIFFERENT directories is refused rather than silently honouring the first: two checkouts
    of harness evolution have two fitness definitions, and a run that used one to build a
    memory root and the other to score it would produce numbers nobody can interpret.
    """
    global _ROOT
    d = Path(harness_evolution_dir).resolve()
    if not (d / "hevo" / "fitness.py").is_file():
        raise HevoLinkError(
            f"{d} does not look like a harness_evolution checkout (no hevo/fitness.py). "
            f"Set `paths.harness_evolution` in config.yaml."
        )
    if _ROOT is not None and _ROOT != d:
        raise HevoLinkError(
            f"already bound to {_ROOT}, refusing to rebind to {d}. Two checkouts have two "
            f"fitness definitions and their numbers are not comparable."
        )
    if _ROOT is None:
        # Prepended, not appended: a `hevo` elsewhere on sys.path would otherwise win, and the
        # failure would be a subtly different fitness rather than an ImportError.
        sys.path.insert(0, str(d))
        _ROOT = d


def root() -> Path:
    if _ROOT is None:
        raise HevoLinkError("hevo_link.bind() has not been called; load the config first")
    return _ROOT


def _module(name: str) -> ModuleType:
    if _ROOT is None:
        raise HevoLinkError(f"cannot import hevo.{name}: hevo_link.bind() has not been called")
    import importlib

    return importlib.import_module(f"hevo.{name}")


# The accessors. Functions rather than module-level imports because `bind()` must run first,
# and a module-level `from hevo import fitness` would make importing THIS module fail before
# the config has ever been read.
def config() -> ModuleType:      return _module("config")       # noqa: E704
def dataset() -> ModuleType:     return _module("dataset")      # noqa: E704
def memory() -> ModuleType:      return _module("memory")       # noqa: E704
def fitness() -> ModuleType:     return _module("fitness")      # noqa: E704
def regrade() -> ModuleType:     return _module("regrade")      # noqa: E704
def evaluate() -> ModuleType:    return _module("evaluate")     # noqa: E704
def loop() -> ModuleType:        return _module("loop")         # noqa: E704
def provenance() -> ModuleType:  return _module("provenance")   # noqa: E704
def io_utils() -> ModuleType:    return _module("io_utils")     # noqa: E704
def roundstate() -> ModuleType:  return _module("roundstate")   # noqa: E704
