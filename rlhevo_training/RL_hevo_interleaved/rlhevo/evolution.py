#!/usr/bin/env python3
"""The evolution phase: theta frozen, phi moves. A complete harness-evolution run per epoch.

    seed     the previous epoch's champion harness
    model    THIS epoch's policy, frozen for the whole phase
    tasks    300 drawn from `harness_dev`, disjoint from everything the policy trained on
    out      the new champion, plus a memory tree that explains why

WHY A FRESH MEMORY ROOT EVERY EPOCH, AND NOT ONE TREE WITH AN `epoch` FIELD
    Harness evolution's accept rule is `fitness(child) > best fitness anywhere in memory`, and
    that is only a comparison because the task set AND THE MODEL are frozen. Interleaving
    moves the model, so a fitness from epoch e-1 is not comparable to one from epoch e --
    and every cross-node comparison in that package (parent selection's Q, the accept bar,
    `paired_vs_parent`, the erosion flags) would silently be comparing across policies.

    There are ~30 such comparisons. Teaching each about epochs is 30 chances to miss one. A
    fresh root makes the invariant hold BY CONSTRUCTION and requires no change to any of them.

    The re-baseline is not overhead: round 0 of the new memory evaluates the seed, which IS
    the incumbent harness measured under the new policy. The loop was going to run it anyway.

WHAT THIS MODULE DOES NOT DO
    It does not implement selection, mutation, validation or scoring. It writes a config,
    invokes `evolve.py`, and reads the result. Every decision inside the phase is harness
    evolution's, unchanged, which is what makes an epoch's tree readable with that package's
    own tools (`evolve.py status`, `tree`, `show`).
"""
from __future__ import annotations

import copy
import json
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml

from . import hevo_link
from . import rollout as rollout_mod
from .config import Config

CONFIG_NAME = "config.yaml"
GOLD_SUFFIX = ".gold"


class EvolutionError(RuntimeError):
    pass


@dataclass(frozen=True)
class Champion:
    """What an epoch's evolution phase produced, and the evidence for it."""

    harness: Path
    node: str
    fitness: float
    seed_fitness: float
    memory_root: Path
    rounds_run: int

    @property
    def delta(self) -> float:
        """Improvement over the incumbent MEASURED UNDER THE SAME POLICY. The only honest one.

        Not `fitness - previous_epoch.fitness`: those two numbers were measured under
        different policies and their difference is not attributable to the harness.
        """
        return self.fitness - self.seed_fitness


# ===========================================================================
# THE PER-EPOCH CONFIG
# ===========================================================================
def render_config(cfg: Config, *, epoch: int, seed_harness: Path, api_base: str,
                  policy_id: str, out: Path) -> Path:
    """Write this epoch's `config.yaml` for harness evolution, and return its path.

    Built by OVERLAYING onto the package's own `config.yaml` rather than by constructing one
    from scratch: that file is the single source of truth for how evolution works, it is
    heavily commented, and it acquires keys over time. Constructing one here would freeze
    today's schema into this file and silently drop anything added later.
    """
    base_path = cfg.paths.harness_evolution / CONFIG_NAME
    if not base_path.is_file():
        raise EvolutionError(f"no base harness-evolution config at {base_path}")
    doc = yaml.safe_load(base_path.read_text()) or {}

    memory_root = out.parent
    doc["rounds"] = cfg.evolution.rounds
    doc.setdefault("paths", {}).update({
        "seed_harness": str(seed_harness),
        "memory_root": str(memory_root),
        "gold_root": str(memory_root.parent / (memory_root.name + GOLD_SUFFIX)),
        "runner": str(cfg.paths.runner),
        "type_grader": str(cfg.paths.type_grader),
        "semantic_grader": str(cfg.paths.semantic_grader),
        "dataset_dir": str(cfg.paths.dataset_dir),
    })
    doc.setdefault("rollout", {}).update({
        "api_base": api_base,
        # The endpoint check is TOLD the truth rather than silenced. Harness evolution probes
        # the served model id and halts when it changes; under interleaving it changes every
        # epoch by design, so the epoch names its own policy and a change WITHIN an epoch is
        # still the halt it should be. See DESIGN.md §3c.
        "policy_id": policy_id,
        "workspace_root": str(cfg.paths.workspace_root),
    })
    ts = doc.setdefault("task_set", {})
    ts.update(copy.deepcopy(cfg.evolution.task_set))
    # The 300 are drawn from `harness_dev` ONLY. Without this the frozen set would be sampled
    # from the whole labelled corpus, most of which the policy has been trained on -- and the
    # harness fitness curve would then rise across epochs with no harness change at all.
    ts["uuid_pool"] = str(cfg.splits_dir() / "harness_dev.uuids.txt")

    _deep_update(doc, copy.deepcopy(cfg.evolution.overrides))
    if cfg.cluster_env:
        doc.setdefault("cluster", {}).setdefault("env", {}).update(cfg.cluster_env)

    # The rung table is the SAME OBJECT both levers score against. Written explicitly rather
    # than inherited, so a divergence between this package's config and harness evolution's is
    # impossible rather than merely unlikely.
    doc.setdefault("fitness", {})["rungs"] = dict(cfg.reward.rungs)

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(doc, sort_keys=False))
    return out


def hevo_config_for_smoke(cfg: Config, out: Path | None = None):
    """A loaded harness-evolution Config for grading a SMOKE rollout on this host.

    `smoke_rollout.py` needs the rung table and the graders, but NOT a new memory tree -- it
    reuses the base config's `memory_root`/`gold_root` because the gold there already exists
    and capturing a fresh one costs a Mathlib run per problem.

    The two fields it may NOT inherit:

      rollout.workspace_root  the base config points at harness evolution's OWN root
                              (`hevo_ws2`), but `rollout.run` builds the smoke's workspaces
                              under `cfg.paths.workspace_root`. Inherit it and `regrade`
                              looks in the wrong tree, finds nothing, and records
                              `host_graded: false` for every rollout -- which `classify`
                              then reads as `no_answer`, i.e. a fitness of 0.0 for a batch
                              that compiled. Measured, 2026-08-28.
      fitness.rungs           the same object both levers score against, exactly as
                              `render_config` writes it.
    """
    base_path = cfg.paths.harness_evolution / CONFIG_NAME
    if not base_path.is_file():
        raise EvolutionError(f"no base harness-evolution config at {base_path}")
    doc = yaml.safe_load(base_path.read_text()) or {}
    doc.setdefault("rollout", {})["workspace_root"] = str(cfg.paths.workspace_root)
    doc.setdefault("fitness", {})["rungs"] = dict(cfg.reward.rungs)
    doc.setdefault("paths", {}).update({
        "runner": str(cfg.paths.runner),
        "type_grader": str(cfg.paths.type_grader),
        "semantic_grader": str(cfg.paths.semantic_grader),
        "dataset_dir": str(cfg.paths.dataset_dir),
    })

    out = Path(out) if out else (Path(cfg.paths.run_root) / "smoke_hevo_config.yaml")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(doc, sort_keys=False))
    return hevo_link.config().Config.load(str(out))


def _deep_update(base: dict, overlay: dict) -> dict:
    for k, v in overlay.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


# ===========================================================================
# THE PHASE
# ===========================================================================
def run(cfg: Config, *, epoch: int, seed_harness: Path, api_base: str, policy_id: str,
        epoch_dir: Path, resume: bool = True) -> Champion:
    """Run one epoch's harness evolution end to end. Blocking, resumable, re-entrant.

    `evolve.py` is invoked as a subprocess rather than imported, deliberately: it owns a
    memory-root lock, a provenance baseline and a process-group discipline that assume they
    are the top-level process. Importing it into this one would put two lock owners and two
    signal regimes in a single interpreter.
    """
    memory_root = epoch_dir / "hevo"
    config_path = render_config(cfg, epoch=epoch, seed_harness=seed_harness,
                                api_base=api_base, policy_id=policy_id,
                                out=memory_root / CONFIG_NAME)

    if memory_root.exists() and not resume:
        raise EvolutionError(f"{memory_root} already exists; pass resume=True to continue it")

    _evolve(cfg, config_path, "init")
    # Zero GPU, and it changes how every later number reads: it measures the ACHIEVABLE
    # ceiling on this task set (score gold against gold) and the false-equivalence rate of the
    # predicate the top two rungs rest on. `fitness.require_controls` refuses to spend GPU
    # time without it, which is the right default and is left on.
    _evolve(cfg, config_path, "controls")
    _evolve(cfg, config_path, "verify")
    _evolve(cfg, config_path, "run")

    return read_champion(memory_root)


def _evolve(cfg: Config, config_path: Path, command: str, *args: str) -> None:
    # `--config` BEFORE the subcommand: it is an option of evolve.py's top-level parser, and
    # after the subcommand argparse rejects it ("unrecognized arguments") -- which is how the
    # first epoch to reach evolution died, at `init`, after its adapter server was up.
    cmd = [sys.executable, str(cfg.paths.harness_evolution / "evolve.py"),
           "--config", str(config_path), command, *args]
    print(f"[evolve] {command} ({config_path})", flush=True)
    rc = subprocess.call(cmd, cwd=str(cfg.paths.harness_evolution))
    if rc != 0:
        raise EvolutionError(f"`evolve.py {command}` exited {rc}. The memory root is on disk "
                             f"and every phase is re-entrant: fix the cause and re-run rather "
                             f"than starting over.")


def hevo_config(memory_root: Path):
    """Load the epoch's harness-evolution config with THEIR loader, not ours.

    It validates the rung chains, the fingerprints and every path, and it is the object the
    graders and the classifier take. Building an equivalent one here would be a second
    definition of the same thing, and the two would drift on the first upstream change.
    """
    return hevo_link.config().Config.load(memory_root / CONFIG_NAME)


def read_champion(memory_root: Path) -> Champion:
    """The best ACCEPTED node in the epoch's tree, and the seed it has to be compared against.

    Scanned from the tree, never read from `memory_index.json`: that file is explicitly a
    cache in harness evolution's design, the tree is the truth, and this loop has no business
    trusting a cache that a mutator session had bash access to.
    """
    tree = hevo_link.memory().scan(hevo_config(memory_root))
    # `accepted()`, NOT `best_node()`. `best_node` maximises over `SCORED = (ACCEPT, REJECT)`
    # -- it returns the highest-fitness node whether or not it cleared the accept bar. Harness
    # evolution rejects a child that fails to beat its parent by `accept_margin` (0.024, one
    # measured standard error) precisely because max-of-N over noisy draws produces winners
    # that do not replicate; `controls.py` estimates ~1.6 such accepts per epoch from noise
    # alone. Selecting the best REJECTED node here re-imported exactly the selection noise
    # that margin exists to exclude, and then froze it as the next epoch's harness and seed.
    accepted = tree.accepted()
    best = max(accepted, key=lambda n: float(n.fitness or 0.0)) if accepted else None
    if best is None:
        raise EvolutionError(
            f"no ACCEPTED node in {memory_root}: the evolution phase produced no harness that "
            f"beat its own seed. That is a legitimate outcome -- the epoch keeps the incumbent "
            f"-- but it must be recorded rather than silently re-seeded.")
    seed = tree.get("d00_r00")
    return Champion(harness=best.harness_path, node=best.name,
                    fitness=float(best.fitness or 0.0),
                    seed_fitness=float(seed.fitness or 0.0),
                    memory_root=memory_root,
                    rounds_run=len([n for n in tree.all() if n.name != "d00_r00"]))


def champion_or_incumbent(memory_root: Path, incumbent: Path) -> tuple[Path, dict]:
    """The harness the NEXT epoch starts from, and why.

    A phase that accepted nothing is not a failure: it means the mutator found no improvement
    on this policy, and the incumbent carries forward unchanged. Returning the incumbent here
    -- rather than raising -- is what lets the loop keep going and lets the run log say
    `no accepted harness this epoch` instead of stopping.
    """
    try:
        c = read_champion(memory_root)
    except EvolutionError as e:
        return incumbent, {"accepted": False, "why": str(e)}
    return c.harness, {"accepted": True, "node": c.node, "fitness": c.fitness,
                       "seed_fitness": c.seed_fitness, "delta": c.delta,
                       "rounds_run": c.rounds_run}


def freeze_champion(harness: Path, into: Path) -> Path:
    """Copy the champion out of the memory tree, so the next epoch's seed cannot be edited.

    The next epoch's mutator gets its own memory root as a writable working directory. If the
    seed pointed INTO the previous epoch's tree, a session could rewrite the harness that
    every number in that tree was measured against -- and the tree would still verify, because
    its integrity baseline lives outside it and covers its own files, not a foreign one.
    """
    # Re-entrant: `freeze_champion` runs one line BEFORE the state advances to EVOLVED, so a
    # kill in that window leaves the champion frozen and the phase still EVOLVING. The resume
    # re-enters here and must be able to rewrite its own 0444 file.
    return rollout_mod.write_readonly(into, lambda f: shutil.copy2(harness, f))


def summary(memory_root: Path) -> dict:
    """What the run log records about an evolution phase. Cheap; reads the tree, not the arms."""
    try:
        c = read_champion(memory_root)
    except EvolutionError as e:
        return {"accepted": False, "why": str(e)}
    log = memory_root / "evolution_log.jsonl"
    rounds = []
    if log.is_file():
        rounds = [json.loads(ln) for ln in log.read_text().splitlines() if ln.strip()]
    return {"accepted": True, "node": c.node, "fitness": c.fitness,
            "seed_fitness": c.seed_fitness, "delta": c.delta, "rounds": len(rounds)}
