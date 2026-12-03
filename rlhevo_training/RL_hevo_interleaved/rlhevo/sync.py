#!/usr/bin/env python3
"""Keep the cluster's copy of the repo identical to this one.

WHY THERE ARE TWO COPIES AT ALL
    The loop drives HPC from a VM that is not a login node (see `remote.py`). The RL phase
    runs inside a container on a compute node, and everything it imports -- the graders,
    `reward.py`, `harness_evolution`, `lean_interaction/run_beq_plus.py` -- has to exist
    there, on a filesystem that node can see. `/work` and `/scratch` are the only candidates,
    and neither is this VM's disk.

WHY THE LAYOUT IS MIRRORED RATHER THAN FLATTENED
    `rlhevo/config.py` computes `REPO = Path(__file__).resolve().parents[3]`, and every path
    in `config.yaml` is repo-relative on purpose. Staging the package alone to
    `$SCRATCH/rlhevo` made `parents[3]` resolve to `/scratch/PROJECT`, so
    `paths.semantic_grader` pointed at a file that has never existed and the reward path
    could not have run. Mirroring the SAME RELATIVE LAYOUT means the same code computes the
    same answer on both machines, with nothing to override.

    `$SCRATCH/rlhevo` survives as a SYMLINK into the mirror, because job scripts and a
    queued reservation refer to it by that name. `.resolve()` follows it, so REPO still comes
    out right.

WHAT IS AND IS NOT COPIED
    Four folders -- `rlhevo_training/`, `harness_runner/`, `harness_initial/` and
    `lean_interaction/` -- and inside them, not the
    results. A folder list stays readable; an explicit file list would have to be re-audited
    every time an import moves.

    Excluded because they are artifacts nothing on the cluster opens:
    `C_harness_evolution_step0/` (402 MB), `step3_distillation_MoME/` (163 MB), `OLD/`.
    That takes the mirror from 572 MB to about 2.7, which is what makes syncing on every
    launch cheap enough to be automatic rather than remembered.

    Two config keys DO point inside those excluded trees -- `evolution.seed` at
    `C_harness_evolution_step0/best_harness.py`, and `splits.excluded_uuids` at
    `step3_distillation_MoME/holdout/...` -- and both are read on the VM, not here: the
    evolution phase runs on the VM (its mutator needs the internet) and `splits.cut` runs
    once at `init`. The harness an RL job actually executes travels in the run directory as
    a read-only copy, so the cluster never resolves `evolution.seed` at all.

    `data/locobench/train` is likewise not copied: 494 MB, and the cluster never reads
    it. An RL step reads the `train.parquet` that `rl.prepare` stages per epoch, and
    `splits.load` degrades to an empty domain map if the corpus is ever absent.

DRIFT IS THE FAILURE MODE, AND IT IS SILENT
    The cluster copy was last written by hand and had drifted BOTH ways: it was missing the
    two graders, `reward.py` and `run_beq_plus.py`, and it held a dozen ad-hoc probe scripts
    that existed nowhere else. Neither direction announces itself -- the first surfaces as an
    ImportError hours into a reservation, the second as work that is simply lost. So the
    mirror is one-way and total (`--delete`), and `interleave.py sync --check` reports drift
    without changing anything.
"""
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from .config import REPO, Config

MIRROR_NAME = "AIProver_code"

# The package's name on the cluster, kept as a symlink into the mirror so that job scripts,
# `clusterb.env` and any already-queued reservation keep resolving.
LEGACY_LINK = "rlhevo"

DEFAULT_FOLDERS = ("rlhevo_training", "harness_runner", "harness_initial",
                   "lean_interaction")

DEFAULT_EXCLUDES = (
    "__pycache__/", "*.pyc", ".git/", ".lake/", "*.olean", "node_modules/",
    ".ipynb_checkpoints/", "*.egg-info/",
    # Results, not code -- 402 MB, 163 MB and a graveyard. See the module docstring for the
    # two config keys that point inside them and why the cluster never resolves either.
    "C_harness_evolution_step0/", "step3_distillation_MoME/", "OLD/",
    # Run outputs, which belong to whichever machine produced them.
    "hevo_ws*/", "rlhevo_ws/", "*.nolsp.bak",
)


class SyncError(RuntimeError):
    pass


def folders(cfg: Config) -> tuple[str, ...]:
    d = (getattr(cfg, "sync", None) or {})
    return tuple(d.get("folders") or DEFAULT_FOLDERS)


def excludes(cfg: Config) -> tuple[str, ...]:
    d = (getattr(cfg, "sync", None) or {})
    return tuple(d.get("excludes") or DEFAULT_EXCLUDES)


def mirror_root(c: Any) -> str:
    return f"{c.scratch}/{MIRROR_NAME}"


def _rsync(c: Any, src: Path, dst: str, ex: tuple[str, ...],
           *, dry_run: bool) -> tuple[int, str]:
    args = ["rsync", "-az", "--delete", "--itemize-changes"]
    if dry_run:
        args.append("--dry-run")
    for e in ex:
        args += ["--exclude", e]
    args += ["-e", f"ssh -o ControlPath={c.sock} -o ControlMaster=no -o BatchMode=yes",
             f"{src}/", f"{c.host}:{dst}/"]
    r = subprocess.run(args, capture_output=True, text=True, timeout=1800)
    return r.returncode, (r.stdout + r.stderr)


def push(cfg: Config, c: Any, *, dry_run: bool = False, verbose: bool = False) -> dict:
    """Mirror the repo folders to the cluster. Returns what changed, per folder."""
    if not c.alive():
        raise SyncError(f"{c.name}: the ControlMaster socket is dead; nothing can be synced")

    root = mirror_root(c)
    ex = excludes(cfg)
    out: dict[str, Any] = {"root": root, "dry_run": dry_run, "folders": {}, "changed": 0}

    for name in folders(cfg):
        src = Path(REPO) / name
        if not src.is_dir():
            raise SyncError(f"sync: {src} is not a directory; check `sync.folders`")
        dst = f"{root}/{name}"
        c.sh(f"mkdir -p {dst}")
        rc, text = _rsync(c, src, dst, ex, dry_run=dry_run)
        if rc != 0:
            raise SyncError(f"sync: rsync {name} failed (rc={rc})\n{text[:2000]}")
        # Itemized lines start with a change flag like `>f+++++++++`; everything else is
        # rsync's own chatter, so counting them is the file count and not a guess.
        items = [ln for ln in text.splitlines()
                 if ln[:1] in (">", "<", "c", "h", "*") and " " in ln]
        out["folders"][name] = {"changed": len(items),
                                "sample": [ln.split(None, 1)[-1] for ln in items[:12]]}
        out["changed"] += len(items)
        if verbose and items:
            print(f"[sync] {name}: {len(items)} path(s)")
            for ln in items[:12]:
                print(f"         {ln}")

    if not dry_run:
        out["link"] = _relink(c, root)
    return out


def _relink(c: Any, root: str) -> str:
    """Point `$SCRATCH/rlhevo` at the mirrored package.

    A queued reservation's `Command=` and every `cluster/*.slurm` refer to the package by the
    old flat path. Replacing it with a symlink keeps all of those working AND makes
    `Path(__file__).resolve().parents[3]` land on the mirror root, which is the whole point.
    A pre-existing DIRECTORY is moved aside rather than deleted -- it is the only copy of
    anything that was written on the cluster and never came back.
    """
    pkg = f"{root}/rlhevo_training/RL_hevo_interleaved"
    link = f"{c.scratch}/{LEGACY_LINK}"
    rc, out = c.sh(
        f'if [ -L {link} ]; then ln -sfn {pkg} {link}; echo relinked; '
        f'elif [ -d {link} ]; then mv {link} {link}.superseded.$(date +%Y%m%d%H%M%S) && '
        f'ln -s {pkg} {link} && echo "moved aside and linked"; '
        f'else ln -s {pkg} {link}; echo created; fi')
    if rc != 0:
        raise SyncError(f"sync: could not link {link} -> {pkg}\n{out[:1000]}")
    return out.strip()


def check(cfg: Config, c: Any) -> dict:
    """What WOULD change, without changing it."""
    return push(cfg, c, dry_run=True)


CLUSTERS = ("clusterb", "clustera")


def _cluster(name: str) -> Any:
    from . import remote as remote_mod
    return remote_mod.clusterb() if name.startswith("clusterb") else remote_mod.clustera()


def push_all(cfg: Config, *, required: str | None = None, verbose: bool = True) -> dict:
    """Mirror to EVERY cluster, not just the one this run trains on.

    WHY ALL OF THEM
        The point of the mirror is that moving a run between machines is a config change
        rather than a staging exercise. That is only true if the machine you move TO is
        already current -- otherwise the first thing a move costs is the sync you skipped,
        discovered at the moment you are already short of resources.

    `required` names the cluster the caller cannot proceed without; its failure raises.
    Every other cluster is BEST EFFORT: a dead ControlMaster on the machine you are not
    training on is a reason to warn, not a reason to refuse to submit.
    """
    out: dict[str, Any] = {"clusters": {}, "changed": 0, "failed": []}
    for name in CLUSTERS:
        try:
            c = _cluster(name)
            r = push(cfg, c, verbose=False)
            out["clusters"][name] = r
            out["changed"] += r["changed"]
            if verbose:
                print(f"[sync] {name}: {r['changed']} path(s) -> {r['root']} "
                      f"({r.get('link', 'linked')})", flush=True)
        except Exception as e:                                  # noqa: BLE001
            out["failed"].append(name)
            out["clusters"][name] = {"error": f"{type(e).__name__}: {e}"}
            if required and name == required:
                raise
            if verbose:
                print(f"[sync] {name}: NOT SYNCED -- {type(e).__name__}: {e}\n"
                      f"       This is the machine you are not training on, so the run "
                      f"continues; moving to it will need a sync first.", flush=True)
    return out
