#!/usr/bin/env python3
"""Rewrite the staged `hevo_config.yaml` so its paths mean something ON THIS NODE.

    reanchor_hevo_config.py <RUN_DIR> <PKG_DIR>

WHY THIS EXISTS. `evolution.write_config` runs on the VM and every path it writes is a VM
path -- the repo, the run root, Mathlib, elan, the workspace root, the split it samples from.
`rl.prepare` then copies that file into the run directory verbatim and rsyncs it to the
cluster, where NONE of those paths resolve: `/home/USER` does not exist on a compute node,
and where it does exist as a mount it is READ-ONLY. Measured, job 954976:

    hevo.io_utils.HevoError: config: `task_set.uuid_pool`
        /home/USER/rlhevo_smoke_pe/splits/harness_dev.uuids.txt does not exist.

That is the reward manager failing on EVERY rollout, hours into a reservation, because the
config it loads to find the rung table also names a file it does not need.

WHY ON THE NODE RATHER THAN ON THE VM. This is the same decision `run_rl_phase.sh` already
makes for `verl.yaml`, and for the same reason: the substitution needs BOTH sides, and only
the node knows its own. `$RUN_DIR` and `$PKG_DIR` are arguments; the per-cluster Lean and
Mathlib paths are in the environment, because `cluster.rl_env_by_system.<system>` was merged
into `env.sh` at prepare time. So the rewrite reads the answer rather than deriving it.

WHAT IS NOT DONE HERE. Nothing is invented. A key is rewritten only when the environment or
an argument actually supplies the replacement; anything else is left alone, so a path this
script does not know about fails loudly at its point of use instead of being silently
pointed somewhere plausible.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import yaml

# `paths` keys that name the REPO, and the env var (if any) that overrides them on a cluster.
_REPO_KEYS = ("seed_harness", "runner", "type_grader", "semantic_grader", "dataset_dir")
# `paths` keys taken straight from the RL environment, which is per-cluster by construction.
#
# `workspace_root` is DELIBERATELY NOT HERE. It lives under `rollout`, not `paths`, and hevo's
# config validator REJECTS an unknown key rather than ignoring it -- by its own message, "a
# misspelled key is silently ignored, so a setting you believe is in effect would not be."
# Writing it into the wrong section failed every rollout of job 954997. It is handled below.
_ENV_KEYS = {"mathlib_root": "BEQ_MATHLIB_ROOT",
             "host_mathlib": "AGENT_MATHLIB_HOST",
             "host_elan": "AGENT_ELAN_HOST"}
# section -> {key: env var}, for the keys that live outside `paths`.
_SECTION_ENV_KEYS = {"rollout": {"workspace_root": "AGENT_WS_ROOT"}}


def _reanchor(value: str, old_root: str, new_root: str) -> str:
    """Swap a path's ROOT, keeping everything below it."""
    if old_root and value.startswith(old_root):
        return str(Path(new_root) / Path(value[len(old_root):].lstrip("/")))
    return value


def main() -> int:
    run_dir = Path(sys.argv[1]).resolve()
    pkg_dir = Path(sys.argv[2]).resolve()
    cfg_path = run_dir / "hevo_config.yaml"
    if not cfg_path.is_file():
        print(f"[reanchor] no {cfg_path}; nothing to do")
        return 0

    doc = yaml.safe_load(cfg_path.read_text()) or {}
    paths = doc.setdefault("paths", {})

    # The VM roots, as recorded at prepare time. Without them nothing below can be rewritten,
    # so this is an error rather than a silent pass -- a config still full of VM paths would
    # fail later, in a Ray worker, with a much worse message.
    vm_repo = os.environ.get("RLHEVO_VM_REPO", "")
    vm_run_root = os.environ.get("RLHEVO_VM_RUN_ROOT", "")
    if not vm_repo or not vm_run_root:
        print("[reanchor] FATAL: RLHEVO_VM_REPO / RLHEVO_VM_RUN_ROOT are not set in env.sh, "
              "so the VM paths in hevo_config.yaml cannot be rewritten.", file=sys.stderr)
        return 2

    # <run_root>/epoch_NN/rl  ->  <run_root>, on THIS node.
    node_run_root = str(run_dir.parent.parent)
    changed = []

    for k in _REPO_KEYS:
        if k in paths:
            new = _reanchor(str(paths[k]), vm_repo, str(pkg_dir.parent.parent))
            if new != str(paths[k]):
                changed.append(k); paths[k] = new

    for k in ("memory_root", "gold_root"):
        if k in paths:
            new = _reanchor(str(paths[k]), vm_run_root, node_run_root)
            if new != str(paths[k]):
                changed.append(k); paths[k] = new

    for k, var in _ENV_KEYS.items():
        v = os.environ.get(var)
        if v and str(paths.get(k, "")) != v:
            changed.append(k); paths[k] = v

    for section, mapping in _SECTION_ENV_KEYS.items():
        block = doc.get(section)
        if not isinstance(block, dict):
            continue
        for k, var in mapping.items():
            v = os.environ.get(var)
            # `k in block`, not `setdefault`: this rewrites what the VM wrote, it does not
            # introduce a key the section did not already have. See the note on `_ENV_KEYS`.
            if v and k in block and str(block[k]) != v:
                changed.append(f"{section}.{k}"); block[k] = v

    # `env` is the block the harness runs under. `env.sh` already holds the merge of
    # `cluster.env` with this cluster's overrides, so the live environment is authoritative
    # for every key the block names.
    env_block = doc.get("env")
    if isinstance(env_block, dict):
        for k in list(env_block):
            v = os.environ.get(k)
            if v and str(env_block[k]) != v:
                changed.append(f"env.{k}"); env_block[k] = v

    # THE SPLIT POOL TRAVELS WITH THE RUN DIRECTORY. It lives at `<run_root>/splits/` on the
    # VM, two levels above the staged directory, so it is copied in beside this config by
    # `rl.prepare` and pointed at here. `hevo`'s validator opens it at load: an unreadable
    # pool would silently fall back to sampling the whole corpus, which is the one thing the
    # pool exists to prevent, so it must resolve even though the RL phase never samples it.
    ts = doc.get("task_set")
    if isinstance(ts, dict) and ts.get("uuid_pool"):
        staged = run_dir / Path(str(ts["uuid_pool"])).name
        new = str(staged) if staged.is_file() else _reanchor(
            str(ts["uuid_pool"]), vm_run_root, node_run_root)
        if new != str(ts["uuid_pool"]):
            changed.append("task_set.uuid_pool"); ts["uuid_pool"] = new

    cfg_path.write_text(yaml.safe_dump(doc, sort_keys=False, width=100))
    print(f"[reanchor] {cfg_path}")
    print(f"[reanchor]   repo     {vm_repo} -> {pkg_dir.parent.parent}")
    print(f"[reanchor]   run root {vm_run_root} -> {node_run_root}")
    print(f"[reanchor]   rewrote  {len(changed)} key(s): {', '.join(changed) or 'none'}")

    # Fail HERE, before Ray is up, if anything still names the VM.
    checked = {**paths, **(doc.get("task_set") or {})}
    for section in _SECTION_ENV_KEYS:
        if isinstance(doc.get(section), dict):
            checked.update({f"{section}.{k}": v for k, v in doc[section].items()})
    left = [f"{k}={v}" for k, v in checked.items()
            if isinstance(v, str) and vm_run_root and v.startswith(vm_run_root)]
    if left:
        print(f"[reanchor] FATAL: still VM-rooted after rewrite: {left}", file=sys.stderr)
        return 3

    # AND PROVE IT LOADS, with the same loader the reward manager will use.
    #
    # A rewrite that produces a well-formed but WRONG config is the failure this whole script
    # exists to prevent, and it does not announce itself: the reward manager loads this file
    # per rollout, so a bad key surfaces as every rollout failing, deep in a Ray worker, with
    # the job already an hour in. That is job 954997, where `workspace_root` was written into
    # `paths` -- a section hevo's validator refuses unknown keys in, precisely because "a
    # misspelled key is silently ignored, so a setting you believe is in effect would not be".
    #
    # Loading it HERE costs a second and turns that into an immediate, readable exit.
    sys.path.insert(0, str(pkg_dir.parent / "harness_evolution"))
    try:
        from hevo import config as hevo_config          # noqa: PLC0415
    except ImportError as e:
        # NOT fatal, and the distinction matters: an unimportable `hevo` says nothing about
        # whether the REWRITE is right, and this script also runs in unit tests against a
        # synthetic package tree. On a compute node it is always importable -- the reward
        # manager imports it -- so the check below is live exactly where it protects a job.
        print(f"[reanchor]   validation SKIPPED: hevo is not importable here ({e})")
        return 0
    try:
        hevo_config.Config.load(cfg_path)
    except Exception as e:                              # noqa: BLE001
        print(f"[reanchor] FATAL: the rewritten config does not load: "
              f"{type(e).__name__}: {e}", file=sys.stderr)
        return 4
    print("[reanchor]   validated: hevo.config.Config.load OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
