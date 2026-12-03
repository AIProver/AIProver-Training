#!/usr/bin/env python3
"""Build a probe RUN_DIR that reaches `update_actor` in minutes, and judge the result.

    probe_actor_step.py build  <src_run_dir> <probe_run_dir> [--util U] [--slots N] ...
    probe_actor_step.py verdict <probe_run_dir>

WHY A SEPARATE RUN DIR RATHER THAN FLAGS ON THE REAL ONE
    The trainer reads `<run_dir>/verl.yaml`, and a probe that mutated the epoch's own copy
    would leave a production run one crash away from training against random rewards. The
    probe gets its own directory, its own agent.yaml naming a DIFFERENT agent, and its own
    parquet whose `agent_name` column routes to the stub. Nothing it writes can be picked up
    by `resume_mode: auto` in the real epoch, because `default_local_dir` moves with it.

WHAT IS DELIBERATELY COPIED VERBATIM
    Everything that decides memory: the model path, `nnodes`/`n_gpus_per_node`/TP, fsdp2 and
    its offload flags, gradient checkpointing, `tiled_mlp`, LoRA rank and target modules,
    `ppo_mini_batch_size`, `ppo_micro_batch_size_per_gpu`, and the prompt/response length
    caps. Shrinking any of those makes the probe pass for the wrong reason -- the open
    question is whether the backward fits in 96 GB alongside vLLM's reservation.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

try:
    import yaml
except ImportError:                                             # pragma: no cover
    print("PROBE-FATAL: pyyaml is required", file=sys.stderr)
    raise

PROBE_AGENT = "lean_harness_probe"


# ===========================================================================
# BUILD
# ===========================================================================
def build(src: Path, dst: Path, args: argparse.Namespace) -> int:
    if not (src / "verl.yaml").exists():
        print(f"PROBE-FATAL: {src}/verl.yaml does not exist; point --src at an epoch's rl dir")
        return 2
    dst.mkdir(parents=True, exist_ok=True)

    doc = yaml.safe_load((src / "verl.yaml").read_text())

    # ---- what the probe changes, and only this -------------------------------------------
    ar = doc.setdefault("actor_rollout_ref", {})
    rollout = ar.setdefault("rollout", {})
    trainer = doc.setdefault("trainer", {})
    data = doc.setdefault("data", {})

    trainer["total_training_steps"] = args.steps
    trainer["total_epochs"] = 1
    trainer["save_freq"] = 1            # a step that trains and cannot be saved is not a pass
    trainer["val_before_train"] = False
    trainer["test_freq"] = -1
    trainer["default_local_dir"] = str(dst / "checkpoints")

    # The reward is fake, so any correction computed against it would be meaningless. This is
    # the same key `rl.render_config` nulls when rollout log-probs are off, and for the same
    # reason: `rollout_corr_helper` refuses batches it cannot reconcile.
    doc.setdefault("algorithm", {})["rollout_correction"] = None

    rollout["agent"] = dict(rollout.get("agent") or {})
    rollout["agent"]["agent_loop_config_path"] = "agent.yaml"
    if args.util is not None:
        rollout["gpu_memory_utilization"] = args.util
    if args.max_num_seqs is not None:
        rollout["max_num_seqs"] = args.max_num_seqs
    if args.shards is not None:
        ar.setdefault("model", {}).setdefault("tiled_mlp", {})["num_shards"] = args.shards

    # `offload_policy` IS NOT `param_offload`, and the difference is the whole failure.
    #     `param_offload` is verl's MANUAL offload: it moves the shard to CPU between phases
    #     and calls `load_fsdp_model_to_gpu` to bring it back. `offload_policy` is FSDP2's
    #     NATIVE `CPUOffloadPolicy(pin_memory=True)`, and setting it flips
    #     `_uses_fsdp2_cpu_offload_policy`, which is the flag guarding
    #     `transformer_impl.py:1033`. With it False -- our production setting -- the LoRA
    #     merge path stages the ENTIRE 27.71 GiB shard back onto the GPU while vLLM is holding
    #     43 GiB, and that is where every observed OOM happened
    #     (`actor_rollout_update_weights`, always ~4 GiB short).
    #     A real bool, not the 0/1 the CLI carries: `FSDPEngineConfig.offload_policy` is
    #     `bool`, and its dataclass `__post_init__` is where verl's assertions live.
    if args.offload_policy is not None:
        for _role in ("actor", "ref"):
            ar.setdefault(_role, {}).setdefault("fsdp_config", {})["offload_policy"] = bool(args.offload_policy)

    # TP AND NODE COUNT. `rl.render_config` asserts nnodes * gpus_per_node == TP * PP, so
    # these move together or the run dies with an opaque vLLM error after the model loads.
    # At TP=16 the 222 GB of weights are 13.9 GiB/GPU instead of 27.8 on BOTH sides (vLLM's
    # copy and the FSDP shard), and the merge chunk that fails at 4.00 GiB halves too.
    if args.tp is not None:
        rollout["tensor_model_parallel_size"] = args.tp
    if args.nnodes is not None:
        trainer["nnodes"] = args.nnodes
    _nn, _gp = int(trainer.get("nnodes", 1)), int(trainer.get("n_gpus_per_node", 1))
    _tp = int(rollout.get("tensor_model_parallel_size", 1))
    _pp = int(rollout.get("pipeline_model_parallel_size", 1) or 1)
    assert _nn * _gp == _tp * _pp, f"nnodes*gpus ({_nn}*{_gp}) != TP*PP ({_tp}*{_pp})"

    reward = doc.setdefault("reward", {}).setdefault("reward_manager", {})
    reward["name"] = "ProbeRewardManager"
    reward["source"] = "importlib"
    reward["module"] = dict(reward.get("module") or {})
    reward["module"]["path"] = args.stubs_path

    data["train_files"] = str(dst / "train.parquet")
    data["val_files"] = str(dst / "train.parquet")

    (dst / "verl.yaml").write_text(yaml.safe_dump(doc, sort_keys=False))

    # ---- agent.yaml: a DIFFERENT name, so a misroute is loud ------------------------------
    (dst / "agent.yaml").write_text(
        f"- name: {PROBE_AGENT}\n  _target_: rlhevo.probe_stubs.ProbeAgentLoop\n")

    # ---- the parquet, with agent_name rerouted -------------------------------------------
    import pandas as pd
    df = pd.read_parquet(src / "train.parquet")
    df["agent_name"] = PROBE_AGENT
    rows = args.rows or len(df)
    df = df.head(rows)
    df.to_parquet(dst / "train.parquet")

    # ---- env.sh, plus the probe's own knobs ----------------------------------------------
    # Sourced, not regenerated: env.sh is what makes paths machine-independent, and a
    # hand-written copy would drift from the one production uses.
    env_lines = (src / "env.sh").read_text().rstrip("\n").splitlines()
    # RLHEVO_STEP_DIR must move with the probe or the stub run scribbles into the epoch's own
    # step records, which is how a real run's `progress.jsonl` would acquire fake rewards.
    # Drop the keys we are about to re-set. Appending without stripping would leave two
    # `export RLHEVO_ROLLOUT_SLOTS=` lines and rely on last-wins -- correct today, and exactly
    # the kind of thing that reads as a contradiction when someone greps the file to find out
    # what concurrency a probe ran at.
    _RESET = re.compile(r"\s*export\s+(RLHEVO_STEP_DIR|RLHEVO_ROLLOUT_SLOTS|RLHEVO_PROBE_\w+)=")
    env_lines = [l for l in env_lines if not _RESET.match(l)]

    # `rollout.agent.num_workers` is what `rl.render_config` divides the TOTAL by, so read it
    # from the config being probed rather than assuming verl's default of 16.
    agent_workers = int(((rollout.get("agent") or {}).get("num_workers") or 16))
    per_worker_slots = max(1, -(-int(args.slots) // max(1, agent_workers)))
    env_lines += [
        f'export RLHEVO_STEP_DIR="{dst / "steps"}"',
        # THE PER-WORKER SHARE, exactly as `rl.render_config` derives it: the agent loop's
        # semaphore is per Ray worker PROCESS, so `rl.max_concurrent_rollouts` is a TOTAL that
        # has to be divided by `rollout.agent.num_workers`. Writing the total here would
        # label the probe with a concurrency 16x what it runs. It does not change this
        # probe's result -- the stub loop returns immediately and holds nothing -- but a
        # number that means something different from the identically-named production number
        # is how a later reader draws the wrong conclusion from a passing run.
        f'export RLHEVO_ROLLOUT_SLOTS={per_worker_slots}',
        f'export RLHEVO_PROBE_SEED={args.seed}',
        f'export RLHEVO_PROBE_TURNS={args.turns}',
    ]
    if args.worst_case:
        env_lines.append("export RLHEVO_PROBE_WORST_CASE=1")
    if args.prompt_len:
        env_lines.append(f"export RLHEVO_PROBE_PROMPT_LEN={args.prompt_len}")
    if args.response_len:
        env_lines.append(f"export RLHEVO_PROBE_RESPONSE_LEN={args.response_len}")
    (dst / "env.sh").write_text("\n".join(env_lines) + "\n")

    # harness.py is not read by the stub loop, but env.sh names it and run_rl_phase.sh
    # asserts every RLHEVO_* path resolves on the node. Link rather than copy: 163 KB is
    # nothing, but two copies that can disagree is a bug waiting to be written.
    # `harness_dev.uuids.txt` TRAVELS WITH THE CONFIG, NOT JUST THE HARNESS.
    #     `reanchor_hevo_config.py` resolves `task_set.uuid_pool` to the copy sitting beside
    #     the config (`run_dir / basename`), and only falls back to rewriting the VM path when
    #     that file is absent. The fallback derives the run root as `run_dir.parent.parent`,
    #     which is right for a staged `<root>/epoch_NN/rl` and WRONG for this probe's flat
    #     directory -- job 1007130 died in 16 s on
    #     `/scratch/PROJECT/USER/splits/harness_dev.uuids.txt does not exist`, having never
    #     reached the actor step it exists to test. Copying the pool keeps the resolution on
    #     the path production uses.
    for name in ("harness.py", "hevo_config.yaml", "harness_dev.uuids.txt"):
        s, d = src / name, dst / name
        if s.exists() and not d.exists():
            shutil.copy2(s, d)

    (dst / "steps").mkdir(exist_ok=True)
    (dst / "PROBE.json").write_text(json.dumps({
        "src": str(src), "steps": args.steps, "rows": rows, "slots": args.slots,
        "util": rollout.get("gpu_memory_utilization"),
        "tiled_mlp_shards": (ar.get("model", {}).get("tiled_mlp", {}) or {}).get("num_shards"),
        "worst_case": bool(args.worst_case), "turns": args.turns,
        "offload_policy": args.offload_policy,
        "nnodes": trainer.get("nnodes"), "gpus_per_node": trainer.get("n_gpus_per_node"),
        "tp": rollout.get("tensor_model_parallel_size"),
    }, indent=2))

    print(f"[probe] built {dst}")
    print(f"[probe]   steps={args.steps} rows={rows} rollout.n={rollout.get('n')} "
          f"slots={args.slots} total -> {per_worker_slots}/worker x {agent_workers} workers")
    print(f"[probe]   util={rollout.get('gpu_memory_utilization')} "
          f"max_num_seqs={rollout.get('max_num_seqs')} "
          f"tiled_mlp={ (ar.get('model',{}).get('tiled_mlp',{}) or {}).get('num_shards') }")
    print(f"[probe]   nnodes={trainer.get('nnodes')} tp={rollout.get('tensor_model_parallel_size')} "
          f"worst_case={bool(args.worst_case)}")
    return 0


# ===========================================================================
# VERDICT
# ===========================================================================
# verl's console logger is `concat_dict_to_str`: "step:N - key:val - key:val"
# (`utils/logger/aggregate_logger.py:26`). It is emitted AFTER the step's metrics are
# reduced, i.e. only once the actor update has actually returned -- which is exactly the
# event this probe exists to observe. Matching on the colon form on purpose: our own reward
# loop logs "step 1: 256 rollouts ...", which is a different and much earlier event.
#
# THE ` - ` IS LOad-BEARING. Bare `step:(\d+)` also matches vLLM's own INFO chatter once
# `VLLM_LOGGING_LEVEL=INFO` is on, and job 959904 duly reported "highest step seen = 949" for
# a 2-step run. `concat_dict_to_str` always emits at least one `key:value` pair after the
# step, so requiring the separator pins it to the trainer's line.
_STEP_RE = re.compile(r"\bstep:(\d+) - ")
_OOM_RE = re.compile(r"OutOfMemoryError|CUDA out of memory")
_NCCL_RE = re.compile(r"Watchdog caught collective operation timeout|NCCL.*timeout")


def _gpu_peaks(dst: Path) -> list[tuple[str, float, float]]:
    """(node, peak GiB, last GiB) from the samplers, if they ran."""
    out = []
    for csv in sorted((dst / "gpu").glob("*.csv")):
        used = []
        for line in csv.read_text().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2 and parts[1].isdigit():
                used.append(int(parts[1]) / 1024.0)
        if used:
            out.append((csv.stem, max(used), used[-1]))
    return out


def verdict(dst: Path) -> int:
    log = dst / "train.log"
    text = log.read_text(errors="replace") if log.exists() else ""
    ckpts = sorted((dst / "checkpoints").glob("global_step_*")) if (dst / "checkpoints").exists() else []
    steps = [int(m.group(1)) for m in _STEP_RE.finditer(text)]

    trained = max(steps) if steps else 0
    oom = bool(_OOM_RE.search(text))
    nccl = bool(_NCCL_RE.search(text))

    print("=" * 72)
    print("PROBE VERDICT")
    print("=" * 72)
    if (dst / "PROBE.json").exists():
        print("config :", json.dumps(json.loads((dst / "PROBE.json").read_text())))
    print(f"log    : {log} ({len(text):,} bytes)")
    print()

    checks = [
        ("a gradient step COMPLETED", trained >= 1, f"highest step seen = {trained}"),
        ("a checkpoint was WRITTEN", bool(ckpts),
         ", ".join(p.name for p in ckpts) or "none under checkpoints/"),
        ("no CUDA OOM", not oom, "OutOfMemoryError in the log" if oom else "clean"),
        ("no NCCL timeout", not nccl, "collective timeout in the log" if nccl else "clean"),
    ]
    ok = True
    for name, passed, detail in checks:
        ok &= passed
        print(f"  [{'PASS' if passed else 'FAIL'}] {name:28s} {detail}")

    peaks = _gpu_peaks(dst)
    if peaks:
        print()
        print("  GPU memory (GiB, from nvidia-smi sampling):")
        for node, peak, last in peaks:
            print(f"    {node:16s} peak {peak:6.1f}   at exit {last:6.1f}   of 95.0")
    else:
        print()
        print("  GPU memory: no samples (the sampler did not run)")

    if oom:
        m = re.search(r"torch\.OutOfMemoryError: [^\n]+", text)
        if m:
            print()
            print("  OOM line:", m.group(0)[:300])

    print()
    print("VERDICT:", "PASS -- the actor step is reachable and completes" if ok
          else "FAIL -- see the failing checks above")
    print("=" * 72)
    return 0 if ok else 1


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build")
    b.add_argument("src", type=Path)
    b.add_argument("dst", type=Path)
    b.add_argument("--steps", type=int, default=2)
    b.add_argument("--rows", type=int, default=0, help="0 = every row in the source parquet")
    b.add_argument("--slots", type=int, default=192)
    b.add_argument("--util", type=float, default=None)
    b.add_argument("--max-num-seqs", dest="max_num_seqs", type=int, default=None)
    b.add_argument("--shards", type=int, default=None, help="model.tiled_mlp.num_shards")
    b.add_argument("--tp", type=int, default=None, help="rollout.tensor_model_parallel_size")
    b.add_argument("--nnodes", type=int, default=None, help="trainer.nnodes")
    b.add_argument("--offload-policy", dest="offload_policy", type=int, default=None,
                   help="1 = FSDP2 CPUOffloadPolicy (skips the merge-time restage)")
    b.add_argument("--turns", type=int, default=43)
    b.add_argument("--prompt-len", dest="prompt_len", type=int, default=0)
    b.add_argument("--response-len", dest="response_len", type=int, default=0)
    b.add_argument("--worst-case", dest="worst_case", action="store_true")
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--stubs-path", dest="stubs_path", required=True)

    v = sub.add_parser("verdict")
    v.add_argument("dst", type=Path)

    a = ap.parse_args(argv)
    return build(a.src, a.dst, a) if a.cmd == "build" else verdict(a.dst)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
