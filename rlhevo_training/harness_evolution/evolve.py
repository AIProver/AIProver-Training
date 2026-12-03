#!/usr/bin/env python3
"""Harness evolution — a tree search over Lean-4 autoformalization harnesses.

    ./evolve.py init                              build the memory root, freeze the task set
    ./evolve.py controls                          two zero-GPU sanity runs. DO THESE FIRST.
    ./evolve.py run --api-base http://node:8041/v1 drive every remaining round
    ./evolve.py step --api-base ...               advance exactly one phase, then stop
    ./evolve.py status                            the tree, the trajectory, the next command
    ./evolve.py watch                             is this run going wrong? read-only, safe live
    ./evolve.py show <node> <uuid>                one evaluation record, rendered
    ./evolve.py noise-probe --api-base ...        measure sigma by re-evaluating the seed
    ./evolve.py regrade --round N                re-grade an INVALID round (no GPU) and re-decide
    ./evolve.py confirm --api-base ...           ONE extra arm on the best node. Do this at
                                                  the end -- without it the headline number is
                                                  the max of 16 noisy draws and cannot be
                                                  distinguished from a run where nothing worked.
    ./evolve.py rescore --into <dir>              re-derive every fitness under a new table

Nothing daemonises: all state is on disk, every phase is re-entrant, and `status` prints the
exact command to advance. That is deliberate -- the mutation needs the internet, the rollouts
need GPUs and apptainer, and the semantic pass needs a Mathlib-loaded Lean REPL, which on this
cluster are not always the same machine.

Read DESIGN.md before changing anything under `fitness:` or `task_set:` in config.yaml.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from hevo import (controls as controls_mod, dataset, fitness, loop, memory,   # noqa: E402
                  provenance, render, report, roundstate)
from hevo.config import Config                                              # noqa: E402
from hevo.io_utils import HevoError, iter_jsonl, read_json                  # noqa: E402


def _install_local_shim() -> None:
    """Put `tools/apptainer-local` on PATH as `apptainer`.

    `runner.container_argv` requires `apptainer` and there is none here, so the shim translates
    the `apptainer exec` command line into a direct local run. Doing it this way means
    `runner.py` -- claims, resume, the MANIFEST drift refusal, the thread pool -- runs
    completely unmodified, rather than being duplicated by a second "local driver" that would
    have to agree with it about resume semantics.

    NO ISOLATION. Read the shim's docstring before trusting a number produced this way.
    """
    shim = HERE / "tools" / "apptainer-local"
    if not shim.is_file():
        raise HevoError(f"rollout.local_execution is set but {shim} is missing")
    bindir = Path.home() / ".local" / "hevo-bin"
    bindir.mkdir(parents=True, exist_ok=True)
    link = bindir / "apptainer"
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(shim)
    os.environ["PATH"] = f"{bindir}{os.pathsep}{os.environ.get('PATH', '')}"


def _cfg(a: argparse.Namespace) -> Config:
    """Load the config and export `cluster.env` IMMEDIATELY.

    Order matters and is not negotiable: `grade_type_correctness` resolves Mathlib and elan at
    module import time, and `runner.container_argv` imports the seed harness for the mount
    template. Anything that touches those before the environment is set gets the container
    defaults (`/mathlib`, `/elan`) and fails on the host.
    """
    cfg = Config.load(Path(a.config) if a.config else None)
    applied = cfg.export_cluster_env()
    if cfg.rollout.local_execution:
        _install_local_shim()
    if applied and getattr(a, "cmd", None) not in ("status", "tree", "show"):
        print("[evolve] cluster env: "
              + ", ".join(f"{k}={v}" for k, v in sorted(applied.items())))
    return cfg


# ===========================================================================
# COMMANDS
# ===========================================================================
def cmd_init(a) -> int:
    cfg = _cfg(a)
    loop.init(cfg, force=a.force)
    print()
    print("NEXT: run the two zero-GPU control experiments before spending any GPU time:")
    print(f"  python3 {__file__} controls")
    print("Then round 0 (the seed baseline):")
    print(f"  python3 {__file__} run --round 0 --api-base <URL>")
    return 0


def cmd_status(a) -> int:
    cfg = _cfg(a)
    print(loop.status(cfg))
    return 0


def cmd_tree(a) -> int:
    cfg = _cfg(a)
    mem = memory.scan(cfg)
    print(render.tree(mem))
    print(render.table(mem))
    print(render.fitness_trajectory(mem))
    return 0


def cmd_run(a) -> int:
    cfg = _cfg(a)
    api = cfg.rollout.resolve_api_base(a.api_base)
    print(f"[evolve] model endpoint: {api}")
    if a.round is not None:
        with provenance.acquire(cfg, what=f"round {a.round}"):
            st = loop.run_round(cfg, a.round, api_base=api, one_phase=False)
            print(f"[evolve] {st.describe()}")
            return 0 if st.done else 3
    return loop.advance(cfg, api_base=api, max_rounds=a.max_rounds)


def cmd_step(a) -> int:
    """Advance the current round and stop, without starting the NEXT round.

    Note what `one_phase` can and cannot mean: the evaluation phases are a single call into
    `evaluate_node` (smoke, rollouts, the two Lean passes, records), because they share a staged
    harness and a workspace nonce and splitting them would mean re-deriving both. So `step`
    stops at a ROUND boundary reliably, and at a phase boundary only up to `VALIDATED`. The help
    text says so rather than promising more.
    """
    cfg = _cfg(a)
    api = cfg.rollout.resolve_api_base(a.api_base)
    rc = loop.advance(cfg, api_base=api, one_phase=True)
    print()
    print(loop.status(cfg))
    return rc


def cmd_show(a) -> int:
    cfg = _cfg(a)
    mem = memory.scan(cfg)
    node = mem.get(a.node)
    if not node.eval_jsonl.is_file():
        raise HevoError(f"{node.name} has no evaluation record at {node.eval_jsonl}")
    for rec in iter_jsonl(node.eval_jsonl):
        if rec.get("uuid") == a.uuid:
            print(report.render_instance(rec))
            return 0
    raise HevoError(f"{a.uuid!r} is not in {node.eval_jsonl}")


def cmd_report(a) -> int:
    """Regenerate a node's summary, report and trajectories from its stored records.

    Derived views only -- it never touches `eval.jsonl`, `STATUS.txt` or `fitness.json`, which
    are the evidence a decision was made from.
    """
    cfg = _cfg(a)
    mem = memory.scan(cfg)
    targets = [mem.get(a.node)] if a.node else [n for n in mem.all()
                                                if n.eval_jsonl.is_file()]
    for node in targets:
        records = list(iter_jsonl(node.eval_jsonl))
        if not records:
            continue
        fit = fitness.score_records(cfg, records)
        summary = report.summarise(cfg, node, fit)
        # Both of these are set by `score_and_decide` on the live path. Omitting them here made
        # `report` DEGRADE a decided node's summary -- dropping its turn budget and its erosion
        # flags -- and that summary is what the next round's prompt reads.
        from hevo.validate import resolved_turn_budget, seed_config_output
        summary.setdefault("turns", {})["turn_budget"] = resolved_turn_budget(
            seed_config_output(cfg, node.harness_path))
        parent = mem.nodes.get(node.parent_name) if node.parent_name else None
        report.add_erosion_flags(node, summary, parent.summary() if parent else {},
                                 mem.seed.summary() if mem.seed else {})
        report.write_summary(node, summary)
        report.write_report(cfg, node, summary)
        n = report.write_trajectories(node, summary)
        print(f"  {node.name}: fitness {fit.fitness:.4f}  {fit.rung_counts}  "
              f"({n} trajectories)")
        if abs(fit.fitness - (node.fitness or fit.fitness)) > 1e-9:
            print(f"    NOTE: recomputed fitness {fit.fitness:.6f} differs from the recorded "
                  f"{node.fitness}. That means the fitness table changed since this node was "
                  f"decided; use `rescore --into <dir>` rather than trusting either number.")
    loop.refresh_views(cfg, mem)
    return 0


def cmd_regrade(a) -> int:
    cfg = _cfg(a)
    api = cfg.rollout.resolve_api_base(a.api_base) if a.from_rollouts else ""
    return loop.regrade_round(cfg, a.round, from_rollouts=a.from_rollouts, api_base=api)


def cmd_rescore(a) -> int:
    cfg = _cfg(a)
    return loop.rescore(cfg, into=Path(a.into))


def cmd_verify(a) -> int:
    """CAN THIS MACHINE RUN THE LOOP RIGHT NOW? One command, one table, a remedy per line.

    Deliberately does NOT stop at the first problem: when porting to a new cluster you want the
    whole list. Every check here is a way the loop fails LATE -- `apptainer` missing kills
    problem 1 of 300, an unbuilt host Mathlib kills the re-grade AFTER the arm, a missing
    `lean_interact` makes the round INVALID with the GPU already spent.
    """
    from hevo import readiness
    cfg = _cfg(a)
    print(f"READINESS  {cfg.source}\n")
    rep = readiness.check(cfg, api_base=a.api_base, deep=not a.quick)
    print(rep.render())
    if (cfg.paths.memory_root / memory.CONFIG_SNAPSHOT).is_file():
        print()
        try:
            loop.preflight(cfg)
            mem = memory.scan(cfg)
            print(f"  OK    memory                    {len(mem.nodes)} node(s), "
                  f"integrity and config snapshot verified")
        except HevoError as e:
            print(f"  FAIL  memory                    {str(e)[:200]}")
            return 2
    return 0 if rep.ready else 2


def cmd_controls(a) -> int:
    cfg = _cfg(a)
    return controls_mod.run_controls(cfg, limit=a.limit)


def cmd_noise_probe(a) -> int:
    cfg = _cfg(a)
    api = cfg.rollout.resolve_api_base(a.api_base)
    return controls_mod.noise_probe(cfg, api_base=api)


def cmd_watch(a) -> int:
    """One screen of "is this run going wrong". Read-only; safe to run against a live loop.

    Everything here is a way the loop can produce a large number without producing a better
    harness. The loop already RECORDS each of them; this puts them on one screen so nobody has
    to go looking.
    """
    cfg = _cfg(a)
    mem = memory.scan(cfg)
    log = report.load_log(mem)
    rounds = roundstate.all_rounds(mem.rounds_dir)
    alarms: list[str] = []

    print(render.fitness_trajectory(mem))
    print(render.table(mem))

    nxt = loop.next_round(cfg, mem)
    inflight = [r for r in rounds if not r.done]
    print("PHASE")
    for r in sorted(rounds, key=lambda r: r.round)[-4:]:
        print(f"  {r.describe()}")
    if inflight:
        print(f"  in flight: round {inflight[0].round} at {inflight[0].phase}")
    elif nxt is not None:
        print(f"  next: round {nxt}")
    else:
        print("  all rounds complete")

    print()
    print("WATCHLIST")
    for node in mem.all():
        s = node.summary()
        if not s:
            continue
        for f in s.get("erosion_flags") or []:
            alarms.append(f"{node.name}: EROSION -- {f}")
        if s.get("n_shared_answers"):
            alarms.append(f"{node.name}: {s['n_shared_answers']} answer(s) shared across "
                          f"instances -- harness scaffolding graded as the answer")
        if s.get("n_trivial_statements"):
            alarms.append(f"{node.name}: {s['n_trivial_statements']} statement(s) closed by the "
                          f"solver tactics alone")
        if s.get("n_disqualified"):
            alarms.append(f"{node.name}: {s['n_disqualified']} instance(s) DISQUALIFIED "
                          f"(axiom gate / forbidden construct)")
        if not s.get("valid", True):
            alarms.append(f"{node.name}: INVALID -- {'; '.join(s.get('invalid_reasons') or [])}")
        tb = (s.get("turns") or {}).get("turn_budget")
        seed_tb = ((mem.seed.summary() or {}).get("turns") or {}).get("turn_budget") \
            if mem.seed else None
        if tb and seed_tb and tb > seed_tb:
            alarms.append(f"{node.name}: turn budget {seed_tb} -> {tb}; cost "
                          f"{(s.get('turns') or {}).get('total_agent_hours')} agent-hours, "
                          f"fitness/agent-hour "
                          f"{(s.get('turns') or {}).get('fitness_per_agent_hour')}")
    for e in log:
        if e.get("status") == "ACCEPT" and e.get("confidence") in ("within_noise",
                                                                   "likely_loss",
                                                                   "clear_loss"):
            alarms.append(f"round {e.get('round')}: ACCEPTED on a delta the paired test calls "
                          f"{e.get('confidence')} ({e.get('delta_vs_parent')}) -- the bar has "
                          f"ratcheted on noise")
        if e.get("override_checks"):
            alarms.append(f"round {e.get('round')}: mutator waived {e['override_checks']}")
    for r in rounds:
        if r.phase in ("SMOKE_FAILED", "MUTATION_FAILED", "INVALID"):
            alarms.append(f"round {r.round}: {r.phase} -- "
                          f"{(r.errors or ['(no detail)'])[-1][:160]}")
        if any("gold" in n.lower() for n in (r.notes or [])):
            alarms.append(f"round {r.round}: the mutator session referenced the GOLD path")

    if alarms:
        for a_ in alarms:
            print(f"  !! {a_}")
    else:
        print("  nothing flagged")
    controls = cfg.paths.memory_root / "task_set" / "semantic_controls.json"
    c = read_json(controls, None) if controls.is_file() else None
    print()
    if c:
        print(f"CEILING  achievable max fitness on this task set "
              f"{c.get('achievable_max_fitness')}  "
              f"(false-equivalence rate {c.get('false_equivalence_rate')})")
    else:
        print("CEILING  unmeasured -- `evolve.py controls` has not run")
    return 1 if alarms else 0


def cmd_confirm(a) -> int:
    """One extra arm on the best node, so the run's headline number has an interval.

    Without it, the frontier's fitness is the maximum of R+1 noisy draws and is biased upward by
    construction -- and a run in which no mutation helped at all still reports a monotone curve
    and a gain of roughly +11%.
    """
    cfg = _cfg(a)
    api = cfg.rollout.resolve_api_base(a.api_base)
    mem = memory.scan(cfg)
    target = a.node or (mem.best_node().name if mem.best_node() else None)
    if not target:
        raise HevoError("nothing has been scored yet, so there is no frontier to confirm.")
    print(f"[evolve] confirming {target} with one additional arm")
    return controls_mod.noise_probe(cfg, api_base=api, node_name=target)


def cmd_validate(a) -> int:
    """Validate a candidate harness by hand, without touching the memory tree.

    Useful for iterating on a harness change outside the loop: it runs exactly the checks a
    real round would run, and writes nothing.
    """
    import json

    from hevo import validate as V
    from hevo.io_utils import unified_diff

    cfg = _cfg(a)
    mem = memory.scan(cfg)
    if mem.seed is None:
        raise HevoError("no seed node; run `evolve.py init` first")
    parent = mem.get(a.parent) if a.parent else mem.seed
    child = Path(a.harness)
    if not child.is_file():
        raise HevoError(f"no such harness: {child}")
    mutation = json.loads(Path(a.mutation).read_text()) if a.mutation else None
    diff = unified_diff(parent.harness_path.read_text(errors="replace"),
                        child.read_text(errors="replace"),
                        old_name=f"a/{parent.name}/harness.py", new_name="b/candidate.py")
    res = V.validate_child(
        cfg, child_harness=child, seed_harness=mem.seed.harness_path,
        parent_harness=parent.harness_path, diff_text=diff,
        gold=dataset.gold_by_uuid(cfg), mutation=mutation,
        existing_harness_shas={n.name: n.harness_sha for n in mem.all()},
        recent_axes=[], recent_kinds=[],
        seed_config_output=V.seed_config_output(cfg, mem.seed.harness_path))
    print(res.report())
    if mutation is None:
        print("\n(no --mutation given, so the mutation.json contract was checked as absent)")
    return 0 if res.ok else 1


def cmd_prompt(a) -> int:
    """Render the round prompt without running the mutator. For inspecting or editing it."""
    from hevo import prompt_round, selection
    cfg = _cfg(a)
    mem = loop.preflight(cfg)
    log = report.load_log(mem)
    stag = roundstate.stagnation(roundstate.all_rounds(mem.rounds_dir))
    sel = selection.select(cfg, mem, round_no=a.round, stagnation=stag, round_history=log)
    child_dir = sel.parent.path / memory.node_dir_name(sel.parent.depth + 1, a.round)
    print(prompt_round.render_prompt(cfg, mem, round_no=a.round, sel=sel,
                                     child_dir=child_dir, log=log))
    return 0


# ===========================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="path to config.yaml (default: beside this script)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("init", help="build the memory root, task set and seed node")
    p.add_argument("--force", action="store_true",
                   help="rebuild the frozen task set and config snapshot (destroys "
                        "comparability with any node already in the tree)")
    p.set_defaults(fn=cmd_init)

    sub.add_parser("status", help="the tree, the trajectory and the next command"
                   ).set_defaults(fn=cmd_status)
    sub.add_parser("tree", help="the memory tree").set_defaults(fn=cmd_tree)
    p = sub.add_parser("verify", help="CAN THIS MACHINE RUN THE LOOP? binaries, mounts, the "
                                      "host Lean canary, the REPL, the mutator CLI, the "
                                      "endpoint, disk. Run this first.")
    p.add_argument("--api-base")
    p.add_argument("--quick", action="store_true",
                   help="skip the host Lean canary (which compiles `import Mathlib`)")
    p.set_defaults(fn=cmd_verify)

    p = sub.add_parser("run", help="drive rounds")
    p.add_argument("--round", type=int, help="a single round; default: every remaining one")
    p.add_argument("--api-base", help="vLLM endpoint; default from config / handoff file")
    p.add_argument("--max-rounds", type=int, help="stop after this many rounds")
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("step", help="advance the current round and stop before the next one "
                                    "(phase-granular up to VALIDATED; the evaluation phases "
                                    "run as one unit)")
    p.add_argument("--api-base")
    p.set_defaults(fn=cmd_step)

    p = sub.add_parser("show", help="print one evaluation record in full")
    p.add_argument("node"); p.add_argument("uuid")
    p.set_defaults(fn=cmd_show)

    p = sub.add_parser("report", help="regenerate summaries, reports and trajectories")
    p.add_argument("node", nargs="?")
    p.set_defaults(fn=cmd_report)

    p = sub.add_parser("regrade", help="re-run a round's grading passes and re-decide "
                                       "(for an INVALID round; costs Lean time, no GPU)")
    p.add_argument("--round", type=int, required=True)
    p.add_argument("--from-rollouts", action="store_true",
                   help="also resume the rollouts and re-grade the arm. Needed when the round "
                        "was INVALID for ungraded instances rather than for unsettled Lean "
                        "verdicts; requires --api-base.")
    p.add_argument("--api-base")
    p.set_defaults(fn=cmd_regrade)

    p = sub.add_parser("rescore", help="re-derive every fitness under the current table")
    p.add_argument("--into", required=True, help="output directory; the tree is not modified")
    p.set_defaults(fn=cmd_rescore)

    p = sub.add_parser("controls", help="zero-GPU metric sanity checks (run these first)")
    p.add_argument("--limit", type=int, default=0, help="only the first N problems")
    p.set_defaults(fn=cmd_controls)

    p = sub.add_parser("noise-probe", help="re-evaluate the seed to measure sigma (~1 arm)")
    p.add_argument("--api-base")
    p.set_defaults(fn=cmd_noise_probe)

    sub.add_parser("watch", help="one screen of 'is this run going wrong' -- erosion flags, "
                                 "shared answers, trivial statements, noise-accepts, failed "
                                 "rounds, budget drift. Read-only."
                   ).set_defaults(fn=cmd_watch)

    p = sub.add_parser("confirm", help="one extra arm on the best node, for a real interval "
                                      "on the run's headline number")
    p.add_argument("--api-base")
    p.add_argument("--node", help="default: the best node in memory")
    p.set_defaults(fn=cmd_confirm)

    p = sub.add_parser("validate", help="validate a candidate harness by hand")
    p.add_argument("harness"); p.add_argument("--parent"); p.add_argument("--mutation")
    p.set_defaults(fn=cmd_validate)

    p = sub.add_parser("prompt", help="render a round's mutator prompt without running it")
    p.add_argument("--round", type=int, required=True)
    p.set_defaults(fn=cmd_prompt)

    a = ap.parse_args()
    try:
        return a.fn(a)
    except HevoError as e:
        print(f"\nERROR: {e}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\ninterrupted; all state is on disk — re-run to continue", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
