#!/usr/bin/env python3
"""The outer loop: one round at a time, every phase re-entrant, all state on disk.

    select -> mutate -> validate -> smoke -> rollouts+regrade -> semantic -> score -> decide

Nothing daemonises. A round is a ~2-hour multi-host process -- the mutation needs the
internet, the rollouts need GPUs and an apptainer runtime, the semantic pass needs a
Mathlib-loaded Lean REPL -- and SLURM will wall a job mid-way. So the phase is a fact in
`rounds/round_NN.json` rather than a program counter, and `evolve.py step` can be run by a
different process on a different machine than the one that ran the previous phase.

FOUR INVARIANTS THIS FILE ENFORCES
    1. Nothing runs without the memory-root lock. Two concurrent phases would put two mutator
       sessions in one node directory, or 2x20 containers (each holding a 2-4 GB Lean LSP) on
       one node.
    2. Every command re-checks the frozen config payload, the grading-code fingerprint, the
       task set's digest and the tree's integrity BEFORE doing anything -- at round start, not
       at scoring time, so a drift costs a second rather than two GPU-hours.
    3. A round that cannot produce a comparable number ends as FAILED or INVALID, never as a
       fitness. A failed mutation costs no GPU time at all.
    4. Fitness is computed from `eval/eval.jsonl` inside the memory tree, never from the raw
       rollout record on purge-eligible scratch.
"""
from __future__ import annotations

import shutil
import time
from pathlib import Path

import yaml

from . import (dataset, evaluate, fitness, memory, mutator, prompt_round, provenance,
               regrade, render, report, roundstate, selection, triviality, validate)
from .config import Config, load_raw
from .io_utils import HevoError, iter_jsonl, read_json, sha256_file, write_json, write_text
from .memory import ACCEPT, FAILED, INVALID, REJECT, Memory, Node
from .roundstate import RoundState


# ===========================================================================
# PRE-FLIGHT
# ===========================================================================
def preflight(cfg: Config, *, need_dataset: bool = True, strict: bool = True) -> Memory:
    """Everything that must be true before any phase runs. Cheap, and always run."""
    cfg.paths.check_inputs_exist()
    snap = read_json(cfg.paths.memory_root / memory.CONFIG_SNAPSHOT, None)
    if snap is None:
        raise HevoError(f"{cfg.paths.memory_root} has no {memory.CONFIG_SNAPSHOT}. Run "
                        f"`evolve.py init` first.")
    now = cfg.frozen_payload()
    drift = {k: (snap.get("frozen", {}).get(k), now[k])
             for k in now if snap.get("frozen", {}).get(k) != now[k]}
    if drift and strict:
        raise HevoError(
            "config.yaml has drifted from the snapshot taken at `init`, in a section that "
            f"defines what a fitness NUMBER MEANS:\n  {list(drift)}\n"
            "Every node in this memory was measured under the snapshotted values, so the "
            "accept rule would now compare numbers from two different metrics. Either restore "
            "the config, start a new memory root, or use `evolve.py rescore --into <dir>` "
            "which re-derives every node's fitness under the new table.\n"
            f"  was: {snap.get('frozen')}\n  now: {now}")
    provenance.check_grading_drift(cfg, strict=strict)
    if need_dataset:
        dataset.verify(cfg, verbose=False)
    mem = memory.scan(cfg)
    provenance.verify_integrity(cfg, mem, strict=strict)
    return mem


# ===========================================================================
# INIT
# ===========================================================================
def init(cfg: Config, *, force: bool = False) -> Memory:
    """Create the memory root, freeze the task set, and install the seed as node `d00_r00`."""
    cfg.paths.check_inputs_exist()
    root = cfg.paths.memory_root
    root.mkdir(parents=True, exist_ok=True)
    (root / memory.ROUNDS_DIR).mkdir(exist_ok=True)
    cfg.paths.gold_root.mkdir(parents=True, exist_ok=True)

    if not dataset.task_set_path(cfg).is_file():
        dataset.build(cfg, force=force)
    dataset.verify(cfg)

    snap_path = root / memory.CONFIG_SNAPSHOT
    if not snap_path.is_file() or force:
        write_json(snap_path, {
            "frozen": cfg.frozen_payload(),
            "fingerprints": cfg.fingerprints(),
            "source": str(cfg.source),
            "raw": cfg.raw,
            "run_id": provenance.run_id(cfg),
            "initialised_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        })
    # The literal config text, so a later reader does not have to reconstruct the comments.
    write_text(root / "config.snapshot.yaml",
               yaml.safe_dump(load_raw(cfg.source), sort_keys=False))
    provenance.save_grading_baseline(cfg)

    mem = memory.scan(cfg)
    if mem.seed is None:
        # The seed is a frozen COPY. The live harness in git is never edited by evolution, and
        # a symlink would let a later commit silently change round 0's meaning.
        seed = memory.create_node(cfg, parent=None, round_no=0,
                                  harness_text=cfg.paths.seed_harness.read_text(
                                      errors="replace"))
        write_json(seed.mutation_path, {
            "slug": "seed",
            "axis": None, "change_kind": None, "change_scope": None,
            "mechanism": "the frozen seed harness; nothing changed",
            "hypothesis": "baseline", "target_failure": None,
            "source": str(cfg.paths.seed_harness),
            "source_sha256_16": sha256_file(cfg.paths.seed_harness),
        })
        memory.write_node_json(cfg, seed, None)
        print(f"[init] seed installed as {seed.name} "
              f"(from {cfg.paths.seed_harness}, sha {seed.harness_sha})")
        mem = memory.scan(cfg)
    refresh_views(cfg, mem)
    provenance.save_integrity(cfg, mem)
    print(f"[init] memory root: {root}")
    print(f"[init] gold (outside the memory root): {dataset.gold_path(cfg)}")
    print(f"[init] run id {provenance.run_id(cfg)}   "
          f"fingerprints {cfg.fingerprints()}")
    return mem


def refresh_views(cfg: Config, mem: Memory) -> None:
    """Regenerate the derived views. Cheap, idempotent, and run after every decision so the
    tree on disk always matches what the next mutator will be shown."""
    memory.write_index(cfg, mem)
    write_text(mem.tree_path, render.tree(mem) + "\n" + render.table(mem) + "\n"
               + render.fitness_trajectory(mem))


# ===========================================================================
# ROUND 0 -- THE SEED
# ===========================================================================
def evaluate_node(cfg: Config, st: RoundState, mem: Memory, node: Node, *,
                  api_base: str) -> RoundState:
    """The four evaluation phases, shared by round 0 and every mutation round."""
    # ---- SMOKE ----
    if roundstate.rank(st.phase) < roundstate.rank(roundstate.SMOKED):
        harness = evaluate.stage_harness(cfg, node, st.round)
        nonce = st.artifacts.get("nonce") or evaluate.make_nonce()
        st.artifacts["nonce"] = nonce
        st.artifacts["staged_harness"] = str(harness)
        st.save()
        # THE ZERO-GPU CONTROLS, before any GPU. README and DESIGN both call them mandatory and
        # nothing enforced it. Without the ceiling control the achievable maximum is ASSUMED to
        # be 1.0, which DESIGN §10 itself calls "exactly the assumption that makes a whole run
        # uninterpretable" -- and it costs no GPU to find out.
        controls_file = cfg.paths.memory_root / "task_set" / "semantic_controls.json"
        if cfg.fitness.require_controls and not controls_file.is_file():
            raise HevoError(
                f"the zero-GPU control experiments have not been run, so the achievable "
                f"fitness ceiling on this task set is unknown and every number this run "
                f"produces would be uninterpretable against it. They cost no GPU:\n"
                f"    python3 evolve.py controls\n"
                f"To proceed without them anyway, set `fitness.require_controls: false`.")
        if cfg.rollout.probe_endpoint:
            probe = provenance.probe_endpoint(api_base)
            provenance.check_endpoint_stable(cfg, probe)
            st.artifacts["endpoint"] = probe
            print(f"[loop] endpoint serving {probe['served_models']}")
        # THE HOST'S LEAN, before any GPU time. The authoritative re-grade runs here, not in the
        # container, and the grader resolves Mathlib/elan from env vars whose defaults are the
        # CONTAINER mounts -- so a misconfiguration would otherwise surface as an unhandled
        # RuntimeError AFTER the 300-container arm, identically on every re-run. One canary
        # compile, ~30s.
        ok, msg = regrade.check_host_lean(cfg)
        if not ok:
            raise HevoError(
                f"this host cannot compile Lean, so the authoritative re-grade would fail "
                f"after the arm was already spent. Checked BEFORE dispatching anything:\n"
                f"{msg[:1500]}")
        print("[loop] host Lean canary OK")
        ok, msg = evaluate.smoke(cfg, node, api_base=api_base, harness=harness, nonce=nonce)
        if not ok:
            # SMOKE_FAILED, never SMOKED: recording a failure as the phase that passed would
            # make the next run skip the smoke and start the full arm on a dead harness.
            st.fail(roundstate.SMOKE_FAILED, msg)
            if not node.is_seed:
                memory.write_status(
                    node, status=FAILED, fitness=None,
                    parent_fitness=(mem.nodes.get(node.parent_name).fitness
                                    if node.parent_name in mem.nodes else None),
                    best_at_decision=mem.best_fitness(),
                    fitness_fingerprint=cfg.fitness_fingerprint, evaluated="0/0",
                    reason=f"the smoke run failed, so the full arm was never started: "
                           f"{msg[:300]}")
                mem2 = memory.scan(cfg)
                refresh_views(cfg, mem2)
                provenance.save_integrity(cfg, mem2)
            raise HevoError(f"the smoke run failed, so the full arm was NOT started "
                            f"(this is the check that saves ~2 GPU-hours):\n{msg}\n\n"
                            f"The round is closed as SMOKE_FAILED and the node is recorded "
                            f"FAILED. If the cause was the endpoint rather than the harness, "
                            f"fix it and delete {st.path} to re-open this round.")
        st.advance(roundstate.SMOKED).note(msg)

    # ---- ROLLOUTS + THE AUTHORITATIVE RE-GRADE ----
    if roundstate.rank(st.phase) < roundstate.rank(roundstate.ROLLOUTS_DONE):
        # Read HERE, not above: these are the only two consumers, and reading them
        # unconditionally meant an entry point that skips the rollouts (`regrade`, or a resume
        # at GRADED) died on a bare KeyError if the round state predated them -- taking the
        # whole run down with a traceback instead of a sentence.
        missing = [k for k in ("staged_harness", "nonce") if k not in st.artifacts]
        if missing:
            raise HevoError(
                f"round {st.round} is at phase {st.phase} but its state is missing "
                f"{missing}, which the rollouts phase needs. That state was written by an "
                f"incompatible version or edited by hand. Delete {st.path} to restart the "
                f"round from selection.")
        harness = Path(st.artifacts["staged_harness"])
        nonce = st.artifacts["nonce"]
        attempts = int(st.artifacts.get("rollout_attempts") or 0)
        while True:
            attempts += 1
            st.artifacts["rollout_attempts"] = attempts
            st.save()
            if attempts == 1:
                ok, msg = evaluate.run_rollouts(cfg, node, api_base=api_base,
                                                harness=harness, nonce=nonce)
            else:
                ok, msg = evaluate.resume_rollouts(cfg, node, api_base=api_base,
                                                   harness=harness, nonce=nonce)
            print(f"[loop] rollouts attempt {attempts}: {msg}")
            # Regrade regardless: it is what decides whether the arm is complete, and it must
            # run before the semantic pass so a container-authored certificate is destroyed.
            stats = regrade.regrade_arm(cfg, node, tag=evaluate.workspace_tag(
                cfg, node, nonce=nonce))
            st.artifacts["regrade"] = stats
            st.save()
            missing = stats["missing"] + stats["infra"]
            frac = missing / max(cfg.task_set.size * cfg.task_set.rollouts_per_problem, 1)
            if frac <= cfg.fitness.max_incomplete_frac:
                break
            if attempts > cfg.rollout.max_rollout_retries:
                st.note(f"{missing} instance(s) still ungraded after {attempts} attempt(s); "
                        f"they will be scored 0.00 and the validity gate will decide")
                break
            print(f"[loop] {missing} instance(s) ungraded ({frac:.1%}); resuming "
                  f"(attempt {attempts + 1} of {cfg.rollout.max_rollout_retries + 1})")
        st.advance(roundstate.ROLLOUTS_DONE)

    # ---- SEMANTIC, then TRIVIALITY ----
    # Both need a Mathlib-loaded Lean REPL and both write into the same rollout record, so they
    # share a phase. Order matters: the triviality pass only asks about instances that compiled
    # and were NOT already verified equivalent, which it cannot know until the semantic verdicts
    # are in.
    if roundstate.rank(st.phase) < roundstate.rank(roundstate.GRADED):
        ok, msg = evaluate.run_semantic(cfg, node)
        st.note(msg)
        if not ok:
            print(f"[loop] the semantic pass did not exit cleanly: {msg}. Type correctness is "
                  f"already on disk; the validity gate will decide whether this round counts.")
        try:
            tstats = triviality.run_pass(cfg, node)
            st.artifacts["triviality"] = tstats
        except Exception as e:                                  # noqa: BLE001
            # Never fatal. Unknown verdicts are CREDITED at `compiles`, so a failure here does
            # not lose an honest instance -- but it does leave the rung ungated, which is
            # exactly what `fitness.max_triviality_unknown_frac` exists to catch.
            st.note(f"the triviality pass failed ({type(e).__name__}: {e}); verdicts left "
                    f"unknown and the validity gate will decide")
            print(f"[loop] triviality pass FAILED: {e}", flush=True)
        # A PATH-BASED interlock, not a mode bit. `chmod 444` was theatre: every writer of this
        # file -- `io_utils.write_text`, `runner.combine`, the semantic grader's `flush` -- uses
        # mkstemp + rename, which needs DIRECTORY write permission, not file permission. So the
        # mode bits would not have stopped a stray `runner.py combine` from wiping the verdicts,
        # which is precisely what `evaluate`'s module docstring warns about. A sentinel that
        # `run_rollouts` refuses to run past is an interlock that actually holds.
        (node.eval_dir / evaluate.GRADED_SENTINEL).write_text(
            f"graded at {time.strftime('%Y-%m-%dT%H:%M:%S')}; runner.py must not be pointed at "
            f"{node.raw_rollouts.name} again -- combine() would rebuild it from workspaces on "
            f"purge-eligible scratch and replace every verdict with 'not finished'.\n")
        st.advance(roundstate.GRADED)

    # ---- SCORE ----
    if roundstate.rank(st.phase) < roundstate.rank(roundstate.SCORED):
        evaluate.build_records(cfg, node)
        st.advance(roundstate.SCORED)
    return st


def score_and_decide(cfg: Config, st: RoundState, mem: Memory, node: Node) -> RoundState:
    """Compute fitness from the canonical record and write the decision."""
    records = list(iter_jsonl(node.eval_jsonl))
    fit = fitness.score_records(cfg, records)

    parent = mem.nodes.get(node.parent_name) if node.parent_name else None
    best = mem.best_fitness()
    write_json(node.fitness_path, {
        **fit.to_json(),
        "node": node.name,
        "parent": node.parent_name,
        "parent_fitness": parent.fitness if parent else None,
        "best_in_memory_at_decision": best,
        "accept_margin": cfg.fitness.accept_margin,
        "task_set_fingerprint": cfg.task_set_fingerprint,
        "rollout_fingerprint": cfg.rollout_fingerprint,
        "grading": provenance.grading_provenance(cfg),
        "endpoint": st.artifacts.get("endpoint"),
        "rollout_attempts": st.artifacts.get("rollout_attempts"),
        "scored_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    })

    summary = report.summarise(cfg, node, fit)
    # The budget the harness actually resolved to, read from its own `config` mode. Recorded
    # per node because it is part of the search space: a gain bought with compute must be
    # attributable to the compute.
    from .validate import resolved_turn_budget, seed_config_output as _cfg_out
    summary.setdefault("turns", {})["turn_budget"] = resolved_turn_budget(
        _cfg_out(cfg, node.harness_path))
    # THE EROSION TRIPWIRE. This call is what makes `rungs.compiles` safe at its configured
    # value -- half of that justification is "any node that buys fitness by weakening
    # statements is flagged", and the function had no callers at all, so the flag never fired
    # and the rung had neither of its two documented guards.
    report.add_erosion_flags(node, summary, parent.summary() if parent else {},
                             mem.seed.summary() if mem.seed else {})
    if summary.get("erosion_flags"):
        print(f"[loop] EROSION SUSPECT on {node.name}:")
        for f in summary["erosion_flags"]:
            print(f"         - {f}")
    report.write_summary(node, summary)
    report.write_report(cfg, node, summary)
    n_traj = report.write_trajectories(node, summary)
    print(f"[loop] {node.name}: fitness {fit.fitness:.4f}  "
          f"rungs {fit.rung_counts}  ({n_traj} trajectories rendered)")

    if not fit.valid:
        # The arm RAN -- it is all on disk -- but the measurement failed its gates, so there is
        # no comparable number. The round is closed rather than silently scored, and the
        # recovery is to re-run the grading passes (cheap, no GPU) rather than the whole round.
        status, reason = INVALID, " | ".join(fit.invalid_reasons)[:400]
    elif node.is_seed:
        # The seed is accepted by definition: it is the baseline every later child is measured
        # against, and there is nothing for it to beat.
        status, reason = ACCEPT, "the seed harness is the baseline and is accepted by definition"
    else:
        bar = (best or 0.0) + cfg.fitness.accept_margin
        if fit.fitness > bar:
            status = ACCEPT
            reason = (f"{fit.fitness:.6f} > best in memory {best:.6f}"
                      + (f" + margin {cfg.fitness.accept_margin}" if cfg.fitness.accept_margin
                         else ""))
        else:
            status = REJECT
            reason = f"{fit.fitness:.6f} did not exceed the bar {bar:.6f}"
    paired = summary.get("paired_vs_parent") or {}
    if paired:
        reason += (f"; paired vs parent {paired.get('delta'):+.4f} "
                   f"(t={paired.get('t')}, {paired.get('confidence')})")

    memory.write_status(node, status=status, fitness=fit.fitness if fit.valid else None,
                        parent_fitness=parent.fitness if parent else None,
                        best_at_decision=best,
                        fitness_fingerprint=cfg.fitness_fingerprint,
                        evaluated=f"{fit.n - fit.n_incomplete}/{fit.n} problems",
                        reason=reason)
    mem = memory.scan(cfg)
    report.append_log(mem, report.log_entry(
        cfg, mem, mem.get(node.name), summary, round_no=st.round, status=status,
        best_at_decision=best, selection_reason=st.notes and st.notes[0] or "",
        stagnation=st.stagnation))
    refresh_views(cfg, mem)
    provenance.save_integrity(cfg, mem)
    if fit.valid:
        st.advance(roundstate.DECIDED, fitness=fit.fitness, status=status)
    else:
        st.status = status
        st.fail(roundstate.INVALID, reason)
    print(f"[loop] round {st.round}: {node.name} -> {status}   ({reason})")
    if not fit.valid:
        # The recommended recovery depends on WHICH gate tripped. `regrade` alone re-runs only
        # the Lean passes; an incomplete-driven INVALID comes from the rollouts and needs them
        # resumed, which `regrade` on its own deliberately skips.
        incomplete_driven = any("host-graded result" in r for r in fit.invalid_reasons)
        print(f"[loop] the rollouts are on disk and are NOT lost.")
        if incomplete_driven:
            print(f"    python3 evolve.py regrade --round {st.round} --from-rollouts "
                  f"--api-base <URL>")
            print(f"  (that gate is driven by ungraded instances, so the rollouts must resume; "
                  f"re-grading alone would reproduce the same verdict)")
        else:
            print(f"    python3 evolve.py regrade --round {st.round}")
            print(f"  (Lean time only, no GPU)")
    return st


# ===========================================================================
# A MUTATION ROUND
# ===========================================================================
def run_round(cfg: Config, round_no: int, *, api_base: str,
              one_phase: bool = False) -> RoundState:
    """Advance round `round_no` as far as it will go (or by one phase)."""
    mem = preflight(cfg)
    st = RoundState.load(mem.rounds_dir, round_no)
    st.fitness_fingerprint = cfg.fitness_fingerprint
    st.task_set_fingerprint = cfg.task_set_fingerprint

    if round_no == 0:
        return _round_zero(cfg, st, mem, api_base=api_base)

    log = report.load_log(mem)

    # ---- SELECT ----
    if roundstate.rank(st.phase) < roundstate.rank(roundstate.SELECTED):
        stag = roundstate.stagnation(roundstate.all_rounds(mem.rounds_dir))
        sel = selection.select(cfg, mem, round_no=round_no, stagnation=stag,
                               round_history=log)
        print(render.scoreboard(sel.scoreboard, mode=sel.mode, c_eff=sel.c_eff,
                                stagnation=sel.stagnation))
        print(f"[loop] parent: {sel.parent.name} — {sel.reason}")
        st.advance(roundstate.SELECTED, parent=sel.parent.name, stagnation=stag,
                   scoreboard=sel.scoreboard,
                   best_at_selection=mem.best_fitness())
        st.notes.insert(0, sel.reason)
        st.artifacts["selection_sigma"] = sel.sigma
        st.artifacts["selection_widened"] = sel.widened
        st.save()
        if one_phase:
            return st
    # Read back, never recompute: `k(v)` changes as soon as this round's child directory
    # exists, so re-deriving the selection on a re-entry could pick a different parent.
    parent = mem.get(st.parent)

    # ---- MUTATE + VALIDATE ----
    if roundstate.rank(st.phase) < roundstate.rank(roundstate.VALIDATED):
        st = _mutate_and_validate(cfg, st, mem, parent, log=log)
        if st.phase == roundstate.MUTATION_FAILED:
            return st
        mem = memory.scan(cfg)
        if one_phase:
            return st
    node = mem.get(st.child)

    # ---- EVALUATE ----
    st = evaluate_node(cfg, st, mem, node, api_base=api_base)
    if one_phase and st.phase != roundstate.SCORED:
        return st
    return score_and_decide(cfg, st, mem, node)


def _round_zero(cfg: Config, st: RoundState, mem: Memory, *, api_base: str) -> RoundState:
    seed = mem.seed
    if seed is None:
        raise HevoError("no seed node; run `evolve.py init` first")
    if roundstate.rank(st.phase) < roundstate.rank(roundstate.VALIDATED):
        # Nothing to select, nothing to mutate, nothing to validate: the seed IS the baseline.
        st.advance(roundstate.VALIDATED, parent=None, child=seed.name, slug="seed")
    node = mem.get(st.child or seed.name)
    st = evaluate_node(cfg, st, mem, node, api_base=api_base)
    return score_and_decide(cfg, st, mem, node)


def _mutate_and_validate(cfg: Config, st: RoundState, mem: Memory, parent: Node, *,
                         log: list[dict]) -> RoundState:
    """Run the mutator, validate what it produced, retry with the errors, or fail the round."""
    # Unreachable in practice -- `selection.select` raises without an ACCEPT node and an ACCEPT
    # node implies a seed -- but asserted rather than relied on: the seed is dereferenced twice
    # below, and an unguarded `None.harness_path` would kill the run with a traceback instead
    # of a sentence.
    if mem.seed is None:
        raise HevoError("the memory has no seed node, so there is nothing to validate a child "
                        "against. Run `evolve.py init`.")
    gold = dataset.gold_by_uuid(cfg)
    existing = {n.name: n.harness_sha for n in mem.all()}
    seed_cfg_out = validate.seed_config_output(cfg, mem.seed.harness_path) if mem.seed else None
    recent = sorted(log, key=lambda e: e.get("round", -1), reverse=True)
    recent_axes = [str(e.get("axis") or "").upper()[:1] for e in recent]
    recent_kinds = [str(e.get("change_kind") or "") for e in recent]

    sel = selection.Selection(parent=parent, scoreboard=st.scoreboard, mode=cfg.selection.mode,
                              c_eff=cfg.selection.c_explore, stagnation=st.stagnation,
                              sigma=float(st.artifacts.get("selection_sigma")
                                          or cfg.selection.sigma),
                              widened=bool(st.artifacts.get("selection_widened")),
                              reason=(st.notes[0] if st.notes else ""))

    # Once per round, before spending an attempt: a CLI that rejects one of our flags would
    # otherwise fail all `max_attempts` identically, and then every remaining round too.
    mutator.preflight(cfg)
    st.artifacts["mutator_cli"] = mutator.cli_version(cfg)
    st.save()

    errors = ""
    for attempt in range(1, cfg.mutator.max_attempts + 1):
        # A FRESH directory every attempt. A killed or retried session leaves a partial
        # `harness.py` and possibly no `mutation.json`; editing that on the next attempt
        # produces a chimera nobody designed, and its diff would be attributed to whichever
        # hypothesis happened to be written last.
        child = _fresh_child(cfg, mem, parent, st.round)
        # RE-SCAN before rendering. `create_node` appends to `parent.children` in memory, and
        # this loop calls it once per attempt -- so on attempt 2 the tree the prompt showed
        # listed the child twice and reported the parent's visit count one too high. The prompt
        # is the mutator's view of the search; it must not be an artefact of the retry loop.
        mem = memory.scan(cfg)
        parent = mem.get(parent.name)
        sel.parent = parent
        prompt = prompt_round.render_prompt(cfg, mem, round_no=st.round, sel=sel,
                                           child_dir=child.path, log=log, retry_errors=errors)
        run = mutator.run(cfg, prompt=prompt, child_dir=child.path,
                          log_dir=child.mutator_dir, attempt=attempt)
        st.mutation_attempts.append({"attempt": attempt, "rc": run.returncode,
                                    "slug": run.slug, "elapsed_sec": round(run.elapsed_sec),
                                    "read_gold": run.read_gold, "message": run.message})
        st.save()

        mut = mutator.load_mutation(child.path)
        # The diff is derived HERE, from the two files -- never accepted from the mutator.
        from .io_utils import unified_diff
        text = child.harness_path.read_text(errors="replace") \
            if child.harness_path.is_file() else ""
        diff = unified_diff(parent.harness_path.read_text(errors="replace"), text,
                            old_name=f"a/{parent.name}/harness.py",
                            new_name=f"b/{child.name}/harness.py")
        write_text(child.diff_path, diff)
        # Python bytecode caches are not a mutation and not a leak channel: they appear
        # precisely BECAUSE the mutator did the right thing and imported/ran the harness to
        # test it. Failing the round for them burns a 15-minute Opus attempt on a build
        # artifact, so prune them before the manifest rather than report them.
        for _pyc in list(child.path.rglob("__pycache__")):
            if _pyc.is_dir():
                shutil.rmtree(_pyc, ignore_errors=True)
        extra = sorted(k for k in provenance.node_file_manifest(child.path)
                       if k not in ("harness.py", "mutation.json", "parent.diff", "node.json")
                       and not k.startswith("mutator/") and not k.startswith("eval/")
                       and not k.endswith(".pyc") and "__pycache__" not in k)

        res = validate.validate_child(
            cfg, child_harness=child.harness_path, seed_harness=mem.seed.harness_path,
            parent_harness=parent.harness_path, diff_text=diff, gold=gold, mutation=mut,
            existing_harness_shas={k: v for k, v in existing.items() if k != child.name},
            recent_axes=recent_axes, recent_kinds=recent_kinds,
            seed_config_output=seed_cfg_out)
        if extra:
            # Only `harness.py` is staged into the container, so an extra file is not a leak
            # channel -- but it is also not part of the mutation, and it is where an
            # undeclared change would hide from the diff scan.
            res.fail(f"the child node directory contains unexpected file(s) {extra}. The "
                     f"harness must be one self-contained file -- nothing else in this "
                     f"directory is read or mounted, so a helper module or a data file would "
                     f"simply not exist inside the container. Delete scratch files, or write "
                     f"them somewhere outside the node directory.",
                     check="extra_files")
        print(res.report())
        write_text(child.mutator_dir / f"validation_attempt{attempt}.txt", res.report())

        if res.ok:
            if mut:
                write_json(child.mutation_path, mut)
            memory.write_node_json(cfg, child, parent)
            st.advance(roundstate.VALIDATED, child=child.name,
                       slug=str((mut or {}).get("slug") or ""))
            if run.read_gold:
                st.note("WARNING: the mutator session referenced the gold Lean path")
            return st

        errors = res.feedback()
        st.errors.append(f"attempt {attempt}: {errors[:800]}")
        st.save()
        print(f"[loop] validation failed on attempt {attempt} of {cfg.mutator.max_attempts}")

    # Out of attempts. The node stays in the tree as FAILED -- it is evidence about the
    # mutator, it raises the parent's visit count so the next round does not deterministically
    # re-select the same parent with the same prompt, and it costs no GPU time.
    child = memory.scan(cfg).nodes.get(_child_name(parent, st.round))
    if child is not None:
        memory.write_status(child, status=FAILED, fitness=None,
                            parent_fitness=parent.fitness, best_at_decision=mem.best_fitness(),
                            fitness_fingerprint=cfg.fitness_fingerprint, evaluated="0/0",
                            reason=f"validation failed on all {cfg.mutator.max_attempts} "
                                   f"attempt(s): {errors[:300]}")
    st.fail(roundstate.MUTATION_FAILED,
            f"no admissible child after {cfg.mutator.max_attempts} attempt(s)")
    st.status = FAILED
    st.save()
    mem = memory.scan(cfg)
    refresh_views(cfg, mem)
    provenance.save_integrity(cfg, mem)
    print(f"[loop] round {st.round}: MUTATION_FAILED — no GPU time was spent")
    return st


def _child_name(parent: Node, round_no: int) -> str:
    return memory.node_dir_name(parent.depth + 1, round_no)


def _fresh_child(cfg: Config, mem: Memory, parent: Node, round_no: int) -> Node:
    """An empty child node directory, wiped if a previous attempt left anything behind."""
    name = _child_name(parent, round_no)
    path = parent.path / name
    if path.exists():
        status, _ = memory._read_status(path / memory.STATUS)   # noqa: SLF001
        if status in memory.DECIDED:
            raise HevoError(f"{path} is already decided ({status}); refusing to overwrite "
                            f"evidence. Delete it deliberately if that is what you want.")
        shutil.rmtree(path, ignore_errors=True)
    return memory.create_node(cfg, parent=parent, round_no=round_no, harness_text="")


# ===========================================================================
# DRIVING
# ===========================================================================
def next_round(cfg: Config, mem: Memory) -> int | None:
    """The lowest round that is not finished, or None when the run is complete."""
    for r in range(0, cfg.rounds + 1):
        st = RoundState.load(mem.rounds_dir, r)
        if not st.done:
            return r
    return None


def advance(cfg: Config, *, api_base: str, one_phase: bool = False,
            max_rounds: int | None = None) -> int:
    """Drive rounds until the run is complete, one phase, or a hard stop."""
    with provenance.acquire(cfg, what="advance"):
        done = 0
        while True:
            mem = preflight(cfg)
            r = next_round(cfg, mem)
            if r is None:
                print("[loop] all rounds complete")
                return 0
            print(f"\n{'=' * 78}\n[loop] ROUND {r} of {cfg.rounds}\n{'=' * 78}")
            st = run_round(cfg, r, api_base=api_base, one_phase=one_phase)
            print(f"[loop] {st.describe()}")
            done += 1
            if one_phase or (max_rounds and done >= max_rounds):
                return 0
            if not st.done:
                # A phase declined to advance (an outstanding rollout tail, a semantic pass
                # that needs re-running). Stop rather than spin.
                print(f"[loop] round {r} is at {st.phase} and did not finish; re-run to "
                      f"continue")
                return 3


# ===========================================================================
# STATUS
# ===========================================================================
def status(cfg: Config) -> str:
    mem = memory.scan(cfg)
    out = [render.tree(mem), render.table(mem), render.fitness_trajectory(mem)]
    rounds = roundstate.all_rounds(mem.rounds_dir)
    out.append("ROUNDS")
    for st in rounds:
        out.append("  " + st.describe())
    nxt = next_round(cfg, mem)
    out.append("")
    if nxt is None:
        out.append(f"All {cfg.rounds} round(s) complete. Best: "
                   f"{mem.best_node().name if mem.best_node() else 'n/a'} at "
                   f"{mem.best_fitness()}")
    else:
        st = RoundState.load(mem.rounds_dir, nxt)
        out.append(f"NEXT: round {nxt}, phase {st.phase} -> {st.next_phase}")
        out.append(f"  python3 evolve.py run --round {nxt} --api-base <URL>")
    drift = []
    try:
        preflight(cfg, strict=False)
    except HevoError as e:
        drift.append(str(e))
    bad = provenance.verify_integrity(cfg, mem, strict=False) + \
        provenance.check_grading_drift(cfg, strict=False)
    if bad or drift:
        out.append("")
        out.append("WARNINGS")
        for b in (bad + drift)[:10]:
            out.append(f"  {b}")
    return "\n".join(out)


# ===========================================================================
# RECOVERY
# ===========================================================================
def regrade_round(cfg: Config, round_no: int, *, from_rollouts: bool = False,
                  api_base: str = "") -> int:
    """Re-run the grading passes for a round whose measurement failed its gates, and re-decide.

    An INVALID round is not a lost arm -- the 300 rollouts are on disk. What is missing is a
    trustworthy verdict, and both causes (unsettled semantic certificates, missing triviality
    checks) are fixed by re-running passes that cost Lean time and no GPU. Re-running the whole
    ROUND would also re-run the mutator and produce a different child, which is not the same
    experiment.

    So this is the one deliberate backwards move in the system, and it is an explicit operator
    command rather than something `advance()` will do on its own: it resets the phase to
    ROLLOUTS_DONE and replays GRADED -> SCORED -> DECIDED.
    """
    with provenance.acquire(cfg, what=f"regrade round {round_no}"):
        mem = preflight(cfg)
        st = RoundState.load(mem.rounds_dir, round_no)
        if st.child is None:
            raise HevoError(f"round {round_no} never produced a child ({st.phase}); there is "
                            f"nothing to regrade.")
        node = mem.get(st.child)
        if not node.raw_rollouts.is_file():
            raise HevoError(
                f"{node.raw_rollouts} is gone, so the rollouts cannot be re-graded. If "
                f"$SCRATCH was purged the arm has to be re-run: delete {st.path} and "
                f"`run --round {round_no}` again.")
        if roundstate.rank(st.phase) < roundstate.rank(roundstate.ROLLOUTS_DONE):
            raise HevoError(f"round {round_no} is only at {st.phase}; the rollouts have not "
                            f"finished, so use `run --round {round_no}` instead.")

        # WHICH gate tripped decides how far back to reset. An incomplete-driven INVALID is
        # produced by `regrade_arm`, which the ROLLOUTS_DONE reset SKIPS -- so re-grading from
        # there would reproduce the identical verdict. `--from-rollouts` resets to SMOKED so the
        # rollouts resume and the arm is re-graded; it needs an endpoint.
        target_phase = roundstate.SMOKED if from_rollouts else roundstate.ROLLOUTS_DONE
        if from_rollouts and not api_base:
            raise HevoError("`--from-rollouts` resumes the rollouts, so it needs --api-base.")
        print(f"[loop] regrading round {round_no} ({node.name}) from {target_phase}")
        # The node's verdict is about to be recomputed, so its STATUS.txt goes first: that is
        # what drops it from the accept bar (`best_fitness` reads STATUS) so it is not compared
        # against its own previous number. The integrity baseline is re-saved IMMEDIATELY,
        # before anything can fail, so a crash mid-regrade does not leave every later command
        # tripping an integrity violation on a file this command deleted deliberately.
        node.status_path.unlink(missing_ok=True)
        st.phase = target_phase
        st.status = None
        st.fitness = None
        st.save()
        provenance.save_integrity(cfg, memory.scan(cfg))

        mem = memory.scan(cfg)
        node = mem.get(st.child)
        st = evaluate_node(cfg, st, mem, node, api_base=api_base)
        return 0 if score_and_decide(cfg, st, mem, node).status in (ACCEPT, REJECT) else 3


# ===========================================================================
# RESCORE
# ===========================================================================
def rescore(cfg: Config, *, into: Path) -> int:
    """Re-derive every node's fitness under the CURRENT fitness table, into a COPY.

    Never in place. `STATUS.txt` and `fitness.json` are the evidence that decided which parents
    were selected and which children were accepted, and a rescore cannot retroactively change
    those decisions -- so overwriting them would produce a tree whose statuses and fitnesses
    disagree about what happened. The copy is the honest artefact: same evaluations, new metric,
    and the accept/reject column is recomputed as "what WOULD have been decided".
    """
    mem = memory.scan(cfg)
    into.mkdir(parents=True, exist_ok=True)
    rows = []
    running_best: float | None = None
    for node in mem.all():
        if not node.eval_jsonl.is_file():
            continue
        records = list(iter_jsonl(node.eval_jsonl))
        fit = fitness.score_records(cfg, records)
        would = (ACCEPT if (running_best is None
                            or fit.fitness > running_best + cfg.fitness.accept_margin)
                 else REJECT)
        if fit.valid and (running_best is None or fit.fitness > running_best):
            running_best = fit.fitness
        rows.append({"node": node.name, "depth": node.depth, "round": node.round,
                     "parent": node.parent_name,
                     "recorded_status": node.status, "recorded_fitness": node.fitness,
                     "rescored_fitness": round(fit.fitness, 6),
                     "would_have_been": would if fit.valid else INVALID,
                     "valid": fit.valid, "rung_counts": fit.rung_counts})
        print(f"  {node.name:10s} recorded {node.fitness}  ->  rescored "
              f"{fit.fitness:.6f}  ({would})")
    write_json(into / "rescore.json",
               {"fitness_fingerprint": cfg.fitness_fingerprint,
                "rungs": cfg.fitness.rungs,
                "semantic_predicate": cfg.fitness.semantic_predicate,
                "accept_margin": cfg.fitness.accept_margin,
                "nodes": rows})
    print(f"[rescore] wrote {into / 'rescore.json'} for {len(rows)} node(s). The memory tree "
          f"was NOT modified.")
    return 0
