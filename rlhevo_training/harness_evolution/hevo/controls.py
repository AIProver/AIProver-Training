#!/usr/bin/env python3
"""Two zero-GPU control experiments, and one GPU noise probe.

RUN THE CONTROLS BEFORE SPENDING ANY GPU TIME. They cost one Mathlib load and some Lean REPL
time, and they answer two questions that otherwise stay unknown for the whole run:

  CEILING CONTROL   score `generated := gold` on every problem. Every instance SHOULD come back
                    equivalent, i.e. reach rung `solved`; one that cannot is capped at
                    `compiles` for every possible harness. Any that does not is broken for EVERY
                    possible harness -- the gold has no extractable declaration, or does not
                    elaborate in the comparison context, or the extraction helpers mangle it --
                    and it silently caps the achievable fitness. Given the documented fragility
                    of `split_lean`, `merge_contexts` and `clean_last_theorem_string`, assuming
                    this is 300/300 is exactly the kind of assumption that makes a whole run
                    uninterpretable.

  NEGATIVE CONTROL  score `generated := the gold of a DIFFERENT problem`. This measures the
                    FALSE-equivalence rate of the exact predicate that `incomplete_faithful`
                    and `solved` rest on,
                    on this corpus, rather than assuming it is zero. If unrelated statements are
                    scored equivalent at any appreciable rate, the faithful band is noise and
                    the whole ladder collapses.

  NOISE PROBE       re-evaluate the SEED on the same 300 problems and compare per-instance. The
                    seed's single noisy number is the bar used for every round and the
                    denominator of every reported delta, and `accept_margin` is supposed to be
                    chosen from sigma. Measuring sigma costs one arm; guessing it costs the
                    interpretation of the entire run. Under a pure null the expected number of
                    new running maxima in 16 draws is H(16)-1 = 2.4, so with `accept_margin: 0`
                    a run in which nothing ever helps still reports two or three "improvements"
                    and a monotone fitness curve.
"""
from __future__ import annotations

import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

from . import dataset, evaluate, fitness, memory, provenance, regrade
from .config import Config
from .io_utils import HevoError, iter_jsonl, read_jsonl, write_json, write_jsonl
from .memory import Node


def _null_accepts(rounds: int) -> float:
    """Expected number of new running maxima in `rounds`+1 iid draws = H(n) - 1.

    i.e. how many ACCEPTs a run reports when NO mutation ever helps, under `accept_margin: 0`.
    The seed counts as the first draw.
    """
    n = max(rounds + 1, 1)
    return sum(1.0 / k for k in range(1, n + 1)) - 1.0


def _synthetic_rollouts(pairs: list[tuple[str, str]]) -> list[dict]:
    """A rollouts file in the shape `grade_semantic_equivalence.py` consumes.

    `exit_ok: True` is asserted rather than measured: the gold is known-good Lean, and the
    grader skips any row whose `type_correctness.exit_ok` is False. This file exists only to
    drive the equivalence comparison, so nothing here is a verdict about a harness.
    """
    return [{"uuid": uid,
             "problem": "", "domain": None, "n_rollouts": 1,
             "rollouts": [{"rollout": 1, "solution_lean": text, "host_graded": True,
                           "type_correctness": {"exit_ok": True, "compiles": True},
                           "semantic_equivalence": {"status": "pending"},
                           "faithful": "not_evaluated"}]}
            for uid, text in pairs]


def _score_pairs(cfg: Config, out_path: Path, pairs: list[tuple[str, str]],
                 label: str) -> dict:
    write_jsonl(out_path, _synthetic_rollouts(pairs))
    cmd = [sys.executable, str(cfg.paths.semantic_grader),
           "--rollouts", str(out_path), "--dataset", str(dataset.gold_path(cfg))]
    if cfg.paths.mathlib_root:
        cmd += ["--mathlib-root", str(cfg.paths.mathlib_root)]
    cmd += ["--timeout", str(cfg.rollout.triviality_timeout),
            "--env-timeout", str(cfg.rollout.triviality_env_timeout)]
    print(f"[controls] {label}: scoring {len(pairs)} pair(s) ...", flush=True)
    try:
        rc = subprocess.run(cmd, timeout=cfg.rollout.triviality_env_timeout
                            + cfg.rollout.triviality_timeout * max(len(pairs), 1)).returncode
    except subprocess.TimeoutExpired:
        print(f"[controls] {label}: TIMED OUT; partial verdicts were flushed by the grader",
              flush=True)
        rc = 124

    tally = {"n": 0, "equivalent": 0, "beq_plus": 0, "beql": 0, "untrustworthy": 0,
             "fail": 0, "unscorable": 0, "unknown": 0, "rc": rc}
    broken: list[dict] = []
    for row in iter_jsonl(out_path):
        for rl in row.get("rollouts") or []:
            tally["n"] += 1
            status, equiv, reason = fitness.classify_semantic(
                cfg, rl, elaborates=True, wrote_answer=True)
            cert = rl.get("semantic_equivalence") or {}
            tally["beq_plus"] += bool(cert.get("beq_plus"))
            tally["beql"] += bool(cert.get("beql"))
            if cert.get("beq_plus") and not cert.get("beq_plus_trustworthy"):
                tally["untrustworthy"] += 1
            if status == fitness.SEM_PASS:
                tally["equivalent"] += 1
            elif status == fitness.SEM_FAIL:
                tally["fail"] += 1
                broken.append({"uuid": row.get("uuid"), "status": status, "reason": reason})
            elif status == fitness.SEM_UNSCORABLE:
                tally["unscorable"] += 1
                broken.append({"uuid": row.get("uuid"), "status": status, "reason": reason})
            else:
                tally["unknown"] += 1
                broken.append({"uuid": row.get("uuid"), "status": status, "reason": reason})
    tally["problem_instances"] = broken[:40]
    return tally


def run_controls(cfg: Config, *, limit: int = 0) -> int:
    gold = dataset.gold_by_uuid(cfg)
    if not gold:
        raise HevoError(f"no gold at {dataset.gold_path(cfg)}; run `init` first")
    uids = sorted(gold)
    if limit:
        uids = uids[:limit]
    out_dir = cfg.paths.memory_root / "task_set"
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- ceiling: generated := gold -----------------------------------------
    ceiling = _score_pairs(cfg, out_dir / "_control_ceiling.jsonl",
                           [(u, gold[u]) for u in uids], "CEILING (generated := gold)")

    # --- negative: generated := another problem's gold ------------------------
    # A fixed derangement, so no instance is paired with itself and the result is reproducible.
    rng = random.Random(f"{cfg.task_set.seed}:negative_control")
    shuffled = uids[:]
    rng.shuffle(shuffled)
    for i, u in enumerate(uids):
        if shuffled[i] == u:
            j = (i + 1) % len(uids)
            shuffled[i], shuffled[j] = shuffled[j], shuffled[i]
    negative = _score_pairs(cfg, out_dir / "_control_negative.jsonl",
                            [(u, gold[shuffled[i]]) for i, u in enumerate(uids)],
                            "NEGATIVE (generated := another problem's gold)")

    n = max(ceiling["n"], 1)
    reachable = ceiling["equivalent"]

    # A DEAD REPL IS NOT A CEILING. `generated := gold` is the same text on both sides, so a run
    # in which NOTHING comes back equivalent has not measured an unreachable corpus -- it has
    # measured a broken Lean install, and reporting that as `achievable_max_fitness` would bake
    # a wrong number into the run's headline. Observed: lean_interact failing to clone its REPL
    # into a project owned by another user returned 0/12 equivalent, which this happily called a
    # ceiling of 0.3.
    if ceiling["unknown"] >= max(1, n // 2) or (n >= 4 and reachable == 0):
        raise HevoError(
            f"the ceiling control scored {reachable}/{n} gold-vs-gold pairs equivalent, with "
            f"{ceiling['unknown']} unknown. Comparing the gold against ITSELF cannot genuinely "
            f"fail at this rate -- the Lean REPL is not working. Nothing was written.\n"
            f"Check the stderr above for the REPL's own error. A common cause is a Mathlib "
            f"project owned by another user: lean_interact insists on managing "
            f"`.lake/packages/REPL` itself and cannot re-clone into a directory it does not "
            f"own. Point `paths.mathlib_root` at a project you own (the heavy olean packages "
            f"can be symlinks).")
    payload = {
        "predicate": cfg.fitness.semantic_predicate,
        "n": ceiling["n"],
        "ceiling": ceiling,
        "negative": negative,
        # The number to quote for the rest of the run.
        "reachable_instances": reachable,
        "achievable_max_fitness": round(
            (reachable * cfg.fitness.rungs["solved"]
             + (ceiling["n"] - reachable) * cfg.fitness.rungs["compiles"]) / n, 4),
        "false_equivalence_rate": round(negative["equivalent"] / max(negative["n"], 1), 4),
        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    write_json(out_dir / "semantic_controls.json", payload)

    print()
    print("=" * 78)
    print("CEILING CONTROL  (generated := gold; every instance SHOULD be equivalent)")
    print(f"  equivalent      {ceiling['equivalent']}/{ceiling['n']} "
          f"= {ceiling['equivalent'] / n:.1%}")
    print(f"  scored not-equivalent {ceiling['fail']}   unscorable {ceiling['unscorable']}   "
          f"unknown {ceiling['unknown']}")
    print(f"  BEq+ {ceiling['beq_plus']}   BEqL {ceiling['beql']}   "
          f"flagged untrustworthy {ceiling['untrustworthy']}")
    print(f"  => the MAXIMUM fitness any harness can reach on this task set is "
          f"{payload['achievable_max_fitness']}")
    if ceiling["equivalent"] < ceiling["n"]:
        print(f"  => {ceiling['n'] - ceiling['equivalent']} instance(s) are unreachable for "
              f"EVERY harness. They are dead weight in the denominator, identical for every "
              f"node, so comparisons stay fair -- but do not read the shortfall as a harness "
              f"failure. First few: "
              f"{[b['uuid'] for b in ceiling['problem_instances'][:5]]}")
    print()
    print("NEGATIVE CONTROL  (generated := a DIFFERENT problem's gold; none should be equivalent)")
    print(f"  false equivalences {negative['equivalent']}/{negative['n']} "
          f"= {payload['false_equivalence_rate']:.1%}")
    if negative["equivalent"]:
        print("  => the predicate accepts unrelated statements at this rate. Rungs 4 and 5 "
              "rest on it, so a non-trivial rate here means the faithful band is partly "
              "noise. Consider `fitness.semantic_predicate: beql`.")
        print(f"     e.g. {[b['uuid'] for b in negative['problem_instances'][:5]]}")
    print("=" * 78)
    print(f"written to {out_dir / 'semantic_controls.json'}")
    return 0


# ===========================================================================
# NOISE PROBE
# ===========================================================================
def _probe_node(cfg: Config, name: str = "noise_probe") -> Node:
    """A node-shaped scratch directory OUTSIDE the tree.

    Its name does not match `NODE_DIR_RE`, so `memory.scan()` ignores it and the probe can
    never be selected as a parent or enter the accept bar.
    """
    path = cfg.paths.memory_root / name
    (path / "eval").mkdir(parents=True, exist_ok=True)
    return Node(name=name, path=path, root=cfg.paths.memory_root, depth=0,
                round=0, parent_name=None, status=memory.PENDING, fitness=None)


def noise_probe(cfg: Config, *, api_base: str, node_name: str | None = None) -> int:
    """Re-evaluate a harness that has ALREADY been evaluated, and report the paired difference.

    Two uses, one mechanism:

      no `node_name`  -- re-evaluate the SEED. Measures sigma on this exact task set, which is
                         what `accept_margin` and `selection.sigma` should be chosen from.
      `node_name` set -- re-evaluate the FRONTIER. This is the CONFIRMATION ARM, and it is the
                         difference between a result and a story. Under a pure null the loop
                         produces ~2.4 accepts, a monotone fitness curve, and a reported gain of
                         about +11% relative to the seed; roughly 93% of runs in which nothing
                         whatsoever worked look exactly like a success. One extra arm on the
                         final node gives a second independent measurement of it, so the
                         reported gain can be stated with an interval instead of asserted.
    """
    mem = memory.scan(cfg)
    if node_name:
        target = mem.get(node_name)
    else:
        target = mem.seed
    if target is None or not target.eval_jsonl.is_file():
        raise HevoError(f"{node_name or 'the seed'} has no evaluation to compare against; "
                        f"evaluate it first.")

    node = _probe_node(cfg, f"confirm_{target.name}" if node_name else "noise_probe")
    node.harness_path.write_text(target.harness_path.read_text(errors="replace"))
    with provenance.acquire(cfg, what="noise-probe"):
        harness = evaluate.stage_harness(cfg, node, 999)
        nonce = evaluate.make_nonce()
        ok, msg = evaluate.run_rollouts(cfg, node, api_base=api_base, harness=harness,
                                       nonce=nonce)
        print(f"[noise] {msg}")
        regrade.regrade_arm(cfg, node, tag=evaluate.workspace_tag(cfg, node, nonce=nonce))
        evaluate.run_semantic(cfg, node)
        from . import triviality
        triviality.run_pass(cfg, node)
        evaluate.build_records(cfg, node)

    a = {r["uuid"]: float((r.get("score") or {}).get("value") or 0.0)
         for r in iter_jsonl(target.eval_jsonl)}
    b = {r["uuid"]: float((r.get("score") or {}).get("value") or 0.0)
         for r in iter_jsonl(node.eval_jsonl)}
    common = sorted(set(a) & set(b))
    if len(common) < 2:
        raise HevoError("the probe produced too few comparable instances")
    diffs = [b[u] - a[u] for u in common]
    fa = sum(a[u] for u in common) / len(common)
    fb = sum(b[u] for u in common) / len(common)
    sd = statistics.stdev(diffs)
    se = sd / (len(diffs) ** 0.5)
    discordant = sum(1 for d in diffs if abs(d) > 1e-12)

    payload = {
        "target": target.name,
        "n": len(common),
        "fitness_run_1": round(fa, 6),
        "fitness_run_2": round(fb, 6),
        "observed_difference": round(fb - fa, 6),
        # THE number this whole command exists to produce.
        "sigma_paired_difference": round(se, 6),
        "discordant_instances": discordant,
        "recommended_accept_margin": round(se, 4),
        "recommended_selection_sigma": round(se / (2 ** 0.5), 4),
        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    # Confirmation of the frontier also needs the gain against the SEED, which is the number
    # the whole run reports.
    if node_name and mem.seed is not None and mem.seed.eval_jsonl.is_file():
        seed_vals = {r["uuid"]: float((r.get("score") or {}).get("value") or 0.0)
                     for r in iter_jsonl(mem.seed.eval_jsonl)}
        both = sorted(set(seed_vals) & set(a) & set(b))
        if both:
            gains = [(a[u] + b[u]) / 2 - seed_vals[u] for u in both]
            g = sum(gains) / len(gains)
            gse = statistics.stdev(gains) / (len(gains) ** 0.5) if len(gains) > 1 else 0.0
            payload["confirmed_gain_vs_seed"] = round(g, 6)
            payload["confirmed_gain_se"] = round(gse, 6)
            payload["confirmed_gain_t"] = round(g / gse, 2) if gse else None

    out_name = f"confirm_{target.name}.json" if node_name else "noise_probe.json"
    write_json(cfg.paths.memory_root / "task_set" / out_name, payload)
    print()
    print("=" * 78)
    label = f"CONFIRMATION ARM on {target.name}" if node_name else "NOISE PROBE"
    print(f"{label} over {len(common)} problems")
    print(f"  the same harness scored {fa:.4f} and then {fb:.4f} "
          f"(difference {fb - fa:+.4f})")
    print(f"  {discordant} problem(s) changed rung between the two runs")
    print(f"  sigma of the PAIRED difference: {se:.4f}")
    print()
    print(f"  => set `fitness.accept_margin: {se:.3f}` for a ~1-sigma bar "
          f"(currently {cfg.fitness.accept_margin})")
    print(f"  => set `selection.sigma: {se / (2 ** 0.5):.3f}` "
          f"(currently {cfg.selection.sigma})")
    if payload.get("confirmed_gain_vs_seed") is not None:
        print()
        print(f"  CONFIRMED GAIN vs the seed, averaged over both measurements of this node:")
        print(f"    {payload['confirmed_gain_vs_seed']:+.4f} "
              f"+/- {payload['confirmed_gain_se']:.4f}  (t = {payload['confirmed_gain_t']})")
        print(f"  THIS is the run's result. The frontier's single-measurement fitness is an "
              f"upper bound:")
        print(f"  it was selected for being the maximum of {cfg.rounds + 1} noisy draws, so it "
              f"is biased upward by")
        print(f"  construction -- roughly 1.8 sigma for a run of this length.")
    else:
        print(f"  With margin 0 over {cfg.rounds} rounds, ~{_null_accepts(cfg.rounds):.1f} "
              f"accepts are expected from noise alone even if no mutation ever helps.")
    print("=" * 78)
    return 0
