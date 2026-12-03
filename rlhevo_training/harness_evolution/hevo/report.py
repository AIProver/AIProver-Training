#!/usr/bin/env python3
"""Turn a node's 300 evaluation records into something a mutator can act on.

Three artefacts, and the reason each exists:

  eval_summary.json   machine-readable aggregates. Everything the round prompt and the
                      evolution log read comes from here, so the numbers a human sees and the
                      numbers the mutator sees cannot diverge.
  eval_report.md      the digest. 300 records with full trajectories is tens of megabytes; no
                      mutator will read them, and proposing from aggregates alone is the most
                      common cause of a useless candidate. So this file leads with the rung
                      HISTOGRAM IN COUNTS, follows with the failure taxonomies, and ends with
                      a curated list of uuids to go deep on.
  trajectories/*.md   those curated instances, pre-rendered. A mutator with Read but no cheap
                      way to slice a 40 MB jsonl will otherwise skim three trajectories and
                      guess.

WHY THE HISTOGRAM LEADS AND THE SCALAR DOES NOT
    At the measured base rates roughly nine-tenths of the corpus sits in the bottom three
    rungs and contributes about a fifth of the fitness. Eliminating the entire 21%
    "wrote nothing" failure -- the largest known failure mode -- moves ~63 instances from rung
    0 to rung 1 and changes fitness by ~+0.004, which is inside the noise: the round would be
    recorded REJECT. Only the histogram shows that the mechanism worked. So the histogram is
    the primary feedback signal and the scalar is only the accept rule.
"""
from __future__ import annotations

import math
import statistics
from collections import Counter
from pathlib import Path

from . import conversation
from .config import RUNG_NAMES, Config
from .fitness import (COMPILES, INCOMPLETE, INCOMPLETE_FAITHFUL, NO_ANSWER,
                      NO_ELABORATE, SOLVED, FitnessResult, erosion_flags,
                      verdict_confidence)
from .io_utils import iter_jsonl, read_json, write_json, write_text
from .memory import Memory, Node

TOP_N = 8
PER_BUCKET = 3      # curated instances per bucket; more is a wall of paths, not evidence


def _top(counter: Counter, n: int = TOP_N) -> list[tuple[str, int]]:
    return counter.most_common(n)


def _median(xs: list[float]) -> float | None:
    return round(statistics.median(xs), 1) if xs else None


# ===========================================================================
# SUMMARY
# ===========================================================================
def summarise(cfg: Config, node: Node, fit: FitnessResult) -> dict:
    """Aggregate a node's records. Streams the file: it is tens of megabytes."""
    stop = Counter(); rejected = Counter(); errors = Counter(); tools = Counter()
    primary = Counter(); direction = Counter(); sem_status = Counter()
    dq = Counter(); domains_fit: dict[str, list[float]] = {}
    turns: list[float] = []; elapsed: list[float] = []; chars: list[float] = []
    signals: dict[str, list[float]] = {}
    n_wrote = n_write_tool = n_timeout = n_retrieval = 0
    per_instance: dict[str, float] = {}
    interesting: dict[str, list[dict]] = {k: [] for k in
                                          ("solved", "incomplete_faithful", "compiles",
                                           "modal_failure", "no_answer", "disqualified")}

    for rec in iter_jsonl(node.eval_jsonl):
        uid = rec["uuid"]
        rung = (rec.get("score") or {}).get("rung")
        val = float((rec.get("score") or {}).get("value") or 0.0)
        per_instance[uid] = val
        domains_fit.setdefault(rec.get("domain") or "unknown", []).append(val)

        tc = rec.get("type_correctness") or {}
        sc = rec.get("semantic_correctness") or {}
        tr = rec.get("trajectory") or {}
        dg = rec.get("diagnosis") or {}

        if tr.get("stop_reason"):
            stop[str(tr["stop_reason"])] += 1
        else:
            stop["(ended on its own terms)"] += 1
        if tc.get("rejected_because"):
            rejected[str(tc["rejected_because"])] += 1
        if dg.get("first_compiler_error"):
            # Whitespace-collapsed so a multi-line Lean error is one legible bucket key, and so
            # two occurrences that differ only in indentation cluster together.
            errors[" ".join(str(dg["first_compiler_error"]).split())[:140]] += 1
        for k, v in (tr.get("tool_calls") or {}).items():
            tools[k] += int(v)
        primary[str(dg.get("primary_failure") or "unknown")] += 1
        sem_status[str(sc.get("status") or "absent")] += 1
        # Only from a REAL verdict. A skipped or errored certificate can still carry a stale
        # `direction_failure`, and counting those makes the total exceed the number of
        # instances that were actually compared -- which reads as a data error.
        if sc.get("status") in ("pass", "fail") and sc.get("direction_failure"):
            direction[str(sc["direction_failure"])] += 1
        if tc.get("disqualified_because"):
            dq[str(tc["disqualified_because"])[:120]] += 1

        if tr.get("n_entries"):
            turns.append(float(tr["n_entries"]))
        if tr.get("elapsed_sec"):
            elapsed.append(float(tr["elapsed_sec"]))
        if (rec.get("output") or {}).get("written"):
            n_wrote += 1
            chars.append(float((rec.get("output") or {}).get("chars") or 0))
        if tr.get("wrote_a_file"):
            n_write_tool += 1
        if tc.get("timed_out"):
            n_timeout += 1
        for k, v in (rec.get("statement_signals") or {}).items():
            if isinstance(v, (int, float)):
                signals.setdefault(k, []).append(float(v))
        if _looks_like_retrieval(rec):
            n_retrieval += 1

        _collect_interesting(interesting, rec, rung)

    # Round-robin by domain before truncating. Records arrive sorted by domain, so a plain
    # head() gave five successes all from `algebraic_structures` -- which tells a mutator
    # nothing about the other two thirds of the corpus.
    for k, rows in interesting.items():
        by_dom: dict[str, list[dict]] = {}
        for r in rows:
            by_dom.setdefault(r.get("domain") or "?", []).append(r)
        mixed: list[dict] = []
        while len(mixed) < PER_BUCKET and any(by_dom.values()):
            for d in sorted(by_dom):
                if by_dom[d] and len(mixed) < PER_BUCKET:
                    mixed.append(by_dom[d].pop(0))
        interesting[k] = mixed
    modal = primary.most_common(1)[0][0] if primary else None

    # Paired comparison against the parent, on the SAME 300 problems. Free -- both nodes
    # scored the identical task set -- and it is the only honest read on a delta at n=300.
    paired = paired_vs(cfg, node, per_instance)

    return {
        "node": node.name,
        "fitness": round(fit.fitness, 6),
        "fitness_by_domain": {d: round(sum(v) / len(v), 6)
                              for d, v in sorted(domains_fit.items())},
        **fit.to_json(),
        "paired_vs_parent": paired,
        "counts": {
            "wrote_an_answer": n_wrote,
            "called_a_write_tool": n_write_tool,
            "timed_out": n_timeout,
            "looks_like_retrieval": n_retrieval,
        },
        "stop_reasons": dict(_top(stop, 12)),
        "vacuity_rejections": dict(_top(rejected, 12)),
        "first_compiler_errors": dict(_top(errors, 12)),
        "primary_failures": dict(primary.most_common()),
        "modal_failure": modal,
        "semantic_status": dict(sem_status.most_common()),
        "semantic_direction_failures": dict(direction.most_common()),
        "disqualifications": dict(_top(dq, 8)),
        "tool_calls": dict(_top(tools, 15)),
        # COST, as a first-class result. The turn budget is part of the search space, so a
        # child can buy fitness with compute -- and that is a legitimate move, but it must be
        # visible. `fitness_per_agent_hour` is what makes "did this win, or did it just spend
        # more?" answerable in one number.
        "turns": {"median_history_entries": _median(turns),
                  "max_history_entries": round(max(turns)) if turns else None,
                  "median_elapsed_sec": _median(elapsed),
                  "p90_elapsed_sec": (round(sorted(elapsed)[int(0.9 * (len(elapsed) - 1))], 1)
                                      if elapsed else None),
                  # AGENT-hours summed over problems, not wall clock: with `workers` in
                  # parallel the wall is roughly this divided by `workers`. Both are reported
                  # because one is the cost and the other is the schedule.
                  "total_agent_hours": round(sum(elapsed) / 3600, 2) if elapsed else None,
                  "projected_wall_hours": (round(sum(elapsed) / 3600 / max(cfg.rollout.workers,
                                                                          1), 2)
                                           if elapsed else None),
                  "turn_budget": None,          # filled in by the caller from the node
                  "fitness_per_agent_hour": (round(fit.fitness / (sum(elapsed) / 3600), 4)
                                             if elapsed and sum(elapsed) > 0 else None),
                  "near_wall_clock": sum(1 for e in elapsed
                                         if e >= 0.9 * cfg.rollout.timeout)},
        "answer_chars": {"median": _median(chars)},
        # The erosion watch. Reported, never optimised: `distinct_constants` counts dotted
        # capitalised identifiers and is inflatable with unused references, so it is a monitor
        # and turning it into a target would destroy it.
        "statement_signals_mean": {k: round(sum(v) / len(v), 2)
                                   for k, v in sorted(signals.items()) if v},
        "interesting_instances": interesting,
    }


_RETRIEVAL_HINTS = (":= by exact?", ":= by apply?", "exact?")


def _looks_like_retrieval(rec: dict) -> bool:
    """Does this answer look like a Mathlib lookup rather than a formalization?

    A one-line `exact <Mathlib name>` proof of a statement lifted from Mathlib is a correct
    answer and also the most likely thing a Mathlib-trained model produces without doing any
    mathematics. Tracked so that "fitness rose" can be checked against "retrieval rose" --
    the search corpus is 100% Mathlib, so a retrieval harness is the most probable local
    optimum and would transfer negatively.
    """
    text = (rec.get("output") or {}).get("lean") or ""
    if not text.strip():
        return False
    sig = rec.get("statement_signals") or {}
    if sig.get("one_tactic_proofs") and sig.get("n_declarations") == 1:
        return True
    return any(h in text for h in _RETRIEVAL_HINTS)


def _collect_interesting(bucket: dict[str, list[dict]], rec: dict, rung: str | None) -> None:
    """Pick instances worth reading in full. Curation, not sampling: a mutator can afford ten
    trajectories, so they must be the ten that carry information."""
    entry = {"uuid": rec["uuid"], "domain": rec.get("domain"), "rung": rung,
             "primary_failure": (rec.get("diagnosis") or {}).get("primary_failure"),
             "first_compiler_error": (rec.get("diagnosis") or {}).get("first_compiler_error"),
             "stop_reason": (rec.get("trajectory") or {}).get("stop_reason"),
             "n_tool_calls": (rec.get("trajectory") or {}).get("n_tool_calls")}
    if rung == SOLVED:
        bucket["solved"].append(entry)
    elif rung == INCOMPLETE_FAITHFUL:
        # The most informative near-miss in the loop: the mathematics is right and only the
        # proof is missing.
        bucket["incomplete_faithful"].append(entry)
    elif rung == COMPILES:
        # Type-correct but unverified -- the class where statement weakening would show up.
        bucket["compiles"].append(entry)
    elif rung == NO_ANSWER:
        bucket["no_answer"].append(entry)
    elif rung in (NO_ELABORATE, INCOMPLETE):
        bucket["modal_failure"].append(entry)
    if (rec.get("type_correctness") or {}).get("disqualified_because"):
        bucket["disqualified"].append(entry)


def paired_vs(cfg: Config, node: Node, per_instance: dict[str, float]) -> dict | None:
    """The paired per-instance delta against the parent.

    Both nodes scored the identical 300 problems, so the per-problem difficulty -- which is
    the dominant variance term -- cancels. This costs nothing and it is the difference between
    "+0.008, REJECT" (uninterpretable) and "+0.008 +/- 0.004 over 31 discordant problems,
    t=2.0" (a result). It does NOT change the accept rule, which is the specified
    `fitness > best_in_memory + accept_margin`; it is reported beside it.
    """
    if not node.parent_name:
        return None
    parent_summary = node.path.parent / "eval" / "eval.jsonl"
    if not parent_summary.is_file():
        return None
    diffs: list[float] = []
    discordant = 0
    for rec in iter_jsonl(parent_summary):
        uid = rec.get("uuid")
        if uid not in per_instance:
            continue
        pv = float((rec.get("score") or {}).get("value") or 0.0)
        d = per_instance[uid] - pv
        diffs.append(d)
        discordant += abs(d) > 1e-12
    if len(diffs) < 2:
        return None
    mean = sum(diffs) / len(diffs)
    sd = statistics.stdev(diffs)
    se = sd / math.sqrt(len(diffs))
    t = mean / se if se > 0 else 0.0
    return {"parent": node.parent_name, "n_paired": len(diffs),
            "delta": round(mean, 6), "se_delta": round(se, 6), "t": round(t, 2),
            "discordant_instances": discordant,
            "confidence": verdict_confidence(mean, se, 0.0)}


# ===========================================================================
# THE MARKDOWN DIGEST
# ===========================================================================
def _bar(count: int, total: int, width: int = 28) -> str:
    fill = int(round(count / max(total, 1) * width))
    return "#" * fill + "." * (width - fill)


def add_erosion_flags(node: Node, summary: dict, parent_summary: dict,
                      seed_summary: dict | None = None) -> dict:
    """Attach the erosion tripwire to a summary, in place. Reported, never enforced."""
    summary["erosion_flags"] = erosion_flags(summary, parent_summary or {}, seed_summary or {})
    return summary


def write_report(cfg: Config, node: Node, summary: dict) -> Path:
    n = summary.get("n") or cfg.task_set.size
    rc = summary.get("rung_counts") or {}
    L: list[str] = []
    a = L.append

    a(f"# Evaluation report — `{node.name}`")
    a("")
    a(f"- fitness **{summary['fitness']:.4f}**   (achievable ceiling on this task set: "
      f"{summary.get('achievable_ceiling', 1.0):.4f})")
    a(f"- one-sigma noise on this statistic: **±{summary.get('sigma_estimate', 0):.4f}** "
      f"— a delta smaller than about twice this is not evidence")
    a(f"- progress index (elaborated, then faithful): {summary.get('progress_index', 0):.4f}")
    if summary.get("paired_vs_parent"):
        p = summary["paired_vs_parent"]
        a(f"- **paired vs parent `{p['parent']}`: {p['delta']:+.4f} ± {p['se_delta']:.4f} "
          f"(t={p['t']}, {p['discordant_instances']} of {p['n_paired']} problems changed) "
          f"→ {p['confidence']}**")
    if not summary.get("valid", True):
        a("")
        a("> **THIS MEASUREMENT DID NOT PASS ITS VALIDITY GATES.**")
        for r in summary.get("invalid_reasons") or []:
            a(f"> - {r}")
    if summary.get("erosion_flags"):
        a("")
        a("> **EROSION SUSPECT.** Everything below `solved` is reachable without the statement")
        a("> being verified equivalent, so this is the shape a fitness gain bought by weakening")
        a("> statements would take. Not a rejection — a signal to check the diff and the")
        a("> `compiles`-rung trajectories before building on this node.")
        for f in summary["erosion_flags"]:
            a(f"> - {f}")
    a("")

    a("## Rung histogram")
    a("")
    a("Counts are what a mechanism moves; values are what the accept rule sums. At a low solve")
    a("rate most of the corpus sits in the bottom rungs while most of the fitness comes from")
    a("the top one, so the two views can disagree about whether a round did anything.")
    a("")
    a("| rung | value | count | share | |")
    a("|---|---|---|---|---|")
    for r in RUNG_NAMES:
        c = rc.get(r, 0)
        a(f"| `{r}` | {cfg.fitness.rungs[r]:.2f} | **{c}** | {c / max(n, 1):.1%} "
          f"| `{_bar(c, n)}` |")
    a("")
    a("Per domain (counts). Domain balance is forced equal at sampling time, so a lopsided "
      "profile here is a property of the harness or the corpus, not of the sampler:")
    a("")
    bd = summary.get("rung_counts_by_domain") or {}
    if bd:
        a("| domain | " + " | ".join(f"`{r}`" for r in RUNG_NAMES) + " | fitness |")
        a("|---" * (len(RUNG_NAMES) + 2) + "|")
        for d, counts in sorted(bd.items()):
            fd = (summary.get("fitness_by_domain") or {}).get(d)
            a(f"| {d} | " + " | ".join(str(counts.get(r, 0)) for r in RUNG_NAMES) +
              f" | {fd:.4f} |" if fd is not None else "")
    a("")

    a("## Where the attempts died")
    a("")
    a(f"- wrote an answer to `Work.lean`: **{summary['counts']['wrote_an_answer']}/{n}**")
    a(f"- called a write/edit tool at all: **{summary['counts']['called_a_write_tool']}/{n}**")
    a(f"- killed by the per-problem wall clock: **{summary['counts']['timed_out']}/{n}**")
    if summary.get("n_trivial_statements"):
        a(f"- **{summary['n_trivial_statements']} instance(s) compiled a statement the solver "
          f"tactics close on their own** — no formalization happened, so they did not earn the "
          f"`compiles` rung. A large number here is the signature of a harness steering the "
          f"model toward trivially true theorems.")
    if summary.get("n_triviality_unknown"):
        a(f"- {summary['n_triviality_unknown']} instance(s) that compiled with an unverified "
          f"statement have no triviality verdict; those were credited at `compiles` ungated.")
    a(f"- answers that look like Mathlib retrieval rather than formalization: "
      f"**{summary['counts']['looks_like_retrieval']}/{n}**  (one declaration closed by a "
      f"single tactic, or an `exact?`-shaped proof; the corpus is 100% Mathlib so this is "
      f"tracked alongside fitness)")
    a("")
    for title, key in (("Primary failure", "primary_failures"),
                       ("Why the agent stopped", "stop_reasons"),
                       ("Vacuity-gate rejections", "vacuity_rejections"),
                       ("First Lean error, clustered", "first_compiler_errors"),
                       ("Semantic certificate status", "semantic_status"),
                       ("Semantic direction failures", "semantic_direction_failures"),
                       ("DISQUALIFIED (unsound proofs)", "disqualifications"),
                       ("Tool calls, total across the arm", "tool_calls")):
        d = summary.get(key) or {}
        if not d:
            continue
        a(f"### {title}")
        a("")
        for k, v in d.items():
            a(f"- `{k}` — **{v}**")
        a("")

    t = summary.get("turns") or {}
    a("### Effort and cost")
    a("")
    a(f"- turn budget this harness resolved to: **{t.get('turn_budget')}**  "
      f"(operator ceiling {cfg.rollout.max_turns_ceiling})")
    a(f"- history entries: median {t.get('median_history_entries')}, "
      f"max {t.get('max_history_entries')}")
    a(f"- wall clock per problem: median {t.get('median_elapsed_sec')} s, "
      f"p90 {t.get('p90_elapsed_sec')} s  (killed at {cfg.rollout.timeout} s)")
    a(f"- problems that came within 10% of the wall clock: **{t.get('near_wall_clock')}** "
      f"— every one of these is at risk of producing no result at all if the budget rises")
    a(f"- cost: **{t.get('total_agent_hours')} agent-hours** summed over problems, "
      f"~{t.get('projected_wall_hours')} h wall at {cfg.rollout.workers} workers")
    a(f"- **fitness per agent-hour: {t.get('fitness_per_agent_hour')}** — the cost-normalised "
      f"number, for comparing nodes that resolved different turn budgets.")
    a(f"- median answer length: {(summary.get('answer_chars') or {}).get('median')} chars")
    a("")
    sig = summary.get("statement_signals_mean") or {}
    if sig:
        a("### Statement signals (erosion watch — a monitor, never a target)")
        a("")
        for k, v in sig.items():
            a(f"- {k}: {v}")
        a("")

    a("## Instances to read in full")
    a("")
    a(f"Picked mechanically across domains. `eval.jsonl` holds all {n} and is best sliced")
    a(f"rather than read whole; `python3 evolve.py show {node.name} <uuid>` renders any one,")
    a("and these are pre-rendered under `eval/trajectories/`.")
    a("")
    for bucket, rows in (summary.get("interesting_instances") or {}).items():
        if not rows:
            continue
        a(f"**{bucket}**")
        for r in rows:
            extra = r.get("first_compiler_error") or r.get("stop_reason") or ""
            a(f"- `{r['uuid']}` ({r.get('domain')}, {r.get('primary_failure')}, "
              f"{r.get('n_tool_calls')} tool calls) {str(extra)[:100]}")
        a("")
    return write_text(node.eval_report, "\n".join(L) + "\n")


# ===========================================================================
# PRE-RENDERED TRAJECTORIES
# ===========================================================================
def write_trajectories(node: Node, summary: dict, *, max_files: int = 14) -> int:
    """Render the curated instances as markdown, so `Read` is enough.

    The canonical record carries every turn with tool inputs and outputs, which is what makes
    it authoritative and also what makes it unreadable at 300 instances. These files are the
    bridge.
    """
    wanted: list[str] = []
    for rows in (summary.get("interesting_instances") or {}).values():
        wanted.extend(r["uuid"] for r in rows)
    wanted = list(dict.fromkeys(wanted))[:max_files]
    if not wanted:
        return 0
    out_dir = node.eval_dir / "trajectories"
    out_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for rec in iter_jsonl(node.eval_jsonl):
        if rec.get("uuid") not in wanted:
            continue
        write_text(out_dir / f"{rec['uuid']}.md", render_instance(rec))
        written += 1
    return written


def render_instance(rec: dict) -> str:
    """One instance, readable end to end. Also what `evolve.py show` prints."""
    tc, sc = rec.get("type_correctness") or {}, rec.get("semantic_correctness") or {}
    tr, dg = rec.get("trajectory") or {}, rec.get("diagnosis") or {}
    L: list[str] = []
    a = L.append
    a(f"# {rec['uuid']}  ({rec.get('domain')})")
    a("")
    a(f"- rung **{(rec.get('score') or {}).get('rung')}**  "
      f"value {(rec.get('score') or {}).get('value')}")
    a(f"- type correctness: **{tc.get('status')}**  (elaborates={tc.get('elaborates')}, "
      f"compiles={tc.get('compiles')}, sorry={tc.get('has_sorry')}, "
      f"rejected_because={tc.get('rejected_because')!r})")
    if tc.get("disqualified_because"):
        a(f"- **DISQUALIFIED**: {tc['disqualified_because']}")
    a(f"- semantic correctness: **{sc.get('status')}**  (equivalent={sc.get('equivalent')}, "
      f"beq_plus={sc.get('beq_plus')}, beql={sc.get('beql')}, "
      f"trustworthy={sc.get('trustworthy')}, direction_failure={sc.get('direction_failure')!r}, "
      f"reason={sc.get('reason')!r})")
    a(f"- diagnosis: **{dg.get('primary_failure')}** — {'; '.join(dg.get('notes') or [])}")
    a(f"- trajectory: {tr.get('n_entries')} entries, {tr.get('n_tool_calls')} tool calls, "
      f"stop_reason={tr.get('stop_reason')!r}, {tr.get('elapsed_sec')} s")
    a(f"- tool mix: {tr.get('tool_calls')}")
    a("")
    a("## The input the agent was given")
    a("")
    a("```")
    a(((rec.get("input") or {}).get("nl_theorem_proof_pair") or "")[:6000])
    a("```")
    a("")
    a("## The Lean it produced")
    a("")
    a("```lean")
    a(((rec.get("output") or {}).get("lean") or "(nothing written)")[:12000])
    a("```")
    a("")
    cert = (rec.get("score") or {}).get("reward_certificate") or ""
    if cert:
        a("## The reward certificate (Lean's errors, axioms, BEq+ verdict, statements compared)")
        a("")
        a("```")
        a(cert[:8000])
        a("```")
        a("")
    a("## The conversation")
    a("")
    a(conversation.to_markdown(rec.get("conversation") or []))
    return "\n".join(L) + "\n"


# ===========================================================================
# THE EVOLUTION LOG
# ===========================================================================
def log_entry(cfg: Config, mem: Memory, node: Node, summary: dict, *,
              round_no: int, status: str, best_at_decision: float | None,
              selection_reason: str, stagnation: int) -> dict:
    """One round's line in the evolution log.

    Deliberately rich. A fitness delta alone is close to useless here: it is one noisy scalar
    summarising a six-rung ladder, it is measured against a GLOBAL bar rather than against the
    parent, and it hides which rung moved. A mutator reading "mechanism M, REJECT" learns that
    M is bad -- even when M improved its parent by +0.02 and the parent happened to be behind
    the frontier. So every line carries the mechanism, the rung delta in counts, the parent-
    relative delta, and a confidence label.
    """
    from .fitness import rung_delta
    mut = node.mutation()
    parent = mem.nodes.get(node.parent_name) if node.parent_name else None
    parent_summary = parent.summary() if parent else {}
    paired = summary.get("paired_vs_parent") or {}
    return {
        "round": round_no,
        "node": node.name,
        "parent": node.parent_name,
        "depth": node.depth,
        "status": status,
        "fitness": summary.get("fitness"),
        "parent_fitness": parent.fitness if parent else None,
        "best_at_decision": best_at_decision,
        "delta_vs_parent": paired.get("delta"),
        "se_delta": paired.get("se_delta"),
        "t": paired.get("t"),
        "confidence": paired.get("confidence"),
        "discordant_instances": paired.get("discordant_instances"),
        # The actionable field: which rungs moved, in counts.
        "rung_delta": rung_delta(summary.get("rung_counts") or {},
                                 parent_summary.get("rung_counts") or {}),
        "rung_counts": summary.get("rung_counts"),
        "axis": mut.get("axis"),
        "change_kind": mut.get("change_kind"),
        "change_scope": mut.get("change_scope"),
        "mechanism": mut.get("mechanism"),
        "hypothesis": mut.get("hypothesis"),
        "target_failure": mut.get("target_failure"),
        "prediction": mut.get("prediction"),
        "predicted_rung_delta": mut.get("predicted_rung_delta"),
        "faithfulness_risk": mut.get("faithfulness_risk"),
        "symbols_touched": mut.get("symbols_touched"),
        "self_critique": mut.get("self_critique"),
        "diff": (node.meta or {}).get("diff"),
        "selection_reason": selection_reason,
        "stagnation_at_selection": stagnation,
        "turn_budget": (summary.get("turns") or {}).get("turn_budget"),
        "turn_budget_change": mut.get("turn_budget"),
        "override_checks": mut.get("override_checks"),
        "changes": mut.get("changes"),
        "secondary": {
            "wrote_an_answer": (summary.get("counts") or {}).get("wrote_an_answer"),
            "fitness_per_agent_hour": (summary.get("turns") or {}).get(
                "fitness_per_agent_hour"),
            "median_history_entries": (summary.get("turns") or {}).get(
                "median_history_entries"),
            "timed_out": (summary.get("counts") or {}).get("timed_out"),
            "looks_like_retrieval": (summary.get("counts") or {}).get("looks_like_retrieval"),
            "median_elapsed_sec": (summary.get("turns") or {}).get("median_elapsed_sec"),
            "total_agent_hours": (summary.get("turns") or {}).get("total_agent_hours"),
            "modal_failure": summary.get("modal_failure"),
            "statement_signals_mean": summary.get("statement_signals_mean"),
            "n_disqualified": summary.get("n_disqualified"),
        },
        "invalid_reasons": summary.get("invalid_reasons") or [],
        "erosion_flags": summary.get("erosion_flags") or [],
    }


def append_log(mem: Memory, entry: dict) -> None:
    """Append to `evolution_log.jsonl`, replacing any previous line for the same round.

    Re-running a phase must not duplicate a round's line: the log is what the mutator reads as
    the history of the search, and a duplicated round reads as two independent experiments.
    """
    rows = [r for r in iter_jsonl(mem.log_jsonl) if r.get("round") != entry.get("round")]
    rows.append(entry)
    rows.sort(key=lambda r: (r.get("round") if r.get("round") is not None else -1))
    from .io_utils import write_jsonl
    write_jsonl(mem.log_jsonl, rows)
    from . import render
    write_text(mem.log_md, "# Evolution log\n\n" + render.evolution_log(rows))


def load_log(mem: Memory) -> list[dict]:
    return list(iter_jsonl(mem.log_jsonl))


def write_summary(node: Node, summary: dict) -> Path:
    return write_json(node.eval_summary, summary)


def load_summary(node: Node) -> dict:
    return read_json(node.eval_summary, {}) or {}
