#!/usr/bin/env python3
"""Render the per-round mutator prompt from `prompts/round_prompt.md.tmpl`.

THE SPLIT, AND WHY IT IS THIS WAY ROUND
    Durable knowledge -- the metric, the frozen surface, the environment invariants that have
    each already cost a run -- goes in the system prompt, so a long evidence dump cannot crowd
    it out. This round's evidence goes here.

    The cost of that split is RECENCY: this prompt arrives after the guide and is much longer,
    so by the time the model writes code the invariants are the stale part of its context. That
    is why section 7 restates the hard constraints as a short checklist at the very END, rather
    than trusting the system prompt to still be salient.

WHAT THIS PROMPT MUST CARRY THAT A FITNESS DELTA DOES NOT
    A delta is one noisy scalar over a six-rung ladder, measured against a GLOBAL bar rather
    than against the parent. A mutator reading "mechanism M, REJECT" concludes M is bad -- even
    when M improved its own parent and the parent merely happened to sit behind the frontier.
    So every past round is shown with its rung delta in counts, its parent-relative delta, a
    confidence label against the noise floor, and its stated prediction next to what actually
    happened. That last column is the only thing in the loop that teaches the mutator its
    priors on THIS problem are miscalibrated.
"""
from __future__ import annotations

from pathlib import Path

from . import render
from .config import RUNG_NAMES, Config
from .fitness import COMPILES, INCOMPLETE_FAITHFUL, NO_ANSWER, SOLVED
from .io_utils import HevoError, human_bytes
from .memory import Memory, Node
from .selection import Selection

# TWO prompt files, and the split is load-bearing:
#   MUTATOR_GUIDE.md   -> --append-system-prompt. Durable knowledge, identical every round, so
#                         a long evidence dump cannot crowd it out.
#   round_prompt.md.tmpl -> -p. This round's evidence and paths.
# There used to be a third (an "appendix" the mutator was told to read from disk). It was
# deleted: most of it restated the guide's metric section and the round prompt's
# evidence-slicing commands, and the rest belonged in the guide. A third channel costs
# duplication plus an indirection the session may simply skip.
TEMPLATE = Path(__file__).resolve().parents[1] / "prompts" / "round_prompt.md.tmpl"
GUIDE = Path(__file__).resolve().parents[1] / "prompts" / "MUTATOR_GUIDE.md"

# NO HARDCODED RATES. An earlier version carried the failure rates of a 220-run batch measured
# on a different corpus and a host where most Lean tools were broken, and rendered a verdict
# column against them. They were off by up to 6x, so every row read "this failure has shrunk"
# -- including for the second-largest live failure band. A stale number in the prompt does not
# sit there inertly; it steers the mutator's choice of target. The comparison below is therefore
# against THIS tree's own seed, which is measured under the same conditions as the parent.


def render_guide(cfg: Config) -> str:
    """The static system prompt, with the ladder table rendered FROM THE CONFIG.

    The values used to be written out in prose, and they went stale the first time the table
    changed -- the mutator would have been told one set of numbers and scored against another,
    on every round, silently. Anything the config can change is substituted here instead, and
    `tests/e2e.py` asserts the guide carries no hardcoded rung value.
    """
    text = GUIDE.read_text(encoding="utf-8")
    rows = ["| rung | condition | value |", "|---|---|---|"]
    for name, cond in (
            ("no_answer", "nothing written to `Work.lean`"),
            ("no_elaborate", "Lean written, `lean Work.lean` exited non-zero"),
            ("incomplete", "elaborates, but not an answer: `sorry`, or the vacuity gate "
                           "rejected it"),
            ("compiles", "type-correct, no `sorry`, a **non-trivial** statement — but not "
                         "verified equivalent"),
            ("incomplete_faithful", "statement **verified equivalent**, proof unfinished"),
            ("solved", "compiles **and** equivalent")):
        rows.append(f"| `{name}` | {cond} | {cfg.fitness.rungs[name]:.2f} |")
    r = cfg.fitness.rungs
    rows += [
        "",
        "Every step is strictly more of the task done than the last, along both chains, so",
        "there is always somewhere to climb: `no_answer < no_elaborate < incomplete < compiles",
        f"< solved` and `incomplete < incomplete_faithful < solved`. Finishing a verified proof",
        f"is worth {r['solved'] / max(r['compiles'], 1e-9):.1f}x compiling an unverified one.",
    ]
    text = text.replace("{{LADDER_TABLE}}", "\n".join(rows))
    if "{{" in text:
        import re as _re
        unfilled = sorted(set(_re.findall(r"{{(\w+)}}", text)))
        raise HevoError(f"MUTATOR_GUIDE.md has unfilled placeholder(s): {unfilled}")
    return text


def _fmt(v: float | None, nd: int = 4) -> str:
    return "n/a" if v is None else f"{v:.{nd}f}"


def _rung_table(cfg: Config, counts: dict[str, int], n: int) -> str:
    """Counts, values and shares. The counts are what a mechanism moves; the values are what
    the accept rule sums. Both are shown so the mutator can do that arithmetic itself."""
    out = ["| rung | value | count | share | one instance moved UP from here is worth |",
           "|---|---|---|---|---|"]
    order = list(RUNG_NAMES)
    for i, r in enumerate(order):
        c = counts.get(r, 0)
        # The arithmetic the guide promises and the mutator would otherwise redo by hand every
        # round -- and get wrong, filling the `predicted vs actual` calibration column with
        # slips rather than with information.
        nxt = ""
        if i + 1 < len(order):
            step = (cfg.fitness.rungs[order[i + 1]] - cfg.fitness.rungs[r]) / max(n, 1)
            nxt = f"+{step:.5f} to `{order[i + 1]}`"
        out.append(f"| `{r}` | {cfg.fitness.rungs[r]:.2f} | **{c}** | {c / max(n, 1):.1%} "
                   f"| {nxt} |")
    out.append("")
    out.append(f"So moving all {counts.get(order[1], 0)} `{order[1]}` instances up one rung is "
               f"worth "
               f"{counts.get(order[1], 0) * (cfg.fitness.rungs[order[2]] - cfg.fitness.rungs[order[1]]) / max(n, 1):+.4f}; "
               f"one more `solved` is worth "
               f"{(cfg.fitness.rungs[order[5]] - cfg.fitness.rungs[order[4]]) / max(n, 1):+.5f}.")
    return "\n".join(out)


def _axis_table(log: list[dict]) -> str:
    """Attempts and best parent-relative delta per axis. The mutator's diversification map."""
    axes = "ABCDEFG"
    stats: dict[str, dict] = {a: {"n": 0, "accepts": 0, "best": None} for a in axes}
    for e in log:
        a = str(e.get("axis") or "").strip().upper()[:1]
        if a not in stats:
            continue                      # the seed has no axis; a "?" row is noise
        stats[a]["n"] += 1
        stats[a]["accepts"] += e.get("status") == "ACCEPT"
        d = e.get("delta_vs_parent")
        if d is not None and (stats[a]["best"] is None or d > stats[a]["best"]):
            stats[a]["best"] = d
    names = {"A": "prompt content/ordering", "B": "turn-budget policy",
             "C": "tool exposure", "D": "verification/repair",
             "E": "context construction", "F": "project scaffolding",
             "G": "harness-driven decomposition"}
    out = ["| axis | area | attempts | accepts | best delta vs parent |", "|---|---|---|---|---|"]
    for a in sorted(stats):
        s = stats[a]
        out.append(f"| {a} | {names.get(a, '(unknown)')} | {s['n']} | {s['accepts']} "
                   f"| {_fmt(s['best'])} |")
    return "\n".join(out)


def _log_table(log: list[dict], *, lineage: set[str] | None = None) -> str:
    """ONE table, with the current lineage marked.

    There used to be two -- "this lineage" and "the whole history" -- and on a shallow tree
    they are the same rows twice, which is a few hundred wasted tokens immediately before the
    ask. A marker column carries the same information.
    """
    if not log:
        return "_(no rounds completed yet)_"
    lineage = lineage or set()
    out = ["| | round | node | axis | mechanism | rung delta (counts) | "
           "delta vs parent | confidence | verdict | predicted vs actual |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for e in log:
        # The seed has no parent, so its "delta" is its own absolute histogram. Showing that
        # in a delta column reads as a gigantic improvement in round 0.
        rd_s = "-" if e.get("parent") is None else (
            ", ".join(f"{k} {v:+d}" for k, v in (e.get("rung_delta") or {}).items() if v)
            or "no rung moved")
        # `prediction` comes from mutator-authored JSON, so it may be a string, a list, or
        # anything else. It used to be `(e.get("prediction") or {}).get(...)`, which raised
        # AttributeError on a string -- and because the bad entry is PERSISTED in the evolution
        # log, every subsequent round then died in `render_prompt` before the mutator was even
        # invoked. The run was dead until someone hand-edited the log.
        pred = e.get("prediction")
        pred = pred if isinstance(pred, dict) else {}
        pred_s = (f"{pred.get('fitness_delta')} / {_fmt(e.get('delta_vs_parent'))}"
                  if pred.get("fitness_delta") is not None else "-")
        mech = str(e.get("mechanism") or "-").replace("|", "/").replace("\n", " ")[:90]
        mark = "**>>**" if e.get("node") in lineage else ""
        out.append(f"| {mark} | {e.get('round')} | `{e.get('node')}` | {e.get('axis') or '-'} "
                   f"| {mech} | {rd_s} "
                   f"| {_fmt(e.get('delta_vs_parent'))} | {e.get('confidence') or '-'} "
                   f"| **{e.get('status')}** | {pred_s} |")
    return "\n".join(out)


def _lineage(mem: Memory, node: Node) -> list[str]:
    """Node names from the seed down to `node`, inclusive."""
    chain, cur = [], node
    while cur is not None:
        chain.append(cur.name)
        cur = mem.nodes.get(cur.parent_name) if cur.parent_name else None
    return list(reversed(chain))


def _profile(summary: dict, n: int) -> str:
    """The <=40-line inline digest. Anything longer crowds out the actual ask."""
    L: list[str] = []
    c = summary.get("counts") or {}
    t = summary.get("turns") or {}
    L.append(f"- wrote an answer: **{c.get('wrote_an_answer')}/{n}**   "
             f"called a write tool at all: **{c.get('called_a_write_tool')}/{n}**   "
             f"killed by the wall clock: **{c.get('timed_out')}/{n}**")
    L.append(f"- median history entries {t.get('median_history_entries')} of a "
             f"{t.get('turn_budget')}-turn budget, median {t.get('median_elapsed_sec')} s per "
             f"problem, {t.get('total_agent_hours')} agent-hours for the arm")
    L.append(f"- answers that look like Mathlib retrieval: "
             f"**{c.get('looks_like_retrieval')}/{n}**")
    if summary.get("n_trivial_statements"):
        L.append(f"- {summary['n_trivial_statements']} instance(s) compiled a statement the "
                 f"solver tactics close on their own, so they did NOT earn `compiles` — "
                 f"nothing was formalized")
    if summary.get("n_disqualified"):
        L.append(f"- **{summary['n_disqualified']} instance(s) DISQUALIFIED as unsound** "
                 f"(axiom gate / forbidden construct)")
    if summary.get("n_gold_unscorable"):
        L.append(f"- {summary['n_gold_unscorable']} instance(s) can never receive an "
                 f"equivalence verdict for a reason in the GOLD (identical for every "
                 f"harness), so the achievable ceiling on this task set is "
                 f"{_fmt(summary.get('achievable_ceiling'))}")
    unsc = (summary.get("n_semantic_unscorable") or 0) - (summary.get("n_gold_unscorable") or 0)
    if unsc > 0:
        L.append(f"- {unsc} further instance(s) got no equivalence verdict because THIS "
                 f"harness's output did not elaborate or declared no theorem — those are "
                 f"yours to fix, and each one is currently capped at `incomplete`")
    for title, key, k in (("why it stopped", "stop_reasons", 6),
                          ("vacuity-gate rejections", "vacuity_rejections", 6),
                          ("first Lean error, clustered", "first_compiler_errors", 6),
                          ("primary failure", "primary_failures", 7),
                          ("semantic certificate status", "semantic_status", 5),
                          ("semantic direction failures", "semantic_direction_failures", 4),
                          ("tool calls, arm total", "tool_calls", 8)):
        d = summary.get(key) or {}
        if not d:
            continue
        items = list(d.items())[:k]
        L.append(f"- {title}: " + ", ".join(f"`{a}` {b}" for a, b in items))
    sig = summary.get("statement_signals_mean") or {}
    if sig:
        L.append("- statement signals (erosion watch): "
                 + ", ".join(f"{a}={b}" for a, b in sig.items()))
    bd = summary.get("fitness_by_domain") or {}
    if bd:
        L.append("- fitness by domain: " + ", ".join(f"{a} {b:.4f}" for a, b in bd.items()))
    for f in summary.get("erosion_flags") or []:
        L.append(f"- **EROSION SUSPECT**: {f}")
    return "\n".join(L)


def _vs_seed(mem, parent, cfg) -> str:
    """Where the parent stands against the SEED OF THIS TREE, per failure band.

    Measured against measured: both numbers come from the same 300 problems, the same model and
    the same host, so a difference means the harness changed something. Nothing here is a prior.
    """
    seed = mem.seed
    if seed is None or seed.name == parent.name:
        return ("_(this parent IS the seed -- the histogram in the previous section is the "
                "baseline, and there is nothing yet to compare it against)_")
    ps, ss = parent.summary(), seed.summary()
    pr, sr = (ps.get("rung_counts") or {}), (ss.get("rung_counts") or {})
    if not pr or not sr:
        return "_(rung counts unavailable for the seed or the parent)_"
    n = ps.get("n") or cfg.task_set.size
    L = [f"Seed `{seed.name}` -> parent `{parent.name}`, same {n} problems, same model, "
         f"same host. Both measured; neither is a prior.", "",
         "| band | seed | parent | change | still open? |", "|---|---|---|---|---|"]
    order = ("no_answer", "no_elaborate", "incomplete", "compiles",
             "incomplete_faithful", "solved")
    for rung in order:
        a, b = sr.get(rung, 0), pr.get(rung, 0)
        if rung == "solved":
            note = "the only band worth 1.00"
        elif b == 0:
            note = "empty"
        elif b >= max(pr.get(r, 0) for r in order if r != "solved"):
            note = "**the largest remaining failure band**"
        else:
            note = f"{b} instance(s), {100.0 * b / max(n, 1):.0f}% of the set"
        L.append(f"| `{rung}` | {a} | {b} | {b - a:+d} | {note} |")
    L.append("")
    L.append("Read the `change` column as the cumulative effect of every accepted mutation so "
             "far, and the last column as where the mass still is. A band that has not moved "
             "across the whole lineage is either genuinely hard or has never been targeted -- "
             "the diffs in the previous sections tell you which.")
    return "\n".join(L)

def _budget_block(cfg: Config, summary: dict) -> str:
    """The measured cost of this parent's arm. Facts, no advice.

    Included because the turn budget is part of the search space and these are the numbers that
    bound it -- not because the loop has a view on what the budget should be. `near_wall_clock`
    is the one that matters operationally: a container killed at `rollout.timeout` writes no
    result at all, so instances already close to it are the ones a bigger budget would lose.
    """
    t = summary.get("turns") or {}
    return "\n".join([
        f"  turn budget this harness resolved to  {t.get('turn_budget')}"
        f"   (ceiling {cfg.rollout.max_turns_ceiling})",
        f"  history entries per problem           median "
        f"{t.get('median_history_entries')}, max {t.get('max_history_entries')}",
        f"  wall clock per problem                median {t.get('median_elapsed_sec')} s, "
        f"p90 {t.get('p90_elapsed_sec')} s   (killed at {cfg.rollout.timeout} s)",
        f"  problems within 10% of the kill point {t.get('near_wall_clock')}",
        f"  arm cost                              {t.get('total_agent_hours')} agent-hours, "
        f"~{t.get('projected_wall_hours')} h wall at {cfg.rollout.workers} workers",
        f"  fitness per agent-hour                {t.get('fitness_per_agent_hour')}",
        f"",
        f"  The budget is INHERITED: every descendant of an accepted node runs at its turn",
        f"  budget. Cost is near-linear in turns, and one arm is allowed "
        f"{cfg.rollout.arm_wall_hours:.1f} h of wall",
        f"  clock ({cfg.rollout.workers} workers). Doubling the budget roughly halves how many "
        f"rounds the run",
        f"  can still afford, for every round after this one.",
    ])


def _interesting(summary: dict, traj_dir: Path) -> str:
    buckets = summary.get("interesting_instances") or {}
    labels = {"solved": "SOLVED",
              "incomplete_faithful": "statement verified equivalent, proof unfinished",
              "compiles": "type-correct but the statement is NOT verified equivalent",
              "modal_failure": "the modal failure",
              "no_answer": "wrote nothing at all",
              "disqualified": "DISQUALIFIED as unsound"}
    L: list[str] = [f"All of these are rendered at `{traj_dir}/<uuid>.md`.", ""]
    for k, rows in buckets.items():
        if not rows:
            continue
        L.append(f"**{labels.get(k, k)}**")
        for r in rows:
            note = " ".join(str(r.get("first_compiler_error")
                                or r.get("stop_reason") or "").split())
            L.append(f"  - `{r['uuid']}`  {r.get('domain')}, {r.get('n_tool_calls')} tool "
                     f"calls{', ' + note[:70] if note else ''}")
        L.append("")
    return "\n".join(L) or "_(no curated instances — the parent's report was not generated)_"



def _parent_claim(mem, parent, cfg) -> str:
    """Did the PARENT's own declared mechanism move the thing it said it would?

    Nothing else in the loop can notice a mechanism that does nothing. A child is accepted on
    its TOTAL fitness, so a bundle of two changes is kept whole even when only one of them
    worked -- and the inert half then runs, costs turns or compiles, and has to be maintained
    by every round after it. Accepting on the aggregate is right; carrying dead weight forward
    silently is not. The only cure is to show the next mutator the parent's own declared target
    beside what the rungs actually did, and to say plainly that deleting it is a legal move.

    So: the parent's own words, beside what actually happened to the rungs.
    """
    from .io_utils import read_json
    if parent.parent_name is None:
        return "_(the parent is the seed: it made no claim, and there is nothing to audit)_"
    try:
        gp = mem.get(parent.parent_name)
    except Exception:                                          # noqa: BLE001
        return "_(the grandparent is no longer in memory; cannot audit the parent's claim)_"
    mut = read_json(parent.path / "mutation.json", {}) or {}
    pred = mut.get("prediction") or {}
    ps, gs = parent.summary(), gp.summary()
    pr, gr = (ps.get("rung_counts") or {}), (gs.get("rung_counts") or {})
    if not pr or not gr:
        return "_(rung counts unavailable for one of the two nodes)_"

    L = [f"The parent `{parent.name}` was accepted on this claim:", ""]
    L.append(f"  mechanism      {str(mut.get('mechanism') or '?')[:220]}")
    L.append(f"  target         {str(mut.get('target_failure') or '?')[:220]}")
    if pred:
        L.append(f"  it predicted   {pred}")
    L.append("")
    L.append(f"What actually happened, `{gp.name}` -> `{parent.name}`:")
    L.append("")
    L.append("| rung | grandparent | parent | change |")
    L.append("|---|---|---|---|")
    for rung in ("no_answer", "no_elaborate", "incomplete", "compiles",
                 "incomplete_faithful", "solved"):
        a, b = gr.get(rung, 0), pr.get(rung, 0)
        L.append(f"| `{rung}` | {a} | {b} | {b - a:+d} |")
    gf = gp.fitness if gp.fitness is not None else 0.0
    pf = parent.fitness if parent.fitness is not None else 0.0
    L.append("")
    L.append(f"  fitness {gf:.4f} -> {pf:.4f}  ({pf - gf:+.4f}); one-sigma noise on this "
             f"statistic is {cfg.selection.sigma:.3f}, so a change smaller than about "
             f"{2 * cfg.selection.sigma:.3f} is not distinguishable from chance.")
    L.append("")
    L.append("READ THIS BEFORE ADDING ANYTHING. If the parent's mechanism did not move the "
             "rung it named, it is dead weight: it still runs, still costs turns or compiles, "
             "and still has to be maintained by every round after it. You are free to keep it, "
             "extend it, or delete it -- but say which you chose and why in `self_critique`, "
             "and if you delete it, that is a legitimate mutation on its own. A round spent "
             "removing something that provably does nothing is worth more than a round adding "
             "a fourth mechanism on top of it.")
    return "\n".join(L)

# ===========================================================================
def render_prompt(cfg: Config, mem: Memory, *, round_no: int, sel: Selection,
                  child_dir: Path, log: list[dict], retry_errors: str = "") -> str:
    if not TEMPLATE.is_file():
        raise HevoError(f"round prompt template missing: {TEMPLATE}")
    parent = sel.parent
    summary = parent.summary()
    n = summary.get("n") or cfg.task_set.size
    seed = mem.seed
    best = mem.best_node()
    bar = (mem.best_fitness() or 0.0) + cfg.fitness.accept_margin
    lineage = set(_lineage(mem, parent))
    lineage_log = [e for e in log if e.get("node") in lineage or e.get("parent") in lineage]
    recent = sorted(log, key=lambda e: e.get("round", -1), reverse=True)[:3]

    widened_note = ""
    if sel.widened:
        widened_note = (f"\n  selection was WIDENED this round: after {sel.stagnation} "
                        f"non-accepting round(s) the\n  candidate pool was restricted to "
                        f"under-expanded nodes and the seed.")
    elif sel.stagnation:
        widened_note = (f"\n  exploration weight is inflated to c={sel.c_eff:.3f} by the "
                        f"non-accepting rounds.")

    retry_block = ""
    if retry_errors:
        retry_block = (
            "================================================================================\n"
            "!! YOUR PREVIOUS ATTEMPT THIS ROUND FAILED VALIDATION. Fix exactly these and\n"
            "!! rewrite both files. The child directory has been cleared.\n"
            "================================================================================\n"
            f"{retry_errors}\n")

    subs = {
        "ROUND": str(round_no),
        "TOTAL_ROUNDS": str(cfg.rounds),
        "CHILD_HARNESS": str(child_dir / "harness.py"),
        "CHILD_MUTATION": str(child_dir / "mutation.json"),
        "RETRY_BLOCK": retry_block,
        "PARENT_HARNESS": str(parent.harness_path),
        "PARENT_NAME": parent.name,
        "PARENT_DEPTH": str(parent.depth),
        "PARENT_ROUND": str(parent.round),
        "PARENT_FITNESS": _fmt(parent.fitness),
        "PARENT_DIFF": str(parent.diff_path) if parent.parent_name else "(seed — no diff)",
        "PARENT_REPORT": str(parent.eval_report),
        "PARENT_EVAL": str(parent.eval_jsonl),
        "SELECTION_REASON": sel.reason,
        "SCOREBOARD": render.scoreboard(sel.scoreboard, mode=sel.mode, c_eff=sel.c_eff,
                                        stagnation=sel.stagnation),
        "SEED_FITNESS": _fmt(seed.fitness if seed else None),
        "BEST_FITNESS": _fmt(mem.best_fitness()),
        "BEST_NODE": best.name if best else "n/a",
        "ACCEPT_BAR": _fmt(bar),
        "SIGMA": _fmt(sel.sigma),
        "ACCEPT_MARGIN": _fmt(cfg.fitness.accept_margin),
        "STAGNATION": str(sel.stagnation),
        "WIDENED_NOTE": widened_note,
        "AXIS_TABLE": _axis_table(log),
        # Compact: one line per node plus its status. Four lines of paths per node is ~60
        # lines of boilerplate by the last round, and the paths that matter (the parent's) are
        # spelled out in section 1. `memory_index.json` has every path, machine-readable.
        "MEMORY_TREE": render.tree(mem, highlight=parent.name, with_paths=False),
        "FULL_LOG": _log_table(log, lineage=lineage),
        "INDEX_PATH": str(mem.index_path),
        "RECENT_DIFFS": "\n".join(
            f"  round {e.get('round')}  {e.get('status')}  "
            f"{mem.nodes[e['node']].diff_path}" for e in recent
            if e.get("node") in mem.nodes) or "  (none yet)",
        "RUNG_TABLE": _rung_table(cfg, summary.get("rung_counts") or {}, n),
        "PROFILE": _profile(summary, n),
        "INTERESTING": _interesting(summary, parent.eval_dir / "trajectories"),
        "PRIOR_DELTA": _vs_seed(mem, parent, cfg),
        "PARENT_CLAIM": _parent_claim(mem, parent, cfg),
        "TURN_BUDGET_BLOCK": _budget_block(cfg, summary),
        "TURN_CEILING": str(cfg.rollout.max_turns_ceiling),
        "TIMEOUT": str(cfg.rollout.timeout),
        # Stated, not guessed. The instruction is "slice this file", and a mutator deciding how
        # to slice it needs to know whether it is 4 MB or 90 MB.
        "EVAL_SIZE": (human_bytes(parent.eval_jsonl.stat().st_size)
                      if parent.eval_jsonl.is_file() else "not yet written"),
        "EVOLVE": str(Path(__file__).resolve().parents[1] / "evolve.py"),
    }
    import re

    template = TEMPLATE.read_text(encoding="utf-8")
    # Checked against the TEMPLATE, before substitution. Checking the rendered text for a bare
    # `{{` was wrong twice over: the substituted content embeds Lean compiler errors and
    # mutator prose, and `{{a, b}}` is ordinary set-of-set notation in a 100%-Mathlib corpus --
    # so a real error message in the parent's report killed the round permanently, with the
    # message `unfilled placeholder(s): []` because the `\w+` pattern matched nothing.
    unfilled = sorted(set(re.findall(r"\{\{(\w+)\}\}", template)) - set(subs))
    if unfilled:
        raise HevoError(f"round prompt template has placeholder(s) this renderer does not "
                        f"fill: {unfilled}. The template and prompt_round.py have drifted.")
    text = template
    for k, v in subs.items():
        text = text.replace("{{" + k + "}}", v)
    return text
