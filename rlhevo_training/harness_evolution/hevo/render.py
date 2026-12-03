#!/usr/bin/env python3
"""Text rendering: the memory tree, the evolution log, the selection scoreboard.

Pure formatting -- no filesystem writes, no decisions. Split out because these three views
are consumed by three different audiences and must be identical for all of them: a human
running `evolve.py status`, the `MEMORY_TREE.txt` snapshot on disk, and the mutator's prompt.
When they diverge, the mutator is reasoning about a different memory than the operator is
looking at.
"""
from __future__ import annotations

from .memory import ACCEPT, DIFF, EVAL_DIR, EVAL_JSONL, EVAL_REPORT, HARNESS, Memory, Node

# Box-drawing, so the tree reads as a tree in a terminal and in a prompt.
_TEE, _ELBOW, _PIPE, _GAP = "├── ", "└── ", "│   ", "    "

_MARK = {"ACCEPT": "ACCEPT", "REJECT": "REJECT", "INVALID": "INVALID",
         "FAILED": "FAILED ", "PENDING": "PENDING"}


def _fit(v: float | None) -> str:
    return "  n/a  " if v is None else f"{v:.4f}"


def tree(mem: Memory, *, highlight: str | None = None, with_paths: bool = True,
         title: str = "MEMORY TREE") -> str:
    """The whole memory as an indented tree.

    Every node line carries the six things a mutator is required to be able to see without
    opening anything: depth, ACCEPT/REJECT, fitness in [0,1], and -- on the continuation
    lines -- the path to its harness source, to its diff against its parent, and to its
    evaluation record.
    """
    if mem.seed is None:
        return f"{title}\n(empty: no seed node yet)\n"

    out: list[str] = []
    counts: dict[str, int] = {}
    for n in mem.all():
        counts[n.status] = counts.get(n.status, 0) + 1
    best = mem.best_node()
    out.append(title)
    out.append(f"  {len(mem.nodes)} node(s): " +
               ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    out.append(f"  best fitness anywhere in memory: {_fit(mem.best_fitness())}"
               + (f"  ({best.name})" if best else ""))
    out.append(f"  a child is ACCEPTed only if it beats that number")
    out.append("")
    out.append("  Legend: depth=tree depth | status | fitness in [0,1] | k=children generated")
    out.append("          `SELECTED` marks this round's parent. Only ACCEPT nodes are"
               " selectable.")
    out.append("")

    def emit(node: Node, prefix: str, connector: str, child_prefix: str) -> None:
        star = "   <<< SELECTED PARENT FOR THIS ROUND" if node.name == highlight else ""
        slug = (node.meta or {}).get("slug") or ((node.mutation().get("slug")) or "")
        label = f"{node.name}" + (f"   [{slug}]" if slug else "   [seed]" if node.is_seed else "")
        out.append(f"{prefix}{connector}{label}")
        info = (f"{child_prefix}    depth={node.depth}  {_MARK.get(node.status, node.status)}"
                f"  fitness={_fit(node.fitness)}  round={node.round}  "
                f"k={len(node.children)}{star}")
        out.append(info)
        if with_paths:
            rel = node.rel
            out.append(f"{child_prefix}    harness : {rel}/{HARNESS}")
            out.append(f"{child_prefix}    diff    : "
                       + (f"{rel}/{DIFF}" if node.parent_name else "(none - seed harness)"))
            out.append(f"{child_prefix}    eval    : {rel}/{EVAL_DIR}/{EVAL_JSONL}"
                       f"   (digest: {rel}/{EVAL_DIR}/{EVAL_REPORT})")
            mech = (node.mutation().get("mechanism") or "").strip().replace("\n", " ")
            if mech:
                out.append(f"{child_prefix}    change  : {mech[:150]}")
        kids = node.children
        for i, kid in enumerate(kids):
            last = i == len(kids) - 1
            out.append(child_prefix.rstrip() and child_prefix or "")
            emit(kid, child_prefix, _ELBOW if last else _TEE,
                 child_prefix + (_GAP if last else _PIPE))

    emit(mem.seed, "", "", "")
    return "\n".join(out) + "\n"


def table(mem: Memory) -> str:
    """A flat, sortable view. Easier to scan than the tree once there are 15 nodes."""
    rows = [("node", "depth", "round", "status", "fitness", "parent", "k", "mechanism")]
    for n in mem.all():
        rows.append((n.name, str(n.depth), str(n.round), n.status, _fit(n.fitness),
                     n.parent_name or "-", str(len(n.children)),
                     ((n.mutation().get("mechanism") or "").replace("\n", " ")[:60] or "-")))
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    out = []
    for i, r in enumerate(rows):
        out.append("  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip())
        if i == 0:
            out.append("  ".join("-" * w for w in widths))
    return "\n".join(out) + "\n"


def evolution_log(entries: list[dict]) -> str:
    """The round-by-round history: what was tried, from what, and whether it worked.

    This is the mutator's answer to "what changed the number and what did not", so it carries
    the MECHANISM text, not only the delta. A table of deltas without mechanisms tells a
    mutator that round 4 failed but not what round 4 tried, which guarantees it gets retried.
    """
    if not entries:
        return "(no rounds completed yet)\n"
    out = ["| round | parent | child | scope | fitness | delta vs parent | verdict | mechanism |",
           "|---|---|---|---|---|---|---|---|"]
    for e in entries:
        f = e.get("fitness")
        pf = e.get("parent_fitness")
        delta = "n/a" if f is None or pf is None else f"{f - pf:+.4f}"
        mech = (e.get("mechanism") or "").replace("\n", " ").replace("|", "/")[:110]
        out.append(f"| {e.get('round')} | {e.get('parent') or '-'} "
                   f"| {e.get('node') or e.get('child') or '-'} "
                   f"| {e.get('change_scope') or '-'} | {_fit(f)} | {delta} "
                   f"| **{e.get('status') or '-'}** | {mech or '-'} |")
    return "\n".join(out) + "\n"


def scoreboard(rows: list[dict], *, mode: str, c_eff: float, stagnation: int) -> str:
    """Why this parent was selected. Printed, stored in the round state, and shown to the
    mutator -- "why am I here" should never require re-deriving the formula by hand."""
    out = [f"PARENT SELECTION  mode={mode}  effective c={c_eff:.3f}  "
           f"stagnation={stagnation} round(s) since the last ACCEPT", ""]
    if not rows:
        return "\n".join(out + ["(no selectable nodes)"]) + "\n"
    hdr = ("candidate", "fitness", "Q(sigma)", "k", "bonus", "score", "")
    body = [hdr, ("-" * 9, "-" * 7, "-" * 8, "-" * 3, "-" * 5, "-" * 6, "")]
    for r in rows:
        # `excluded_because` is the whole reason a higher-scoring row was passed over. It was
        # computed and then dropped here, so the table showed the top scorer NOT selected with
        # no explanation -- and `_explain` filled the gap with a claim about expansion that was
        # often false.
        note = ("<-- selected" if r.get("selected")
                else f"excluded: {r['excluded_because']}" if r.get("excluded_because")
                else "")
        body.append((r["name"], f"{r['fitness']:.4f}", f"{r['q']:.3f}", str(r["k"]),
                     f"{r['bonus']:.3f}", f"{r['score']:.4f}", note))
    widths = [max(len(str(r[i])) for r in body) for i in range(len(hdr))]
    for r in body:
        out.append("  " + "  ".join(str(c).ljust(w) for c, w in zip(r, widths)).rstrip())
    return "\n".join(out) + "\n"


def fitness_trajectory(mem: Memory, *, width: int = 56) -> str:
    """A one-line-per-round sparkline of the fitness history and the running best.

    Saturation is the signal that decides focused-vs-structural mutation, and it is far more
    legible as a shape than as a column of numbers.
    """
    nodes = [n for n in mem.all() if n.fitness is not None]
    if not nodes:
        return "(nothing scored yet)\n"
    lo = min(n.fitness for n in nodes)
    hi = max(n.fitness for n in nodes)
    span = max(hi - lo, 1e-9)
    out = ["FITNESS TRAJECTORY  (bar = this node's fitness; * = a new best)", ""]
    best = float("-inf")
    for n in nodes:
        new_best = n.fitness > best
        best = max(best, n.fitness)
        fill = int(round((n.fitness - lo) / span * (width - 1))) + 1
        out.append(f"  r{n.round:02d} d{n.depth:02d} {n.status[:6]:6s} {n.fitness:.4f} "
                   f"{'#' * fill}{' ' * (width - fill)} {'*' if new_best else ''}")
    out.append("")
    out.append(f"  best so far: {best:.4f}")
    return "\n".join(out) + "\n"
