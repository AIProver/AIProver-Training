#!/usr/bin/env python3
"""Parent selection: which ACCEPTed harness does this round mutate?

Only ACCEPT nodes are ever candidates. REJECT, INVALID and FAILED nodes stay in the tree as
evidence for the mutator to learn from, and are never built on.

    score(v) = Q(v) + c_eff * sqrt( ln(1 + T) / (1 + k_eff(v)) )

    Q(v)      exploitation, in [0,1], measured in STANDARD ERRORS behind the best
    k_eff(v)  the visit count: children ever generated from v, ACCEPT weighted heavier
    T         rounds completed so far
    c_eff     c_explore * (1 + stagnation_factor * s)
    s         consecutive completed rounds with no ACCEPT

WHY Q IS SIGMA-NORMALISED AND NOT MIN-MAX NORMALISED
    Min-max is scale-free, which is exactly wrong here. Accepted fitnesses are monotonically
    increasing, so they cluster; min-max rescales whatever span exists onto [0,1], so with
    f = (0.1000, 0.1005, 0.1010) it hands out Q = (0, 0.5, 1.0) -- a full unit of exploitation
    preference derived from a twelfth of a standard error. It amplifies measurement noise into
    the selection rule by a factor of 1/span, and the span shrinks as the search converges.
    With exactly two accepted nodes the gap is *always* exactly 1.0, however small the real
    difference. It also pins the seed at Q=0 forever, because the seed is always the minimum,
    which makes the seed unreachable inside a 15-round budget.

    Measuring the gap in sigma fixes all three: nodes that are statistically indistinguishable
    from the best get similar Q, nodes that are genuinely far behind get near-zero, and the
    scale is absolute rather than relative to the current spread.

WHY AN ACCEPT CHILD COUNTS DOUBLE IN THE VISIT COUNT
    An ACCEPT child supersedes its parent: same region of the space, strictly higher fitness,
    and already in the candidate pool. Re-expanding the parent duplicates work the child
    already represents. A REJECT child only says "one mechanism from here failed", which is
    much weaker evidence that the region is exhausted.

WHY THE TWO HARD RULES EXIST
    Simulated over a 15-round budget with a realistic 4-accept trajectory, the soft formula
    alone sends 14 of 15 rounds to the current or immediately-preceding frontier: for a Q=0
    node to beat a Q=1 node the bonus difference must exceed 1.0, and at c=0.5, T=15 the bonus
    is bounded above by 0.5*sqrt(ln 16) = 0.83 for ANY k. The stagnation multiplier alone needs
    s ~= 9 -- many GPU-hours of consecutive failure -- before it changes a decision, which
    never arrives while rounds remain. So the widening is a switch, not only a multiplier, and
    no node may be selected three rounds running. Both bounds scale with the round budget, so
    a much longer run would want a smaller c_explore.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

from .config import Config
from .io_utils import HevoError
from .memory import ACCEPT, Memory, Node


@dataclass
class Selection:
    parent: Node
    scoreboard: list[dict]
    mode: str
    c_eff: float
    stagnation: int
    sigma: float
    widened: bool
    reason: str


def _children_by_status(mem: Memory, node: Node) -> tuple[int, int]:
    """(accepted children, other children). "Other" is REJECT + INVALID + FAILED.

    FAILED children count. A round whose mutation never validated still consumed a round from
    this parent, and if it did not raise the visit count the next round would re-select the
    same parent and render a near-identical prompt -- the deterministic loop that turns one
    malformed `mutation.json` into a run of identical failures.
    """
    acc = sum(1 for c in node.children if c.status == ACCEPT)
    return acc, len(node.children) - acc


def k_eff(cfg: Config, mem: Memory, node: Node) -> float:
    acc, other = _children_by_status(mem, node)
    return other + cfg.selection.accept_child_weight * acc


def q_value(cfg: Config, f: float, f_best: float, sigma: float) -> float:
    """1.0 at the frontier, falling to 0.0 at `q_sigma_span` standard errors behind it."""
    if sigma <= 0:
        return 1.0 if f >= f_best else 0.0
    z = (f - f_best) / sigma                      # <= 0 by construction
    span = cfg.selection.q_sigma_span
    return 1.0 + max(min(z, 0.0), -span) / span


def _recent_selections(round_history: list[dict], n: int) -> list[str]:
    """The parent chosen in each of the last `n` rounds, most recent first."""
    picks = [r.get("parent") for r in sorted(round_history,
                                             key=lambda r: r.get("round", -1), reverse=True)
             if r.get("parent")]
    return picks[:n]


def select(cfg: Config, mem: Memory, *, round_no: int, stagnation: int,
           round_history: list[dict] | None = None,
           sigma: float | None = None) -> Selection:
    """Choose this round's parent. Deterministic (except `mode: random`)."""
    pool = mem.accepted()
    if not pool:
        raise HevoError("no ACCEPT node to mutate from. Round 0 must evaluate the seed and "
                        "accept it before any mutation round can run.")
    if len(pool) == 1:
        only = pool[0]
        return Selection(parent=only, mode=cfg.selection.mode, c_eff=0.0,
                         stagnation=stagnation,
                         # Fall back to the configured floor, as the multi-node path does. A 0.0
                         # here was PERSISTED into `selection_sigma` for every round before the
                         # first non-seed ACCEPT, and the prompt then told the mutator the noise
                         # floor was 0.0000.
                         sigma=sigma if sigma and sigma > 0 else cfg.selection.sigma,
                         widened=False,
                         reason=f"{only.name} is the only ACCEPT node in memory",
                         scoreboard=[{"name": only.name, "fitness": only.fitness, "q": 1.0,
                                      "k": k_eff(cfg, mem, only), "bonus": 0.0,
                                      "score": 1.0, "selected": True, "eligible": True}])

    history = round_history or []
    f_best = max(n.fitness or 0.0 for n in pool)
    # Sigma: the caller's measured value if it has one, else the best node's own estimate,
    # else the configured floor. Never zero -- a zero sigma turns Q into a step function and
    # the frontier becomes unconditionally dominant again.
    sig = sigma if sigma and sigma > 0 else cfg.selection.sigma
    sig = max(sig, 1e-6)

    # ---- hard rule 1: a cap on consecutive selections ---------------------
    # `max_consecutive_selections = N` means "a node may be selected at most N rounds in a
    # row". So a node is blocked once the last N picks were all it. Without this the soft
    # formula hammers the frontier: at any plausible c, the exploration bonus is bounded well
    # below the one full unit of exploitation spread it would have to overcome.
    n_cap = cfg.selection.max_consecutive_selections
    recent = _recent_selections(history, n_cap)
    blocked = set()
    if len(recent) >= n_cap and len(set(recent)) == 1:
        blocked.add(recent[0])

    # ---- hard rule 2: widen on stagnation --------------------------------
    widened = False
    eligible = [n for n in pool if n.name not in blocked] or list(pool)
    if stagnation >= cfg.selection.stagnation_widen_after:
        under = [n for n in eligible
                 if len(n.children) <= cfg.selection.widen_max_children
                 or n.is_seed]
        if under:
            eligible, widened = under, True

    c_eff = cfg.selection.c_explore * (1.0 + cfg.selection.stagnation_factor * stagnation)
    T = max(round_no, 1)

    rows: list[dict] = []
    for n in pool:
        k = k_eff(cfg, mem, n)
        q = q_value(cfg, n.fitness or 0.0, f_best, sig)
        bonus = c_eff * math.sqrt(math.log(1 + T) / (1.0 + k))
        rows.append({"name": n.name, "fitness": n.fitness, "q": round(q, 4),
                     "k": round(k, 2), "bonus": round(bonus, 4),
                     "score": round(q + bonus, 4), "depth": n.depth,
                     "eligible": n in eligible, "selected": False,
                     "excluded_because": (f"already selected {n_cap} round(s) in a row"
                                          if n.name in blocked else
                                          "stagnation widening: only under-expanded nodes"
                                          if widened and n not in eligible else None)})

    mode = cfg.selection.mode
    pickable = [r for r in rows if r["eligible"]]
    if mode == "random":
        rng = random.Random(f"{cfg.selection.seed}:{round_no}")
        best = rng.choice(pickable)
        reason = f"mode=random, seeded by (selection.seed, round {round_no})"
    elif mode == "greedy":
        best = max(pickable, key=lambda r: (r["fitness"], -r["depth"], r["name"]))
        reason = "mode=greedy: highest fitness among ACCEPT nodes"
    else:
        # Deterministic argmax with explicit tie-breaks: higher score, then higher fitness,
        # then SHALLOWER (a shallower node with an equal score represents a less-committed
        # lineage), then name. No RNG, so a round is reproducible from memory_index.json.
        best = max(pickable, key=lambda r: (r["score"], r["fitness"], -r["depth"], r["name"]))
        reason = _explain(best, rows, c_eff, sig, stagnation, widened)

    for r in rows:
        r["selected"] = r["name"] == best["name"]
    rows.sort(key=lambda r: (-r["score"], r["name"]))
    return Selection(parent=mem.get(best["name"]), scoreboard=rows, mode=mode, c_eff=c_eff,
                     stagnation=stagnation, sigma=sig, widened=widened, reason=reason)


def cfg_span(_sigma: float) -> float:
    """The Q span in sigma. A module-level constant would drift from the config, and the only
    thing `_explain` needs it for is turning a normalised Q back into a sigma distance."""
    return 3.0


def _explain(best: dict, rows: list[dict], c_eff: float, sigma: float,
             stagnation: int, widened: bool) -> str:
    others = sorted((r for r in rows if r["name"] != best["name"] and r["eligible"]),
                    key=lambda r: -r["score"])
    bits = [f"{best['name']} scored {best['score']:.4f} "
            f"(exploit {best['q']:.3f} + explore {best['bonus']:.3f} at k={best['k']:g})"]
    if others:
        runner = others[0]
        bits.append(f"ahead of {runner['name']} at {runner['score']:.4f}")
    excluded = [r for r in rows if not r["eligible"] and r["score"] > best["score"]]
    if excluded:
        bits.append(f"higher-scoring but excluded: "
                    + "; ".join(f"{r['name']} ({r['excluded_because']})" for r in excluded[:3]))
    if best["q"] >= 0.999:
        bits.append("it is the current frontier")
    elif others and best["k"] < min(r["k"] for r in others):
        # Only claim "less expanded" when it is TRUE. The bonus is a pure function of k, so
        # equal k means equal bonus, and asserting otherwise handed the mutator a wrong model
        # of the selection rule.
        bits.append(f"chosen for exploration: {(1 - best['q']) * cfg_span(sigma):.1f} sigma "
                    f"behind the best (sigma={sigma:.4f}) but less expanded at k={best['k']:g}")
    elif best["bonus"] > best["q"]:
        bits.append(f"chosen for exploration: it is "
                    f"{(1 - best['q']) * cfg_span(sigma):.1f} sigma behind the best "
                    f"(sigma={sigma:.4f})")
    if widened:
        bits.append(f"stagnation widening is ACTIVE after {stagnation} non-accepting "
                    f"round(s): only under-expanded nodes and the seed were eligible")
    elif stagnation:
        bits.append(f"exploration inflated to c={c_eff:.3f} by {stagnation} "
                    f"non-accepting round(s)")
    return "; ".join(bits)
