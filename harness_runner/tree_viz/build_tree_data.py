#!/usr/bin/env python3
"""Extract a harness-evolution memory tree into the single JSON the viewer reads.

    python3 build_tree_data.py <memory_root> [-o data.json]

The viewer (index.html) is static and fetches `data.json` from its own directory, so the
default output lands next to it. Every field here is read from the memory tree as the loop
wrote it -- nothing is recomputed, so the page cannot disagree with `evolve.py status`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

# The rung ladder, worst to best. Order matters: the viewer renders bars in this order and
# the fitness table is keyed by it, so a rung added to the loop must be added here too.
RUNGS = ("no_answer", "no_elaborate", "incomplete", "compiles", "incomplete_faithful", "solved")
RUNG_LABEL = {
    "no_answer": "nothing written",
    "no_elaborate": "doesn't compile",
    "incomplete": "incomplete (sorry)",
    "compiles": "compiles, unverified",
    "incomplete_faithful": "faithful, unproven",
    "solved": "solved",
}
RUNG_VALUE = {"no_answer": 0.0, "no_elaborate": 0.05, "incomplete": 0.15,
              "compiles": 0.30, "incomplete_faithful": 0.50, "solved": 1.00}


def _json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.is_file() else {}


def build(root: Path) -> dict:
    log = {r["node"]: r for r in
           (json.loads(l) for l in (root / "evolution_log.jsonl").read_text().splitlines() if l.strip())}

    nodes = []
    for nj_path in sorted(root.rglob("node.json")):
        d = nj_path.parent
        nj, fj = _json(nj_path), _json(d / "fitness.json")
        sj, mj = _json(d / "eval" / "eval_summary.json"), _json(d / "mutation.json")
        lg = log.get(d.name, {})
        tools = sj.get("tool_calls") or {}
        nodes.append({
            "name": d.name,
            "parent": nj.get("parent"),
            "depth": nj.get("depth"),
            "round": nj.get("round"),
            # The seed has no log row: it is accepted by definition, not by the accept rule.
            "status": lg.get("status") or ("ACCEPT" if nj.get("parent") is None else "UNKNOWN"),
            "slug": nj.get("slug"),
            "axis": nj.get("axis"),
            "mechanism": nj.get("mechanism") or lg.get("mechanism"),
            "change_kind": lg.get("change_kind"),
            "change_scope": lg.get("change_scope"),
            "fitness": fj.get("fitness"),
            "parent_fitness": fj.get("parent_fitness"),
            "delta": lg.get("delta_vs_parent"),
            "best_at_decision": lg.get("best_at_decision"),
            "se_delta": lg.get("se_delta"),
            "confidence": lg.get("confidence"),
            "sigma": fj.get("sigma_estimate"),
            "ceiling": fj.get("achievable_ceiling"),
            "progress": fj.get("progress_index"),
            "diff": nj.get("diff"),
            "rungs": fj.get("rung_counts"),
            "rung_delta": lg.get("rung_delta"),
            "fitness_by_domain": sj.get("fitness_by_domain"),
            "by_domain": fj.get("rung_counts_by_domain"),
            "target_failure": mj.get("target_failure"),
            "predicted_delta": (mj.get("prediction") or {}).get("fitness_delta"),
            "turn_budget": mj.get("turn_budget"),
            # Top tools only: the tail is a long list of single calls that tells you nothing
            # and would dominate the panel.
            "tools": dict(sorted(tools.items(), key=lambda kv: -kv[1])[:12]) or None,
            "turns": sj.get("turns"),
            "counts": sj.get("counts"),
            "stop_reasons": sj.get("stop_reasons"),
            "primary_failures": sj.get("primary_failures"),
            "erosion": sj.get("erosion_flags"),
        })

    if not nodes:
        raise SystemExit(f"no node.json found under {root} -- is that a memory root?")

    seed = next((n for n in nodes if n["parent"] is None), nodes[0])
    best = max((n for n in nodes if n["fitness"] is not None), key=lambda n: n["fitness"])
    cfg = _json(root / "config.snapshot.json")
    return {
        "meta": {
            "root": str(root),
            "n_problems": seed.get("rungs") and sum(seed["rungs"].values()),
            "ceiling": seed.get("ceiling"),
            "sigma": seed.get("sigma"),
            "seed": seed["name"],
            "seed_fitness": seed["fitness"],
            "best": best["name"],
            "best_fitness": best["fitness"],
            "rounds": max(n["round"] for n in nodes),
            "n_accept": sum(1 for n in nodes if n["status"] == "ACCEPT"),
            "n_reject": sum(1 for n in nodes if n["status"] == "REJECT"),
            # The served model is recorded per node in fitness.json, not in the config --
            # the config names an endpoint, and what that endpoint serves is probed at run time.
            "model": ((_json(root / seed["name"] / "fitness.json").get("endpoint") or {})
                      .get("served_models") or [None])[0],
            "mutator": ((cfg.get("raw") or {}).get("mutator") or {}).get("model"),
            "rungs": list(RUNGS),
            "rung_label": RUNG_LABEL,
            "rung_value": RUNG_VALUE,
        },
        "nodes": nodes,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("memory_root", type=Path)
    ap.add_argument("-o", "--out", type=Path,
                    default=Path(__file__).resolve().parent / "data.json")
    a = ap.parse_args()
    data = build(a.memory_root)
    a.out.write_text(json.dumps(data, indent=1))
    m = data["meta"]
    print(f"{a.out}: {len(data['nodes'])} nodes, {m['n_accept']} accept / {m['n_reject']} reject, "
          f"{m['seed_fitness']:.4f} -> {m['best_fitness']:.4f} (ceiling {m['ceiling']:.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
