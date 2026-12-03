#!/usr/bin/env python3
"""A gold-bearing corpus from the 771 LoCoLib VALIDATION instances, which ship with no Lean gold.

    /home/USER/lean_env/bin/python3 curation/build_val_gold_corpus.py --out data/training_sets/val_gold_v1

WHERE THE GOLD COMES FROM. `results/*_semanticEval.jsonl` holds, for every model the
benchmark was run on, up to 4 sampled formalizations per instance with their verdicts:
    TC   `LLM_Syntax?#k == "yes"`                          (compiled against Mathlib)
    SC   two judges (Claude, GPT), each an FL-vs-FL tier and an NL-vs-NL verdict
A sample is a gold CANDIDATE when it is TC and SC under the rule chosen by --sc-rule, using the
scorers of `evaluation/metrics.py` VERBATIM (loaded from that file, never re-implemented):
    strict   `consensus_semantic_score == 1.0`   both judges: FL `full`, NL not `no`   (default)
    or       `or_fl_and_nl_score == 1.0`         either FL judge `full`, both NL not `no`
An instance with no candidate is discarded.

A JUDGED-CORRECT FORMALIZATION IS NOT YET A GOLD. The reward compares every rollout against it, so
it must also pass `admit_golds`: no sorry/admit/native_decide, no type declarations of its own,
and grade(gold, gold) with real Lean + BEq+ is `solved`. Candidates are tried in a fixed order --
strongest judged agreement first, then shortest proof body (fewer places for an unmatched
auxiliary) -- and the first admitted one is the gold.

Output is the curated schema `hevo` loads (`train_<domain>.jsonl`), with provenance per row.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve()
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE.parents[1]))

from curation.admit_golds import _grade, static_reason              # noqa: E402

_FENCE = re.compile(r"```(?:lean4?|Lean4?)?\s*\n(.*?)```", re.S)


def _scorers() -> dict:
    """metrics.py's SC scorers, exec'd from the file so the definition cannot drift."""
    src = (REPO / "evaluation/metrics.py").read_text()
    block = src[src.index("_FL_TIER_TO_SCORE = "):src.index("def detect_num_judges")]
    ns: dict = {}
    exec(block, ns)                                                  # noqa: S102
    return ns


def lean_of(output: str) -> str:
    """The Lean inside an LLM_Output: the last fenced block, else the raw text if it is Lean."""
    blocks = _FENCE.findall(output or "")
    if blocks:
        return blocks[-1].strip() + "\n"
    t = (output or "").strip()
    return t + "\n" if t.startswith("import ") else ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--sc-rule", choices=("strict", "or"), default="strict")
    ap.add_argument("--max-tries", type=int, default=3, help="candidates graded per instance")
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ns = _scorers()
    score = ns["consensus_semantic_score"] if a.sc_rule == "strict" else ns["or_fl_and_nl_score"]

    val = {}
    for f in sorted((REPO / "data/locobench/val").glob("val_*.jsonl")):
        for line in f.open():
            r = json.loads(line)
            val[r["uuid"]] = r

    cands: dict[str, dict[str, dict]] = collections.defaultdict(dict)
    # EVERY judged file: the zero-shot model runs AND the harness ablations (B init, C best), which
    # a results-only scan missed (234 -> 236 strict, 415 -> 419 or).
    judged = sorted(list((REPO / "results").glob("*semanticEval*.jsonl"))
                    + list((REPO / "ablations").rglob("*semanticEval*.jsonl")))
    for f in judged:
        model = re.split(r"-zeroShot-|-(?:best|init)Harness-", f.name)[0] + (
            "" if "results" in str(f) else f"[{f.parent.parent.name}]")
        for line in f.open():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            u = r.get("uuid")
            if u not in val:
                continue
            for k in range(1, int(r.get("INFERENCE_SAMPLES") or 4) + 1):
                if str(r.get(f"LLM_Syntax?#{k}", "")).lower() != "yes":
                    continue
                if score(r, k, 2) != 1.0:
                    continue
                strict_ok = ns["consensus_semantic_score"](r, k, 2) == 1.0
                lean = lean_of(r.get(f"LLM_Output#{k}", ""))
                if not lean.strip():
                    continue
                h = hashlib.sha256(lean.encode()).hexdigest()[:16]
                c = cands[u].setdefault(h, {"lean": lean, "sources": [], "static": static_reason(lean),
                                            "strict": False})
                c["sources"].append(f"{model}#{k}")
                c["strict"] = c["strict"] or strict_ok

    # Order: statically admissible first, then most independent agreements, then shortest.
    order = {u: sorted(cs.values(), key=lambda c: (c["static"] is not None, not c["strict"],
                                                   -len(c["sources"]), len(c["lean"])))
             for u, cs in cands.items()}
    cache_path = out / "admission.jsonl"
    cache = {}
    if cache_path.is_file():
        for line in cache_path.open():
            v = json.loads(line)
            cache[v["key"]] = v

    picked: dict[str, dict] = {}
    tried = collections.Counter()
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        live: dict = {}

        def submit_next(u: str) -> None:
            while tried[u] < min(a.max_tries, len(order[u])) and u not in picked:
                c = order[u][tried[u]]
                tried[u] += 1
                key = f"{u}:{hashlib.sha256(c['lean'].encode()).hexdigest()[:16]}"
                if c["static"]:
                    cache.setdefault(key, {"key": key, "admitted": False, "reason": c["static"]})
                    continue
                if key in cache:
                    if cache[key]["admitted"]:
                        picked[u] = c
                    continue
                live[ex.submit(_grade, key, c["lean"])] = (u, c)
                return

        for u in order:
            submit_next(u)
        done = 0
        while live:
            f = next(as_completed(live))
            u, c = live.pop(f)
            v = f.result()
            v["key"] = v.pop("uuid")
            cache[v["key"]] = v
            with cache_path.open("a") as fh:
                fh.write(json.dumps(v, ensure_ascii=False) + "\n")
            if v["admitted"]:
                picked[u] = c
            else:
                submit_next(u)
            done += 1
            if done % 20 == 0:
                print(f"[val-gold] graded {done} in {time.time()-t0:.0f}s, admitted {len(picked)} "
                      f"of {len(order)} instances", flush=True)

    rows = collections.defaultdict(list)
    for u, c in picked.items():
        r = val[u]
        gold = c["lean"]
        rows[r["domain"]].append({
            "uuid": u, "domain": r["domain"], "source": r.get("source_name"),
            "source_name": r.get("source_name"), "source_subset": r.get("source_subset"),
            "informal_statement": r.get("informal_statement"), "informal_proof": r.get("informal_proof"),
            "input_nl-thm-proof-pair": r.get("input_nl-thm-proof-pair"),
            "output_lean-thm-proof-pair": gold, "formal_proof": gold,
            "sc_strict": c["strict"],
            "gold_provenance": (f"model-generated, TC yes, SC {'strict consensus' if c['strict'] else 'or-FL/and-NL'}"
                                f" 1.0, self-grade solved; from {', '.join(c['sources'][:6])}"),
        })
    for dom, rs in rows.items():
        with (out / f"train_{dom}.jsonl").open("w") as fh:
            for x in sorted(rs, key=lambda x: x["uuid"]):
                fh.write(json.dumps(x, ensure_ascii=False) + "\n")
    rej = collections.Counter(("static: " + v["reason"].split("(")[0].strip()) if v.get("outcome") is None
                              and not v["admitted"] else (v.get("outcome") or "admitted")
                              for v in cache.values())
    report = {"sc_rule": a.sc_rule, "val_instances": len(val), "with_candidate": len(order),
              "admitted": len(picked),
              "admitted_strict": sum(1 for c in picked.values() if c["strict"]),
              "by_domain": {d: len(v) for d, v in rows.items()},
              "by_source": dict(collections.Counter(x["source"] for v in rows.values() for x in v)),
              "candidate_verdicts": dict(rej)}
    (out / "REPORT.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
