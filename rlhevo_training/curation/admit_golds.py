#!/usr/bin/env python3
"""ADMIT A GOLD ONLY IF THE REWARD CAN PAY FULL MARKS AGAINST IT.

    /home/USER/lean_env/bin/python3 curation/admit_golds.py --cache <admission.jsonl> \
        [--hevo-per-domain 100 --rl-per-domain 700 --workers 12]
    then: build_hard_corpus.py --out <dir> --admission <admission.jsonl> ...  (same quotas)

A gold is the reference the reward compares every rollout against, so a bad gold is not one bad
row: it caps every rollout on that problem. The rule is the reward's own verdict:

    STATIC  no `sorry` / `admit` / `native_decide` (the last pulls in `Lean.ofReduceBool`, which
            completeness flags), at least one theorem, and NO type-level declarations of its own
            (def / abbrev / inductive / structure / class / instance / axiom / opaque). The agent
            sees only the NL, so it must invent its own types, and BEq+ cannot prove statements
            equivalent across two independently written types -- the row would pay ~0.30 for a
            perfect answer.
    DYNAMIC grade(gold, gold) with REAL Lean and REAL BEq+ must come back `solved`.

MEASURED, 12-row sample of curated_hard_v1/hevo: 5 failed the dynamic rule -- a custom inductive
(Mizar_Logic_050720), `native_decide` (Mizar_NumberTheory_045583), and two Mathlib golds whose
statement does not elaborate standalone (section `variable`s; equation-compiler `| ... =>` with
no `:=`). None of that is visible without running Lean.

GRADES ONLY WHAT WILL BE DRAWN. The builder walks each (domain, source) pool hardest-first; this
walks it the same way and grades the next few candidates until the quota is admitted or the pool
falls below the floor. The cache is append-only and keyed by uuid, so a rerun (or a larger quota)
never regrades a row.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))

from reward_checks.completeness import strip_comments                  # noqa: E402
from reward_checks.combine import declares_theorem                     # noqa: E402

_FORBIDDEN_TACTICS = re.compile(r"(?<![A-Za-z0-9_'.])(sorry|admit|native_decide)(?![A-Za-z0-9_'])")
_TYPE_DECL = re.compile(
    r"^\s*(?:@\[[^\]]*\]\s*)?(?:(?:private|protected|noncomputable|partial|unsafe|nonrec)\s+)*"
    r"(def|abbrev|inductive|structure|class|instance|axiom|opaque|constant)\b", re.M)


def static_reason(gold: str) -> str | None:
    """Why this gold can never be admitted, or None if it may be graded."""
    src = strip_comments(gold or "")
    if not declares_theorem(src):
        return "no theorem/lemma declared"
    m = _FORBIDDEN_TACTICS.search(src)
    if m:
        return f"uses `{m.group(1)}`"
    m = _TYPE_DECL.search(src)
    if m:
        return f"declares its own `{m.group(1)}` (not matchable from NL)"
    return None


def load_verdicts(cache: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    if cache.is_file():
        for line in cache.open():
            line = line.strip()
            if line:
                v = json.loads(line)
                out[v["uuid"]] = v
    return out


def _grade(uuid: str, gold: str) -> dict:
    """Worker: gold against itself. Each worker process holds its own BEq+ REPL."""
    from reward_checks import grade
    import reward
    t = time.time()
    try:
        r = grade(gold, gold)
        ok = r.outcome == reward.SOLVED
        # "--- SEMANTIC : 1.000 ---\n<text>\n\n--- BREVITY ..." -> <text>
        sem = r.certificate.split("--- SEMANTIC", 1)[-1].split("---", 2)[1].strip().splitlines()
        return {"uuid": uuid, "admitted": ok, "outcome": r.outcome, "reward": r.reward,
                "reason": None if ok else f"self-grade {r.outcome}",
                "semantic": " | ".join(sem[:3])[:300], "secs": round(time.time() - t, 1)}
    except Exception as e:                                        # noqa: BLE001
        return {"uuid": uuid, "admitted": False, "outcome": "error", "reward": None,
                "reason": f"grader raised {type(e).__name__}: {e}"[:300],
                "secs": round(time.time() - t, 1)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--hevo-per-domain", type=int, default=100)
    ap.add_argument("--hevo-floor", type=float, default=0.85)
    ap.add_argument("--rl-per-domain", type=int, default=700)
    ap.add_argument("--rl-floor", type=float, default=0.60)
    ap.add_argument("--mizar-share", type=float, default=0.5)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--only", choices=("hevo", "rl"), default=None)
    a = ap.parse_args()

    from curation import build_hard_corpus as B
    cache = Path(a.cache)
    cache.parent.mkdir(parents=True, exist_ok=True)
    verdicts = load_verdicts(cache)
    pools = B.build_pools()
    used_uuid: set[str] = set()
    used_stmt: set[str] = set()

    def record(v: dict) -> None:
        verdicts[v["uuid"]] = v
        with cache.open("a") as fh:
            fh.write(json.dumps(v, ensure_ascii=False) + "\n")

    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for name, per_domain, floor in (("hevo", a.hevo_per_domain, a.hevo_floor),
                                        ("rl", a.rl_per_domain, a.rl_floor)):
            # Cells, in the builder's order. Mathlib's quota is whatever Mizar could not fill,
            # so it is only known once Mizar is settled: two passes.
            for src_pass in ("mizar", "mathlib"):
                state = {}
                for dom in B.DOMAINS:
                    if src_pass == "mizar":
                        quota = round(per_domain * a.mizar_share)
                    else:
                        got_mz = sum(1 for r in pools[(dom, "mizar")]
                                     if r["uuid"] in used_uuid and r.get("_set") == name)
                        quota = per_domain - got_mz
                    state[dom] = {"quota": quota, "cursor": 0, "picked": 0, "inflight": 0}

                def top_up(dom: str) -> list:
                    """Submit candidates until admitted + in-flight covers the quota."""
                    st, pool, futs = state[dom], pools[(dom, src_pass)], []
                    while st["picked"] + st["inflight"] < st["quota"] and st["cursor"] < len(pool):
                        r = pool[st["cursor"]]; st["cursor"] += 1
                        if r["difficulty"] < floor:
                            st["cursor"] = len(pool); break
                        if r["uuid"] in used_uuid or r["_stmt"] in used_stmt:
                            continue
                        gold = r["output_lean-thm-proof-pair"]
                        v = verdicts.get(r["uuid"])
                        if v is None:
                            why = static_reason(gold)
                            if why:
                                v = {"uuid": r["uuid"], "admitted": False, "outcome": "static",
                                     "reward": None, "reason": why}
                                record(v)
                        if v is not None:
                            if v["admitted"]:
                                take(dom, r)
                            continue
                        f = ex.submit(_grade, r["uuid"], gold)
                        f.meta = (dom, r); st["inflight"] += 1; futs.append(f)
                    return futs

                def take(dom: str, r: dict) -> None:
                    used_uuid.add(r["uuid"]); used_stmt.add(r["_stmt"]); r["_set"] = name
                    state[dom]["picked"] += 1

                pending = set()
                for dom in B.DOMAINS:
                    pending.update(top_up(dom))
                t0, done = time.time(), 0
                while pending:
                    f = next(as_completed(pending))
                    pending.discard(f)
                    dom, r = f.meta
                    state[dom]["inflight"] -= 1
                    v = f.result(); record(v); done += 1
                    if v["admitted"] and state[dom]["picked"] < state[dom]["quota"] \
                            and r["_stmt"] not in used_stmt:
                        take(dom, r)
                    pending.update(top_up(dom))
                    if done % 10 == 0 or not pending:
                        print(f"[{name}/{src_pass}] graded {done} in {time.time()-t0:.0f}s  " +
                              "  ".join(f"{d[:6]}={s['picked']}/{s['quota']}"
                                        for d, s in state.items()), flush=True)
                print(f"== {name}/{src_pass}: " + ", ".join(
                    f"{d} {s['picked']}/{s['quota']}" for d, s in state.items()), flush=True)
            if a.only == name:
                break
    n_ok = sum(v["admitted"] for v in verdicts.values())
    print(f"cache: {len(verdicts)} verdicts, {n_ok} admitted -> {cache}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
