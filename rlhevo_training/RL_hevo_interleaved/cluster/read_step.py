#!/usr/bin/env python3
"""Read the SIGNALS out of a finished RL step, not just its exit code.

    cluster/read_step.py <run_dir>
    cluster/read_step.py <run_dir> --compare <ablation C node>/eval/host_grades.jsonl

WHY THIS EXISTS
    "exit 0" has never once been the interesting fact about a step. Every expensive failure in
    this project looked healthy at the exit code and was visible in one of these numbers.
    Read them TOGETHER -- each one alone has been misleading at least once.

    THE FIELD NAMES HERE WERE READ OFF A REAL STEP RECORD, NOT GUESSED. The first version of
    this file invented `rung_counts`, `ai_turns` and a flat rollout row; the real names are
    `histogram`, `history_entries`, and one row per PROBLEM with a nested `rollouts` list. It
    printed all-zeros against a real run and would have done so at the worst moment.
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import statistics

# Ablation C, best harness (d05_r08), 300 problems -- the reference every line compares to.
C = {"wrote": "299/300", "median_s": 232, "p90_s": 732, "killed": "0/300", "turns": 29,
     "solved": 210, "fitness": 0.7677}
# Two measured RL runs, for orientation.
THINK_OFF_TOKENS, THINK_ON_TOKENS = 4227, 9737


def _rows(p: pathlib.Path) -> list[dict]:
    if not p.is_file():
        return []
    out = []
    for line in p.read_text(errors="replace").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out


def _flat(raw: list[dict]) -> list[dict]:
    """raw_rollouts.jsonl is one row per PROBLEM with a nested `rollouts` list."""
    out = []
    for r in raw:
        for ro in (r.get("rollouts") or []):
            d = dict(ro)
            d["uuid"] = r.get("uuid")
            d["domain"] = r.get("domain")
            out.append(d)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=pathlib.Path)
    ap.add_argument("--compare", type=pathlib.Path, default=None)
    a = ap.parse_args()

    steps = sorted((a.run_dir / "steps").glob("*/summary.json"))
    if not steps:
        print(f"NO STEP RECORD under {a.run_dir}/steps.")
        print("The step did not finish GRADING. That is a result, not an absence -- read")
        print("slurm_*.out for where it stopped, and remember the tail is usually the SYMPTOM.")
        return 1

    for sp in steps:
        s = json.loads(sp.read_text())
        print(f"\n=== {sp.parent.name} " + "=" * 54)
        n = int(s.get("rollouts") or 0)
        print(f"  mean_reward        {s.get('mean_reward')}        <- C fitness {C['fitness']}")
        print(f"  rollouts/groups    {n} / {s.get('groups')}   with gradient "
              f"{s.get('groups_with_gradient')} ({s.get('gradient_fraction')})")

        h = s.get("histogram") or {}
        wrote = n - int(h.get("no_answer", 0))
        print(f"  histogram          {h}")
        print(f"  wrote an answer    {wrote}/{n}"
              f"{'' if not n else f' ({100*wrote/n:.0f}%)'}        <- C {C['wrote']}")

        # 1. THINKING. `mean_trained_tokens` is the cheapest proxy and it is decisive:
        #    4,227 was the run with reasoning_effort dropped; 9,737 the same config with it on.
        mt = s.get("mean_trained_tokens")
        verdict = ""
        if isinstance(mt, (int, float)):
            verdict = ("  <- looks THINKING-OFF" if mt < 1.3 * THINK_OFF_TOKENS
                       else "  <- consistent with thinking ON")
        print(f"  mean_trained_tok   {mt}{verdict}"
              f"   (off~{THINK_OFF_TOKENS}, on~{THINK_ON_TOKENS})")

        # 2. THE GRADING BARRIER. `missing` > 0 means the grader could not see those
        #    workspaces, which `classify` reads as no_answer -- a low mean reward that is an
        #    INFRASTRUCTURE failure wearing a result's clothes.
        g = (s.get("grading") or {}).get("regrade") or {}
        flag = "  <- WORKSPACES UNREACHABLE, the reward is not real" if g.get("missing") else ""
        print(f"  regrade            {g}{flag}")
        print(f"  truncated {s.get('truncated')}   no_model_call {s.get('no_model_call')}"
              f"   prompt_over_budget {s.get('prompt_over_budget')}"
              f"   max_prompt {s.get('prompt_tokens_max')}")

        ros = _flat(_rows(sp.parent / "eval" / "raw_rollouts.jsonl"))
        if not ros:
            print("  raw_rollouts       MISSING -- cannot read per-rollout signals")
            continue

        # 3. THE CLOCK. The one number that separates a working harness from a thrashing cache.
        secs = [r["elapsed_sec"] for r in ros if isinstance(r.get("elapsed_sec"), (int, float))]
        if secs:
            ss = sorted(secs)
            killed = sum(1 for r in ros if "limit" in str(r.get("stop_reason") or "").lower()
                         or "killed" in str(r.get("stop_reason") or "").lower())
            print(f"  elapsed_sec        median {statistics.median(ss):.0f}  "
                  f"p90 {ss[max(0, int(.9*len(ss))-1)]:.0f}  max {ss[-1]:.0f}"
                  f"        <- C median {C['median_s']}, p90 {C['p90_s']}")
            print(f"  hit a limit        {killed}/{len(ros)}        <- C killed {C['killed']}")

        hist = [int(r.get("history_entries") or 0) for r in ros]
        if hist:
            print(f"  history_entries    median {statistics.median(hist):.0f}"
                  f"        <- C median {C['turns']}  (130 was the thinking-off run)")

        # 4. reasoning_effort -- WHAT THE HARNESS ASKED FOR, WHICH IS NOT WHAT IT GOT.
        #     This field is the harness's own config, so it reads 'high' even when the prompt
        #     rendered 'none'. Measured on the collapsed run: reasoning_effort 'high' on 201
        #     rollouts while `mean_trained_tokens` was 4,227, i.e. thinking was OFF. The two
        #     DISAGREEING is the bug -- the shim now compares them per session and records it
        #     in shim_errors. So read this line together with mean_trained_tok above, never
        #     alone, and treat 'high' here as a claim rather than evidence.
        eff = collections.Counter(str((r.get("model") or {}).get("reasoning_effort"))
                                  for r in ros)
        note = "  <- the REQUEST; cross-check mean_trained_tok for what happened"
        if set(eff) - {"high"}:
            note = "  <- MUST be 'high'; a 'None' here is a rollout that never called the model"
        print(f"  reasoning_effort   {dict(eff)}{note}")

        # 5. TOOLS. 70 m_lean_* against 405 bash was a model that HAD its tools and would not
        #    use them -- a harness finding, not an infrastructure one.
        tools = collections.Counter()
        for r in ros:
            for k, v in (r.get("tool_calls") or {}).items():
                tools[k] += int(v or 0)
        lean = sum(v for k, v in tools.items() if k.startswith("m_lean"))
        bash = tools.get("bash", 0)
        led = "LEAN-LED" if lean > bash else "BASH-LED  <- not using its Lean tools"
        print(f"  tool mix           m_lean_* {lean}  bash {bash}  {led}")
        print(f"  top tools          {dict(tools.most_common(6))}")

        # 6. The budget_reserve livelock: every exploration call denied past RESERVE_HARD.
        res = [int((r.get("hook_state") or {}).get("reserve_calls") or 0) for r in ros]
        if any(res):
            print(f"  reserve_calls      median {statistics.median(res):.0f}  max {max(res)}"
                  f"        (denials past 3700 s are uncapped -- a known livelock)")

        stops = collections.Counter(str(r.get("stop_reason"))[:44] for r in ros)
        print(f"  stop_reasons       {dict(stops.most_common(4))}")
        errs = collections.Counter(str(r.get("agent_error"))[:50] for r in ros
                                   if r.get("agent_error"))
        if errs:
            print(f"  agent_error        {dict(errs.most_common(4))}")

        # ---- the A/B ----------------------------------------------------------------
        if a.compare and a.compare.is_file():
            ours = {}
            for r in _rows(sp.parent / "eval" / "host_grades.jsonl"):
                if r.get("uuid"):
                    ours.setdefault(r["uuid"], r)
            theirs = {}
            for r in _rows(a.compare):
                if r.get("uuid"):
                    theirs.setdefault(r["uuid"], r)
            both = sorted(set(ours) & set(theirs))
            print(f"\n  --- A/B vs {a.compare.parent.parent.name}: {len(both)} shared uuid(s) "
                  f"of {len(ours)} ours / {len(theirs)} theirs ---")
            if not both:
                print("      NO OVERLAP. The two arms describe DIFFERENT problems and their")
                print("      numbers cannot be subtracted -- this is exactly how 'RL 6% vs")
                print("      C 70%' was quoted all day and meant nothing. Use --uuids-from.")
            else:
                ok = sum(1 for u in both if bool(ours[u].get("exit_ok"))
                         == bool(theirs[u].get("exit_ok")))
                rl_ok = sum(1 for u in both if ours[u].get("exit_ok"))
                c_ok = sum(1 for u in both if theirs[u].get("exit_ok"))
                print(f"      compiles:  RL {rl_ok}/{len(both)}   C {c_ok}/{len(both)}   "
                      f"agree on {ok}/{len(both)}")
                print("      per-uuid disagreements (** = differ):")
                shown = 0
                for u in both:
                    o, t = ours[u], theirs[u]
                    if bool(o.get("exit_ok")) == bool(t.get("exit_ok")) or shown >= 12:
                        continue
                    shown += 1
                    print(f"      ** {u[:42]:42s} rl={str(o.get('exit_ok')):5s} "
                          f"C={str(t.get('exit_ok')):5s}  {str(o.get('rejected_because'))[:30]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
