#!/usr/bin/env python3
"""End-to-end dry run: build a memory, synthesise evaluations, score, report, select, render
the mutator prompt. No cluster, no GPU, no Lean.

This is the test that catches the failures unit tests do not: a placeholder that never got
filled, a report section that is empty because a field was renamed, a prompt that has grown to
40 kB, a selection rule that picks the same parent every round. Run it after any change to the
fitness table, the report, the selection rule or the prompt.

    python3 tests/e2e.py [--keep] [--rounds 6]
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

HEV = Path(__file__).resolve().parents[1]
for p in (str(HEV), str(HEV / "tests")):
    if p not in sys.path:
        sys.path.insert(0, p)

from hevo import fitness, loop, memory as M, report, roundstate, selection  # noqa: E402
from hevo import prompt_round                                              # noqa: E402
from hevo.config import Config                                             # noqa: E402
from hevo.io_utils import iter_jsonl                                       # noqa: E402
from synth import DEFAULT_MIX, synth_eval                                  # noqa: E402

fails: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"   [{detail}]" if detail else ""))
    if not ok:
        fails.append(name)


def _score(cfg, node, mix, seed):
    synth_eval(cfg, node, seed=seed, mix=mix)
    recs = list(iter_jsonl(node.eval_jsonl))
    fit = fitness.score_records(cfg, recs)
    summary = report.summarise(cfg, node, fit)
    summary.setdefault("turns", {})["turn_budget"] = 60
    report.write_summary(node, summary)
    report.write_report(cfg, node, summary)
    report.write_trajectories(node, summary)
    return fit, summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", action="store_true", help="do not delete the temp memory root")
    ap.add_argument("--rounds", type=int, default=6)
    a = ap.parse_args()

    tmp = Path(tempfile.mkdtemp(prefix="hevo_e2e_"))
    gold = Path(tempfile.mkdtemp(prefix="hevo_e2e_gold_"))
    cfg = Config.load()
    cfg = replace(cfg, rounds=a.rounds,
                  paths=replace(cfg.paths, memory_root=tmp, gold_root=gold))

    print("\n=== init ===")
    mem = loop.init(cfg)
    check("seed node created", mem.seed is not None and mem.seed.name == "d00_r00")
    check("gold is outside the memory root",
          not str(gold).startswith(str(tmp)) and (gold / "gold.jsonl").is_file())
    check("task set frozen", (tmp / "task_set" / "eval_set.jsonl").is_file())
    from hevo.prompt_round import GUIDE, render_guide
    raw_guide = GUIDE.read_text()
    rung_vals = {f"{v:.2f}" for v in cfg.fitness.rungs.values() if v not in (0.0, 1.0)}
    check("the guide hardcodes no rung value (it is rendered from config)",
          not any(f"| {v} |" in raw_guide for v in rung_vals),
          f"looked for {sorted(rung_vals)}")
    check("the rendered guide has no unfilled placeholder",
          "{{" not in render_guide(cfg))
    check("the rendered guide carries the current ladder",
          all(f"| {v:.2f} |" in render_guide(cfg) for v in cfg.fitness.rungs.values()))
    check("only two prompt files exist",
          sorted(p.name for p in (HEV / "prompts").iterdir())
          == ["MUTATOR_GUIDE.md", "round_prompt.md.tmpl"])

    print("\n=== round 0: the seed ===")
    fit, summary = _score(cfg, mem.seed, DEFAULT_MIX, 1)
    check("seed fitness in range", 0.0 < fit.fitness < 1.0, f"{fit.fitness:.4f}")
    check("measurement valid", fit.valid, str(fit.invalid_reasons)[:120])
    check("denominator is the whole task set", fit.n == cfg.task_set.size)
    check("ceiling is not lowered by harness failures",
          fit.achievable_ceiling > 0.9, f"ceiling {fit.achievable_ceiling:.3f}")
    check("sigma reported", 0 < fit.sigma_estimate < 0.05, f"{fit.sigma_estimate:.4f}")
    check("report has a rung histogram",
          "Rung histogram" in mem.seed.eval_report.read_text())
    check("trajectories rendered",
          len(list((mem.seed.eval_dir / "trajectories").glob("*.md"))) >= 5)
    M.write_status(mem.seed, status=M.ACCEPT, fitness=fit.fitness, parent_fitness=None,
                   best_at_decision=None, fitness_fingerprint=cfg.fitness_fingerprint,
                   evaluated=f"{fit.n}/{fit.n}", reason="seed baseline")
    mem = M.scan(cfg)
    report.append_log(mem, report.log_entry(cfg, mem, mem.get("d00_r00"), summary,
                                            round_no=0, status=M.ACCEPT,
                                            best_at_decision=None,
                                            selection_reason="seed", stagnation=0))
    loop.refresh_views(cfg, mem)

    print("\n=== mutation rounds (synthetic outcomes) ===")
    # A trajectory that improves, then stalls -- the shape the selection rule must cope with.
    improving = [0.02, 0.03, -0.01, -0.005, -0.02, 0.0]
    picked: list[str] = []
    prompts: list[int] = []
    for r in range(1, a.rounds + 1):
        mem = M.scan(cfg)
        log = report.load_log(mem)
        stag = roundstate.stagnation(roundstate.all_rounds(mem.rounds_dir))
        sel = selection.select(cfg, mem, round_no=r, stagnation=stag, round_history=log)
        picked.append(sel.parent.name)

        child_dir = sel.parent.path / M.node_dir_name(sel.parent.depth + 1, r)
        prompt = prompt_round.render_prompt(cfg, mem, round_no=r, sel=sel,
                                            child_dir=child_dir, log=log)
        prompts.append(len(prompt))
        (tmp / f"_prompt_r{r}.md").write_text(prompt)

        # Nudge the mix so the child's fitness moves by roughly the scripted delta.
        delta = improving[(r - 1) % len(improving)]
        mix = dict(DEFAULT_MIX)
        shift = delta / max(cfg.fitness.rungs["solved"], 1e-9)
        mix["solved"] = max(0.0, mix["solved"] + shift)
        mix["no_elaborate"] = max(0.0, mix["no_elaborate"] - shift)

        child = M.create_node(cfg, parent=mem.get(sel.parent.name), round_no=r,
                              harness_text=sel.parent.harness_path.read_text()
                              + f"\n# round {r} mutation\nX_{r} = {r}\n")
        import json
        child.mutation_path.write_text(json.dumps({
            "slug": f"mechanism_{r}", "axis": "ABCDEFG"[r % 7],
            "change_kind": "control_flow", "change_scope":
                "structural" if stag >= cfg.selection.stagnation_widen_after else "focused",
            "target_failure": "truncated at the turn cap",
            "hypothesis": f"h{r}", "mechanism": f"synthetic mechanism {r}",
            "changes": [{"axis": "B", "mechanism": f"synthetic mechanism {r}"}],
            "prediction": {"fitness_delta": delta}, "faithfulness_risk": "none",
            "symbols_touched": ["TASK"], "self_critique": "synthetic"}))
        M.write_node_json(cfg, child, mem.get(sel.parent.name))

        cfit, csummary = _score(cfg, child, mix, 100 + r)
        best = mem.best_fitness()
        status = (M.ACCEPT if cfit.fitness > (best or 0) + cfg.fitness.accept_margin
                  else M.REJECT)
        M.write_status(child, status=status, fitness=cfit.fitness,
                       parent_fitness=sel.parent.fitness, best_at_decision=best,
                       fitness_fingerprint=cfg.fitness_fingerprint,
                       evaluated=f"{cfit.n}/{cfit.n}", reason="synthetic")
        st = roundstate.RoundState.load(mem.rounds_dir, r)
        st.advance(roundstate.DECIDED, parent=sel.parent.name, child=child.name,
                   fitness=cfit.fitness, status=status, stagnation=stag)
        mem = M.scan(cfg)
        report.append_log(mem, report.log_entry(cfg, mem, mem.get(child.name), csummary,
                                                round_no=r, status=status,
                                                best_at_decision=best,
                                                selection_reason=sel.reason,
                                                stagnation=stag))
        loop.refresh_views(cfg, mem)
        print(f"  r{r}: parent {sel.parent.name} -> {child.name} "
              f"f={cfit.fitness:.4f} {status}  (stag {stag}, "
              f"{'WIDENED' if sel.widened else 'normal'})")

    print("\n=== checks ===")
    mem = M.scan(cfg)
    check("every round produced a node", len(mem.nodes) == a.rounds + 1)
    check("selection visited more than one parent", len(set(picked)) > 1,
          f"picked {picked}")
    n_cap = cfg.selection.max_consecutive_selections
    runs = []
    for name in picked:
        if runs and runs[-1][0] == name:
            runs[-1][1] += 1
        else:
            runs.append([name, 1])
    check(f"no parent picked more than {n_cap}x in a row",
          all(r[1] <= n_cap for r in runs), f"{picked} -> runs {runs}")
    check("tree renders", "MEMORY TREE" in (tmp / "MEMORY_TREE.txt").read_text())
    check("evolution log has one line per round",
          len(list(iter_jsonl(mem.log_jsonl))) == a.rounds + 1)
    log = list(iter_jsonl(mem.log_jsonl))
    check("log carries rung deltas", any(e.get("rung_delta") for e in log[1:]))
    check("log carries confidence labels", all(e.get("confidence") for e in log[1:]))
    check("prompt size is sane (2k-10k tokens)",
          all(8_000 <= n <= 40_000 for n in prompts),
          f"chars {min(prompts)}..{max(prompts)} (~{min(prompts)//4}..{max(prompts)//4} tok)")
    check("no unfilled placeholders in any prompt",
          not any("{{" in (tmp / f"_prompt_r{r}.md").read_text()
                  for r in range(1, a.rounds + 1)))

    # WHAT THE MUTATOR MUST BE TOLD, asserted rather than hoped for. A prompt can render
    # cleanly, fit the budget and still omit the one thing that decides whether a round is
    # useful -- and a dropped paragraph leaves no trace anywhere.
    _prompt = (tmp / f"_prompt_r{a.rounds}.md").read_text()
    # THE ASYMMETRY, which lives in the GUIDE -- `mutator.py` renders it and writes it to
    # `guide.md`, "exactly what the session was given", alongside the round prompt. The reward
    # compares the agent's Lean to a GOLD the agent never sees, so a mutator that does not know
    # this will try to fix semantic failures with mechanisms the agent cannot run -- or, worse,
    # by building the answer in.
    from hevo.prompt_round import render_guide
    _guide = render_guide(cfg)
    check("the guide explains what the agent sees vs what the reward compares",
          "the agent sees" in _guide and "the reward compares" in _guide)
    check("...and that predicting the gold from English IS the task",
          "Predicting the gold IS the task" in _guide)
    check("...and separates that from building the answer in",
          "building the answer in" in _guide)
    check("...and the guide still renders with no unfilled placeholder", "{{" not in _guide)
    # THE CERTIFICATES. The rung says an instance scored 0.05; only the certificate says why,
    # and only the SEMANTIC section distinguishes a statement that is too WEAK from one that is
    # too STRONG -- two failures needing opposite harness changes.
    check("the prompt points at the per-instance certificates",
          "reward_certificate" in _prompt)
    check("...and explains the WEAKER/STRONGER asymmetry the scalar cannot carry",
          "WEAKER than the English" in _prompt and "STRONGER" in _prompt)
    idx = tmp / "memory_index.json"
    check("index written", idx.is_file())

    # Log re-append must not duplicate a round.
    report.append_log(mem, log[-1])
    check("log append is idempotent per round",
          len(list(iter_jsonl(mem.log_jsonl))) == a.rounds + 1)

    print(f"\nmemory root: {tmp}")
    print(f"prompts:     {tmp}/_prompt_r*.md")
    if not a.keep:
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.rmtree(gold, ignore_errors=True)
        shutil.rmtree(Path(str(tmp) + ".hevo-state"), ignore_errors=True)
    print(f"\n{'ALL PASS' if not fails else f'{len(fails)} FAILURE(S): {fails}'}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
