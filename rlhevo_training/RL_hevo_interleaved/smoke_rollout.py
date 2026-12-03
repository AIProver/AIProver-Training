#!/usr/bin/env python3
"""Run THE expensive primitive on real GPUs, end to end, and time it.

    harness -> vLLM (Leanstral, on the cluster) -> Lean type check -> BEq+ -> reward.py

This is the half of the pipeline that needs no verl: `rollout.run` drives containers on THIS
host against a remote GPU endpoint -- exactly how `harness_runner/keeper.sh` has been running
for days -- and `rollout.evaluate` produces the per-rollout Score that IS the RL reward and
whose mean IS the harness fitness.

WHY IT IS WORTH RUNNING BEFORE THE RL PHASE IS READY
    Every number this project reports comes through here. If the reward path is wrong, the RL
    half optimises the wrong thing and the evolution half measures the wrong thing, and no
    amount of verl correctness helps. It also produces the one measurement nothing else can
    give: how long a single rollout actually takes, which is what decides whether 20 steps of
    256 rollouts fits in a 24-hour allocation.

    python3 smoke_rollout.py --n 2 --api http://localhost:18052/v1
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from rlhevo import evolution, rollout, splits
from rlhevo.config import Config


def _hevo_config(cfg: Config):
    """The harness-evolution Config this smoke grades against.

    `hevo_config_for_smoke` overlays the two fields a smoke may not inherit from that
    package's own config -- the workspace root and the rung table. See its docstring.
    """
    from rlhevo import hevo_link
    if hasattr(evolution, "hevo_config_for_smoke"):
        return evolution.hevo_config_for_smoke(cfg)
    print("[smoke] WARNING: evolution.hevo_config_for_smoke is missing; grading against "
          "harness_evolution/config.yaml VERBATIM, whose workspace_root is not this loop's")
    return hevo_link.config().Config.load(
        str(Path(cfg.paths.harness_evolution) / "config.yaml"))


def _gold_uuids(hevo_cfg) -> set[str] | None:
    """The uuids BEq+ can actually score, or None if there is no gold file to read."""
    gold = Path(hevo_cfg.paths.gold_root) / "gold.jsonl"
    if not gold.is_file():
        print(f"[smoke] no gold at {gold}; BEq+ will skip every problem")
        return None
    out = set()
    for line in gold.read_text().splitlines():
        if line.strip():
            try:
                out.add(json.loads(line)["uuid"])
            except (ValueError, KeyError):
                continue
    return out



# ===========================================================================
# THE AGENT CONTRACT
#
# Every failure this pipeline has hit on ClusterA has had ONE shape: something the agent's
# environment must supply was silently absent, and nothing noticed until 8 GPUs had spent half
# an hour producing a batch of well-formed zeros. The list so far, each found by reading
# wreckage rather than by a check:
#
#   * the grader looked in <tag>/1/<uuid>, the runner wrote <tag>/rollout1/<uuid>
#   * workspaces sat on node-local /tmp while a single reward actor read them from another node
#   * LEAN_MCP_SITE defaulted to a ClusterB path that EXISTS on ClusterA and holds x86 objects,
#     so the MCP server never started and 23 m_lean_* tools vanished with nothing logged
#   * the model called `lean_loogle` when the registered name is `m_lean_loogle` -- the
#     signature of a tool schema that never reached it
#
# None of these needed a GPU to detect. They needed one rollout and four assertions. That is
# what this function is: the contract asserted in one place, cheaply, before anything expensive
# runs. A new failure of this shape should be added here, not discovered again.
# ===========================================================================
def check_contract(rollouts, ev, ws_root: Path) -> list[str]:
    """Assert the agent actually had, and used, the environment it was promised."""
    import collections
    import glob as _glob

    base = ws_root / rollouts.tag
    problems: list[str] = []

    # 1. the workspace exists where the GRADER will look for it, not merely somewhere
    dirs = sorted(base.glob("rollout*/*/"))
    if not dirs:
        problems.append(f"no workspace under {base}/rollout*/ -- the grader reads exactly this "
                        f"shape (runner.py:98); a divergent copy zeroes every reward")

    # 2. the tools the harness needs were REGISTERED with the agent runtime
    metas = sorted(_glob.glob(str(base / "rollout*/*/.vibe/logs/session/session_*/meta.json")))
    names: list[str] = []
    for m in metas[:1]:
        try:
            avail = (json.loads(Path(m).read_text()).get("tools_available") or [])
        except Exception:
            continue
        names = [(t.get("function") or {}).get("name") for t in avail]
    if not names:
        problems.append("could not read tools_available from any vibe session -- cannot tell "
                        "whether the agent was given its tools")
    else:
        missing = [t for t in ("write_file", "read_file", "bash", "grep") if t not in names]
        if missing:
            problems.append(f"tools NOT registered: {missing}. Without write_file the agent "
                            f"cannot produce an answer at all.")
        if not any(n and n.startswith("m_lean") for n in names):
            problems.append("no m_lean_* tools registered -- the Lean MCP server did not start. "
                            "Check LEAN_MCP_PY / LEAN_MCP_SITE for THIS architecture; the "
                            "harness default is a ClusterB path that also exists on ClusterA.")

    # 3. the schema actually REACHED the model. A model that has it uses the registered names;
    #    one that does not guesses, getting common names right and unusual ones wrong.
    used: collections.Counter = collections.Counter()
    for f in base.glob("rollout*/*/result.json"):
        try:
            tc = json.loads(f.read_text()).get("tool_calls")
        except Exception:
            continue
        if isinstance(tc, dict):
            used.update({k: int(v) for k, v in tc.items()})
    if used and names:
        invented = [k for k in used if k not in names]
        if invented:
            problems.append(f"the model called tools that are not registered: {invented}. That "
                            f"is what it looks like when the tool schema never reaches the "
                            f"model -- check that the shim forwards `tools` on the FIRST "
                            f"request of a session (shim.Shim.session caches per key).")

    # 4. an answer exists, and the reward can tell rollouts apart
    wrote = sum(1 for d in dirs if (d / "proj" / "Work.lean").is_file()
                and (d / "proj" / "Work.lean").stat().st_size > 0)
    if dirs and not wrote:
        problems.append(f"0 of {len(dirs)} rollouts wrote proj/Work.lean. Nothing downstream can "
                        f"score above the bottom rung, whatever the logs say.")
    rewards = {round(float(getattr(sc, "value", 0.0)), 4) for sc in (ev.scores or [])}
    if len(rewards) == 1:
        problems.append(f"every reward is identical ({rewards.pop()}). GRPO's within-group "
                        f"variance is then 0, so every advantage is 0 and the update is a no-op.")

    print(f"\n[contract] workspaces {len(dirs)} | wrote Work.lean {wrote} | "
          f"tools registered {len(names)} | tools used {dict(used.most_common(6))}")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--api", default="http://localhost:18052/v1")
    ap.add_argument("--n", type=int, default=2, help="problems")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--timeout", type=int, default=2700)
    ap.add_argument("--out", type=Path, default=Path.home() / "rlhevo_smoke")
    ap.add_argument("--no-semantic", action="store_true",
                    help="skip BEq+ (needs a Mathlib-loaded Lean REPL)")
    ap.add_argument("--any-uuid", action="store_true",
                    help="do not restrict to problems the gold file covers; the semantic "
                         "half will then SKIP and `compiles` is the best reachable outcome")
    a = ap.parse_args()

    cfg = Config.load(a.config)
    print(f"[smoke] endpoint {a.api}")
    print(f"[smoke] harness  {cfg.harness_seed}")

    # The task set comes from the frozen splits if they exist, so a smoke measures the same
    # problems the real run would. Falling back to the raw dataset would silently measure a
    # different distribution.
    try:
        s = splits.load(cfg)
        uuids = s["harness_dev"][:a.n]
        print(f"[smoke] {a.n} problems from harness_dev (splits {s.fingerprint[:12]})")
    except Exception as e:                                       # noqa: BLE001
        print(f"[smoke] no splits ({type(e).__name__}); run `interleave.py init` first")
        return 2

    # THE GOLD CHECK, BEFORE ANY GPU TIME IS SPENT.
    #
    # The semantic half of the reward -- everything above `compiles` -- is answered by
    # BEq+ against a gold `reference_lean`, and `grade_semantic_equivalence` SKIPS, with a
    # certificate rather than an error, any uuid the gold file does not cover. A smoke run
    # on uncovered problems therefore reports `compiles` as its best outcome and looks like
    # a working reward path when the top three rungs were never reachable. Measured
    # 2026-08-28: the first two `harness_dev` uuids scored `compiles`/0.30 with
    # `reason: "no gold reference_lean for this uuid"` on both.
    #
    # This borrows the gold from `hevo_cfg.paths.gold_root`, which for a smoke is harness
    # evolution's own root -- a DIFFERENT frozen 300 -- so the overlap with `harness_dev` is
    # small (14 of 1000) but nonzero. The real run does not have this problem: `render_config`
    # gives each epoch its own `gold_root` and `evolve.py controls` captures gold for that
    # epoch's task set.
    hevo_cfg = _hevo_config(cfg)
    covered = _gold_uuids(hevo_cfg)
    if covered is not None and not a.any_uuid:
        eligible = [u for u in s["harness_dev"] if u in covered]
        if not eligible:
            print(f"[smoke] NO harness_dev problem has gold in {hevo_cfg.paths.gold_root}; "
                  f"the semantic half cannot run and `compiles` would be the ceiling.\n"
                  f"        Pass --any-uuid to measure the type half only.")
            return 2
        if len(eligible) < a.n:
            print(f"[smoke] only {len(eligible)} of harness_dev has gold; running those")
        uuids = eligible[:a.n]
        print(f"[smoke] restricted to problems covered by {hevo_cfg.paths.gold_root} "
              f"({len(eligible)} eligible) so BEq+ can actually score")

    tasks = rollout.load_tasks(cfg, uuids)
    for t in tasks:
        mark = "" if covered is None or t.uuid in covered else "  [NO GOLD -> BEq+ will skip]"
        print(f"    {t.uuid}  domain={t.domain}  nl={len(t.nl)} chars  "
              f"gold={len(t.gold)} chars{mark}")

    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    r = rollout.run(cfg, tasks=tasks, harness=cfg.harness_seed, api_base=a.api,
                    directory=a.out, run_id="smoke", epoch=0, purpose="smoke",
                    rollouts_per_problem=1, workers=a.workers, timeout=a.timeout,
                    extra_args=cfg.harness_extra_args)
    rollout_s = time.time() - t0
    print(f"\n[smoke] rollout returncode={r.returncode} in {rollout_s:.0f}s "
          f"({rollout_s / max(1, len(tasks)):.0f}s per problem at {a.workers} workers)")
    print(f"[smoke] workspace tag {r.tag}")

    t1 = time.time()
    ev = rollout.evaluate(cfg, hevo_cfg, r, semantic=not a.no_semantic)
    grade_s = time.time() - t1

    print(f"\n[smoke] graded in {grade_s:.0f}s")
    print(f"[smoke] fitness (mean reward) = {ev.fitness:.4f}")
    print(f"[smoke] outcome histogram    = {json.dumps(ev.summary().get('histogram', {}))}")
    for sc in getattr(ev, "scores", [])[:10]:
        print(f"    {getattr(sc, 'uuid', '?')}  outcome={getattr(sc, 'outcome', '?')}  "
              f"reward={getattr(sc, 'value', '?')}")

    print(f"\n[smoke] TOTAL {rollout_s + grade_s:.0f}s for {len(tasks)} problem(s)")
    print(f"[smoke] extrapolated: one RL step of "
          f"{cfg.rl.problems_per_step * cfg.rl.rollouts_per_problem} rollouts at "
          f"{cfg.rl.max_concurrent_rollouts} concurrent would take about "
          f"{(rollout_s / max(1, len(tasks))) * cfg.rl.problems_per_step * cfg.rl.rollouts_per_problem / max(1, cfg.rl.max_concurrent_rollouts) / 3600:.1f} h")
    # The contract decides the exit code, not the return code. A runner that exits 0 having
    # produced nothing gradeable is the failure mode this whole file exists to catch.
    failures = check_contract(
        r, ev, Path(os.environ.get("AGENT_WS_ROOT") or cfg.paths.workspace_root))
    if failures:
        print("\n[contract] FAILED -- do not spend GPU-hours on this:")
        for f in failures:
            print(f"  - {f}")
        return 2
    print("[contract] OK -- the agent had its tools, wrote an answer, and the rewards differ")
    return 0 if r.returncode in (0, 3) else 1


if __name__ == "__main__":
    raise SystemExit(main())
