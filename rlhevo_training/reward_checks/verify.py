#!/usr/bin/env python3
"""IS THE REWARD DEPLOYABLE HERE? Run this on any machine that will score a rollout.

    /home/USER/lean_env/bin/python3 rlhevo_training/reward_checks/verify.py
    ... --lean      also compile a file and run BEq+ (slow; proves the toolchain, not just the paths)

WHY A SEPARATE VERIFIER. The reward runs on the VM that drives the loop AND on a ClusterA compute
node inside a container, and the failure that matters -- a path that exists on one and not the
other -- is invisible until a rollout is already three hours in. Everything here is a question
that can be answered in seconds BEFORE a reservation starts, and each answer names the thing to
fix rather than just failing.

Exit 0 only if the reward can actually score a rollout on this machine.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

_p = _f = _w = 0


def say(good, label, detail=""):
    global _p, _f
    if good: _p += 1
    else: _f += 1
    print(f"  {'OK  ' if good else 'FAIL'}  {label}" + (f"   [{detail}]" if detail else ""))


def ok(label, cond=True, detail=""):
    say(bool(cond), label, detail)


def bad(label, detail=""):
    say(False, label, detail)


def warn(label, detail=""):
    global _w; _w += 1; print(f"  WARN  {label}" + (f"   [{detail}]" if detail else ""))


def section(t): print(f"\n=== {t} ===")


def main(argv: list[str]) -> int:
    deep = "--lean" in argv

    section("1. the ladder and the checks agree on the rungs")
    import reward as R
    from reward_checks import CheckResult, consolidate           # noqa: F401
    names = set(R.OUTCOMES)
    ok("reward.py defines six rungs", len(names) == 6, ", ".join(R.OUTCOMES))
    ok("every rung has a value", set(R.DEFAULT_REWARDS) == names)
    chain_ok = all(R.DEFAULT_REWARDS[a] < R.DEFAULT_REWARDS[b] for a, b in
                   zip(R.OUTCOMES, R.OUTCOMES[1:]))
    say(chain_ok, "the ladder is strictly increasing",
        " < ".join(f"{R.DEFAULT_REWARDS[o]:.2f}" for o in R.OUTCOMES))
    say(R.BREVITY_BAND <= 0.5, "the brevity band is a deduction, not a rung",
                                           f"band={R.BREVITY_BAND}")

    section("2. the pipeline config agrees with reward.py")
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "RL_hevo_interleaved"))
        from rlhevo.config import Config
        cfg = Config.load(Path(__file__).resolve().parents[1] / "RL_hevo_interleaved" / "config.yaml")
        (ok if set(cfg.reward.rungs) == names else bad)(
            "config.reward.rungs names exactly reward.py's rungs")
        (ok if abs(cfg.reward.brevity_band - R.BREVITY_BAND) < 1e-9 else warn)(
            "config brevity_band matches reward.py",
            f"config={cfg.reward.brevity_band} code={R.BREVITY_BAND}")
        # VALUES, not just names. `check_reward_matches_shared_definition` compares the rung
        # NAMES -- they are a wire format -- and deliberately NOT the numbers, because the
        # table is fingerprinted and must be changeable for a rescore without editing code.
        # So a difference is REPORTED, not forbidden: a deliberate change should be visible in
        # the log and an accidental one should not be silent.
        if cfg.reward.rungs != R.DEFAULT_REWARDS:
            warn("config rung VALUES differ from reward.py's defaults (allowed, noted)",
                 f"config={cfg.reward.rungs}")
        else:
            ok("config rung values match reward.py's defaults")
        # THE DERIVATION THAT COULD ACTUALLY BREAK. hevo scores with `cfg.fitness.rungs`, which
        # `evolution.render_config` derives from `cfg.reward.rungs` -- so both levers share ONE
        # ladder by construction. If a refactor broke that, RL and hevo would be scored on
        # different tables, the epoch's keep-or-roll-back comparison would be meaningless, and
        # nothing in any log would say so.
        try:
            import tempfile
            import yaml as _y
            from rlhevo import evolution as _ev
            with tempfile.TemporaryDirectory() as _td:
                _out = _ev.render_config(cfg, epoch=0, seed_harness=cfg.harness_seed,
                                         api_base="", policy_id="verify",
                                         out=Path(_td) / _ev.CONFIG_NAME)
                _h = (_y.safe_load(Path(_out).read_text()).get("fitness") or {}).get("rungs")
            (ok if _h == cfg.reward.rungs else bad)(
                "the rendered hevo table IS the RL table (one ladder, both levers)",
                "identical" if _h == cfg.reward.rungs else f"hevo={_h}")
        except Exception as e:                                    # noqa: BLE001
            warn("could not render a hevo config to compare tables", f"{type(e).__name__}: {e}")
    except Exception as e:                                        # noqa: BLE001
        warn("pipeline config not loadable here", f"{type(e).__name__}: {e}")

    section("3. both consumers reach ONE evaluation")
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "harness_evolution"))
        from hevo import fitness
        ok("hevo.fitness imports the reward module", hasattr(fitness, "checks_from_record"))
        (ok if fitness.reward.__file__.endswith("reward.py") else bad)(
            "hevo and reward_checks share ONE reward module object")
        from reward_checks import combine
        say(fitness.reward is combine._reward, 
            "...and therefore one `Signals` class identity")
    except Exception as e:                                        # noqa: BLE001
        bad("hevo.fitness could not be imported", f"{type(e).__name__}: {e}")

    section("4. no hardcoded host paths in the scoring path")
    bad_paths = []
    for f in Path(__file__).resolve().parent.glob("*.py"):
        if f.name in ("test_checks.py", "stress_test.py", "verify.py", "beq_plus.py"):
            continue
        for i, line in enumerate(f.read_text().splitlines(), 1):
            code = line.split("#", 1)[0]
            if "/home/" in code or "/scratch/" in code or "/work/" in code:
                bad_paths.append(f"{f.name}:{i}")
    say(not bad_paths, "no absolute host path is baked into a module",
                                   ", ".join(bad_paths) or "clean")

    section("5. Lean is resolvable HERE")
    from reward_checks import env as E
    d = E.describe()
    for k, v in d.items():
        (ok if not v.startswith("UNRESOLVED") else bad)(f"{k} resolves", v[:90])

    section("6. the reward can score a rollout")
    from reward_checks import grade
    gold = "import Mathlib\ntheorem g (n : Nat) : n + 0 = n := by simp\n"
    gen = "import Mathlib\ntheorem mine (m : Nat) : m + 0 = m := by omega\n"
    r = grade(gen, gold, run_lean=False, run_beq=False)
    say(r.certificate and r.reward is not None, 
        "grade() returns a scalar AND a certificate with nothing verified",
        f"{r.outcome} {r.reward}")
    say(r.reward == 0.0, "...and an unverifiable rollout scores the BOTTOM",
                                     f"{r.reward}")
    if deep:
        import time
        t0 = time.time(); r = grade(gen, gold, run_beq=False)
        say(r.outcome != R.NOTHING_WRITTEN, 
            "real Lean compiled the candidate", f"{r.outcome} in {time.time()-t0:.1f}s")
        t0 = time.time(); r2 = grade(gen, gold)
        (say if r2.outcome == R.SOLVED else (lambda l, d='': warn(l, d)))(r2.outcome == R.SOLVED, 
            "real BEq+ matched an equivalent statement",
            f"{r2.outcome} {r2.reward:.4f} in {time.time()-t0:.1f}s")
    else:
        warn("Lean/BEq+ not exercised", "pass --lean to compile and run BEq+ for real")

    print(f"\n{_p} ok, {_w} warn, {_f} fail")
    print("DEPLOYABLE" if not _f else "NOT DEPLOYABLE")
    return 1 if _f else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
