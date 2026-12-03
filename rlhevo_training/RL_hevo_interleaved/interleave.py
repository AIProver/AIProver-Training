#!/usr/bin/env python3
"""Interleaved RL and harness evolution.

    THE WHOLE THING, IN ONE PICTURE

        theta = the policy      (a HuggingFace model)
        phi   = the harness     (prompt, control flow, tool wiring)

        rollout(phi, theta, tasks)  ->  Rollouts        the ONE expensive operation
                     |
             +-------+-------+
             |               |
        mean reward      per-rollout
        = FITNESS        (tokens, reward)
             |               |
        evolve phi       train theta

        for each epoch:
            A. RL         phi frozen, theta moves     rl_train
            B. EVOLUTION  theta frozen, phi moves     harness_dev   (disjoint from rl_train)
            C. GATE       is the PAIR better?         joint_dev

    Alternation, not simultaneity: each lever moves against a frozen counterpart, because
    that is the only condition under which either measurement means anything.

    Both levers are scored by ONE definition, `rlhevo_training/reward.py`. The mean of it over
    a frozen task set is a harness's fitness; the same number on a single rollout is the RL
    reward. Neither package owns it.

    USAGE

        interleave.py init                 cut the splits, snapshot the config
        interleave.py verify               everything checkable without a GPU
        interleave.py status               where the run is, and the exact next command
        interleave.py step                 advance ONE phase and stop
        interleave.py run                  drive every remaining epoch
        interleave.py report               the run log, rendered

    Nothing daemonises. All state is on disk. Every phase is re-entrant, because the RL phase
    needs GPUs, the evolution phase needs the internet for the mutator, and the semantic pass
    needs a Mathlib-loaded Lean REPL -- and on this cluster those are not the same machine.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import traceback
from dataclasses import dataclass, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rlhevo import evolution, remote, report, rl, rollout, serving, splits, state  # noqa: E402
from rlhevo.config import Config, ConfigError                                       # noqa: E402


# ===========================================================================
# THE TWO LEVERS, AS ONE VALUE
# ===========================================================================
@dataclass(frozen=True)
class Levers:
    """What an epoch starts from and what it hands to the next one.

    Kept together because they are only ever meaningful as a pair: a fitness belongs to a
    (harness, policy), and the gate accepts or rejects the PAIR. Splitting them into two
    variables is how a run ends up reporting a harness delta that was really a policy delta.
    """

    harness: Path
    adapter: Path | None          # None = the base model, which IS the epoch-0 policy
    policy_id: str

    @staticmethod
    def initial(cfg: Config) -> "Levers":
        return Levers(harness=cfg.harness_seed, adapter=None, policy_id="base")

    def describe(self) -> dict:
        return {"harness": str(self.harness), "adapter": str(self.adapter or ""),
                "policy_id": self.policy_id}


# ===========================================================================
# THE CONTEXT
# ===========================================================================
@dataclass
class Ctx:
    cfg: Config
    run: state.Run
    split: splits.SplitSet
    local: bool = False

    @staticmethod
    def open(config_path: str | None, *, local: bool = False) -> "Ctx":
        cfg = Config.load(config_path)
        if not cfg.splits_dir().is_dir():
            raise ConfigError(f"no splits at {cfg.splits_dir()}; run `interleave.py init`")
        _check_snapshot(cfg)
        return Ctx(cfg=cfg, run=state.Run.open(cfg.run_root, cfg.epochs),
                   split=splits.load(cfg), local=local)

    def levers_before(self, epoch: int) -> Levers:
        """What epoch `n` starts from: the last DECIDED epoch's output, or the seed.

        Read from the recorded state rather than carried in memory, so `step` -- which runs
        one phase in a fresh process -- resumes onto exactly what `run` would have.
        """
        levers = Levers.initial(self.cfg)
        for e in self.run.epochs[:epoch]:
            got = e.data.get("levers_after")
            if e.done and got:
                levers = Levers(harness=Path(got["harness"]),
                                adapter=Path(got["adapter"]) if got.get("adapter") else None,
                                policy_id=got["policy_id"])
        return levers


def _check_snapshot(cfg: Config) -> None:
    """Refuse to run against a config whose FROZEN sections have drifted.

    `reward`, `splits` and the evolution task set decide what a number means, and this loop
    compares numbers across epochs. A drift does not make a later epoch worse; it makes the
    comparison meaningless, which is harder to notice and impossible to fix afterwards.
    """
    p = cfg.run_root / "config.snapshot.json"
    if not p.is_file():
        return
    was = json.loads(p.read_text())
    if was.get("fingerprint") != cfg.fingerprint:
        raise ConfigError(
            f"config fingerprint drift: this run was initialised with "
            f"{was.get('fingerprint')}, the config now hashes to {cfg.fingerprint}.\n"
            f"  was: {json.dumps(was.get('frozen'), indent=2, sort_keys=True)}\n"
            f"  now: {json.dumps(cfg.frozen, indent=2, sort_keys=True)}\n"
            f"Every number already recorded is in the old units. Start a new run root.")


# ===========================================================================
# A. THE RL PHASE          phi frozen, theta moves
# ===========================================================================
def rl_phase(ctx: Ctx, e: state.Epoch, levers: Levers) -> Levers:
    """Train the policy under the frozen harness. Returns the levers with theta advanced."""
    # Checked HERE and not only in `verify`, because this is the function that spends the
    # reservation. A cap the harness cannot land inside costs 48 GPU-hours and returns a batch
    # of well-formed zeros, and `run`/`step` never called verify.
    budget = _check_rollout_budget(ctx.cfg)
    if budget:
        raise RuntimeError("rollout budget: " + " ".join(budget))
    if e.at_least(state.RL_DONE):
        got = e.data.get("rl") or {}
        return replace(levers, adapter=Path(got["adapter"]) if got.get("adapter") else None,
                       policy_id=got.get("policy_id", levers.policy_id))

    e.advance(state.RL_RUNNING, levers_before=levers.describe())
    epoch_dir = ctx.cfg.epoch_dir(e.number)

    # The epoch's harness-evolution config is written BEFORE the RL phase, not at the start of
    # the evolution phase, and that ordering is load-bearing: it is the object the RL reward
    # is computed from as well as the one the harness is scored against. One config, both
    # levers -- or they are optimising two different functions with the same name.
    hevo_config = evolution.render_config(
        ctx.cfg, epoch=e.number, seed_harness=levers.harness,
        api_base="", policy_id=levers.policy_id,
        out=epoch_dir / "hevo" / evolution.CONFIG_NAME)

    result = rl.run(ctx.cfg, epoch=e.number, harness=levers.harness,
                    uuids=ctx.split["rl_train"], epoch_dir=epoch_dir,
                    hevo_config=hevo_config, adapter_in=levers.adapter, local=ctx.local)

    e.advance(state.RL_DONE, rl={"adapter": str(result.adapter or ""),
                                 "policy_id": result.policy_id,
                                 "steps": result.steps,
                                 "metrics": result.metrics})
    report.log(ctx.cfg, e.number, "rl", result.metrics
               | {"adapter": str(result.adapter or ""), "steps": result.steps})
    return replace(levers, adapter=result.adapter, policy_id=result.policy_id)


# ===========================================================================
# B. THE EVOLUTION PHASE   theta frozen, phi moves
# ===========================================================================
def evolution_phase(ctx: Ctx, e: state.Epoch, levers: Levers) -> Levers:
    """Evolve the harness under the frozen policy. Returns the levers with phi advanced.

    Round 0 of this phase re-evaluates the INCUMBENT harness under the new policy. That is not
    overhead: a fitness measured under theta_{e-1} is not comparable to one measured under
    theta_e, so the incumbent has to be re-baselined before any child can be judged against
    it -- and round 0 is that re-baseline. See DESIGN.md §3.
    """
    if e.at_least(state.EVOLVED):
        got = e.data.get("evolution") or {}
        return replace(levers, harness=Path(got["harness"])) if got.get("harness") else levers
    if ctx.cfg.evolution.rounds <= 0:
        # RL-ONLY RUNS. No round would be run, so no policy server is started for one: the
        # harness is carried forward unchanged and the epoch goes on to the gate.
        e.advance(state.EVOLVED, evolution={"harness": str(levers.harness), "accepted": False,
                                            "skipped": True})
        return levers

    e.advance(state.EVOLVING)
    epoch_dir = ctx.cfg.epoch_dir(e.number)
    ep = serving.endpoint(ctx.cfg, adapter=levers.adapter, policy_id=levers.policy_id,
                          epoch_dir=epoch_dir)
    print(f"[epoch {e.number}] evolution against {ep}", flush=True)
    try:
        evolution.run(ctx.cfg, epoch=e.number, seed_harness=levers.harness,
                      api_base=ep.api_base, policy_id=levers.policy_id, epoch_dir=epoch_dir)
    finally:
        serving.release(ep)

    champion, why = evolution.champion_or_incumbent(epoch_dir / "hevo", levers.harness)
    if why.get("accepted"):
        # Frozen outside the memory tree. The NEXT epoch's mutator gets a writable memory root;
        # a seed that pointed into this tree could be rewritten after the fact, and the tree
        # would still verify because its integrity baseline covers its own files, not a
        # foreign one.
        champion = evolution.freeze_champion(champion, epoch_dir / "harness.py")

    e.advance(state.EVOLVED, evolution={"harness": str(champion), **why})
    report.log(ctx.cfg, e.number, "evolution", why | {"harness": str(champion)})
    return replace(levers, harness=champion)


# ===========================================================================
# C. THE GATE              is the PAIR better?
# ===========================================================================
def gate_phase(ctx: Ctx, e: state.Epoch, before: Levers, after: Levers) -> dict:
    """Score both pairs on `joint_dev` and decide whether the epoch is kept.

    The gate exists because the two levers are measured on different sets under different
    conditions, and neither delta is a statement about the PAIR. It is deliberately weak: at
    K=1 on 500 problems the standard error is the same order as the effects being measured, so
    this catches a pair that got WORSE. It does not certify that one got better.
    """
    if e.at_least(state.GATED):
        return e.data.get("gate") or {}
    if not ctx.cfg.gate.enabled:
        e.advance(state.GATED, gate={"skipped": True})
        return {"skipped": True}

    epoch_dir = ctx.cfg.epoch_dir(e.number)
    hevo_cfg = evolution.hevo_config(epoch_dir / "hevo")
    uuids = ctx.split["joint_dev"][:ctx.cfg.gate.problems]
    tasks = rollout.load_tasks(ctx.cfg, uuids)

    ep = serving.endpoint(ctx.cfg, adapter=after.adapter, policy_id=after.policy_id,
                          epoch_dir=epoch_dir)
    try:
        # Only the NEW pair is rolled out. The old pair's number comes from the previous
        # epoch's gate, because re-measuring it would cost a second full arm to reproduce a
        # number already on disk -- and would introduce a rollout-noise difference between the
        # two sides of a comparison that is supposed to isolate the levers.
        now = _score_pair(ctx, hevo_cfg, tasks, levers=after, api_base=ep.api_base,
                          directory=epoch_dir / "gate", epoch=e.number)
    finally:
        serving.release(ep)

    prev = _previous_gate(ctx, e.number)
    delta = now - prev if prev is not None else None
    passed = prev is None or delta > ctx.cfg.gate.margin
    result = {"fitness": now, "previous": prev, "delta": delta, "passed": bool(passed),
              "margin": ctx.cfg.gate.margin, "n": len(tasks),
              "before": before.describe(), "after": after.describe()}
    e.advance(state.GATED, gate=result)
    report.log(ctx.cfg, e.number, "gate", result)
    return result


def _score_pair(ctx: Ctx, hevo_cfg, tasks, *, levers: Levers, api_base: str,
                directory: Path, epoch: int) -> float:
    """One (harness, policy) pair on the gate set -> its mean reward. THE primitive, again."""
    r = rollout.run(ctx.cfg, tasks=tasks, harness=levers.harness, api_base=api_base,
                    directory=directory, run_id="gate", epoch=epoch, purpose="joint",
                    rollouts_per_problem=ctx.cfg.gate.rollouts_per_problem,
                    workers=int(ctx.cfg.evolution.overrides.get("rollout", {})
                                .get("workers", 24)),
                    timeout=int(ctx.cfg.evolution.overrides.get("rollout", {})
                                .get("timeout", 2700)),
                    extra_args=ctx.cfg.harness_extra_args)
    # THE GATE'S OWN GOLD, where the semantic grader looks. Without this the gate graded
    # against whatever gold_root happened to hold -- the hevo phase's, covering a DISJOINT
    # set of problems -- so no gate rollout's BEq+ certificate could settle and every one of
    # them was capped at `compiles` (0.30). The gate's entire job is to tell two pairs apart,
    # and a ceiling that applies to both hides most of the difference while still returning a
    # believable number. See `rollout.gold_visible`.
    with rollout.gold_visible(hevo_cfg, tasks):
        ev = rollout.evaluate(ctx.cfg, hevo_cfg, r)
    (directory / "evaluation.json").write_text(json.dumps(ev.summary(), indent=2) + "\n")
    return ev.fitness


def _previous_gate(ctx: Ctx, epoch: int) -> float | None:
    """The INCUMBENT pair's fitness -- the score of the pair this epoch actually started from.

    NOT simply the last recorded gate fitness, which is what this used to return and which made
    the gate ratchet DOWNWARDS:

        epoch 0   scores 0.50, accepted           <- the pair epoch 2 is built on
        epoch 1   scores 0.40, gate FAILED, rolled back to epoch 0's levers
        epoch 2   compared against 0.40, not 0.50 -> it passes at 0.45

    0.45 is worse than the pair it was built on, and it is accepted and carried forward. Each
    rejection made the next epoch easier to pass, so `roll_back` -- the safer-looking option --
    progressively weakened the only check on the pair. The same hole opened across an epoch with
    `gate.enabled: false` and across a terminally-failed epoch.

    `incumbent_fitness` is written by `run_epoch` when it decides, and it carries the ACCEPTED
    pair's score forward across rejections. Reading one field beats re-deriving the accept
    history here, which is how the original got it wrong.
    """
    for e in reversed(ctx.run.epochs[:epoch]):
        got = e.data.get("incumbent_fitness")
        if got is not None:
            return float(got)
    return None


# ===========================================================================
# THE EPOCH
# ===========================================================================
def run_epoch(ctx: Ctx, e: state.Epoch) -> None:
    """A -> B -> C -> decide. Each step is a no-op if it already happened."""
    before = ctx.levers_before(e.number)
    print(f"\n=== epoch {e.number}: {e.phase} -> {e.next_action()} "
          f"(harness={before.harness.name}, policy={before.policy_id})", flush=True)

    after = rl_phase(ctx, e, before)
    after = evolution_phase(ctx, e, after)
    gate = gate_phase(ctx, e, before, after)

    kept = after if (gate.get("passed", True) or
                     ctx.cfg.gate.on_failure == "record_only") else before
    if kept is before:
        # Rolling the POLICY back is the expensive half and the reason this is the default: an
        # epoch that made the pair worse must not seed the next one. The evidence stays on
        # disk either way -- nothing is deleted, the epoch is simply not carried forward.
        print(f"[epoch {e.number}] gate FAILED (delta={gate.get('delta')}); rolling back to "
              f"harness={before.harness.name} policy={before.policy_id}", flush=True)

    # The incumbent's score, carried forward. On acceptance it is what this epoch measured; on
    # a rollback it stays whatever the accepted pair scored, so the next epoch is compared
    # against the pair it is actually built on. See `_previous_gate`.
    incumbent = (gate.get("fitness") if kept is after else _previous_gate(ctx, e.number))
    e.advance(state.DECIDED, levers_after=kept.describe(),
              accepted=kept is after,
              incumbent_fitness=incumbent,
              harness_fitness=(e.data.get("evolution") or {}).get("fitness"),
              gate_delta=gate.get("delta"))
    report.log(ctx.cfg, e.number, "decided",
               {"accepted": kept is after, **kept.describe()})


# ===========================================================================
# COMMANDS
# ===========================================================================
def cmd_init(args) -> int:
    cfg = Config.load(args.config)
    # The corpus, the seed harness and the exclusion lists -- checked HERE, where the splits
    # are about to be cut from them, rather than on every `load` on every machine. `load`
    # also runs inside the trainer's container, where none of these are mirrored.
    cfg.check_authoring_paths()

    # RE-CUTTING SPLITS INVALIDATES EVERY EPOCH THAT HAS ALREADY USED THEM, so refuse when
    # the run root is not empty. `--force` exists to re-cut a run that has not started; it
    # was never meant to be usable on one in flight, and nothing said so.
    #
    # This is not hypothetical. A smoke config meant for its own run root failed to override
    # `paths.run_root` (it set a top-level `run_root`, which is ignored), so `init --force`
    # re-cut the PRODUCTION splits while a job was queued against them: rl_train went
    # 17,057 -> 18,587 and the fingerprint changed. They were restored only because the cut
    # is seeded and deterministic. The next such accident may not be.
    existing = sorted((cfg.run_root / "epochs").glob("epoch_*.json")) \
        if (cfg.run_root / "epochs").is_dir() else []
    if existing and args.force and not getattr(args, "i_know", False):
        print(f"error: {cfg.run_root} already has {len(existing)} epoch(s) on disk. Re-cutting "
              f"the splits would invalidate them -- the harness fitness curve would move "
              f"because the TASKS moved, with nothing in the record to say so.\n"
              f"       If that is genuinely what you want, pass --i-know-this-invalidates-the-run.\n"
              f"       If you meant a different run, set `paths.run_root` (NOT a top-level "
              f"`run_root`, which is ignored).", file=sys.stderr)
        return 2

    cfg.run_root.mkdir(parents=True, exist_ok=True)
    s = splits.build(cfg, force=args.force)
    snap = cfg.run_root / "config.snapshot.json"
    snap.write_text(json.dumps(cfg.snapshot(), indent=2, sort_keys=True) + "\n")
    if cfg.source:
        (cfg.run_root / "config.snapshot.yaml").write_text(cfg.source.read_text())
    print(f"[init] run root      {cfg.run_root}")
    print(f"[init] splits        {s.counts()}  fingerprint={s.fingerprint}")
    print(f"[init] frozen config fingerprint={cfg.fingerprint}")
    print(f"[init] next: interleave.py verify")
    return 0



def _check_policy_remotely(cfg) -> list[str]:
    """Does `policy.path` exist, with weights, on the cluster configured to train?

    Returns problems, never raises: a dead ssh socket is a reason to say so and carry on with
    the rest of `verify`, not a reason to lose the other twenty checks.
    """
    from rlhevo import remote as _remote      # noqa: PLC0415  -- optional at import time
    system = str((cfg.rl.cluster or {}).get("system", "") or "")
    try:
        c = _remote.clusterb() if system.startswith("clusterb") else _remote.clustera()
    except Exception as e:                                          # noqa: BLE001
        return [f"policy.path could not be checked on {system or '?'}: {type(e).__name__}: {e}"]
    path = str(cfg.policy.path)
    rc, out = c.sh(f"test -d {path} && ls {path}/*.safetensors 2>/dev/null | wc -l "
                   f"&& test -f {path}/config.json && echo CONFIG_OK", timeout=60)
    if rc != 0:
        return [f"policy.path: {path} is not a directory with weights on {c.host} "
                f"(rc={rc}). The trainer loads it from there, not from this VM."]
    shards = next((int(t) for t in out.split() if t.isdigit()), 0)
    problems = []
    if shards < 1:
        problems.append(f"policy.path: {path} on {c.host} contains no .safetensors")
    if "CONFIG_OK" not in out:
        problems.append(f"policy.path: {path} on {c.host} has no config.json -- a "
                        f"mistral-native checkpoint cannot be trained")
    if not problems:
        print(f"[verify] policy.path OK on {c.host}: {shards} shards + config.json")
    # A RUN THAT NEVER SERVES NEEDS NO SERVING CHECKPOINT. `serve_path` (and the mistral-native
    # config fix that goes with it) exist for the evolution phase and the gate; with
    # `evolution.rounds: 0` and `gate.enabled: false` this is RL only, and demanding a 223 GB
    # per-expert copy on a machine that will never serve it blocks the run for nothing. Said out
    # loud, because the moment either lever is switched back on the checkpoint IS required.
    serves = cfg.evolution.rounds > 0 or cfg.gate.enabled
    if serves:
        problems.extend(_check_serve_path(c, cfg))
    else:
        print(f"[verify] RL-only run (evolution.rounds=0, gate off): skipping the serving "
              f"checkpoint checks on {c.host}. Turn either lever on and they apply again.")
    problems.extend(_check_host_ram(c, cfg, path))
    problems.extend(_check_verl_patch(c))
    problems.extend(_check_verl_lm_head_patch(c))
    problems.extend(_check_leanstral_fix(c, cfg, path, serve_too=serves))
    problems.extend(_check_lean_versions(c, cfg))
    problems.extend(_check_disk(c, cfg))
    problems.extend(_check_mcp_server(c, cfg))
    problems.extend(_check_rollout_budget(cfg))
    problems.extend(_check_minibatch(cfg))
    problems.extend(_check_harness_provenance(cfg))
    problems.extend(_check_policy_endpoint(cfg))
    return problems


# The env vars the harness reads its own clock from. The VALUE is a default inside the harness
# source, so the rollout cap in config.yaml and these constants are COUPLED -- and until job
# 956575 nothing checked that. See `_check_rollout_budget`.
_HARNESS_CLOCK = {
    "AGENT_RESERVE_SOFT": "stops exploring",
    "AGENT_RESERVE_HARD": "refuses to explore",
    "AGENT_FINALIZE_DEADLINE": "must have landed",
    "AGENT_COMPILE_TIMEOUT": "one compile",
}


def _harness_clock(seed: Path, env: dict) -> dict[str, int]:
    """The harness's own deadlines: its source defaults, with this run's env overrides applied.

    Read from the SOURCE rather than hardcoded here, because the harness is EVOLVED -- a later
    generation may carry different reserves, and a number copied into this file would then be
    describing a harness that no longer exists.
    """
    src = seed.read_text()
    out: dict[str, int] = {}
    for var in _HARNESS_CLOCK:
        if var in env and str(env[var]).strip().isdigit():
            out[var] = int(str(env[var]).strip())          # this run overrides the default
            continue
        m = re.search(r"os\.environ\.get\(\s*[\"']" + var + r"[\"']\s*,\s*[\"'](\d+)[\"']",
                      src)
        if m:
            out[var] = int(m.group(1))
    return out


def _check_mcp_server(c, cfg) -> list[str]:
    """Can the agent's Lean MCP server actually start on THIS cluster?

    Its absence is silent, which is why this check exists. `best_harness.py` builds the server
    as `LEAN_MCP_PY -m lean_lsp_mcp` with `LEAN_MCP_SITE` on PYTHONPATH, and defaults them to
    `python3` and a **ClusterB** site-packages directory. storage is cross-mounted, so on
    ClusterA that path EXISTS and contains x86_64 extensions on an aarch64 node -- the import
    fails, the server never registers, and every `m_lean_*` tool disappears from the model's
    tool list with nothing logged anywhere.

    Measured, job 957493: the model was left with `bash` and `read_file` alone, searched with
    `bash` at roughly the 2.5x rate the harness documents for runs that produce no answer, and
    hit the 90-turn cap without ever writing `Work.lean`. Six of six rollouts, reward 0.0. The
    containerised runner sets both variables itself (`--env LEAN_MCP_SITE=/mcp/...`); under
    `rollout.local_execution` nothing does, so they must come from `cluster.rl_env_by_system`.
    """
    env = dict(cfg.cluster_env or {})
    env.update(cfg.rl_cluster_env or {})
    py, site = env.get("LEAN_MCP_PY"), env.get("LEAN_MCP_SITE")
    if not py or not site:
        return [f"LEAN_MCP_PY / LEAN_MCP_SITE are not set for {c.host}. The harness would fall "
                f"back to `python3` and a ClusterB site-packages path; on another "
                f"architecture that path can EXIST and still not import, and the Lean MCP "
                f"tools then vanish without an error."]
    rc, out = c.sh(f"test -x {py} && {py} -c 'import lean_lsp_mcp' && echo MCP_OK", timeout=120)
    if "MCP_OK" not in out:
        return [f"the Lean MCP server cannot start on {c.host}: `{py} -c 'import lean_lsp_mcp'` "
                f"failed (rc={rc}). Without it the agent loses every m_lean_* tool and searches "
                f"with bash until the turn cap. Output: {out.strip()[:200]}"]
    print(f"[verify] lean MCP server imports on {c.host} ({py.rsplit('/', 3)[-3]})")
    return []

def _check_serve_path(c, cfg) -> list[str]:
    """Is there a checkpoint vLLM can actually SERVE, and is it still on disk?

    Training and serving need the same weights in DIFFERENT layouts -- fused for transformers,
    per-expert for vLLM's native loader -- so `policy.serve_path` is a second directory, not a
    second copy of the same one. Two things can go wrong and both are quiet:

      * it is not configured, so `serving._launch` falls back to `policy.path` and vLLM dies
        with `KeyError: layers.0.mlp.experts.down_proj` AFTER the allocation is granted;
      * it is configured and has been PURGED. The only copy lives on ClusterA `$SCRATCH`, which
        HPC purges on access age, and it was last read 2026-08-30. Losing it costs a ~3 h
        `unpack_experts.slurm` rebuild, discovered at the moment the evolution phase starts.

    Checked with `ls`, not by loading anything: the question is whether the bytes are there.
    """
    sp = cfg.policy.serve_path
    if sp is None:
        return ["policy.serve_path is not set. The RL phase is fine (rollout_load_format is "
                "`dummy`), but the EVOLUTION phase and the GATE need a vLLM server, and vLLM "
                "cannot read the FUSED checkpoint `policy.path` names -- its native loader "
                "only generates per-expert names. Point serve_path at the per-expert copy."]
    sp = str(sp)
    rc, out = c.sh(f"test -d {sp} && ls {sp}/*.safetensors 2>/dev/null | wc -l", timeout=60)
    shards = next((int(t) for t in out.split() if t.isdigit()), 0) if rc == 0 else 0
    if rc != 0 or shards < 1:
        return [f"policy.serve_path: {sp} has no .safetensors on {c.host}. This is the ONLY "
                f"checkpoint vLLM can serve; if $SCRATCH purged it, rebuild with "
                f"cluster/unpack_experts.slurm (~3 h) and stage it to /work so it cannot "
                f"happen again."]
    if sp.startswith("/scratch"):
        print(f"[verify] policy.serve_path OK on {c.host}: {shards} shards -- but it is on "
              f"$SCRATCH, which is PURGED on access age. Stage it to /work (~266 GB free) "
              f"before it disappears mid-run.")
    else:
        print(f"[verify] policy.serve_path OK on {c.host}: {shards} shards")
    return []


def _check_policy_endpoint(cfg) -> list[str]:
    """Can phase B reach a policy server AT ALL -- asked now, not 90 minutes into the epoch?

    The evolution phase and the gate both need Leanstral served over HTTP: `evolution.run` is
    handed an `api_base` and every rollout it makes goes there. With `serving.backend: handoff`
    -- the default, and what this repo has always used -- that server is OPERATOR-MANAGED. The
    loop does not start it; it waits for it, for `serving.ready_timeout` seconds, which is 5400.

    So a run with no server up does not fail. It advances epoch 0 to EVOLVING, blocks for
    ninety minutes, and only then raises -- having spent the RL phase's GPU time first. That is
    the slowest possible way to learn a fact that `curl` answers in one second.

    A WARNING, not a failure, and deliberately so: the RL phase needs no endpoint (verl serves
    the policy in-process from the colocated vLLM), so a verify that refused here would block
    the half of the loop that is ready to run. The point is that the gap is STATED.
    """
    serving = (cfg.raw.get("serving") or {})
    backend = str(serving.get("backend", "handoff"))
    api_base = str(serving.get("api_base") or "").strip()
    timeout = int(serving.get("ready_timeout", 5400))

    if backend == "slurm":
        # THE SCRIPT MUST ASK FOR AS MANY NODES AS ITS TENSOR-PARALLEL SIZE.
        #     `serving._launch` passes only --partition/--account/--time, so the node count has
        #     to come from the script's own `#SBATCH -N`. On ClusterA a `gh` node has ONE GH200,
        #     so TP=4 means four nodes and a Ray cluster spanning them; a script that declares
        #     one node lands on one GPU and vLLM refuses the tensor-parallel size AFTER the
        #     allocation is granted. That is exactly how `verl_config/serve_policy.sbatch`
        #     fails here -- it is written for a ClusterB h100 node, which has 4 GPUs in one
        #     box and a `vllm` on PATH, neither of which is true on ClusterA.
        rel = str(serving.get("sbatch") or "")
        if not rel:
            return ["serving.backend is `slurm` but serving.sbatch is unset"]
        repo = Path(__file__).resolve().parents[2]
        script = Path(rel) if Path(rel).is_absolute() else repo / rel
        if not script.is_file():
            return [f"serving.sbatch does not exist: {script}"]
        body = script.read_text(errors="replace")
        m = re.search(r"^#SBATCH\s+-N\s+(\d+)", body, re.M)
        nodes = int(m.group(1)) if m else 0
        tp = int(re.search(r"TP=\$\{TP:-(\d+)\}", body).group(1)) if re.search(
            r"TP=\$\{TP:-(\d+)\}", body) else 0
        gpn = 1 if str(serving.get("system", "clustera")) == "clustera" else 4
        problems = []
        if nodes * gpn < max(tp, 1):
            problems.append(
                f"{script.name} declares `#SBATCH -N {nodes or '?'}` but needs TP={tp or '?'} "
                f"GPUs, and a {serving.get('system', 'clustera')} node has {gpn}. "
                f"`serving._launch` passes no --nodes, so the script's own -N is the whole "
                f"story: it would land on {nodes * gpn} GPU(s) and vLLM would refuse the "
                f"tensor-parallel size after the allocation was granted.")
        if re.search(r"^\s*(exec\s+)?vllm\s+serve", body, re.M):
            problems.append(
                f"{script.name} runs `vllm` straight off PATH. On a ClusterA compute node vLLM "
                f"lives inside the apptainer container; only a ClusterB login/compute node "
                f"has one in ~/lean_env. Invoke it through the container exec.")
        if not problems:
            print(f"[verify] serving.backend=slurm: {script.name} asks for {nodes} node(s) "
                  f"x {gpn} GPU for TP={tp}, and runs vLLM inside the container.")
        return problems

    if not api_base:
        return ["serving.api_base is empty and serving.backend is `handoff`, so the endpoint "
                "would be read from the handoff file at serving.handoff. Set one or the other."]

    import urllib.error
    import urllib.request
    try:
        with urllib.request.urlopen(f"{api_base.rstrip('/')}/models", timeout=5) as r:
            body = json.loads(r.read().decode())
        served = [m.get("id") for m in (body.get("data") or [])]
        print(f"[verify] policy endpoint {api_base} is UP, serving {served}")
        want = cfg.policy.model_id
        if want and want not in served:
            return [f"the endpoint at {api_base} serves {served}, which does not include "
                    f"`{want}`. The harness asks for that exact name and the name is FROZEN, "
                    f"so every rollout would 404."]
        return []
    except (urllib.error.URLError, OSError, ValueError, TimeoutError) as e:
        print(f"[verify] NOTE: no policy server at {api_base} ({type(e).__name__}). The RL "
              f"phase does not need one -- verl serves the policy in-process -- but the "
              f"EVOLUTION phase and the GATE do, and with backend `handoff` the loop will "
              f"WAIT {timeout}s ({timeout / 3600:.1f} h) for it before failing. Start the "
              f"server and the tunnel before `interleave.py step` reaches phase B.")
        return []


def _check_harness_provenance(cfg) -> list[str]:
    """Is the harness RL trains with the SAME harness the benchmark was measured with?

    This is not pedantry. Every "RL scores X, ablation C scores 0.7677" comparison assumes the
    two arms run one harness, and for a while that was recorded as VERIFIED -- the RL workspace
    tag embeds sha256(harness)[:8], and it read `310da480`, which was `best_harness.py`. The
    seed has since been edited three times and now hashes `29bcce74`, so the claim went stale
    without anything noticing: the fitness number it is compared against was produced by
    different bytes.

    The three edits are real FIXES, each paid for by a measured failure in an RL job -- the
    inert `lakefile.toml` that sent the agent hunting a `Main.lean` it invented (642 wasted
    calls), the missing `TmpProjDir.lean` root that made a bare `lake build` fail 1,330 times,
    and a tool-prefix rule moved to the front of the prompt. They make the RL arm's environment
    STRICTLY friendlier than the one C was measured in. That is a good change and a confounded
    comparison at the same time, which is exactly why it has to be visible.

    So this is a WARNING, not a failure: the drift is intended, and the point is that a number
    quoted against C's 0.7677 carries a caveat that somebody has to see. It turns fatal only if
    the seed is missing, because then nothing is being trained at all.
    """
    seed = cfg.harness_seed
    if not seed or not Path(seed).is_file():
        return [f"harness.seed does not exist: {seed}. This is the harness every rollout runs; "
                f"without it the RL phase has nothing to execute."]
    import hashlib
    body = Path(seed).read_bytes()
    mine = hashlib.sha256(body).hexdigest()
    print(f"[verify] harness seed {Path(seed).name} sha256={mine[:8]} "
          f"({len(body)} bytes)")

    # The benchmark's own harness, if the ablation is checked out beside us.
    repo = Path(__file__).resolve().parents[2]
    ref = repo / "ablations" / "C_harness_evolution_step0" / "best_harness.py"
    if not ref.is_file():
        return []
    theirs = hashlib.sha256(ref.read_bytes()).hexdigest()
    if theirs == mine:
        print(f"[verify] harness MATCHES ablation C's best_harness.py -- fitness 0.7677 is a "
              f"like-for-like reference")
        return []
    import difflib
    a = ref.read_text(errors="replace").splitlines()
    b = Path(seed).read_text(errors="replace").splitlines()
    n = sum(1 for d in difflib.unified_diff(a, b, n=0) if d[:1] in "+-" and d[:3] not in ("+++", "---"))
    print(f"[verify] NOTE: harness differs from ablation C's best_harness.py "
          f"({mine[:8]} vs {theirs[:8]}, {n} lines). C's fitness 0.7677 was measured with "
          f"THOSE bytes, so it is a reference point and not a control. Compare on the same "
          f"PROBLEMS via cluster/prepare_smoke.py --uuids-from, and read any gap with this "
          f"difference in mind.")
    return []


def _check_minibatch(cfg) -> list[str]:
    """`ppo_mini_batch_size` must divide by the data-parallel size, or the STEP dies.

    verl asserts this inside `update_actor`, which is after every rollout in the step has been
    generated and graded. Measured, job 957679: 24 rollouts ran for 80 minutes on 8 nodes, the
    first `Work.lean` this pipeline has ever produced was written and scored, and then the
    update raised `Got mini_batch_size=4 and self.engine.get_data_parallel_size()=8` and the
    whole step was lost. The cost of the check is a modulo; the cost of not having it is the
    entire step, after all of its GPU time has been spent.
    """
    # `cfg.rl.cluster` is the MERGED mapping -- `rl.cluster` overlaid with
    # `rl.clusters.<system>` -- so the node counts are already in it. An earlier version of this
    # check reached for `cfg.rl.clusters`, which does not exist on the dataclass, read nothing,
    # and returned an empty list: a check that silently passes is worse than no check, so a
    # missing field is now reported rather than skipped.
    rl = cfg.rl
    c = dict(getattr(rl, "cluster", None) or {})
    nodes = int(c.get("trainer_nodes") or 0)
    per = int(c.get("gpus_per_node") or 0)
    dp = nodes * per
    mb = int(getattr(rl, "ppo_mini_batch_size", 0) or 0)
    # IT IS `ppo_mini_batch_size * rollout.n` THAT IS ASSERTED, NOT THE CONFIG VALUE.
    #     `ray_trainer.py:1328` does `ppo_mini_batch_size *= rollout.n` before handing it down,
    #     and `engine_workers.py:266` asserts the PRODUCT against the data-parallel size.
    #     Checking the bare config value is strictly too strict -- `m % dp == 0` implies
    #     `m*n % dp == 0`, so it can never pass something that then fails, but it CAN fail
    #     something that would have been fine. It did: it reported `ppo_mini_batch_size 8 is
    #     not a multiple of 16` for a config whose effective mini-batch was 8 x 8 = 64, and
    #     the "fix" changed a real hyperparameter -- the number of gradient steps per batch --
    #     to satisfy a check that was measuring the wrong quantity.
    n = int(getattr(rl, "rollouts_per_problem", 0) or 0)
    if not dp or not mb or not n:
        return [f"cannot check ppo_mini_batch_size against the data-parallel size: "
                f"trainer_nodes={nodes or '?'} gpus_per_node={per or '?'} "
                f"ppo_mini_batch_size={mb or '?'} rollouts_per_problem={n or '?'} "
                f"for system {c.get('system', '?')}"]
    eff = mb * n
    if eff % dp:
        return [f"ppo_mini_batch_size {mb} x rollouts_per_problem {n} = {eff} is not a multiple "
                f"of the data-parallel size {dp} ({nodes} nodes x {per} gpu). verl scales by "
                f"rollout.n (ray_trainer.py:1328) and asserts the product in update_actor, "
                f"i.e. AFTER the whole step has been generated and graded, so the step is "
                f"lost. Use a ppo_mini_batch_size whose product with {n} is a multiple of "
                f"{dp}."]
    print(f"[verify] ppo_mini_batch_size {mb} x {n} rollouts = {eff}, "
          f"a multiple of the data-parallel size {dp}")
    return []

def _check_rollout_budget(cfg) -> list[str]:
    """Can a rollout actually FINISH inside its wall-clock cap?

    The cap (`evolution.overrides.rollout.timeout`, the runner's `--timeout`) is a hard kill.
    The harness plans against its own deadlines: it explores until AGENT_RESERVE_SOFT, refuses
    to explore past AGENT_RESERVE_HARD, and must have landed by AGENT_FINALIZE_DEADLINE -- then
    it still has to compile and grade, one AGENT_COMPILE_TIMEOUT each. So it needs

        FINALIZE_DEADLINE + 2 x COMPILE_TIMEOUT

    seconds before the kill, or it is killed MID-LANDING: a complete `proj/Work.lean` on disk
    and no `result.json`, which every downstream reader scores as "wrote nothing".

    This is not hypothetical. hevo_step0val/BUDGET_CHANGE.md records ~30% of runs lost that way
    at a 2700 s cap, and the reserves were then scaled x2.67 for a 7200 s cap -- but the cap in
    THIS pipeline's config.yaml stayed 2700, below even the 2900 s soft notice. Every production
    rollout would have been killed while still exploring. Checking it is one subtraction; not
    checking it cost a 48-hour reservation.
    """
    cap = (cfg.evolution.overrides.get("rollout", {}) or {}).get("timeout")
    if not cap:
        return ["evolution.overrides.rollout.timeout is unset -- the runner would use its own "
                "default, which is not necessarily the one the harness plans against"]
    # The RL phase's environment is `cluster_env` with `rl_cluster_env` overlaid, which is
    # exactly the order the phase itself applies -- so an AGENT_* override set for RL only is
    # honoured here too, rather than checking the harness against an environment it never sees.
    env = dict(cfg.cluster_env or {})
    env.update(cfg.rl_cluster_env or {})
    seed = Path(cfg.harness_seed)
    if not seed.is_file():
        return [f"harness.seed {seed} is missing -- cannot check the rollout budget against it"]

    clock = _harness_clock(seed, env)
    missing = [v for v in _HARNESS_CLOCK if v not in clock]
    if missing:
        return [f"cannot read {', '.join(missing)} from {seed.name}: the harness's own "
                f"deadlines are unknown, so the {cap}s cap cannot be checked. If the harness "
                f"renamed them, teach _HARNESS_CLOCK the new names -- do not skip the check."]

    soft, fin, comp = (clock["AGENT_RESERVE_SOFT"], clock["AGENT_FINALIZE_DEADLINE"],
                       clock["AGENT_COMPILE_TIMEOUT"])
    need = fin + 2 * comp
    problems = []
    if cap < need:
        problems.append(
            f"rollout timeout {cap}s is BELOW what {seed.name} needs to land: "
            f"FINALIZE_DEADLINE {fin} + 2 x COMPILE_TIMEOUT {comp} = {need}s. Rollouts will be "
            f"killed mid-landing, writing Work.lean but no result.json, and every reward will "
            f"read as 'wrote nothing'. Raise the cap to >= {need}s, or lower the harness's "
            f"deadlines via AGENT_FINALIZE_DEADLINE/AGENT_COMPILE_TIMEOUT.")
    if cap <= soft:
        problems.append(
            f"rollout timeout {cap}s is at or below AGENT_RESERVE_SOFT {soft}s, so the harness "
            f"is killed BEFORE it is ever told the clock is running out. It never lands.")
    if not problems:
        print(f"[verify] rollout budget OK: cap {cap}s >= {need}s to land "
              f"(soft {soft}, finalize {fin}, compile {comp}) per {seed.name}")
    return problems



def _check_disk(c, cfg) -> list[str]:
    """Is there room for the checkpoints this run will write, on BOTH filesystems?

    A phase saves every step so a killed 48 h reservation resumes exactly where it stopped, and
    the run is 9 epochs x 20 steps. At roughly a gigabyte per checkpoint that is ~180 GB if
    nothing prunes -- which is verl's default (`max_actor_ckpt_to_keep: null` keeps everything),
    so `render_config` sets it to 3 and this checks the result rather than trusting it.

    TWO filesystems, because they fail differently:
      the CLUSTER writes the checkpoints, and its scratch is unquota'd but purge-eligible
      the VM   writes the step records the whole experiment is read from, on a 154 GB root that
               has been full before
    Running out on either loses days of rollouts, and it is a subtraction that can be done
    before a reservation rather than discovered inside one.
    """
    import shutil

    want_cluster_gb = 40      # 3 kept checkpoints + the phase's rollout records, with slack
    # THE VM'S SHARE IS SMALL BUT NOT NEGLIGIBLE, and it is not the RL records.
    #     Measured: the whole VM run root is ~15 MB, 2-4 MB per epoch, because checkpoints,
    #     rollout traces and Lean workspaces all stay on cluster scratch and `collect()` reads
    #     back only the adapter path and each step's summary.json.
    #     THE MEMORY TREE IS NOT THE CONSUMER, AND THIS COMMENT USED TO SAY IT WAS.
    #     "several GB per epoch" was a guess. Measured 2026-09-15: ablation C's FULL 15-round
    #     tree is 96 MB, and `hevo_memory2` -- the fattest one on this disk, also 15 rounds --
    #     is 1.3 GB. At `evolution.rounds: 6` x 9 epochs = 54 rounds that is 0.4-4.7 GB, not 22.
    #
    #     THE ACTUAL CONSUMER IS ROLLOUT WORKSPACES, AND HERE IS THE MEASURED SIZE.
    #     One problem workspace is ~850 KB (`result.json` 296 KB, `proj/` 152 KB, agent.log,
    #     problem.txt). There is NO per-workspace `.lake`: Mathlib is mounted read-only and only
    #     `Work.lean` is built, which is what keeps them small. So
    #         300 problems x 850 KB  ~= 250 MB per ROUND
    #         x `evolution.rounds` 6  ~= 1.5 GB per EPOCH
    #         x 9 epochs              ~= 13.5 GB
    #     plus 0.4-4.7 GB of memory tree. Against ~24 GB free that FITS, with little margin, and
    #     the margin runs out around epoch 8.
    #
    #     THE VM CANNOT PUT THESE ON CLUSTER SCRATCH. It has no Lustre/NFS mount and no sshfs
    #     (checked: `/scratch` and `/work` do not exist here), because the evolution phase runs
    #     on the VM -- the mutator shells out to the Claude Code CLI, which lives here. Only the
    #     ROLLOUTS could move to ClusterA, which is the same split the RL phase already uses and is
    #     the right long-term fix.
    #
    #     Until then, if this trips: drop COMPLETED rounds' workspaces. They are re-derivable
    #     and the verdicts are already in the node's `eval/`. Do it only for a round whose
    #     `eval/host_grades.jsonl` exists -- deleting a workspace the host regrade still needs
    #     is what once made `host_graded: false` on every rollout and reported fitness 0.0 for a
    #     batch that had compiled.
    #
    # 20, NOT 25, AND THE CHANGE IS A MEASUREMENT REPLACING A GUESS.
    #     25 came with the "several GB per epoch of memory tree" reasoning above, which was
    #     wrong by 4-40x. The measured need for a full 9-epoch run is ~13.5 GB of workspaces
    #     plus 0.4-4.7 GB of memory tree, i.e. **14-18 GB**. 20 keeps real margin over the top
    #     of that range and still refuses a disk that cannot finish the run.
    #
    #     This is NOT "lower it until it passes". A threshold nobody can satisfy gets ignored,
    #     and then a genuine failure hides in a check that is always red -- which is worse than
    #     no check. If the honest number ever exceeds what this disk has, the answer is to move
    #     the evolution phase's ROLLOUTS to the cluster (the mutator must stay here; it shells
    #     out to the Claude Code CLI), not to shave this number again.
    want_vm_gb = 20

    problems = []
    rc, out = c.sh("df -BG --output=avail /scratch 2>/dev/null | tail -1", timeout=60)
    try:
        avail = int("".join(ch for ch in (out or "") if ch.isdigit()) or 0)
    except ValueError:
        avail = 0
    if avail and avail < want_cluster_gb:
        problems.append(f"{c.name} scratch has {avail} GB free, under the {want_cluster_gb} GB "
                        f"this phase needs for checkpoints and rollout records")
    elif avail:
        print(f"[verify] {c.name} scratch: {avail} GB free (need ~{want_cluster_gb})")

    vm = shutil.disk_usage(cfg.paths.run_root.parent if cfg.paths.run_root.exists()
                           else "/home/USER")
    vm_gb = vm.free // 2**30
    if vm_gb < want_vm_gb:
        problems.append(f"the VM has {vm_gb} GB free under {cfg.paths.run_root}, under the "
                        f"{want_vm_gb} GB the step records need. The driver writes every step's "
                        f"scores and summary here, and this disk has filled before.")
    else:
        print(f"[verify] VM disk: {vm_gb} GB free (need ~{want_vm_gb})")
    return problems


def _check_verl_patch(c) -> list[str]:
    """Is verl's MoE weight-loader patch able to unwrap THIS model?

    `patch_vllm_moe_model_weight_loader` is what gives the fused MoE parameters a
    `weight_loader`, i.e. it is the FSDP -> vLLM weight sync. Upstream it unwraps a
    multimodal wrapper by hardcoded Qwen class names, so for Leanstral's
    `Mistral3ForConditionalGeneration` over a DeepSeek-V3 backbone it lands on the
    *ForCausalLM and dies with `'DeepseekV3ForCausalLM' object has no attribute 'layers'`
    when the rollout server starts -- late, and inside the reservation.

    `cluster/patch_verl_moe_wrapper.py` fixes it in the overlay. Overlays are rebuilt from
    time to time, and an unpatched one fails in a way that costs a whole allocation, so the
    presence of the patch is asserted here rather than assumed.
    """
    rc, out = c.sh(
        "for v in $VERLENV /work/PROJECT/USER/*/verlenv; do "
        "  f=$v/verl/utils/vllm/patch.py; [ -f \"$f\" ] && "
        "  python3 /scratch/PROJECT/USER/rlhevo/cluster/patch_verl_moe_wrapper.py "
        "  \"$f\" --check 2>&1 && break; done", timeout=90)
    if "already patched" in out or "OK " in out:
        print(f"[verify] verl MoE wrapper patch present on {c.name}")
        return []
    return [f"verl's MoE weight-loader patch is MISSING on {c.name}: {out.strip()[:300]}\n"
            f"       run: cluster/patch_verl_moe_wrapper.py <verlenv>/verl/utils/vllm/patch.py"]


def _check_verl_lm_head_patch(c) -> list[str]:
    """Is FSDP2 leaving `lm_head` in the root's parameter group?

    Upstream, `_select_fsdp2_wrap_targets` gives `lm_head` its own `fully_shard` whenever the
    model does not tie its embeddings -- which this run forces, because the same flag is what
    makes non-zero ranks skip materialising the whole checkpoint in host RAM. A separately
    sharded `lm_head` is a DTensor until its pre-forward hook runs, and verl's fused log-prob
    path never calls the module: it reads `self.lm_head.weight` as an attribute. The matmul
    then gets one plain tensor and one DTensor and dies with

        RuntimeError: aten.mm.default got mixed torch.Tensor and DTensor

    inside `compute_log_prob` -- i.e. after rollouts, reward and Lean have all run, which on
    the real model is hours into a reservation. Job 955019 found it in four minutes on the
    tiny fixture; this check is what keeps it that cheap.
    """
    rc, out = c.sh(
        "for v in $VERLENV /work/PROJECT/USER/*/verlenv; do "
        "  f=$v/verl/utils/fsdp_utils.py; [ -f \"$f\" ] && "
        "  python3 /scratch/PROJECT/USER/rlhevo/cluster/patch_verl_fsdp2_lm_head.py "
        "  \"$f\" --check 2>&1 && break; done", timeout=90)
    if "already patched" in out or "OK " in out:
        print(f"[verify] verl FSDP2 lm_head patch present on {c.name}")
        return []
    return [f"verl's FSDP2 lm_head patch is MISSING on {c.name}: {out.strip()[:300]}\n"
            f"       run: cluster/patch_verl_fsdp2_lm_head.py <verlenv>/verl/utils/fsdp_utils.py"]


def _check_leanstral_fix(c, cfg, path: str, *, serve_too: bool = True) -> list[str]:
    """Does the checkpoint describe LEANSTRAL, and does the trainer compute it?

    The RL checkpoints are the community deepseek_v3 conversion: no `llama_4_scaling`, the wrong
    yarn attention factor, a sigmoid router, bos/eos 0/1 (BRINGUP "LIKELY ROOT CAUSE"; job 998544
    scored 0.144 against ablation C's 0.7677 with the agent lost from its first turn). The config
    is rewritten from the checkpoint's own params.json by `cluster/fix_leanstral_config.py`, and
    `cluster/patch_transformers_deepseek_v3_leanstral.py` makes the trainer honour it. A
    re-downloaded checkpoint or a rebuilt overlay undoes either SILENTLY -- nothing crashes, the
    policy just becomes a different model -- so both are asserted, not assumed.
    """
    problems = []
    serve = getattr(cfg.policy, "serve_path", None) if serve_too else None
    for d in [path] + ([serve] if serve else []):
        _, out = c.sh(f'python3 /scratch/PROJECT/USER/rlhevo/cluster/fix_leanstral_config.py "{d}" '
                      f'--check 2>&1', timeout=60)
        if "already fixed" in out:
            print(f"[verify] Leanstral config fix present: {d}")
        else:
            problems.append(f"Leanstral config NOT fixed at {d} on {c.name}: {out.strip()[-300:]}\n"
                            f"       run: cluster/fix_leanstral_config.py {d}")
    _, out = c.sh(
        "for v in $VERLENV /work/PROJECT/USER/*/verlenv; do "
        "  f=$v/transformers/models/deepseek_v3/modeling_deepseek_v3.py; [ -f \"$f\" ] && "
        "  python3 /scratch/PROJECT/USER/rlhevo/cluster/patch_transformers_deepseek_v3_leanstral.py "
        "  \"$f\" --check 2>&1 && break; done", timeout=90)
    if "already patched" in out:
        print(f"[verify] transformers deepseek_v3 Leanstral patch present on {c.name}")
    else:
        problems.append(f"transformers deepseek_v3 Leanstral patch MISSING on {c.name}: {out.strip()[-300:]}\n"
                        f"       run: cluster/patch_transformers_deepseek_v3_leanstral.py "
                        f"<verlenv>/transformers/models/deepseek_v3/modeling_deepseek_v3.py")
    return problems


def _lean_stack(run, mathlib_root: str, pyenv_glob: str) -> dict:
    """`{toolchain, mathlib, lean_interact}` for one machine, via a shell callable."""
    rc, out = run(
        f"echo TOOLCHAIN=$(cat {mathlib_root}/lean-toolchain 2>/dev/null); "
        f"echo MATHLIB=$(python3 -c \"import json;m=json.load(open('{mathlib_root}/lake-manifest.json'));"
        f"print([p['rev'] for p in m['packages'] if p['name']=='mathlib'][0])\" 2>/dev/null); "
        f"echo LEANINTERACT=$(ls -d {pyenv_glob}/lean_interact-*.dist-info 2>/dev/null "
        f"| head -1 | sed 's/.*lean_interact-//;s/[.]dist-info//')", timeout=90)
    got = {}
    for line in (out or "").splitlines():
        if "=" in line:
            k, _, v = line.partition("=")
            got[k.strip().lower()] = v.strip()
    return got


def _check_lean_versions(c, cfg) -> list[str]:
    """Does this cluster grade with the SAME Lean stack harness evolution measured on?

    THE WHOLE PROJECT RESTS ON ONE PRIMITIVE HAVING ONE MEANING. The RL reward and the harness
    fitness are the same three calls -- regrade, semantic, `reward.py` -- and every fitness in
    the record was produced by the VM's Lean. If a cluster grades with a different Mathlib
    revision or a different REPL, `solved` stops meaning the same thing, and the epoch-to-epoch
    comparison that both levers are judged by compares two different functions with one name.

    Nothing else checks this. `check_grading_env` asserts the paths EXIST; it cannot notice
    that the tree behind a path is a different revision. And the drift would be invisible in
    the numbers -- a slightly different Mathlib moves a handful of verdicts, which reads as
    ordinary run-to-run variation rather than as a changed measuring stick.

    Compared, not hardcoded: the VM is read at check time, so re-pinning Mathlib upstream
    updates both sides at once instead of leaving a stale constant in this file.
    """
    import subprocess

    def _vm(cmd: str, timeout: int = 90):
        r = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout

    vm_root = str(cfg.cluster_env.get("BEQ_MATHLIB_ROOT")
                  or cfg.cluster_env.get("AGENT_MATHLIB") or "")
    cl_root = str(cfg.rl_cluster_env.get("BEQ_MATHLIB_ROOT")
                  or cfg.rl_cluster_env.get("AGENT_MATHLIB") or "")
    if not vm_root or not cl_root:
        return []

    here = _lean_stack(_vm, vm_root, "/home/USER/lean_env/lib/python3*/site-packages")
    # NOT `$VERLENV`: `c.sh` runs a plain non-login shell that never sources the machine env
    # file, so the variable is empty and the glob matches the whole filesystem root. The
    # overlay's location is the same shape on both clusters, and the verl-patch checks above
    # already use this form for the same reason.
    there = _lean_stack(c.sh, cl_root, "/work/PROJECT/USER/*/verlenv")

    problems = []
    for key, what in (("toolchain", "the Lean toolchain"),
                      ("mathlib", "the Mathlib revision"),
                      ("leaninteract", "lean_interact")):
        a, b = here.get(key, ""), there.get(key, "")
        if a and b and a != b:
            problems.append(
                f"{what} DIFFERS between the VM and {c.name}: {a!r} vs {b!r}.\n"
                f"       Harness evolution measured every recorded fitness with the VM's, so a\n"
                f"       different one on the training cluster silently redefines what `solved`\n"
                f"       means and makes the epoch-to-epoch comparison meaningless.")
        elif not b:
            problems.append(f"could not read {what} on {c.name} (looked under {cl_root!r})")
    if not problems:
        print(f"[verify] lean stack matches the VM on {c.name}: "
              f"{here.get('toolchain','?')}, mathlib {here.get('mathlib','?')[:12]}, "
              f"lean_interact {here.get('leaninteract','?')}")
    return problems


def _check_host_ram(c, cfg, path: str) -> list[str]:
    """Can a node of the target partition hold the checkpoint IN HOST RAM?

    THIS IS THE CHECK THAT WOULD HAVE SAVED A RESERVATION. transformers materialises the whole
    checkpoint in host RAM on a rank before FSDP shards it, so the peak is the LOAD, not the
    shard, and adding nodes does not divide it. ClusterA (212.75 GB/node) was tried with a 223 GB
    checkpoint across 8 nodes and died at `WorkerDict.__init__`, 194.11 GB in, six minutes into
    the allocation -- and nothing in the config or in verl objected beforehand, because every
    GPU-side number was fine.

    The reference copy is counted too when `use_kl_loss` is on: verl builds a frozen reference
    policy as well as the actor, and both are loaded the same way.
    """
    part = str((cfg.rl.cluster or {}).get("partition", "") or "")
    if not part:
        return []
    # `scontrol show node`, NOT `sinfo -o %m`. ClusterA's SLURM does not track memory and reports
    # `%m` as 1, so the sinfo form computed a 0 GB node and FAILED a perfectly good
    # configuration. A check that cries wolf on the correct setup is worse than no check, so
    # an unreadable value is reported as unknown and the run is allowed to proceed.
    rc, out = c.sh(f"du -sb {path} 2>/dev/null | cut -f1; "
                   f"scontrol show node $(sinfo -p {part} -h -N -o %N | head -1) 2>/dev/null | "
                   f"grep -oE 'RealMemory=[0-9]+' | head -1 | cut -d= -f2", timeout=120)
    nums = [int(t) for t in out.split() if t.isdigit()]
    if rc != 0 or not nums:
        return [f"could not measure the checkpoint on {c.host}"]
    ckpt_gb = nums[0] / 1e9
    MIN_PLAUSIBLE_MB = 8192
    if len(nums) < 2 or nums[1] < MIN_PLAUSIBLE_MB:
        print(f"[verify] host RAM on {part}: NOT REPORTED by this scheduler "
              f"({'no value' if len(nums) < 2 else str(nums[1]) + ' MB'}) -- cannot check the "
              f"{ckpt_gb:.0f} GB load. Proceeding.")
        return []
    node_gb = nums[1] / 1024.0                      # scontrol reports MB
    copies = 2 if cfg.rl.kl_coef > 0 else 1
    need = ckpt_gb * copies
    label = "actor + frozen reference" if copies == 2 else "actor"
    if need > 0.90 * node_gb:
        return [f"HOST RAM: a {part} node has {node_gb:.0f} GB but loading the {ckpt_gb:.0f} GB "
                f"checkpoint needs ~{need:.0f} GB ({label}). transformers materialises the "
                f"whole checkpoint per rank BEFORE FSDP shards it, so more nodes will not "
                f"help. This is what OOM-killed job 953626 on ClusterA."]
    print(f"[verify] host RAM OK on {part}: {node_gb:.0f} GB/node vs ~{need:.0f} GB "
          f"needed ({ckpt_gb:.0f} GB x {copies}, {label})")
    return []


def cmd_verify(args) -> int:
    """Everything checkable without a GPU. Run it before spending one."""
    ctx = Ctx.open(args.config)
    cfg, problems = ctx.cfg, []

    cfg.check_reward_matches_shared_definition()
    print(f"[verify] reward table matches rlhevo_training/reward.py")

    # Only meaningful on the machine that authors a run; `verify` is that machine by
    # definition, and saying so is cheaper than discovering it at `init`.
    try:
        cfg.check_authoring_paths()
        print("[verify] corpus, seed harness and exclusion lists are present")
    except ConfigError as e:
        problems.append(str(e))

    counts = ctx.split.counts()
    print(f"[verify] splits {counts} fingerprint={ctx.split.fingerprint}")
    overlap = set(ctx.split["rl_train"]) & set(ctx.split["harness_dev"])
    if overlap:
        problems.append(f"rl_train and harness_dev overlap on {len(overlap)} uuid(s)")
    need = cfg.evolution.task_set["per_domain"] * 3
    if len(ctx.split["harness_dev"]) < need:
        problems.append(f"harness_dev has {len(ctx.split['harness_dev'])} problems but the "
                        f"evolution task set needs {need}")

    for label, p in (("harness.seed", cfg.harness_seed), ("runner", cfg.paths.runner)):
        if not p.exists():
            problems.append(f"{label}: {p} does not exist")

    # `policy.path` IS CHECKED ON THE CLUSTER, NOT HERE. It names a directory on storage
    # (`/work`), which this VM does not mount -- so a local `exists()` reports False for a
    # checkpoint that is perfectly fine, and `verify` could never pass. Checking it over the
    # ssh socket is not a workaround for that: it is the stronger check, because it asks the
    # machine that will actually load the weights, and it also catches a checkpoint that was
    # staged to the OTHER cluster's scratch.
    problems.extend(_check_policy_remotely(cfg))

    # `AGENT_WS_ROOT` is an OUTPUT: the runner builds workspaces there, and it not existing
    # yet is the normal state before the first rollout. Everything else in this section is an
    # input the agent needs and cannot create.
    cfg.paths.workspace_root.mkdir(parents=True, exist_ok=True)
    for k, v in cfg.cluster_env.items():
        if k == "AGENT_WS_ROOT":
            Path(v).mkdir(parents=True, exist_ok=True)
            continue
        if v and not Path(v).exists():
            problems.append(f"cluster.env.{k}: {v} does not exist. On a different "
                            f"architecture the container image, the Mathlib oleans and both "
                            f"venvs must be REBUILT, not copied -- ClusterA is aarch64 and "
                            f"ClusterB is x86.")

    # Render an epoch's configs into a scratch directory: the fastest way to find a bad
    # override is to have harness evolution's own loader read it.
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        try:
            p = evolution.render_config(cfg, epoch=0, seed_harness=cfg.harness_seed,
                                        api_base="http://localhost:1/v1", policy_id="verify",
                                        out=Path(td) / "hevo" / evolution.CONFIG_NAME)
            evolution.hevo_config(p.parent)
            print(f"[verify] the generated harness-evolution config loads")
        except Exception as e:                                  # noqa: BLE001
            problems.append(f"the generated harness-evolution config is invalid: {e}")

    if args.parity:
        # A traceback from the check that exists to give a verdict is the worst outcome: the
        # operator cannot tell "it failed" from "it could not run".
        try:
            problems += _parity(cfg)
        except Exception as e:                                  # noqa: BLE001
            import traceback
            traceback.print_exc()
            problems.append(f"--parity could not complete ({type(e).__name__}: {e}). That is "
                            f"NOT a pass: the tokenization invariant is unverified.")

    if problems:
        print("\n[verify] FAILED:")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("[verify] OK. Next: interleave.py run")
    return 0


def _parity(cfg: Config) -> list[str]:
    """The two checks that need the real tokenizer, and therefore the cluster.

    Both guard silent corruption rather than crashes, which is why they are a command rather
    than an assertion somewhere: on a host without the model they cannot run at all, and a
    check that is skipped silently is worse than one that is absent.
    """
    from rlhevo import mistral_tools, parity

    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(cfg.policy.path))
    except Exception as e:                                      # noqa: BLE001
        return [f"--parity needs the model's tokenizer at {cfg.policy.path}, which could not "
                f"be loaded here ({type(e).__name__}: {e}). Run this on the cluster."]

    out: list[str] = []
    try:
        from verl.utils.tokenizer.continuous_token_wiring import (
            create_continuous_token_builder, infer_continuous_token_model_family)
        # `model_family` is KEYWORD-ONLY AND REQUIRED in verl 0.9.0; calling with the
        # tokenizer alone is a TypeError, which is how this check failed the first time it
        # was ever run. The factory does not infer -- `infer_...` is a separate call, and for
        # `mistral4` it returns DEFAULT and logs that no model-specific builder matched.
        fam = infer_continuous_token_model_family(tokenizer_name_or_path=str(cfg.policy.path))
        builder = create_continuous_token_builder(
            tok, model_family=fam, tokenizer_name_or_path=str(cfg.policy.path))
    except Exception:                                           # noqa: BLE001
        return ["--parity needs verl's ContinuousTokenBuilder, which is what the RL phase "
                "actually uses; checking against anything else would prove nothing."]

    # DID verl RECOGNISE THIS MODEL?
    #     `_MODEL_TYPE_TO_FAMILY` registers qwen2/qwen3*, minimax*, glm4*, gemma4, gpt_oss and
    #     deepseek_v2/v3/v4 -- and no Mistral family. On an unknown `model_type` the factory
    #     does NOT raise: it logs a warning and returns a GENERIC builder. This model's type is
    #     `mistral4`, so the fallback is the expected path, and a generic builder framing
    #     `[INST]` / `[TOOL_CALLS]` boundaries is precisely how every turn in the run could be
    #     off by a few tokens with nothing to show for it.
    #
    #     So the fallback is reported, loudly, and then the parity check below decides whether
    #     it actually matters. Reporting it without the check would be alarmism; running the
    #     check without reporting it would hide which builder was tested.
    print(f"[parity] builder: {type(builder).__name__}")
    try:
        from verl.utils.tokenizer import continuous_token_wiring as _w
        # The real name in verl 0.9.0, verified on the cluster 2026-08-28. The old guess
        # returned {} , so this NOTE could never fire -- it would have stayed silent about
        # exactly the fallback it exists to announce.
        families = getattr(_w, "_CONTINUOUS_TOKEN_BUILDER_REGISTRY", {})
        mt = getattr(getattr(tok, "config", None), "model_type", None) or "unknown"
        fam_names = {getattr(k, "value", str(k)) for k in families}
        if not any("mistral" in f for f in fam_names):
            print(f"[parity] NOTE model_type={mt!r} is not in verl's builder registry "
                  f"({len(families)} families), so this is verl's GENERIC builder. The "
                  f"comparison below is what decides whether that is adequate.")
    except Exception:                                           # noqa: BLE001
        pass

    report = parity.check(tok, builder, reasoning_effort=cfg.policy.reasoning_effort)
    print(parity.render(report))
    for d in report.observation_divergences:
        out.append(f"tokenization parity failed in an OBSERVATION span at token {d.index}; "
                   f"the tokens trained on would not be the tokens sampled")
    out.extend(f"token mask: {e}" for e in report.mask_errors)

    samples = ['[TOOL_CALLS][{"name": "m_lean_goal", "arguments": {"line": 3}}]',
               '[THINK]checking[/THINK][TOOL_CALLS][{"name": "m_lean_run_code", '
               '"arguments": {"code": "theorem t : 1 = 1 := rfl"}}]',
               "no tools here, just prose"]
    disagreements = mistral_tools.parity_check(samples, tok)
    if disagreements:
        out += [f"tool-parser parity: {d}" for d in disagreements]
    else:
        print("[parity] the tool parser agrees with vLLM's on every sample")
    return out


def cmd_status(args) -> int:
    ctx = Ctx.open(args.config)
    print(report.render_status(ctx.cfg, ctx.run))
    return 0


def cmd_report(args) -> int:
    ctx = Ctx.open(args.config)
    print(report.render_log(ctx.cfg))
    return 0


def cmd_run(args) -> int:
    ctx = Ctx.open(args.config, local=args.local)
    with state.Lock(ctx.cfg.run_root):
        while True:
            e = ctx.run.current()
            if e is None:
                print("[run] every epoch is decided.")
                return 0
            if args.epoch is not None and e.number != args.epoch:
                print(f"[run] epoch {args.epoch} is not the current one ({e.number}).")
                return 2
            try:
                run_epoch(ctx, e)
            except remote.SubmissionRefused as exc:
                # THE SCHEDULER SAID NO. NOTHING RAN, SO NOTHING IS DECIDED.
                #
                # HPC's submit filter refuses for reasons that are not about this experiment
                # -- a filesystem over 95% of quota, an expired allocation, a queue closed for
                # maintenance. Recording that as RL_FAILED and advancing is the worst possible
                # reading: the epoch is spent without a single step having run, and the loop
                # moves on with one fewer epoch of budget. It cost epoch 0 exactly that way,
                # to a full disk that took one `rm` to clear.
                #
                # The epoch is therefore left in whatever phase it was in -- PENDING or
                # RL_RUNNING -- so re-running the same command retries it once the operator
                # has fixed the environment. Exit 3 distinguishes "fix the machine and rerun"
                # from exit 1's "the run itself went wrong".
                print(f"\n[run] epoch {e.number}: the scheduler REFUSED the submission. "
                      f"Nothing ran, so the epoch is left as-is and can simply be re-run "
                      f"once this is fixed:\n{exc}", file=sys.stderr)
                report.log(ctx.cfg, e.number, "submission_refused", {"why": str(exc)[:400]})
                return 3
            except Exception as exc:                            # noqa: BLE001
                # A PHASE THAT PRODUCED NOTHING HAS NOT SPENT THE EPOCH.
                #
                # `RL_FAILED` is terminal, so `current()` skips that epoch forever and the run
                # loses one of its nine. That is the right record for a failure AFTER real
                # steps -- an adapter exists, rewards were written, and re-running would train
                # twice on the same rollouts. It is the wrong record for a failure with zero
                # completed steps, which is what every infrastructure fault looks like: a
                # SIGBUS, a host-RAM OOM, a missing field in a streaming chunk. None of those
                # decided anything about the policy or the harness.
                #
                # It cost four epochs before this was noticed -- 0 through 3 marked RL_FAILED
                # with no steps at all, i.e. 44% of the scientific budget spent on plumbing.
                # The scheduler-refusal branch above already reasons this way; this extends the
                # same rule to any failure that produced no step.
                # THE TEST IS "DID AN ADAPTER COME OUT", NOT "DID ANY STEP RUN".
                #     An earlier version keyed this on step records existing, which is not the
                #     same question. Job 958394 wrote two step records -- 256 rollouts, 118 of
                #     them producing Lean, 2 compiling, a real reward spread -- and then died
                #     encoding a message, with no adapter saved. Step records existed, so the
                #     epoch was marked RL_FAILED, which is terminal, and the loop advanced to
                #     epoch 1 to train the BASE policy again under a new epoch label.
                #
                #     An epoch that saved no adapter advanced nothing. Whatever it managed to
                #     compute, theta is exactly where it started, so the only correct thing to
                #     do is retry it. Its rollouts and step records stay on disk either way.
                # A SERVER THE SCHEDULER NEVER RAN IS NOT A FAILED PHASE. Recording it as the
                # terminal EVOLVE_FAILED is what ended epoch 0 of the first live loop: the RL
                # phase had trained and exported an adapter, the serving job sat in a congested
                # queue, and the epoch was closed for good over time spent waiting for nodes.
                # A busy queue says nothing about the policy or the harness, so it stays
                # retryable -- and `serving._launch` re-adopts the queued job on the next run.
                from rlhevo.serving import ServingNotScheduled
                if isinstance(exc, ServingNotScheduled):
                    print(f"\n[run] epoch {e.number}: {exc}. Left retryable -- a queue wait is "
                          f"not a failed phase.", file=sys.stderr)
                    report.log(ctx.cfg, e.number, "failed_retryable",
                               {"why": str(exc)[:400], "cause": "serving never scheduled"})
                    return 1
                adapter = (e.data.get("rl") or {}).get("adapter") or ""
                ckpts = sorted((ctx.cfg.epoch_dir(e.number) / "rl" / "checkpoints")
                               .glob("global_step_*"))
                if not adapter and not ckpts:
                    steps = len(sorted((ctx.cfg.epoch_dir(e.number) / "rl" / "steps")
                                       .glob("*/summary.json")))
                    print(f"\n[run] epoch {e.number} produced no adapter "
                          f"({steps} step record(s), {len(ckpts)} checkpoint(s)); leaving it "
                          f"retryable rather than advancing to the next epoch", file=sys.stderr)
                    report.log(ctx.cfg, e.number, "failed_retryable",
                               {"why": str(exc)[:400], "steps": steps})
                    return 1
                phase = (state.RL_FAILED if not e.at_least(state.RL_DONE)
                         else state.EVOLVE_FAILED)
                e.fail(phase, f"{type(exc).__name__}: {exc}",
                       traceback=traceback.format_exc()[-4000:])
                report.log(ctx.cfg, e.number, "failed", {"phase": phase, "why": str(exc)})
                print(f"\n[run] epoch {e.number} failed at {phase}: {exc}", file=sys.stderr)
                return 1
            if args.epoch is not None or args.once:
                return 0


def cmd_step(args) -> int:
    """Advance ONE phase and stop, printing the next command.

    The three phases want three different machines, so a single `run` that drives all of them
    is the exception rather than the rule. This is the everyday command.
    """
    ctx = Ctx.open(args.config, local=args.local)
    with state.Lock(ctx.cfg.run_root):
        e = ctx.run.current()
        if e is None:
            print("[step] every epoch is decided.")
            return 0
        before = ctx.levers_before(e.number)
        levers = before
        if not e.at_least(state.RL_DONE):
            rl_phase(ctx, e, levers)
        elif not e.at_least(state.EVOLVED):
            levers = rl_phase(ctx, e, levers)
            evolution_phase(ctx, e, levers)
        elif not e.at_least(state.GATED):
            levers = evolution_phase(ctx, e, rl_phase(ctx, e, levers))
            gate_phase(ctx, e, before, levers)
        else:
            run_epoch(ctx, e)
    print(report.render_status(ctx.cfg, state.Run.open(ctx.cfg.run_root, ctx.cfg.epochs)))
    return 0


def cmd_sync(args) -> int:
    """Mirror the repo folders this loop runs from onto the cluster.

    Runs automatically inside `rl.launch`; this exposes it so drift can be inspected without
    submitting anything, and repaired the moment it is noticed.
    """
    from rlhevo import remote as remote_mod, sync as sync_mod

    cfg = Config.load(args.config)
    # DEFAULT IS EVERY CLUSTER. Moving a run between machines should be a config change, not
    # a staging exercise, and that is only true if the machine you move TO is already
    # current. `--cluster` narrows it when you deliberately want one.
    targets = ([args.cluster] if args.cluster
               else [t for t in sync_mod.CLUSTERS])

    total, drifted = 0, 0
    for name in targets:
        try:
            c = (remote_mod.clusterb() if name.startswith("clusterb")
                 else remote_mod.clustera())
            result = (sync_mod.check(cfg, c) if args.check
                      else sync_mod.push(cfg, c, verbose=False))
        except Exception as e:                                  # noqa: BLE001
            print(f"{name:10s} NOT REACHED -- {type(e).__name__}: {e}")
            total += 1
            continue
        head = "would sync" if args.check else "synced"
        print(f"{name:10s} {head}: {result['root']}")
        for folder, d in result["folders"].items():
            print(f"  {folder:24s} {d['changed']:4d} path(s)")
            if args.check:
                for line in d["sample"][:8]:
                    print(f"      {line}")
        if not args.check:
            print(f"  {'package symlink':24s} {result.get('link', '?')}")
        drifted += result["changed"]

    if args.check and drifted:
        print(f"\n{drifted} path(s) differ. `interleave.py sync` to mirror them.")
    return 1 if (total or (args.check and drifted)) else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", help="path to config.yaml (default: beside this script)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("init", help="cut the splits and snapshot the frozen config")
    p.add_argument("--force", action="store_true", help="re-cut the splits (invalidates the run)")
    p.add_argument("--i-know-this-invalidates-the-run", dest="i_know", action="store_true",
                   help="allow --force even though the run root already has epochs")
    p.set_defaults(fn=cmd_init)

    p = sub.add_parser("verify", help="every check that needs no GPU")
    p.add_argument("--parity", action="store_true",
                   help="also check tokenization and tool-parser parity; needs the model's "
                        "tokenizer, so run it on the cluster")
    p.set_defaults(fn=cmd_verify)
    sub.add_parser("status", help="where the run is, and the next command").set_defaults(fn=cmd_status)
    sub.add_parser("report", help="the run log").set_defaults(fn=cmd_report)

    p = sub.add_parser("sync", help="mirror this repo onto the cluster (automatic on launch)")
    p.add_argument("--check", action="store_true",
                   help="report drift and exit non-zero; change nothing")
    p.add_argument("--cluster", choices=("clusterb", "clustera"), default=None,
                   help="only this machine; default is every cluster")
    p.set_defaults(fn=cmd_sync)

    p = sub.add_parser("run", help="drive every remaining epoch")
    p.add_argument("--epoch", type=int, help="a single epoch")
    p.add_argument("--once", action="store_true", help="one epoch, then stop")
    p.add_argument("--local", action="store_true", help="do not submit to SLURM")
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("step", help="advance ONE phase and stop")
    p.add_argument("--local", action="store_true")
    p.set_defaults(fn=cmd_step)

    args = ap.parse_args()
    try:
        return args.fn(args)
    except (ConfigError, state.StateError, splits.ConfigError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
