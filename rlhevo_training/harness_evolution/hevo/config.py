#!/usr/bin/env python3
"""Load, validate and freeze `config.yaml`.

Two jobs beyond parsing, both about making a run mean something:

  1. VALIDATE EAGERLY. A typo in `fitness.rungs` or a missing dataset file must fail on the
     first command, not two GPU-hours into round 4. Every field is checked here.
  2. FREEZE WHAT DEFINES THE NUMBERS. `fitness` and `task_set` decide what a fitness VALUE
     MEANS, and the accept rule compares a child against every node ever evaluated. So both
     sections are fingerprinted and snapshotted into the memory root on `init`, and the loop
     refuses to run against a config whose fingerprint drifted. Everything else -- workers,
     timeouts, the mutator's model, the api base -- may be changed freely between rounds.
"""
from __future__ import annotations

import os
import re

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .io_utils import HevoError, sha256_obj, sha256_text

# The repo root: harness_evolution/hevo/config.py -> harness_evolution -> rlhevo_training -> repo
REPO = Path(__file__).resolve().parents[3]
PKG_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PKG_DIR / "config.yaml"

# Rung names are a closed set: the classifier in fitness.py switches on exactly these, so an
# extra or missing key is a configuration error rather than a silently ignored line.
# The ladder is a TYPE-CORRECTNESS PROGRESSION with semantic correctness as the final step:
#
#     no_answer  <  no_elaborate  <  incomplete  <  compiles  <  compiles_half  <  solved
#                                    incomplete  <  incomplete_half  <  incomplete_faithful  <  solved
#
# The `_half` rungs are a BEq+ match in one direction (v_SC = 0.5 in the paper's Table 1).
#
# `compiles` versus `incomplete_faithful` is deliberately NOT ordered by these invariants --
# "a compiling proof of an unverified statement" and "an unfinished proof of a verified one" are
# not comparable a priori, and which one ranks higher is the single most consequential choice in
# the whole design. It is a config decision, argued in DESIGN.md §4.4, and the assertions in
# `Fitness.parse` deliberately allow either.
RUNG_NAMES = ("no_answer", "no_elaborate", "incomplete", "compiles", "incomplete_half",
              "incomplete_faithful", "compiles_half", "solved")

# The two chains the values MUST respect, whichever profile is chosen.
RUNG_CHAINS = (
    ("no_answer", "no_elaborate", "incomplete", "compiles", "compiles_half", "solved"),
    ("no_answer", "no_elaborate", "incomplete", "incomplete_half", "incomplete_faithful",
     "solved"),
)
SEMANTIC_PREDICATES = ("beq_plus_trustworthy", "beq_plus", "beql")
SELECTION_MODES = ("uct", "greedy", "random")
ROLLOUT_AGGREGATIONS = ("mean", "max")


_VAR = re.compile(r"\$\{(\w+)(?::-([^}]*))?\}")


def expanded_text(path: str | Path) -> str:
    """A config file's text with `${VAR}` and `${VAR:-default}` replaced from the environment.

    An empty or unset variable takes the default; one without a default is left as written, so
    a missing site value is visible rather than silently empty.
    """
    return _VAR.sub(lambda m: os.environ.get(m[1]) or (m[0] if m[2] is None else m[2]),
                    Path(path).read_text(encoding="utf-8"))


def _merged(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = _merged(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_raw(path: str | Path) -> dict:
    """A config as a dict, expanded, with `extends: <file>` naming a base it overrides key by key.

    Profiles such as `config.paper.yaml` hold only the values they change this way.
    """
    path = Path(path)
    raw = yaml.safe_load(expanded_text(path)) or {}
    base = raw.pop("extends", None) if isinstance(raw, dict) else None
    return _merged(load_raw(path.parent / base), raw) if base else raw


def _resolve(p: str | Path) -> Path:
    """Resolve against the repo root unless already absolute, so config.yaml can use short
    repo-relative paths and still work from any working directory."""
    q = Path(p).expanduser()
    return q if q.is_absolute() else (REPO / q)


def _need(d: dict, key: str, where: str) -> Any:
    if key not in d:
        raise HevoError(f"config: `{where}.{key}` is required and missing")
    return d[key]


def _num(v: Any, where: str, *, lo: float | None = None, hi: float | None = None) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise HevoError(f"config: `{where}` must be a number, got {v!r}")
    v = float(v)
    if lo is not None and v < lo:
        raise HevoError(f"config: `{where}` must be >= {lo}, got {v}")
    if hi is not None and v > hi:
        raise HevoError(f"config: `{where}` must be <= {hi}, got {v}")
    return v


def _int(v: Any, where: str, *, lo: int | None = None, hi: int | None = None) -> int:
    if isinstance(v, bool) or not isinstance(v, int):
        raise HevoError(f"config: `{where}` must be an integer, got {v!r}")
    if lo is not None and v < lo:
        raise HevoError(f"config: `{where}` must be >= {lo}, got {v}")
    if hi is not None and v > hi:
        raise HevoError(f"config: `{where}` must be <= {hi}, got {v}")
    return v


# ===========================================================================
# SECTIONS
# ===========================================================================
@dataclass(frozen=True)
class Paths:
    seed_harness: Path
    memory_root: Path
    gold_root: Path
    runner: Path
    type_grader: Path
    semantic_grader: Path
    dataset_dir: Path
    mathlib_root: Path | None
    host_mathlib: Path | None
    host_elan: Path | None

    @staticmethod
    def parse(d: dict) -> "Paths":
        return Paths(
            seed_harness=_resolve(_need(d, "seed_harness", "paths")),
            memory_root=_resolve(_need(d, "memory_root", "paths")),
            gold_root=_resolve(d.get("gold_root")
                               or (str(_need(d, "memory_root", "paths")) + ".gold")),
            runner=_resolve(_need(d, "runner", "paths")),
            type_grader=_resolve(_need(d, "type_grader", "paths")),
            semantic_grader=_resolve(_need(d, "semantic_grader", "paths")),
            dataset_dir=_resolve(_need(d, "dataset_dir", "paths")),
            mathlib_root=(_resolve(d["mathlib_root"])
                          if (d.get("mathlib_root") or "").strip() else None),
            host_mathlib=(_resolve(d["host_mathlib"])
                          if (d.get("host_mathlib") or "").strip() else None),
            host_elan=(_resolve(d["host_elan"])
                       if (d.get("host_elan") or "").strip() else None),
        )

    def host_lean_env(self) -> dict[str, str]:
        """`AGENT_MATHLIB` / `AGENT_ELAN` for the HOST grader, defaulted from the trusted seed
        harness's own `HOST_MATHLIB` / `HOST_ELAN`.

        `grade_type_correctness` resolves both at MODULE IMPORT time from those two variables,
        and their defaults (`/mathlib`, `/elan`) are the CONTAINER mount points -- which do not
        exist on the host, where the authoritative re-grade actually runs. Unset, `lean_path()`
        raises a bare `RuntimeError` that no `except` clause in the grader catches, and it does
        so AFTER the 300-container arm. Defaulting from the seed harness keeps one source of
        truth for where Mathlib and elan live.
        """
        env: dict[str, str] = {}
        mathlib, elan = self.host_mathlib, self.host_elan
        if mathlib is None or elan is None:
            try:
                import importlib.util
                spec = importlib.util.spec_from_file_location("_hevo_seed_paths",
                                                             self.seed_harness)
                if spec and spec.loader:
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
                    mathlib = mathlib or Path(str(getattr(mod, "HOST_MATHLIB", "")))
                    elan = elan or Path(str(getattr(mod, "HOST_ELAN", "")))
            except Exception:                                  # noqa: BLE001
                pass
        if mathlib and str(mathlib) not in ("", "."):
            env["AGENT_MATHLIB"] = str(mathlib)
        if elan and str(elan) not in ("", "."):
            env["AGENT_ELAN"] = str(elan)
        return env

    def check_inputs_exist(self) -> None:
        """Assert the files we do not create ourselves are actually there.

        Not called from `parse`, so `--help` and `status` work on a machine where the cluster
        mounts are absent; called by every command that is about to use them.
        """
        for label, p in (("paths.seed_harness", self.seed_harness),
                         ("paths.runner", self.runner),
                         ("paths.type_grader", self.type_grader),
                         ("paths.semantic_grader", self.semantic_grader)):
            if not p.is_file():
                raise HevoError(f"config: `{label}` does not exist: {p}")
        if not self.dataset_dir.is_dir():
            raise HevoError(f"config: `paths.dataset_dir` is not a directory: {self.dataset_dir}")


def _per_domain(v, domains: dict) -> "int | dict[str, int]":
    if isinstance(v, dict):
        if set(v) != set(domains):
            raise HevoError(f"config: `task_set.per_domain` mapping must name exactly the domains "
                            f"{sorted(domains)}; got {sorted(v)}")
        return {k: _int(n, f"task_set.per_domain.{k}", lo=1) for k, n in sorted(v.items())}
    return _int(v, "task_set.per_domain", lo=1)


@dataclass(frozen=True)
class TaskSet:
    per_domain: int | dict[str, int]  # one count for every domain, or an exact count per domain
    domains: dict[str, str]          # domain name -> jsonl filename
    seed: int
    rollouts_per_problem: int
    uuid_pool: Path | None = None    # sample from THESE uuids only; see below

    def count(self, domain: str) -> int:
        """Problems drawn from `domain`. A mapping gives each domain its own exact count: a corpus
        whose golds are unevenly available (val_gold: few number-theory golds survive) is used
        WHOLE rather than truncated to its smallest domain."""
        if isinstance(self.per_domain, dict):
            return self.per_domain[domain]
        return self.per_domain

    @property
    def size(self) -> int:
        return sum(self.count(d) for d in self.domains)

    @staticmethod
    def parse(d: dict) -> "TaskSet":
        domains = _need(d, "domains", "task_set")
        if not isinstance(domains, dict) or not domains:
            raise HevoError("config: `task_set.domains` must be a non-empty mapping of "
                            "domain name -> jsonl filename")
        for k, v in domains.items():
            if not isinstance(k, str) or not isinstance(v, str):
                raise HevoError(f"config: `task_set.domains` entry {k!r}: {v!r} must be "
                                f"string -> string")
        pool = d.get("uuid_pool") or None
        if pool is not None:
            pool = _resolve(pool)
            if not pool.is_file():
                raise HevoError(f"config: `task_set.uuid_pool` {pool} does not exist. An "
                                f"unreadable pool would silently fall back to sampling the "
                                f"whole corpus, which is exactly what the pool exists to "
                                f"prevent.")
        return TaskSet(
            per_domain=_per_domain(_need(d, "per_domain", "task_set"), domains),
            domains=dict(domains),
            seed=_int(_need(d, "seed", "task_set"), "task_set.seed"),
            rollouts_per_problem=_int(d.get("rollouts_per_problem", 1),
                                      "task_set.rollouts_per_problem", lo=1, hi=16),
            uuid_pool=pool,
        )

    def fingerprint_payload(self) -> dict:
        """What must not change mid-run. `rollouts_per_problem` IS included: fitness at K=1
        and fitness at K=4 are different statistics and comparing them across nodes would
        make the accept rule meaningless.

        `uuid_pool` enters as the SHA OF ITS CONTENTS, not its path. The pool decides which
        problems can be drawn, so two runs with the same seed and different pools have
        different task sets -- and a path alone would call them identical. A file that is
        edited in place is a task-set change and must be detected as one.
        """
        payload = {"per_domain": self.per_domain,
                   "domains": dict(sorted(self.domains.items())),
                   "seed": self.seed, "rollouts_per_problem": self.rollouts_per_problem}
        if self.uuid_pool is not None:
            payload["uuid_pool_sha"] = sha256_text(self.uuid_pool.read_text())[:16]
        return payload


@dataclass(frozen=True)
class Rollout:
    api_base: str
    server_handoff: Path | None
    workspace_root: Path | None
    # WHO is being served at `api_base`, when the served model NAME cannot tell you.
    #
    # `provenance.probe_endpoint` compares the endpoint's advertised model ids against the
    # baseline and halts on a change, because fitness is compared across days and almost
    # certainly across several server allocations. That check is blind to a server relaunched
    # with different WEIGHTS under the same served name -- which is exactly what an RL-updated
    # policy is. Setting this makes the policy version part of the endpoint's identity, so a
    # model that changes mid-run is still the halt it should be.
    #
    # Empty (the default) keeps the historical behaviour exactly: name-only identity.
    policy_id: str
    workers: int
    timeout: int
    max_turns_ceiling: int
    harness_extra_args: tuple[str, ...]
    expected_toolchain: str
    probe_endpoint: bool
    max_rollout_retries: int
    triviality_timeout: int
    triviality_env_timeout: int
    arm_wall_hours: float
    local_execution: bool

    @staticmethod
    def parse(d: dict) -> "Rollout":
        handoff = (d.get("server_handoff") or "").strip()
        extra = d.get("harness_extra_args") or []
        if not isinstance(extra, list) or any(not isinstance(x, str) for x in extra):
            raise HevoError("config: `rollout.harness_extra_args` must be a list of strings")
        return Rollout(
            api_base=(d.get("api_base") or "").strip(),
            server_handoff=Path(handoff).expanduser() if handoff else None,
            policy_id=(d.get("policy_id") or "").strip(),
            workspace_root=(Path(str(d["workspace_root"])).expanduser()
                            if (d.get("workspace_root") or "").strip() else None),
            workers=_int(d.get("workers", 20), "rollout.workers", lo=1, hi=256),
            timeout=_int(d.get("timeout", 2700), "rollout.timeout", lo=60),
            # A SAFETY BOUND, not a search restriction. The turn budget is MUTABLE -- a
            # harness that raises it is making a legitimate, and probably necessary, change
            # given that ~90% of the seed's runs die at the cap. But `rollout.timeout` kills a
            # container at a fixed wall clock, so a budget high enough that most containers
            # get killed turns a mutation into 300 ungraded instances and an INVALID round --
            # the search learns nothing and the GPU hours are gone. The ceiling exists to make
            # that specific waste impossible, and the loop reports the cost of every node so a
            # win bought with compute is visible rather than silent.
            max_turns_ceiling=_int(d.get("max_turns_ceiling", 400),
                                   "rollout.max_turns_ceiling", lo=1, hi=100000),
            harness_extra_args=tuple(extra),
            expected_toolchain=(d.get("expected_toolchain") or "").strip(),
            probe_endpoint=bool(d.get("probe_endpoint", True)),
            max_rollout_retries=_int(d.get("max_rollout_retries", 2),
                                     "rollout.max_rollout_retries", lo=0, hi=20),
            triviality_timeout=_int(d.get("triviality_timeout", 60),
                                    "rollout.triviality_timeout", lo=5),
            triviality_env_timeout=_int(d.get("triviality_env_timeout", 600),
                                        "rollout.triviality_env_timeout", lo=30),
            # An EXPLICIT wall budget for one arm. Derived worst-case (every problem hitting
            # `timeout`, serialised across `workers`) came to ~19 h, which is no bound at all
            # relative to any allocation -- SLURM would kill the job first and the watchdog
            # would never fire. The point of the watchdog is to catch a wedged runner, so the
            # number should be what an arm is ALLOWED to take, not what it could theoretically.
            arm_wall_hours=_num(d.get("arm_wall_hours", 6.0), "rollout.arm_wall_hours",
                                lo=0.25, hi=72.0),
            # Run the agent DIRECTLY on this host instead of inside apptainer, via
            # `tools/apptainer-local`. There is NO ISOLATION in that mode -- see the shim's
            # docstring. For getting the loop moving on a single-user machine, not for a number
            # anyone relies on.
            local_execution=bool(d.get("local_execution", False)),
        )

    def fingerprint_payload(self) -> dict:
        """The rollout settings that change what is being MEASURED rather than how long it
        takes.

        `harness_extra_args` is here because `--no-mcp` would ablate the whole tool surface,
        which is a different experiment. `max_turns_ceiling` is deliberately NOT here: the turn
        budget belongs to the harness and is part of the search space, so the ceiling is an
        operator guard rail that may be raised between rounds. `workers` and `timeout` are
        excluded for the same reason -- operational, retunable."""
        return {"harness_extra_args": list(self.harness_extra_args),
                "expected_toolchain": self.expected_toolchain,
                "rollouts_column": "input_nl-thm-proof-pair"}

    def resolve_api_base(self, override: str | None = None) -> str:
        """The vLLM endpoint, from --api-base, then config, then the server handoff file.

        The handoff file is what the server job writes (`node=... port=... job=...`); reading
        it here means the loop follows the server across restarts instead of being pinned to a
        hostname that was true yesterday. It carries a jobid precisely so a stale file
        pointing at a dead node is diagnosable -- we surface the whole line on failure.
        """
        if override:
            return override.strip()
        if self.api_base:
            return self.api_base
        if self.server_handoff and self.server_handoff.is_file():
            raw = self.server_handoff.read_text(errors="replace").strip()
            node = port = ""
            for tok in raw.replace("\n", " ").split():
                if tok.startswith("node="):
                    node = tok[5:].split(".")[0]
                elif tok.startswith("port="):
                    port = tok[5:]
            if node and port:
                return f"http://{node}:{port}/v1"
            raise HevoError(f"could not parse node=/port= from {self.server_handoff}: {raw!r}")
        raise HevoError("no model endpoint: pass --api-base, or set `rollout.api_base`, or "
                        "point `rollout.server_handoff` at the server's handoff file")


@dataclass(frozen=True)
class Fitness:
    semantic_predicate: str
    rungs: dict[str, float]
    rollout_aggregation: str
    accept_margin: float
    max_incomplete_frac: float
    max_semantic_unknown_frac: float
    require_nontrivial_statement: bool
    max_triviality_unknown_frac: float
    min_unknown_to_invalidate: int
    max_identical_answers: int
    require_controls: bool

    @staticmethod
    def parse(d: dict) -> "Fitness":
        pred = _need(d, "semantic_predicate", "fitness")
        if pred not in SEMANTIC_PREDICATES:
            raise HevoError(f"config: `fitness.semantic_predicate` must be one of "
                            f"{SEMANTIC_PREDICATES}, got {pred!r}")
        raw = _need(d, "rungs", "fitness")
        if not isinstance(raw, dict):
            raise HevoError("config: `fitness.rungs` must be a mapping")
        missing = [k for k in RUNG_NAMES if k not in raw]
        extra = [k for k in raw if k not in RUNG_NAMES]
        if missing or extra:
            raise HevoError(f"config: `fitness.rungs` must have exactly {list(RUNG_NAMES)}; "
                            f"missing={missing} unexpected={extra}")
        rungs = {k: _num(raw[k], f"fitness.rungs.{k}", lo=0.0, hi=1.0) for k in RUNG_NAMES}

        # MONOTONICITY ALONG EACH CHAIN IS A CORRECTNESS PROPERTY, NOT A STYLE PREFERENCE.
        # Every step within a chain is unambiguously "more of the task done", so a later rung
        # worth less than an earlier one would mean some strictly-worse outcome scores higher
        # and the search would be pointed at it. Checked here so a hand-edited config cannot
        # quietly invert the objective.
        for chain in RUNG_CHAINS:
            for a, b in zip(chain, chain[1:]):
                if rungs[b] < rungs[a]:
                    raise HevoError(
                        f"config: `fitness.rungs` must be non-decreasing along the chain "
                        f"{' -> '.join(chain)}; {b}={rungs[b]} < {a}={rungs[a]}. Every step "
                        f"along a chain is strictly more of the task done, so inverting one "
                        f"inverts the objective.")
        if rungs["solved"] <= rungs["compiles"]:
            raise HevoError(
                "config: `fitness.rungs.solved` must strictly exceed `compiles`, or a "
                "compiling proof of an unverified statement is worth as much as a verified "
                "one and semantic correctness buys nothing.")

        # THE ANTI-EROSION EXPOSURE, made explicit rather than left implicit. Everything below
        # `solved` is reachable WITHOUT the statement being verified equivalent to the gold, so
        # `max(compiles, incomplete_faithful)` is the ceiling of a harness whose policy is
        # "weaken the statement until it compiles". Measured on this corpus, that policy is
        # cheap: `instance : Inhabited Nat := <0>` type-checks and is not vacuous. So the
        # ceiling is reported at load time and compared against a rough honest baseline; this
        # is a WARNING, not an error, because the trade is the operator's to make.
        # `compiles` ALONE, not max(compiles, incomplete_faithful): the latter requires the
        # statement to be verified equivalent to the gold, so it is by definition not reachable
        # by weakening. `compiles` is the only rung a harness can reach on every problem
        # without the statement meaning anything.
        # With `require_nontrivial_statement` on, reaching `compiles` needs a statement the
        # solver tactics cannot close by themselves, so the trivial-theorem policy no longer
        # earns it and a much higher value is safe. Without the gate, `compiles` IS that
        # policy's ceiling and anything above ~0.10 lets it dominate.
        gated = bool(d.get("require_nontrivial_statement", True))
        unverified_ceiling = rungs["compiles"]
        if not gated and unverified_ceiling >= 0.15:
            import sys as _sys
            print(f"[config] WARNING: `fitness.require_nontrivial_statement` is FALSE and "
                  f"`fitness.rungs.compiles` is {unverified_ceiling:.2f}. That value is then "
                  f"the ceiling of a harness that emits a trivially true theorem and proves it "
                  f"-- `theorem t (n : Nat) : n = n := rfl` passes the vacuity gate -- "
                  f"reachable on nearly every problem, against an honest harness scoring well "
                  f"under it. Either re-enable the gate or lower `compiles` to ~0.10. "
                  f"See DESIGN.md §4.4.", file=_sys.stderr)

        agg = d.get("rollout_aggregation", "mean")
        if agg not in ROLLOUT_AGGREGATIONS:
            raise HevoError(f"config: `fitness.rollout_aggregation` must be one of "
                            f"{ROLLOUT_AGGREGATIONS}, got {agg!r}")
        return Fitness(
            semantic_predicate=pred,
            rungs=rungs,
            rollout_aggregation=agg,
            accept_margin=_num(d.get("accept_margin", 0.0), "fitness.accept_margin",
                               lo=0.0, hi=1.0),
            max_incomplete_frac=_num(d.get("max_incomplete_frac", 0.02),
                                     "fitness.max_incomplete_frac", lo=0.0, hi=1.0),
            max_semantic_unknown_frac=_num(d.get("max_semantic_unknown_frac", 0.05),
                                           "fitness.max_semantic_unknown_frac",
                                           lo=0.0, hi=1.0),
            # THE GATE THAT MAKES A HIGH `compiles` VALUE SAFE. A statement the solver tactics
            # close on their own has formalized nothing, so it does not earn the rung.
            require_nontrivial_statement=bool(d.get("require_nontrivial_statement", True)),
            max_triviality_unknown_frac=_num(d.get("max_triviality_unknown_frac", 0.15),
                                             "fitness.max_triviality_unknown_frac",
                                             lo=0.0, hi=1.0),
            # An absolute floor alongside the fractions. The unknown rates are computed over
            # small denominators early in a run (the elaborating set can be ~20 instances), so
            # a fraction alone would let one or two REPL hiccups invalidate a two-hour arm.
            min_unknown_to_invalidate=_int(d.get("min_unknown_to_invalidate", 5),
                                           "fitness.min_unknown_to_invalidate", lo=1),
            # An answer byte-identical to more than this many OTHER instances in the same arm is
            # harness scaffolding, not a formalization of its problem, and scores 0.00.
            max_identical_answers=_int(d.get("max_identical_answers", 5),
                                       "fitness.max_identical_answers", lo=1),
            require_controls=bool(d.get("require_controls", True)),
        )

    def fingerprint_payload(self) -> dict:
        """Only the fields that change what a fitness NUMBER IS.

        `accept_margin` and the two gates are deliberately excluded: they change which
        children are accepted and which rounds are declared invalid, but not the value of
        `fitness` for a given evaluation -- so tightening a gate between rounds must not
        invalidate every node already scored.
        """
        return {"semantic_predicate": self.semantic_predicate,
                "rungs": {k: self.rungs[k] for k in RUNG_NAMES},
                "rollout_aggregation": self.rollout_aggregation}

    @property
    def fingerprint(self) -> str:
        return sha256_obj(self.fingerprint_payload())


@dataclass(frozen=True)
class Selection:
    mode: str
    c_explore: float
    stagnation_factor: float
    seed: int
    sigma: float
    q_sigma_span: float
    accept_child_weight: float
    max_consecutive_selections: int
    stagnation_widen_after: int
    widen_max_children: int

    @staticmethod
    def parse(d: dict) -> "Selection":
        mode = d.get("mode", "uct")
        if mode not in SELECTION_MODES:
            raise HevoError(f"config: `selection.mode` must be one of {SELECTION_MODES}, "
                            f"got {mode!r}")
        return Selection(
            mode=mode,
            c_explore=_num(d.get("c_explore", 0.9), "selection.c_explore", lo=0.0, hi=10.0),
            stagnation_factor=_num(d.get("stagnation_factor", 0.25),
                                   "selection.stagnation_factor", lo=0.0, hi=10.0),
            seed=_int(d.get("seed", 0), "selection.seed"),
            # The noise floor the exploitation term is measured in. Must be > 0: a zero sigma
            # turns Q into a step function and the frontier becomes unconditionally dominant,
            # which is the failure mode min-max normalisation had.
            sigma=_num(d.get("sigma", 0.012), "selection.sigma", lo=1e-6, hi=1.0),
            q_sigma_span=_num(d.get("q_sigma_span", 3.0), "selection.q_sigma_span",
                              lo=0.5, hi=20.0),
            accept_child_weight=_num(d.get("accept_child_weight", 2.0),
                                     "selection.accept_child_weight", lo=1.0, hi=10.0),
            max_consecutive_selections=_int(d.get("max_consecutive_selections", 2),
                                            "selection.max_consecutive_selections", lo=1),
            stagnation_widen_after=_int(d.get("stagnation_widen_after", 3),
                                        "selection.stagnation_widen_after", lo=1),
            widen_max_children=_int(d.get("widen_max_children", 1),
                                    "selection.widen_max_children", lo=0),
        )


@dataclass(frozen=True)
class Mutator:
    cli: str
    model: str
    effort: str
    max_attempts: int
    timeout: int
    permission_mode: str
    allowed_tools: tuple[str, ...]
    isolate_settings: bool
    oauth_token_file: Path | None
    flag_gold_access: bool

    @staticmethod
    def parse(d: dict) -> "Mutator":
        tools = d.get("allowed_tools") or []
        if not isinstance(tools, list) or any(not isinstance(t, str) for t in tools):
            raise HevoError("config: `mutator.allowed_tools` must be a list of strings")
        if not tools:
            raise HevoError("config: `mutator.allowed_tools` is empty; a headless session "
                            "with no pre-approved tools cannot read, write or run anything")
        tf = (d.get("oauth_token_file") or "").strip()
        return Mutator(
            cli=(d.get("cli") or "claude").strip(),
            model=(d.get("model") or "opus").strip(),
            effort=(d.get("effort") or "high").strip(),
            max_attempts=_int(d.get("max_attempts", 2), "mutator.max_attempts", lo=1, hi=10),
            timeout=_int(d.get("timeout", 5400), "mutator.timeout", lo=60),
            permission_mode=(d.get("permission_mode") or "acceptEdits").strip(),
            allowed_tools=tuple(tools),
            isolate_settings=bool(d.get("isolate_settings", True)),
            oauth_token_file=Path(tf).expanduser() if tf else None,
            flag_gold_access=bool(d.get("flag_gold_access", True)),
        )


@dataclass(frozen=True)
class Validation:
    freeze_model_dict: bool
    run_config_mode: bool
    compare_resolved_model: bool
    forbid_env_writes: bool
    model_freeze_exempt_keys: tuple[str, ...]
    min_diff_lines: int
    max_prose_only_fraction: float
    forbid_consecutive_prose_only: bool
    inert_symbols: tuple[str, ...]
    reference_literal_chars: int
    banned_literals: tuple[str, ...]
    reject_duplicate_harness: bool
    smoke_problems: int
    axis_no_repeat_window: int

    @staticmethod
    def parse(d: dict) -> "Validation":
        def _strlist(key: str, default: list[str]) -> tuple[str, ...]:
            v = d.get(key, default) or []
            if not isinstance(v, list) or any(not isinstance(x, str) for x in v):
                raise HevoError(f"config: `validation.{key}` must be a list of strings")
            return tuple(v)

        return Validation(
            freeze_model_dict=bool(d.get("freeze_model_dict", True)),
            run_config_mode=bool(d.get("run_config_mode", True)),
            compare_resolved_model=bool(d.get("compare_resolved_model", True)),
            forbid_env_writes=bool(d.get("forbid_env_writes", True)),
            # The turn budget is part of the search space: it is exempt from the MODEL freeze
            # by KEY, so removing a key from this list is how you would re-freeze it. There is
            # no separate on/off flag -- one mechanism, not two that can disagree.
            model_freeze_exempt_keys=_strlist("model_freeze_exempt_keys",
                                              ["max_turns", "api_timeout"]),
            min_diff_lines=_int(d.get("min_diff_lines", 1), "validation.min_diff_lines", lo=0),
            max_prose_only_fraction=_num(d.get("max_prose_only_fraction", 0.90),
                                         "validation.max_prose_only_fraction", lo=0.0, hi=1.0),
            forbid_consecutive_prose_only=bool(d.get("forbid_consecutive_prose_only", True)),
            inert_symbols=_strlist("inert_symbols", []),
            reference_literal_chars=_int(d.get("reference_literal_chars", 120),
                                         "validation.reference_literal_chars", lo=16),
            banned_literals=_strlist("banned_literals", []),
            reject_duplicate_harness=bool(d.get("reject_duplicate_harness", True)),
            smoke_problems=_int(d.get("smoke_problems", 1), "validation.smoke_problems",
                                lo=0, hi=10),
            axis_no_repeat_window=_int(d.get("axis_no_repeat_window", 3),
                                       "validation.axis_no_repeat_window", lo=0, hi=15),
        )


# ===========================================================================
# THE WHOLE THING
# ===========================================================================
@dataclass(frozen=True)
class Config:
    rounds: int
    paths: Paths
    task_set: TaskSet
    rollout: Rollout
    fitness: Fitness
    selection: Selection
    mutator: Mutator
    validation: Validation
    cluster_env: dict[str, str] = field(default_factory=dict)
    source: Path = field(default=DEFAULT_CONFIG)
    raw: dict = field(default_factory=dict, repr=False)

    def export_cluster_env(self) -> dict[str, str]:
        """Put `cluster.env` into `os.environ`, and return what was set.

        Must run BEFORE anything imports the graders or the seed harness: both resolve their
        paths at MODULE IMPORT time from exactly these variables, so setting them afterwards has
        no effect. `evolve.py` calls this as its first action.

        `setdefault`, so a value already exported by an sbatch script or by hand wins -- the
        config is the default, not an override.
        """
        import os

        applied: dict[str, str] = {}
        for k, v in (self.cluster_env or {}).items():
            v = str(v).strip()
            if not v:
                continue
            os.environ.setdefault(k, v)
            applied[k] = os.environ[k]
        return applied

    # ---- fingerprints ----------------------------------------------------
    @property
    def fitness_fingerprint(self) -> str:
        return self.fitness.fingerprint

    @property
    def task_set_fingerprint(self) -> str:
        return sha256_obj(self.task_set.fingerprint_payload())

    @property
    def rollout_fingerprint(self) -> str:
        return sha256_obj(self.rollout.fingerprint_payload())

    def fingerprints(self) -> dict:
        return {"fitness": self.fitness_fingerprint,
                "task_set": self.task_set_fingerprint,
                "rollout": self.rollout_fingerprint}

    def frozen_payload(self) -> dict:
        """Exactly what `init` snapshots and every later command re-checks."""
        return {"fitness": self.fitness.fingerprint_payload(),
                "task_set": self.task_set.fingerprint_payload(),
                "rollout": self.rollout.fingerprint_payload()}

    # ---- loading ---------------------------------------------------------
    @staticmethod
    def load(path: Path | None = None) -> "Config":
        src = Path(path) if path else DEFAULT_CONFIG
        if not src.is_file():
            raise HevoError(f"config file not found: {src}")
        try:
            raw = load_raw(src)
        except yaml.YAMLError as e:
            raise HevoError(f"{src}: not valid YAML: {e}") from e
        if not isinstance(raw, dict):
            raise HevoError(f"{src}: top level must be a mapping")

        SECTION_KEYS = {
            "paths": {"seed_harness", "memory_root", "gold_root", "runner", "type_grader",
                      "semantic_grader", "dataset_dir", "mathlib_root", "host_mathlib",
                      "host_elan"},
            "task_set": {"per_domain", "domains", "seed", "rollouts_per_problem",
                         "uuid_pool"},
            "rollout": {"api_base", "server_handoff", "workspace_root", "max_turns_ceiling",
                        "policy_id",
                        "harness_extra_args", "expected_toolchain", "workers", "timeout",
                        "probe_endpoint", "max_rollout_retries", "triviality_timeout",
                        "triviality_env_timeout", "arm_wall_hours", "local_execution"},
            "fitness": {"semantic_predicate", "rungs", "rollout_aggregation", "accept_margin",
                        "max_incomplete_frac", "max_semantic_unknown_frac",
                        "min_unknown_to_invalidate", "max_identical_answers",
                        "require_controls",
                        "require_nontrivial_statement",
                        "max_triviality_unknown_frac"},
            "selection": {"mode", "sigma", "q_sigma_span", "c_explore", "stagnation_factor",
                          "accept_child_weight", "max_consecutive_selections",
                          "stagnation_widen_after", "widen_max_children", "seed"},
            "mutator": {"cli", "model", "effort", "max_attempts", "timeout", "permission_mode",
                        "allowed_tools", "isolate_settings", "oauth_token_file",
                        "flag_gold_access"},
            "validation": {"freeze_model_dict", "run_config_mode", "compare_resolved_model",
                           "forbid_env_writes", "model_freeze_exempt_keys", "min_diff_lines",
                           "max_prose_only_fraction", "forbid_consecutive_prose_only",
                           "inert_symbols", "reference_literal_chars", "banned_literals",
                           "reject_duplicate_harness", "smoke_problems",
                           "axis_no_repeat_window"},
        }
        # Checked PER SECTION, not only at the top level. A typo inside `validation:` or
        # `selection:` was silently ignored, so a setting the operator believed was in force
        # simply was not -- which is how a run gets misinterpreted rather than failing.
        for section, allowed in SECTION_KEYS.items():
            got = raw.get(section)
            if isinstance(got, dict):
                stray = sorted(set(got) - allowed)
                if stray:
                    raise HevoError(
                        f"{src}: unknown key(s) {stray} in section `{section}`. Expected one "
                        f"of {sorted(allowed)}. A misspelled key is silently ignored, so a "
                        f"setting you believe is in effect would not be.")

        known = {"rounds", "cluster", "paths", "task_set", "rollout", "fitness", "selection",
                 "mutator", "validation"}
        unknown = sorted(set(raw) - known)
        if unknown:
            # Loud, not ignored: a misspelled top-level key means a setting the operator
            # believes is in effect silently is not, which is how a run gets misinterpreted.
            raise HevoError(f"{src}: unknown top-level key(s) {unknown}; expected {sorted(known)}")

        return Config(
            rounds=_int(_need(raw, "rounds", ""), "rounds", lo=0, hi=1000),
            paths=Paths.parse(_need(raw, "paths", "")),
            task_set=TaskSet.parse(_need(raw, "task_set", "")),
            rollout=Rollout.parse(raw.get("rollout") or {}),
            fitness=Fitness.parse(_need(raw, "fitness", "")),
            selection=Selection.parse(raw.get("selection") or {}),
            mutator=Mutator.parse(raw.get("mutator") or {}),
            validation=Validation.parse(raw.get("validation") or {}),
            cluster_env={str(k): str(v) for k, v in
                         ((raw.get("cluster") or {}).get("env") or {}).items()},
            source=src,
            raw=raw,
        )
