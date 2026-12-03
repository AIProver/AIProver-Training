#!/usr/bin/env python3
"""ONE command that answers "can this machine run the loop right now, and if not, what is
missing" -- with a concrete remedy per line.

Every check here exists because it is a way the loop fails LATE. The expensive failure mode is
not a missing binary, it is a missing binary discovered after a 300-container arm: `apptainer`
absent means `runner.container_argv` raises on problem 1 of 300; a host Mathlib that is not
built means the authoritative re-grade raises AFTER the arm; `lean_interact` absent means the
semantic pass exits non-zero and the round is INVALID with the GPU already spent.

So this runs all of it up front, in seconds, and prints a table rather than raising on the first
problem -- because when you are porting to a new cluster you want the whole list, not the first
item.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from . import dataset, provenance, regrade
from .config import Config

OK, WARN, FAIL, SKIP = "OK", "WARN", "FAIL", "skip"


@dataclass
class Check:
    name: str
    status: str
    detail: str = ""
    remedy: str = ""


@dataclass
class Report:
    checks: list[Check] = field(default_factory=list)

    def add(self, name: str, status: str, detail: str = "", remedy: str = "") -> None:
        self.checks.append(Check(name, status, detail, remedy))

    @property
    def failures(self) -> list[Check]:
        return [c for c in self.checks if c.status == FAIL]

    @property
    def ready(self) -> bool:
        return not self.failures

    def render(self) -> str:
        w = max((len(c.name) for c in self.checks), default=10)
        out = []
        for c in self.checks:
            out.append(f"  {c.status:4s}  {c.name.ljust(w)}  {c.detail}")
            if c.remedy and c.status in (FAIL, WARN):
                out.append(f"        {' ' * w}  -> {c.remedy}")
        n_fail = len(self.failures)
        n_warn = sum(1 for c in self.checks if c.status == WARN)
        out.append("")
        out.append(f"  {len(self.checks)} checks: {len(self.checks) - n_fail - n_warn} OK, "
                   f"{n_warn} warning(s), {n_fail} FAILURE(S)")
        out.append("  READY TO RUN" if self.ready else
                   "  NOT READY -- fix the FAIL lines above")
        return "\n".join(out)


def _bin(rep: Report, name: str, *, required: bool, remedy: str) -> str | None:
    path = shutil.which(name)
    if path:
        rep.add(f"binary: {name}", OK, path)
        return path
    rep.add(f"binary: {name}", FAIL if required else WARN, "not on PATH", remedy)
    return None


def _dir(rep: Report, label: str, path: Path | None, *, required: bool,
         remedy: str, must_contain: str | None = None) -> None:
    if path is None:
        rep.add(label, WARN, "not configured", remedy)
        return
    if not path.exists():
        rep.add(label, FAIL if required else WARN, f"{path} does not exist", remedy)
        return
    if must_contain and not list(path.glob(must_contain)):
        rep.add(label, FAIL if required else WARN,
                f"{path} exists but has no {must_contain}", remedy)
        return
    rep.add(label, OK, str(path))


def _import(rep: Report, mod: str, *, required: bool, remedy: str) -> None:
    import importlib.util
    try:
        found = importlib.util.find_spec(mod) is not None
    except (ImportError, ValueError):
        found = False
    if found:
        rep.add(f"python: {mod}", OK, "importable")
    else:
        rep.add(f"python: {mod}", FAIL if required else WARN, "not importable", remedy)


def check(cfg: Config, *, api_base: str | None = None, deep: bool = True) -> Report:
    """Everything, in the order the loop would hit it."""
    rep = Report()

    # ---- 1. the loop's own inputs -------------------------------------------
    try:
        cfg.paths.check_inputs_exist()
        rep.add("config paths", OK, f"{cfg.source}")
    except Exception as e:                                     # noqa: BLE001
        rep.add("config paths", FAIL, str(e)[:160],
                "fix the `paths:` section of config.yaml")

    # ---- 2. the rollout runtime: this is where a 300-problem arm dies at #1 --
    apptainer = _bin(rep, "apptainer", required=True,
                     remedy="module load hpc-apptainer/1.4.1  (module is unavailable in a "
                            "non-login shell unless the profile is sourced -- see run.sbatch), "
                            "or set `rollout.local_execution: true` to run without a container")
    shimmed = False
    if apptainer:
        try:
            out = subprocess.run([apptainer, "--version"], capture_output=True, text=True,
                                 timeout=30).stdout
            shimmed = "HEVO_APPTAINER_SHIM" in out
        except (OSError, subprocess.SubprocessError):
            pass
    if shimmed:
        rep.add("ISOLATION", WARN, "apptainer is the local shim -- the agent runs on this host "
                                   "with no container",
                "the solving agent has bash and full filesystem access, including the gold and "
                "the memory tree. Integrity checks DETECT tampering but do not prevent it. "
                "Re-run on a machine with real apptainer before relying on a number.")
    _bin(rep, "squeue", required=False,
         remedy="not fatal: the lock falls back to age-gating and `seconds_left` degrades")

    # The SIF and the container mounts come from the TRUSTED seed harness, which is what
    # `runner.container_argv` imports -- so check the same values the runner will use.
    seed_paths = _seed_harness_paths(cfg)
    for label, key, contains in ((None if shimmed else "container image (SIF)", "SIF", None),
                                 ("mount: Mathlib (container)", "HOST_MATHLIB",
                                  ".lake/packages"),
                                 ("mount: elan", "HOST_ELAN", "toolchains"),
                                 ("mount: mistral-vibe", "HOST_VIBE", None),
                                 ("mount: lean-lsp-mcp", "HOST_MCP", None)):
        if label is None:
            continue                    # the shim drops the image entirely
        v = seed_paths.get(key)
        if v is None:
            rep.add(label, WARN, f"{key} not found in the seed harness",
                    "check harness_initial/lean_harness.py")
            continue
        p = Path(v)
        if not p.exists():
            rep.add(label, FAIL, f"{p} does not exist",
                    f"set AGENT_{'SIF' if key == 'SIF' else key.replace('HOST_', '') + '_HOST'} "
                    f"or fix {key} in the seed harness. On a new cluster these are all "
                    f"architecture-specific and must be rebuilt.")
        elif contains and not list(p.glob(contains)):
            rep.add(label, FAIL, f"{p} exists but has no {contains}",
                    "this mount is not a built project")
        else:
            rep.add(label, OK, str(p))

    # ---- 3. the HOST's Lean: the authoritative re-grade runs here ------------
    env = cfg.paths.host_lean_env()
    rep.add("host Lean env", OK if env else WARN,
            ", ".join(f"{k}={v}" for k, v in env.items()) or "unresolved",
            "set `paths.host_mathlib` / `paths.host_elan` in config.yaml")
    if deep:
        ok, msg = regrade.check_host_lean(cfg)
        rep.add("host Lean canary", OK if ok else FAIL,
                "compiles `import Mathlib` + a trivial theorem" if ok
                else " ".join(msg.split())[:200],
                "the authoritative re-grade runs on the HOST, not in the container. Without "
                "this it raises AFTER the 300-problem arm, identically on every re-run.")

    # ---- 3b. THE AGENT'S LEAN TOOLS -----------------------------------------
    # A tool that is advertised but broken is worse than one that is absent: the prompt sends
    # the agent to it, the call errors, and the turn is gone. Measured once on a host where
    # this was unchecked: `lean_local_search` 0 ok / 501 err, `lean_diagnostic_messages`
    # 1 ok / 326 err -- and a whole evolution round was spent routing around it instead of
    # improving the harness. Both causes are cheap to detect, so detect them.
    _lean_tool_checks(rep, cfg)

    # ---- 4. the Lean REPL passes --------------------------------------------
    _import(rep, "lean_interact", required=True,
            remedy="pip install lean-interact into the interpreter that runs evolve.py. "
                   "Without it the semantic pass exits non-zero, every certificate stays "
                   "pending, and the round is INVALID with the GPU already spent.")
    _dir(rep, "semantic REPL project", cfg.paths.mathlib_root, required=False,
         remedy="set `paths.mathlib_root` to a BUILT project pinning the same toolchain, or "
                "export BEQ_MATHLIB_ROOT", must_contain=".lake")

    # ---- 5. the mutator ----------------------------------------------------
    try:
        from . import mutator
        mutator.preflight(cfg)
        rep.add("mutator CLI", OK, f"{cfg.mutator.cli} accepts every flag the loop passes")
    except Exception as e:                                     # noqa: BLE001
        rep.add("mutator CLI", FAIL, str(e)[:200],
                "pin `mutator.cli` to a version that supports these flags. One unsupported "
                "flag makes EVERY round fail identically.")

    # ---- 6. the task set and the gold ---------------------------------------
    if dataset.task_set_path(cfg).is_file():
        try:
            info = dataset.verify(cfg, verbose=False)
            rep.add("task set", OK, f"{info['n']} problems {info['by_domain']}")
        except Exception as e:                                 # noqa: BLE001
            rep.add("task set", FAIL, str(e)[:200], "rebuild in a fresh memory root")
        gold = dataset.gold_path(cfg)
        rep.add("gold (outside the memory root)", OK if gold.is_file() else FAIL,
                f"{gold}", "re-run `evolve.py init`")
    else:
        rep.add("task set", WARN, "not built yet", "python3 evolve.py init")

    # ---- 7. the controls, which `run` refuses without -----------------------
    controls = cfg.paths.memory_root / "task_set" / "semantic_controls.json"
    if cfg.fitness.require_controls:
        rep.add("zero-GPU controls", OK if controls.is_file() else FAIL,
                str(controls) if controls.is_file() else "not run",
                "python3 evolve.py controls   (no GPU; measures the achievable ceiling)")
    else:
        rep.add("zero-GPU controls", WARN, "require_controls is false",
                "the achievable ceiling is being ASSUMED to be 1.0")

    # ---- 8. the workspace root and its free space ---------------------------
    ws = regrade.resolve_ws_root(cfg)
    if ws.parent.exists():
        free = shutil.disk_usage(ws.parent).free / 1e9
        rep.add("workspace root", OK if free > 50 else WARN,
                f"{ws}  ({free:.0f} GB free)",
                "each arm writes 300 per-problem workspaces; <50 GB is tight")
    else:
        rep.add("workspace root", FAIL, f"{ws.parent} does not exist",
                "set `rollout.workspace_root` or export AGENT_WS_ROOT")
    mem = cfg.paths.memory_root
    anchor = mem if mem.exists() else mem.parent
    if anchor.exists():
        free = shutil.disk_usage(anchor).free / 1e9
        rep.add("memory root", OK if free > 20 else WARN, f"{mem}  ({free:.0f} GB free)",
                "each node embeds 300 trajectories; a full run is several GB. Do not put this "
                "on $HOME.")

    # ---- 9. the model endpoint ---------------------------------------------
    if api_base is None:
        try:
            api_base = cfg.rollout.resolve_api_base(None)
        except Exception as e:                                 # noqa: BLE001
            rep.add("model endpoint", FAIL, str(e)[:160],
                    "start the vLLM server, or pass --api-base")
            api_base = None
    if api_base:
        try:
            probe = provenance.probe_endpoint(api_base)
            rep.add("model endpoint", OK, f"{api_base} serving {probe['served_models']}")
        except Exception as e:                                 # noqa: BLE001
            rep.add("model endpoint", FAIL, str(e)[:200],
                    "the server must answer GET /v1/models before an arm is dispatched")

    # ---- 10. provenance -----------------------------------------------------
    prov = provenance.grading_provenance(cfg)
    rep.add("grading fingerprint", OK, prov["grading_fingerprint"])
    if prov.get("git", {}).get("dirty"):
        rep.add("git tree", WARN, "dirty",
                "the recorded commit will not describe the code that ran")
    return rep


def _seed_harness_paths(cfg: Config) -> dict:
    """`SIF` and the `HOST_*` mounts, read from the trusted seed harness.

    Read from there rather than from config because `runner.container_argv` imports that module
    and builds the apptainer command line from exactly these values -- so checking anything else
    would be checking a number the runner does not use.
    """
    import importlib.util
    try:
        spec = importlib.util.spec_from_file_location("_hevo_seed", cfg.paths.seed_harness)
        if spec is None or spec.loader is None:
            return {}
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    except Exception:                                          # noqa: BLE001
        return {}
    return {k: getattr(mod, k, None)
            for k in ("SIF", "HOST_MATHLIB", "HOST_ELAN", "HOST_VIBE", "HOST_MCP")}


def _lean_tool_checks(rep: Report, cfg: Config) -> None:
    """`rg` on PATH, and leanclient's version gate against the toolchain the project pins.

    Deliberately does NOT start a language server: that costs a Mathlib import and `verify` is
    meant to answer in seconds. `tools/smoke-lean-tools.py` is the deep check -- it drives the
    real MCP server and calls all 23 tools -- and this points at it.
    """
    if shutil.which("rg"):
        rep.add("agent tool: lean_local_search", OK, f"rg at {shutil.which('rg')}")
    else:
        rep.add("agent tool: lean_local_search", FAIL, "ripgrep (rg) not on PATH",
                "lean_local_search is a ripgrep wrapper and errors on EVERY call without it "
                "(501 errors in one 300-problem arm). Fix: tools/fix-lean-tools.sh, then put "
                "$HOME/.local/hevo-bin first on PATH.")

    # The LSP-backed tools -- goal state, diagnostics, hover, completions, ~15 of the 23 -- all
    # die together if leanclient refuses the pinned toolchain.
    pinned = None
    for root in (cfg.paths.host_mathlib, cfg.paths.mathlib_root):
        f = Path(root) / "lean-toolchain" if root else None
        if f and f.is_file():
            m = re.search(r"v(\d+)\.(\d+)", f.read_text(errors="replace"))
            if m:
                pinned = (int(m.group(1)), int(m.group(2)))
                break
    gate = None
    mcp_host = os.environ.get("AGENT_MCP_HOST")
    if mcp_host:
        for c in Path(mcp_host).glob("lib/python*/site-packages/leanclient/aio/client.py"):
            m = re.search(r"^MIN_LEAN_VERSION = \((\d+), (\d+)\)", c.read_text(errors="replace"),
                          re.M)
            if m:
                gate = (int(m.group(1)), int(m.group(2)))
            break
    if pinned is None or gate is None:
        rep.add("agent tools: LSP-backed", WARN,
                f"could not resolve both (project pins {pinned}, leanclient gate {gate})",
                "run tools/smoke-lean-tools.py to check the tools directly")
    elif pinned < gate:
        rep.add("agent tools: LSP-backed", FAIL,
                f"project pins Lean {pinned[0]}.{pinned[1]} but leanclient requires "
                f">= {gate[0]}.{gate[1]}",
                "~15 tools (lean_goal, lean_diagnostic_messages, lean_hover_info, "
                "completions, references, verify, multi_attempt ...) will fail on EVERY call, "
                "and the loop will waste rounds working around it. Fix: "
                "tools/fix-lean-tools.sh")
    else:
        rep.add("agent tools: LSP-backed", OK,
                f"leanclient gate {gate[0]}.{gate[1]} <= pinned {pinned[0]}.{pinned[1]}")
