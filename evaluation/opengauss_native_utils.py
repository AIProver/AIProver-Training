"""OpenGauss NATIVE-agent backend for step1 (OPENGAUSS_BACKEND="native").

This is the second of OpenGauss's two agent paths, and it is NOT the one
`opengauss_utils.py` drives. The difference matters, so state it plainly:

    opengauss_utils.py   the MANAGED /autoformalize workflow. OpenGauss stages
                         lean4-skills + the lean-lsp MCP server and then spawns
                         a vendor CLI -- `claude` or `codex` -- which is the
                         thing that actually calls a model. Those CLIs only
                         speak to their own vendors, so a self-hosted model
                         cannot be the agent there without a protocol shim.

    THIS FILE            OpenGauss's own tool-calling agent, `run_agent.AIAgent`,
                         pointed straight at an OpenAI-compatible endpoint. It
                         is the path OpenGauss's README documents for local
                         vLLM ("Point Gauss at that server ... OPENAI_BASE_URL"),
                         so a vLLM-served Leanstral drives the agent directly,
                         with no CLI and no shim in between.

WHY A CUSTOM TOOLSET RATHER THAN OpenGauss's "autoformalize" ONE
    `autoformalize` resolves to web + file + browser -- 15 tools, none of which
    can run Lean. An agent on that toolset writes Lean it has never compiled,
    which is a strictly weaker harness than the managed workflow it is being
    compared against (that one gets lean-lsp diagnostics). So we register a
    toolset that adds `terminal`, and the prompt requires the agent to run
    `lake env lean` until the file is clean. `terminal` exists in OpenGauss's
    registry but belongs to no declared toolset, so it is unreachable through
    `--enabled_toolsets` without this registration.

WHY EACH SAMPLE IS A SUBPROCESS
    `AIAgent` is a large stateful object that chdir's, mutates os.environ, opens
    sqlite session state and installs stdio guards. Samples must not inherit one
    another's state, and a wedged sample must die on a wall-clock timeout rather
    than hang the run. A process boundary gives both for free, and matches how
    the managed backends already behave (they too shell out per sample).

THE REASONING-EFFORT TRAP, WHICH IS LOAD-BEARING
    Leanstral is a reasoning model whose chat template reads a TOP-LEVEL
    `reasoning_effort` field and DEFAULTS IT TO "none". `AIAgent` sends thinking
    config as OpenRouter's `extra_body["reasoning"] = {...}` -- and, worse, its
    `_supports_reasoning_extra_body()` returns False outright for any base_url
    that is neither OpenRouter nor Nous, which a localhost vLLM is not. So by
    default this path sends NO reasoning field at all and the model renders
    `reasoning_effort=none`: thinking silently switched off.

    That exact failure has already cost this project once (4% vs 55.6% on
    identical weights and an identical harness). `_patch_sampling()` below forces
    the top-level field onto every request, and `verify_reasoning_effort()`
    PROVES it round-trips against the live endpoint instead of trusting that it
    does.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path


# --- env knobs (exported by step1_run_inference.sh from CONFIG.conf) ---------
ENV_REPO = "OPENGAUSS_REPO"
ENV_BASE_URL = "OPENGAUSS_NATIVE_BASE_URL"
ENV_API_KEY = "OPENGAUSS_NATIVE_API_KEY"
ENV_MODEL = "OPENGAUSS_NATIVE_MODEL"
ENV_MAX_ITER = "OPENGAUSS_NATIVE_MAX_ITERATIONS"
ENV_REASONING = "OPENGAUSS_NATIVE_REASONING_EFFORT"
ENV_TEMPERATURE = "OPENGAUSS_NATIVE_TEMPERATURE"
ENV_MAX_TOKENS = "OPENGAUSS_NATIVE_MAX_TOKENS"
ENV_LEAN_TEMPLATE = "OPENGAUSS_NATIVE_LEAN_TEMPLATE"
ENV_WORKSPACE_DIR = "OPENGAUSS_NATIVE_WORKSPACE_DIR"
ENV_KEEP_WORKSPACES = "OPENGAUSS_NATIVE_KEEP_WORKSPACES"
ENV_TIMEOUT = "OPENGAUSS_TIMEOUT"
ENV_MAX_RETRIES = "OPENGAUSS_MAX_RETRIES"
ENV_PYTHON = "OPENGAUSS_NATIVE_PYTHON"
ENV_SAMPLE_PARALLEL = "OPENGAUSS_NATIVE_SAMPLE_PARALLEL"

DEFAULT_TIMEOUT = 1800
DEFAULT_MAX_RETRIES = 3
DEFAULT_MAX_ITERATIONS = 40
# The file the agent is told to write. Naming it up front makes capture a
# lookup rather than a guess, and gives the prompt one unambiguous target.
TARGET_LEAN = "Solution.lean"


def _env(name: str, default: str = "") -> str:
    return str(os.environ.get(name, default) or default).strip()


def _env_int(name: str, default: int) -> int:
    try:
        return int(_env(name, str(default)))
    except ValueError:
        return default


# =============================================================================
# Workspace: a per-sample Lean project that BORROWS a prebuilt Mathlib
# =============================================================================

def _lean_template() -> Path:
    """The prebuilt Lean+Mathlib project every sample borrows from.

    Its `.lake/packages` is SYMLINKED, never copied: the built Mathlib is ~6 GB
    and 3084 copies of it is not a thing that fits on any disk we have. The
    packages are read-only to the sample (everything under them is prebuilt, so
    nothing needs to write there) while `Solution.lean` and any build output the
    agent triggers stay inside the sample's own directory.
    """
    tmpl = _env(ENV_LEAN_TEMPLATE)
    if not tmpl:
        raise SystemExit(
            f"ERROR: {ENV_LEAN_TEMPLATE} is unset. Point it at a BUILT Lean 4 + "
            "Mathlib project (one containing "
            ".lake/packages/mathlib/.lake/build/lib/lean/Mathlib/Tactic.olean). "
            "Without it the agent cannot type-check, and step1 degrades to "
            "blind generation."
        )
    root = Path(tmpl).expanduser().resolve()
    marker = root / ".lake/packages/mathlib/.lake/build/lib/lean/Mathlib/Tactic.olean"
    if not marker.is_file():
        raise SystemExit(
            f"ERROR: {ENV_LEAN_TEMPLATE}={root} is not a BUILT Mathlib project "
            f"(missing {marker.relative_to(root)}). Build it with `lake exe cache get` "
            "first -- a half-built project makes every `lake env lean` fail with "
            "import errors, which the agent will misread as its own mistake."
        )
    return root


def _make_workspace(template: Path, tag: str) -> Path:
    """Create one sample's Lean project and return its root."""
    base = _env(ENV_WORKSPACE_DIR) or tempfile.gettempdir()
    root = Path(base).expanduser().resolve() / f"sample-{tag}"
    (root / ".lake").mkdir(parents=True, exist_ok=True)
    for name in ("lakefile.lean", "lean-toolchain", "lake-manifest.json"):
        src = template / name
        if src.is_file():
            (root / name).write_bytes(src.read_bytes())
    link = root / ".lake" / "packages"
    if not link.exists():
        link.symlink_to(template / ".lake" / "packages", target_is_directory=True)
    return root


# .lean files WE put in the workspace. They are Lean, they parse, and they are
# not an answer to anything -- so they must never be captured as one.
#
# Measured: against a dead endpoint the agent wrote nothing, the fallback glob
# picked up the scaffolded `lakefile.lean`, and the sample came back as a
# perfectly well-formed <formal_proof> containing `require mathlib from git`.
# That is worse than an empty sample in every way: it is non-empty, so the row
# would be marked INFERENCE_DONE and never retried, and it would go to step2 to
# be scored as the model's formalization.
_SCAFFOLD_LEAN = {"lakefile.lean"}


def _capture_lean(root: Path) -> str:
    """Return the Lean the agent wrote, wrapped for `extract_fl_proof`.

    Deliberately NOT a recursive walk. `.lake/packages` is a symlink into a
    ~6 GB Mathlib build holding hundreds of thousands of files; an rglob that
    filters `.lake` out AFTER descending into it would stat every one of them,
    per sample. Depth is capped at 2 and `.lake` is pruned before descent.
    """
    preferred = root / TARGET_LEAN
    candidates: list[Path] = []
    if preferred.is_file():
        candidates.append(preferred)
    for p in sorted(root.glob("*.lean")) + sorted(root.glob("*/*.lean")):
        if ".lake" in p.parts or p in candidates or p.name in _SCAFFOLD_LEAN:
            continue
        candidates.append(p)
    for path in candidates:
        try:
            code = path.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            continue
        if code:
            return f"<formal_proof>\n```lean4\n{code}\n```\n</formal_proof>"
    return ""


def _capture_from_text(text: str) -> str:
    """Fallback: a Lean block in the agent's final message.

    Only used when no file was written -- the file is the real artifact, since
    it is the thing the agent actually compiled.
    """
    if not text:
        return ""
    if "<formal_proof>" in text:
        return text.strip()
    for block in reversed(re.findall(r"```(?:lean4?|)\s*\n(.*?)```", text, re.S)):
        code = block.strip()
        if code and re.search(r"\b(theorem|lemma|def|example|instance)\b", code):
            return f"<formal_proof>\n```lean4\n{code}\n```\n</formal_proof>"
    return ""


# =============================================================================
# The prompt the agent works under
# =============================================================================

def _system_prompt(workspace: Path) -> str:
    """Workspace contract for the agent.

    The task itself arrives as the pipeline's own `wrapPromptInQuery` text, byte
    for byte the same string every other backend receives, so the ONLY thing
    this adds is where to write and how to check. Keeping the task prompt shared
    is what makes this arm comparable to the non-agentic ones.
    """
    return f"""You are formalizing mathematics in Lean 4 (toolchain v4.23.0) inside a real, prebuilt Lean project.

WORKSPACE
  Project root : {workspace}
  Your file    : {workspace / TARGET_LEAN}
  Mathlib is ALREADY BUILT here. `import Mathlib` resolves immediately; you do
  not need to build it, fetch a cache, or edit any lakefile.

HOW TO WORK
  1. Write your complete Lean 4 formalization to {TARGET_LEAN} with write_file
     (include the imports; `import Mathlib` is the normal choice).
  2. Type-check it by running this EXACT command with the terminal tool:
         lake env lean {TARGET_LEAN}
     Use a timeout of at least 240 seconds. It prints nothing when the file is
     correct; otherwise it prints the Lean errors with line and column.
  3. If there are errors, fix {TARGET_LEAN} and type-check again. Keep going
     until the command prints no errors, or until you have no better idea.

RULES
  - Do NOT finish before running `lake env lean {TARGET_LEAN}` at least once.
    An unchecked answer is worth much less than a checked one.
  - Never write `sorry`, `admit`, or a placeholder proof to stand in for work
    you did not do. A failing honest proof is better than a fake passing one.
  - The final state of {TARGET_LEAN} on disk IS your answer; it is read from
    disk, not from your chat message. Make sure the file holds your best
    complete version before you stop.
  - Do not edit anything under .lake/, and do not touch files outside the
    project root.
"""


# =============================================================================
# reasoning_effort: force it, then PROVE it
# =============================================================================

_REASONING_PATCH = '''
def _patch_sampling(effort, temperature):
    """Force TOP-LEVEL `reasoning_effort` and `temperature` onto every request.

    reasoning_effort: see this module's docstring. AIAgent will not send one to
    a localhost vLLM, and Leanstral's template defaults the field to "none", so
    without this the whole run is a reasoning model with reasoning switched off.
    It is a first-class OpenAI SDK parameter, so it serializes to the top level
    of the body -- exactly where vLLM's mistral tokenizer mode reads it before
    handing it to apply_chat_template.

    temperature: AIAgent sends NONE, leaving it to the server default. That is
    load-bearing here rather than cosmetic, because this run draws k=4 samples
    per problem: at temperature 0 all four would be the same string and pass@4
    would silently collapse into pass@1. vLLM's default happens to be 1.0 today,
    which is also Leanstral's own recommendation -- but pass@k must not rest on
    a server-side default staying what it is.
    """
    import openai
    from openai.resources.chat import completions as _c

    original = _c.Completions.create

    def create(self, *args, **kwargs):
        if effort:
            kwargs.setdefault("reasoning_effort", effort)
        if temperature is not None:
            kwargs.setdefault("temperature", temperature)
        return original(self, *args, **kwargs)

    _c.Completions.create = create
'''


def verify_reasoning_effort(base_url: str, api_key: str, model: str,
                            effort: str, timeout: int = 180) -> dict:
    """Prove the endpoint honours `reasoning_effort` before spending a run on it.

    Returns a dict describing what actually came back. The caller decides what
    to do about it; this function only measures. Two requests, identical but for
    the field, because the signature of the failure is comparative: with
    thinking off the model emits a short answer and NO `reasoning_content`.
    """
    from openai import OpenAI

    client = OpenAI(base_url=base_url, api_key=api_key or "EMPTY", timeout=timeout)
    msgs = [{"role": "user",
             "content": "In Lean 4 with Mathlib, state and prove that addition on "
                        "the natural numbers is commutative. Think it through."}]

    def _one(send_effort):
        kw = dict(model=model, messages=msgs, max_tokens=2048, temperature=1.0)
        if send_effort:
            kw["reasoning_effort"] = effort
        r = client.chat.completions.create(**kw)
        m = r.choices[0].message
        reasoning = getattr(m, "reasoning_content", None) or getattr(m, "reasoning", None)
        return {
            "reasoning_chars": len(reasoning or ""),
            "content_chars": len(m.content or ""),
            "completion_tokens": getattr(r.usage, "completion_tokens", None),
        }

    without = _one(False)
    with_ = _one(True)
    return {
        "effort": effort,
        "without_effort": without,
        "with_effort": with_,
        # The field is doing something iff asking for it changes the answer's
        # shape. Equal on both counts means it was dropped somewhere.
        "honoured": (with_["reasoning_chars"] > without["reasoning_chars"]
                     or (with_["completion_tokens"] or 0) > (without["completion_tokens"] or 0) * 1.5),
    }


# =============================================================================
# The child process: exactly one sample
# =============================================================================

_CHILD = '''#!/usr/bin/env python3
"""One OpenGauss native-agent sample. Written by opengauss_native_utils.py.

Runs in its own process so a wedged agent can be killed on a wall clock and so
no sample inherits another's chdir/env/sqlite state.
"""
import json, os, sys

job = json.load(open(sys.argv[1]))

# ---------------------------------------------------------------------------
# EGRESS GUARD: this process may talk to localhost and NOTHING ELSE.
#
# The arm under test is "Leanstral inside OpenGauss". But OpenGauss owns a
# SECOND model client for side tasks (context compression, memory flush), and
# when unconfigured it walks a fallback chain that ends in
#     Codex OAuth   -> reads ~/.codex/auth.json          -> gpt-5.3-codex
#     Anthropic     -> reads ~/.claude/.credentials.json -> claude-haiku
# Both files exist on this VM. Any sample that tripped that path would quietly
# spend the user's Claude/ChatGPT subscription AND contaminate a result
# published as Leanstral-only. Separately, every AIAgent start fetches model
# metadata from openrouter.ai.
#
# Configuration cannot rule all of that out; a socket can. The model endpoint
# is the local end of the ssh tunnel, so every legitimate connection is to
# loopback. Anything else is refused and RECORDED, so "nothing leaked" is a
# fact in a log rather than an assumption. Scope: this Python process only.
# Lean runs as a separate `lake` subprocess and needs no network.
# ---------------------------------------------------------------------------
import socket as _socket, ipaddress as _ip, time as _time

_EGRESS_LOG = job.get("egress_log") or ""
_orig_connect = _socket.socket.connect
_orig_connect_ex = _socket.socket.connect_ex


def _allowed(sock, address):
    if sock.family not in (_socket.AF_INET, _socket.AF_INET6):
        return True                                  # unix sockets etc.
    host = address[0] if isinstance(address, tuple) else address
    if host in ("localhost",):
        return True
    try:
        return _ip.ip_address(host).is_loopback
    except ValueError:
        return False


def _refuse(address):
    if _EGRESS_LOG:
        try:
            with open(_EGRESS_LOG, "a") as fh:
                fh.write("%s pid=%d BLOCKED %r\\n" % (_time.strftime("%F %T"), os.getpid(), address))
        except OSError:
            pass
    raise ConnectionRefusedError("egress guard: non-loopback connection refused: %r" % (address,))


def _guarded_connect(self, address):
    if not _allowed(self, address):
        _refuse(address)
    return _orig_connect(self, address)


def _guarded_connect_ex(self, address):
    if not _allowed(self, address):
        _refuse(address)
    return _orig_connect_ex(self, address)


_socket.socket.connect = _guarded_connect
_socket.socket.connect_ex = _guarded_connect_ex

# Compression is the side task most able to fire mid-sample. Leanstral serves a
# 1M context and these sessions are capped at 40 iterations, so it has nothing
# to do here -- and disabled, it can never go looking for a summarizer model.
os.environ["CONTEXT_COMPRESSION_ENABLED"] = "false"

sys.path.insert(0, job["repo"])
os.chdir(job["workspace"])
os.environ["TERMINAL_CWD"] = job["workspace"]

{reasoning_patch}
_patch_sampling(job.get("reasoning_effort"), job.get("temperature"))

# REGISTER `terminal` EXPLICITLY. OpenGauss's `_discover_tools()` imports only
# tools.web_tools, tools.file_tools and tools.browser_tool -- terminal_tool is
# NOT in that list, so `terminal` lands in the registry only as a side effect of
# some other import. Measured: a toolset of
# [read_file, write_file, patch, search_files, terminal] resolves WITH terminal,
# while [write_file, terminal] resolves WITHOUT it, in the same interpreter.
# That is a silent loss of the only tool that can compile Lean, so it is pinned
# here rather than left to import order.
import tools.terminal_tool  # noqa: F401

from toolsets import create_custom_toolset
from model_tools import get_tool_definitions
from run_agent import AIAgent

# `terminal` ships in OpenGauss's registry but in no declared toolset, so it is
# unreachable via enabled_toolsets until we declare one that names it. Without
# it the agent cannot compile anything.
create_custom_toolset(
    "lean-autoformalize",
    tools=["read_file", "write_file", "patch", "search_files", "terminal"],
    description="Lean 4 autoformalization: file edits plus a shell for lake/lean.",
)

# Then PROVE it survived resolution. An agent that silently lost `terminal` still
# writes plausible Lean and still scores -- it just never compiles any of it,
# which is a different (weaker) harness wearing this one's name. Better to lose
# the sample loudly than to publish that number.
_resolved = {{f["function"]["name"] for f in get_tool_definitions(
    enabled_toolsets=["lean-autoformalize"], quiet_mode=True)}}
if "terminal" not in _resolved:
    json.dump({{"ok": False, "final": "", "turns": None,
               "error": "terminal tool missing from resolved toolset %s -- "
                        "the agent would have no way to type-check" % sorted(_resolved)}},
              open(sys.argv[2], "w"))
    raise SystemExit(3)

result = {{"ok": False, "final": "", "error": None, "turns": None, "tools_called": []}}
try:
    agent = AIAgent(
        base_url=job["base_url"],
        api_key=job["api_key"],
        model=job["model"],
        api_mode="chat_completions",
        max_iterations=job["max_iterations"],
        enabled_toolsets=["lean-autoformalize"],
        ephemeral_system_prompt=job["system_prompt"],
        max_tokens=job.get("max_tokens") or None,
        tool_delay=0.0,
        quiet_mode=True,
        skip_context_files=True,
        skip_memory=True,
        save_trajectories=False,
    )
    convo = agent.run_conversation(job["prompt"])
    if isinstance(convo, dict):
        result["final"] = convo.get("final_response") or convo.get("response") or ""
        msgs = convo.get("messages")
        if isinstance(msgs, list):
            result["turns"] = len(msgs)
            # WHICH tools the model actually called. The question this answers is
            # the one a Lean specialist driving a general agent loop can fail
            # silently: did it ever compile (`terminal`), or only write files?
            called = []
            for m in msgs:
                for tc in (m.get("tool_calls") or []) if isinstance(m, dict) else []:
                    fn = (tc.get("function") or {{}}) if isinstance(tc, dict) else {{}}
                    if fn.get("name"):
                        called.append(fn["name"])
            result["tools_called"] = called
    else:
        result["final"] = str(convo or "")
    result["ok"] = True
except BaseException as exc:                      # noqa: BLE001 - reported, not swallowed
    result["error"] = f"{{type(exc).__name__}}: {{exc}}"

with open(sys.argv[2], "w") as fh:
    json.dump(result, fh)
'''


def _child_script(cache_dir: Path) -> Path:
    """Materialise the child runner once per process, next to the workspaces."""
    path = cache_dir / "_opengauss_native_child.py"
    body = _CHILD.format(reasoning_patch=_REASONING_PATCH)
    if not path.is_file() or path.read_text(encoding="utf-8") != body:
        path.write_text(body, encoding="utf-8")
    return path


# =============================================================================
# Public entry point
# =============================================================================

# INFRASTRUCTURE failures: the endpoint was unreachable or broke mid-request.
# These are NOT the model's fault and must never be persisted as a sample.
#
# The distinction is load-bearing. gpu_inference marks a row INFERENCE_DONE once
# every slot holds a non-empty string, and resume skips such rows FOREVER. So a
# tunnel that dies for twenty minutes would fill hundreds of rows with four
# error strings apiece and permanently retire them from the run -- a known way
# this project has lost work before. Samples that fail this way are reported with
# the marker `is_api_call_failure()` recognises, which makes gpu_inference skip
# the row entirely (leaving it "no"/"partial" and retryable) and, after enough
# consecutive rows, stop the dataset rather than grind through a dead endpoint.
_INFRA = (
    "connection error", "connection reset", "connection refused",
    "remote end closed", "bad gateway", "service unavailable",
    "internal server error", "502", "503", "504", "name or service not known",
    "apiconnectionerror", "apitimeouterror", "internalservererror",
    "max retries exceeded", "failed to establish a new connection",
)

# The marker string, kept in sync with gpu_inference.is_api_call_failure().
INFRA_MARKER = "opengauss-native call failed"


def _looks_infra(text: str) -> bool:
    low = (text or "").lower()
    return any(m in low for m in _INFRA)


def _looks_transient(text: str) -> bool:
    """Worth spending another attempt on. Wider than _looks_infra: a wall-clock
    timeout is retried too, but is NOT infrastructure -- the agent had its full
    budget and produced nothing, which is a real miss and must be recorded as
    one rather than silently re-queued forever."""
    low = (text or "").lower()
    return _looks_infra(low) or "timed out" in low or "timeout" in low


def ensure_native_backend_ready() -> None:
    """Fail fast, before the first row, on anything that would fail on all of them."""
    repo = Path(_env(ENV_REPO, str(Path.home() / "OpenGauss"))).expanduser().resolve()
    if not (repo / "run_agent.py").is_file():
        raise SystemExit(
            f"ERROR: {ENV_REPO}={repo} is not an OpenGauss checkout (no run_agent.py). "
            "git clone https://github.com/math-inc/OpenGauss.git"
        )
    base_url = _env(ENV_BASE_URL)
    if not base_url:
        raise SystemExit(
            f"ERROR: {ENV_BASE_URL} is unset. Point it at the OpenAI-compatible "
            "endpoint serving the policy, e.g. http://localhost:8043/v1"
        )
    if not _env(ENV_MODEL):
        raise SystemExit(f"ERROR: {ENV_MODEL} is unset (the served model name).")
    _lean_template()                      # raises with a precise message if unbuilt

    python = _env(ENV_PYTHON, sys.executable)
    probe = subprocess.run(
        [python, "-c", "import sys; sys.path.insert(0, %r); import run_agent, toolsets" % str(repo)],
        capture_output=True, text=True, timeout=300,
    )
    if probe.returncode != 0:
        raise SystemExit(
            f"ERROR: {ENV_PYTHON}={python} cannot import OpenGauss's agent:\n"
            f"{probe.stderr.strip()[-2000:]}\n"
            "Install it into that interpreter: pip install -e '<OpenGauss>[lite,mcp]'"
        )


def query_opengauss_native(prompt: str, n_samples: int = 1) -> list[str]:
    """Run the OpenGauss native agent `n_samples` times for one dataset row.

    Returns one string per sample, each either a <formal_proof> block that
    `extract_fl_proof` can read or an "ERROR [...]" marker. A marker is a
    deliberate, recorded miss: pass@k tolerates a fraction of them, and
    recording one costs far less than re-running the row.
    """
    repo = str(Path(_env(ENV_REPO, str(Path.home() / "OpenGauss"))).expanduser().resolve())
    base_url = _env(ENV_BASE_URL)
    api_key = _env(ENV_API_KEY, "EMPTY")
    model = _env(ENV_MODEL)
    effort = _env(ENV_REASONING, "high")
    temperature = float(_env(ENV_TEMPERATURE, "1.0") or 1.0)
    timeout = _env_int(ENV_TIMEOUT, DEFAULT_TIMEOUT)
    retries = max(1, _env_int(ENV_MAX_RETRIES, DEFAULT_MAX_RETRIES))
    max_iter = _env_int(ENV_MAX_ITER, DEFAULT_MAX_ITERATIONS)
    max_tokens = _env_int(ENV_MAX_TOKENS, 0)
    keep = _env(ENV_KEEP_WORKSPACES, "0") not in ("", "0", "false", "False")
    python = _env(ENV_PYTHON, sys.executable)

    template = _lean_template()
    ws_base = Path(_env(ENV_WORKSPACE_DIR) or tempfile.gettempdir()).expanduser().resolve()
    ws_base.mkdir(parents=True, exist_ok=True)
    child = _child_script(ws_base)

    parallel = max(1, min(n_samples, _env_int(ENV_SAMPLE_PARALLEL, 1)))

    def _one_sample(k: int) -> str:
        tag = f"{os.getpid()}-{k}-{uuid.uuid4().hex[:8]}"
        answer, last_err = "", "no attempt ran"
        for attempt in range(1, retries + 1):
            # A FRESH workspace per ATTEMPT, not per sample. A retry that
            # inherited the previous attempt's Solution.lean could be captured
            # as a success it never produced.
            workspace = _make_workspace(template, f"{tag}-a{attempt}")
            job = {
                "repo": repo,
                "workspace": str(workspace),
                "base_url": base_url,
                "api_key": api_key,
                "model": model,
                "reasoning_effort": effort,
                "temperature": temperature,
                "max_iterations": max_iter,
                "max_tokens": max_tokens or None,
                "prompt": prompt,
                "system_prompt": _system_prompt(workspace),
                "egress_log": str(ws_base.parent / "egress_blocked.log"),
            }
            job_path = workspace / "_job.json"
            out_path = workspace / "_result.json"
            job_path.write_text(json.dumps(job), encoding="utf-8")

            started = time.time()
            timed_out = False
            try:
                proc = subprocess.run(
                    [python, str(child), str(job_path), str(out_path)],
                    capture_output=True, text=True, timeout=timeout,
                    cwd=str(workspace),
                )
                stderr, rc = proc.stderr or "", proc.returncode
            except subprocess.TimeoutExpired as exc:
                timed_out, stderr, rc = True, (exc.stderr or b"").decode("utf-8", "replace"), -1

            child_result = {}
            if out_path.is_file():
                try:
                    child_result = json.loads(out_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    child_result = {}

            # THE FILE ON DISK WINS, whatever the exit code says. A sample killed
            # at the timeout, or one whose last API call failed, has usually
            # already written and compiled a real answer -- throwing that away
            # because the process died badly loses work we paid for.
            answer = _capture_lean(workspace) or _capture_from_text(child_result.get("final", ""))
            elapsed = int(time.time() - started)
            tools = child_result.get("tools_called") or []
            n_compile = tools.count("terminal")
            if answer:
                print(f"[opengauss-native] sample {k + 1}/{n_samples} ok "
                      f"({elapsed}s, attempt {attempt}{', timed out' if timed_out else ''}, "
                      f"turns={child_result.get('turns')}, tool_calls={len(tools)}, "
                      f"compiles={n_compile})",
                      flush=True)
                break

            last_err = (child_result.get("error")
                        or ("wall-clock timeout after %ds" % timeout if timed_out else "")
                        or (stderr.strip()[-500:] if stderr.strip() else f"rc={rc}, no Lean written"))
            print(f"[opengauss-native] sample {k + 1}/{n_samples} attempt {attempt}/{retries} "
                  f"produced no Lean after {elapsed}s: {last_err[:200]}", flush=True)
            if not keep:
                _cleanup(workspace)
                workspace = None            # so the post-loop sweep is a no-op
            if not (_looks_transient(last_err) or timed_out):
                break                       # a real bug retries into the same wall
        # Remove the winning workspace too: the Lean text is captured by now, and
        # 3084 samples each leaving a project dir behind (plus whatever `lake`
        # wrote into .lake/build) is a slow disk leak on a box with 23 GB free.
        if workspace is not None and not keep:
            _cleanup(workspace)
        if answer:
            return (answer)
        elif _looks_infra(last_err):
            # Infrastructure, not the model. Reported with the marker
            # gpu_inference.is_api_call_failure() recognises, so the row is
            # SKIPPED rather than retired as four failed samples.
            return (f"ERROR [{INFRA_MARKER}]: {last_err}")
        else:
            # A real miss: the agent ran and produced no usable Lean. Burn the
            # pass@k slot rather than re-spending on it.
            return (f"ERROR [opengauss-native]: {last_err}")

    # SAMPLES OF ONE ROW ARE INDEPENDENT -- separate workspaces (the tag carries
    # k and a uuid), separate processes, temperature 1.0 -- so running them
    # concurrently changes no result, only wall clock. It exists because the
    # bottleneck measured on 2026-09-16 was the CLIENT, not the server: with 32
    # sequential workers vLLM sat at 27-30 running requests, 0 waiting, and
    # 27-30% KV cache. Raising parallelism HERE rather than adding workers keeps
    # the shard boundaries identical, which is what per-shard resume keys on.
    if parallel == 1:
        return [_one_sample(k) for k in range(n_samples)]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=parallel) as pool:
        return list(pool.map(_one_sample, range(n_samples)))   # map keeps k order


def _cleanup(workspace: Path) -> None:
    """Remove a sample workspace, never following the packages symlink."""
    import shutil
    link = workspace / ".lake" / "packages"
    try:
        if link.is_symlink():
            link.unlink()
    except OSError:
        return
    shutil.rmtree(workspace, ignore_errors=True)
