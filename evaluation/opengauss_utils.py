"""OpenGauss helpers for step1 inference (opengauss backend).

Drives math-inc/OpenGauss's *managed Lean autoformalize workflow* once per
sample and captures the produced Lean 4 text. OpenGauss normally runs as an
interactive tmux orchestrator that spawns the workflow in a detached "swarm"
daemon thread (so `gauss -q` returns before the proof is done and the output
is never captured). We bypass only that swarm wrapper: we call OpenGauss's own
staging entrypoint

    gauss_cli.autoformalize.resolve_autoformalize_request(...)

which performs the *full* real setup — Gauss/Lean project discovery, lean4-skills
plugin staging, the lean-lsp MCP server, the startup-context file, backend
selection (claude-code vs codex) and the child environment — and returns a
ready-to-run argv + env. We then run that backend SYNCHRONOUSLY in the
foreground in its headless mode (`codex exec` / `claude -p`) and capture stdout.

Backends (set OPENGAUSS_BACKEND or pass `backend`):
  - "codex"        : OpenAI Codex CLI. We re-inject the model (and, if set, the
                     provider) that gauss's staged CODEX_HOME omits, via `codex exec -c`.
  - "claude-code"  : Claude Code CLI.

Configuration is read from environment variables (exported by
step1_run_inference.sh from CONFIG.conf); see OPENGAUSS_* below. Anything not
set falls back to a sensible default.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


# --- env knob names (exported by step1_run_inference.sh from CONFIG.conf) ----
ENV_REPO = "OPENGAUSS_REPO"
ENV_BACKEND = "OPENGAUSS_BACKEND"
ENV_WORKFLOW = "OPENGAUSS_WORKFLOW"
ENV_PROJECT_DIR = "OPENGAUSS_PROJECT_DIR"
ENV_AUTH_MODE = "OPENGAUSS_AUTH_MODE"
ENV_TIMEOUT = "OPENGAUSS_TIMEOUT"
ENV_MAX_RETRIES = "OPENGAUSS_MAX_RETRIES"
ENV_LEAN_TOOLCHAIN = "OPENGAUSS_LEAN_TOOLCHAIN"
# codex model / provider re-injection
ENV_CODEX_MODEL = "OPENGAUSS_CODEX_MODEL"
ENV_CODEX_PROVIDER = "OPENGAUSS_CODEX_PROVIDER"
# claude
ENV_CLAUDE_MODEL = "OPENGAUSS_CLAUDE_MODEL"

SUPPORTED_BACKENDS = ("codex", "claude-code", "native")
SUPPORTED_WORKFLOWS = (
    "autoformalize", "prove", "formalize", "draft", "autoprove",
)
DEFAULT_TIMEOUT = 1200  # seconds per sample
DEFAULT_MAX_RETRIES = 3  # retries per sample on transient backend errors
DEFAULT_LEAN_TOOLCHAIN = "leanprover/lean4:v4.23.0"

# Substrings that mark a TRANSIENT backend failure (provider throttling / 5xx /
# stream resets). A run that ends only with these — and wrote no Lean file — is
# worth retrying rather than burning a pass@k sample.
_TRANSIENT_MARKERS = (
    "exceeded on-demand capacity",
    "server had an error",
    "stream disconnected before completion",
    "throttl",
    "too many requests",
    "rate limit",
    "503",
    "service unavailable",
    "timed out",
    "connection reset",
    # A CLI wrapper briefly failing to resolve or refresh its credentials: the run ends
    # rc=1 with this on stderr and no Lean file -- a transient worth retrying.
    "unable to run claude",
    "expired",
    "unable to locate credentials",
)


def _looks_transient(text: str) -> bool:
    low = (text or "").lower()
    return any(m in low for m in _TRANSIENT_MARKERS)


# Additional transient markers that are only safe to treat as retryable during
# STAGING (resolve_autoformalize_request), NOT during the model run. When
# several workers stage concurrently they share one managed plugin cache
# (.../claude-home/.claude/plugins/cache/lean4-skills/lean4/<ver>); one worker
# can hit FileNotFoundError on the version dir while another is mid-creation,
# e.g. "[Errno 2] No such file or directory: '4.4.10'". The dir is populated a
# moment later, so a retry succeeds. We scope this to staging because a bare
# "no such file" during the actual run could mask a real error (genuine missing
# prerequisites are pre-checked in ensure_opengauss_backend_ready and raise
# SystemExit, which we never swallow).
_STAGING_TRANSIENT_MARKERS = (
    "no such file or directory",
    "filenotfounderror",
    "file exists",          # mkdir race on the same shared cache dir
    "fileexistserror",
)


def _looks_transient_staging(text: str) -> bool:
    low = (text or "").lower()
    return _looks_transient(low) or any(m in low for m in _STAGING_TRANSIENT_MARKERS)


def _env(name: str, default: str = "") -> str:
    return str(os.environ.get(name, default) or default).strip()


def _normalize_backend(name: str) -> str:
    n = (name or "").strip().lower()
    aliases = {
        "codex": "codex",
        "codex-cli": "codex",
        "openai-codex": "codex",
        "claude": "claude-code",
        "claude-code": "claude-code",
        "claude_code": "claude-code",
        # OpenGauss's OWN tool-calling agent (run_agent.AIAgent) pointed straight
        # at an OpenAI-compatible endpoint -- the path its README documents for a
        # local vLLM. Unlike the two above it spawns no vendor CLI, so a
        # self-hosted model can BE the agent. See opengauss_native_utils.py.
        "native": "native",
        "gauss": "native",
        "run_agent": "native",
    }
    if n not in aliases:
        raise ValueError(
            f"unknown OpenGauss backend {name!r} (expected one of {SUPPORTED_BACKENDS})"
        )
    return aliases[n]


def _add_repo_to_path(repo: str) -> None:
    """Put the OpenGauss checkout on sys.path so `gauss_cli` is importable."""
    repo_path = Path(repo).expanduser().resolve()
    if not repo_path.is_dir():
        raise SystemExit(
            f"ERROR: {ENV_REPO}={repo!r} is not a directory. Clone OpenGauss "
            "(git clone https://github.com/math-inc/OpenGauss.git) and point "
            f"{ENV_REPO} at it in CONFIG.conf."
        )
    if not (repo_path / "gauss_cli").is_dir():
        raise SystemExit(
            f"ERROR: {repo_path} does not look like an OpenGauss checkout "
            "(no gauss_cli/ directory)."
        )
    if str(repo_path) not in sys.path:
        sys.path.insert(0, str(repo_path))


# Marker dropped into any project we scaffolded ourselves, so we can tell our
# throwaway scratch projects apart from a real user-supplied Lean/Mathlib
# project (which we must reuse, not isolate per-sample).
_SCRATCH_MARKER = ".gauss-scratch-managed"


def _scaffold_minimal_lean_project(root: Path, toolchain: str) -> None:
    """Write a minimal lakefile.toml + lean-toolchain under *root* if it is not
    already a Lean project, and drop our scratch marker."""
    from gauss_cli.project import is_lean_project_root

    root.mkdir(parents=True, exist_ok=True)
    if not is_lean_project_root(root):
        (root / "lakefile.toml").write_text(
            'name = "GaussScratch"\n'
            'defaultTargets = ["GaussScratch"]\n\n'
            '[[lean_lib]]\n'
            'name = "GaussScratch"\n',
            encoding="utf-8",
        )
    toolchain_file = root / "lean-toolchain"
    if not toolchain_file.exists():
        toolchain_file.write_text(f"{toolchain}\n", encoding="utf-8")
    (root / _SCRATCH_MARKER).write_text("", encoding="utf-8")


def _is_user_lean_project(project_dir: str) -> bool:
    """True only if OPENGAUSS_PROJECT_DIR is a real, USER-supplied Lean project
    (e.g. a built Mathlib checkout) — reuse it as-is. A dir that is a Lean
    project only because WE scaffolded it (carries _SCRATCH_MARKER) is NOT a
    user project: we still want fresh per-sample isolation."""
    from gauss_cli.project import is_lean_project_root

    root = Path(project_dir).expanduser().resolve()
    if (root / _SCRATCH_MARKER).exists():
        return False
    return is_lean_project_root(root)


def _ensure_lean_scratch_project(project_dir: str, toolchain: str,
                                 sample_tag: str | None = None) -> Path:
    """Return an active Lean 4 + Gauss project for one run.

    OpenGauss's resolver requires a `.gauss/project.yaml` next to a Lean root
    (`lakefile.toml`/`lakefile.lean` + `lean-toolchain`). We do NOT build
    Mathlib here — step2 runs the real Lean type-check; step1 only needs the
    model to emit Lean text.

    - If OPENGAUSS_PROJECT_DIR already IS a Lean project (e.g. a real Mathlib
      checkout), it is reused as-is (sample_tag ignored) — we can't clone
      Mathlib per sample.
    - Otherwise we scaffold a FRESH minimal project per sample at
      `<project_dir>/sample-<tag>/`, so each sample's *.lean output is a
      genuinely new artifact and samples never see each other's files (which
      would contaminate pass@k).
    """
    from gauss_cli.project import initialize_gauss_project

    base = Path(project_dir).expanduser().resolve()
    if _is_user_lean_project(project_dir):
        root = base
    else:
        root = base / f"sample-{sample_tag}" if sample_tag else base
        _scaffold_minimal_lean_project(root, toolchain)
    # Idempotent: returns the existing project if already initialised.
    project = initialize_gauss_project(root, name="gauss-scratch")
    return Path(project.root)


def _headless_codex_argv(argv, cwd: str) -> list[str]:
    """Rewrite gauss's interactive codex argv into a captured `codex exec` run,
    re-injecting the model (and, when OPENGAUSS_CODEX_PROVIDER is set, the provider)
    that gauss's staged CODEX_HOME omits.
    """
    codex_exe = argv[0]
    prompt = argv[-1]  # gauss always appends the startup prompt last

    model = _env(ENV_CODEX_MODEL, "gpt-5.5")
    provider = _env(ENV_CODEX_PROVIDER, "")

    cmd = [
        codex_exe, "exec",
        "--dangerously-bypass-approvals-and-sandbox",
        "--skip-git-repo-check",
        "--cd", cwd,
        "-c", f"model={model}",
    ]
    if provider:
        cmd += ["-c", f"model_provider={provider}"]
    cmd.append(prompt)
    # codex exec: prompt is positional; stdin must be empty (it would otherwise
    # be read as the prompt). Return None to signal "no stdin".
    return cmd, None


def _headless_claude_argv(argv, managed_context) -> list[str]:
    """Rewrite gauss's interactive claude argv into a captured `claude -p` run.

    We keep the real HOME (so the `claude` CLI finds its own login) and instead pass
    the staged lean4-skills plugin + lean-lsp MCP config explicitly, so the managed
    staging still applies without relying on a reset HOME.
    """
    claude_exe = argv[0]
    prompt = argv[-1]
    model = _env(ENV_CLAUDE_MODEL)  # empty -> keep gauss's --model from argv

    # gauss argv: [claude, --model, M, <perm flags...>, prompt]
    chosen_model = model
    if not chosen_model:
        try:
            chosen_model = argv[argv.index("--model") + 1]
        except (ValueError, IndexError):
            chosen_model = ""

    cmd = [claude_exe]
    if chosen_model:
        cmd += ["--model", chosen_model]
    cmd += ["-p", "--permission-mode", "bypassPermissions"]
    plugin_root = getattr(managed_context, "plugin_root", None)
    if plugin_root and Path(plugin_root).is_dir():
        cmd += ["--plugin-dir", str(plugin_root)]
    mcp_cfg = getattr(managed_context, "mcp_config_path", None)
    if mcp_cfg and Path(mcp_cfg).is_file():
        cmd += ["--mcp-config", str(mcp_cfg)]
    # Pass the prompt via STDIN, not as a positional arg. Claude Code's
    # --mcp-config / --plugin-dir / --add-dir are all variadic and would
    # otherwise swallow a trailing positional prompt ("Invalid MCP
    # configuration: file not found: <prompt>"). `--print` reads the prompt
    # from stdin when no positional is given.
    return cmd, prompt


def _snapshot_lean_files(lean_root: Path) -> dict[str, tuple[float, int]]:
    """Map of *.lean path -> (mtime, size) under lean_root, skipping build dirs."""
    snap: dict[str, tuple[float, int]] = {}
    if not lean_root.is_dir():
        return snap
    for p in lean_root.rglob("*.lean"):
        parts = set(p.parts)
        if ".lake" in parts or "lake-packages" in parts or ".git" in parts:
            continue
        try:
            st = p.stat()
            snap[str(p)] = (st.st_mtime, st.st_size)
        except OSError:
            continue
    return snap


def _wrap_lean(code: str) -> str:
    return f"<formal_proof>\n```lean4\n{code.strip()}\n```\n</formal_proof>"


def _read_lean_file(path: str) -> str:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""


def _capture_generated_lean(lean_root: Path,
                            before: dict[str, tuple[float, int]]) -> str:
    """Return the Lean text the workflow wrote, wrapped in a <formal_proof>
    ```lean4 block so the pipeline's extract_fl_proof picks it up.

    Resolution order:
      1. A *.lean file that was created or modified during the run.
      2. If none changed (e.g. the agent rewrote identical content to a file
         that already existed from a prior sample), the most recently modified
         *.lean file under lean_root.
    Returns "" if no usable Lean file exists.
    """
    after = _snapshot_lean_files(lean_root)
    changed = [
        path for path, meta in after.items()
        if path not in before or before[path] != meta
    ]
    candidates = changed if changed else list(after.keys())
    if not candidates:
        return ""
    candidates.sort(key=lambda p: after[p][0], reverse=True)
    code = _read_lean_file(candidates[0])
    return _wrap_lean(code) if code else ""


def _capture_from_stdout(stdout: str) -> str:
    """Pull a Lean code block out of the agent's stdout summary, if present
    (```lean / ```lean4 / generic ``` fence, or an existing <formal_proof>)."""
    text = stdout or ""
    if "<formal_proof>" in text:
        return text.strip()
    m = re.findall(r"```(?:lean4?|)\s*\n(.*?)```", text, re.S)
    for block in reversed(m):
        code = block.strip()
        # Heuristic: a real Lean answer mentions theorem/lemma/def/example.
        if code and re.search(r"\b(theorem|lemma|def|example|instance)\b", code):
            return _wrap_lean(code)
    return ""


def _run_one(prompt: str, backend: str, workflow: str, project_root: Path,
             auth_mode: str, timeout: int, real_home: Path,
             max_retries: int = DEFAULT_MAX_RETRIES) -> str:
    from gauss_cli.autoformalize import resolve_autoformalize_request

    command = f"/{workflow} {prompt}"
    config = {
        "gauss": {
            "autoformalize": {
                "backend": backend,
                "auth_mode": auth_mode,
                "handoff_mode": "auto",
            }
        }
    }

    # Make the scratch project the active dir so discovery succeeds, and make
    # sure uv/uvx + git + rg + the backend binary are reachable.
    base_env = dict(os.environ)
    base_env["GAUSS_AUTOFORMALIZE_BACKEND"] = backend
    base_env["GAUSS_AUTOFORMALIZE_AUTH_MODE"] = auth_mode

    # Staging (project discovery + lean4-skills plugin install via the backend
    # CLI) can itself hit a transient failure (a CLI credential refresh in flight).
    # Retry staging on transient errors so a brief lapse doesn't burn the
    # sample; a genuine config error (raised non-transient) still surfaces.
    plan = None
    for stage_attempt in range(1, max_retries + 1):
        try:
            plan = resolve_autoformalize_request(
                command,
                config,
                active_cwd=str(project_root),
                base_env=base_env,
            )
            break
        except SystemExit:
            raise
        except Exception as e:  # noqa: BLE001
            msg = str(e)
            if stage_attempt < max_retries and _looks_transient_staging(msg):
                backoff = min(30, 3 * (2 ** (stage_attempt - 1)))
                print(
                    f"[opengauss] {backend} staging transient failure "
                    f"(attempt {stage_attempt}/{max_retries}); retrying in {backoff}s"
                )
                time.sleep(backoff)
                continue
            return f"ERROR [OpenGauss {backend} staging failed: {msg}]"
    if plan is None:
        return f"ERROR [OpenGauss {backend} staging failed after {max_retries} attempts]"

    argv = list(plan.handoff_request.argv)
    cwd = plan.handoff_request.cwd
    mctx = plan.managed_context
    lean_root = Path(getattr(mctx, "lean_root", project_root))

    child_env = dict(plan.handoff_request.env)
    # gauss resets HOME to a managed dir, which hides the CLIs' own login state.
    # Restore the real HOME; codex still reads its staged config from the explicit
    # CODEX_HOME we leave untouched.
    child_env["HOME"] = str(real_home)

    if backend == "codex":
        run_argv, stdin_text = _headless_codex_argv(argv, cwd)
    else:
        run_argv, stdin_text = _headless_claude_argv(argv, mctx)

    last_err = ""
    for attempt in range(1, max_retries + 1):
        # Snapshot the Lean tree so we can recover the file the workflow writes
        # (the workflow's real artifact is a .lean file, not stdout).
        before = _snapshot_lean_files(lean_root)
        # claude -p reads the prompt from stdin (stdin_text set); codex exec
        # takes it positionally and must get empty stdin (stdin_text is None,
        # else it would read piped stdin as the prompt). `input` and `stdin`
        # are mutually exclusive in subprocess.run, so set only one.
        run_kwargs = dict(
            cwd=cwd, env=child_env, capture_output=True, text=True, timeout=timeout,
        )
        if stdin_text is not None:
            run_kwargs["input"] = stdin_text
        else:
            run_kwargs["stdin"] = subprocess.DEVNULL
        try:
            proc = subprocess.run(run_argv, **run_kwargs)
        except subprocess.TimeoutExpired:
            # Even on timeout the agent may have written a .lean file already.
            captured = _capture_generated_lean(lean_root, before)
            if captured:
                return captured
            last_err = f"timed out after {timeout}s"
        except Exception as e:  # noqa: BLE001
            return f"ERROR [OpenGauss {backend} launch failed: {e}]"
        else:
            # 1. A *.lean file created/modified during this run is always a
            #    genuine artifact — accept it regardless of return code (a good
            #    file can land even when transient throttling makes rc!=0).
            after = _snapshot_lean_files(lean_root)
            changed = [p for p, m in after.items()
                       if p not in before or before[p] != m]
            if changed:
                changed.sort(key=lambda p: after[p][0], reverse=True)
                code = _read_lean_file(changed[0])
                if code:
                    return _wrap_lean(code)

            # On a CLEAN finish (rc==0) the agent may have rewritten identical
            # content to a pre-existing file (no mtime change) and/or printed
            # the Lean inline. Trust these only when rc==0 so we never return
            # stale Lean from a prior sample after a failed run.
            if proc.returncode == 0:
                from_stdout = _capture_from_stdout(proc.stdout or "")
                if from_stdout:
                    return from_stdout
                if after:
                    newest = max(after, key=lambda p: after[p][0])
                    code = _read_lean_file(newest)
                    if code:
                        return _wrap_lean(code)

            last_err = (
                f"rc={proc.returncode} stdout_len={len(proc.stdout or '')} "
                f"stderr_tail={(proc.stderr or '').strip()[-400:]}"
            )

        # Nothing usable produced. Retry only on transient backend failures.
        if attempt < max_retries and _looks_transient(last_err):
            backoff = min(30, 3 * (2 ** (attempt - 1)))
            print(
                f"[opengauss] {backend} transient failure "
                f"(attempt {attempt}/{max_retries}); retrying in {backoff}s"
            )
            time.sleep(backoff)
            continue
        break

    return f"ERROR [OpenGauss {backend} produced no Lean output; {last_err}]"


def query_opengauss(
    prompt: str,
    n_samples: int = 1,
    *,
    backend: str | None = None,
    workflow: str | None = None,
) -> list[str]:
    """Run the OpenGauss managed Lean workflow `n_samples` times for one row.

    Samples run sequentially (each may write scratch files into the shared
    Lean project). Returns one string per sample; failures are recorded as
    "ERROR [...]" so pass@k tolerates a fraction without re-spending tokens.
    """
    backend = _normalize_backend(backend or _env(ENV_BACKEND, "codex"))
    # The native agent shares nothing below this point: no vendor CLI to stage,
    # no lean4-skills plugin, no managed HOME. Dispatch before any of it runs.
    if backend == "native":
        from opengauss_native_utils import query_opengauss_native
        return query_opengauss_native(prompt, n_samples)
    workflow = (workflow or _env(ENV_WORKFLOW, "autoformalize")).strip().lstrip("/").lower()
    if workflow not in SUPPORTED_WORKFLOWS:
        raise ValueError(
            f"unknown OpenGauss workflow {workflow!r} (expected one of {SUPPORTED_WORKFLOWS})"
        )
    auth_mode = _env(ENV_AUTH_MODE, "login")
    try:
        timeout = int(_env(ENV_TIMEOUT, str(DEFAULT_TIMEOUT)))
    except ValueError:
        timeout = DEFAULT_TIMEOUT
    try:
        max_retries = max(1, int(_env(ENV_MAX_RETRIES, str(DEFAULT_MAX_RETRIES))))
    except ValueError:
        max_retries = DEFAULT_MAX_RETRIES
    toolchain = _env(ENV_LEAN_TOOLCHAIN, DEFAULT_LEAN_TOOLCHAIN)

    real_home = Path(os.environ.get("HOME", str(Path.home()))).expanduser().resolve()

    _add_repo_to_path(_env(ENV_REPO, str(Path.home() / "OpenGauss")))
    project_dir = _env(ENV_PROJECT_DIR, "../opengauss_project")
    # Reuse a real user-supplied Lean project as-is; otherwise each sample gets
    # its own fresh minimal scratch project so outputs never collide.
    reuse_shared = _is_user_lean_project(project_dir)
    # For our scaffolded scratch dirs, scope by BACKEND so two concurrent runs
    # (e.g. codex and claude-code in separate tmux panes) never share a project
    # tree and clobber each other's .lean files. A real user project is left
    # untouched (we can't fork a Mathlib checkout per backend).
    if not reuse_shared:
        project_dir = str(Path(project_dir).expanduser() / backend)

    outs: list[str] = []
    for i in range(n_samples):
        # Unique-ish per-sample tag without Math.random/Date (pid+index).
        sample_tag = None if reuse_shared else f"{os.getpid()}-{i}"
        try:
            project_root = _ensure_lean_scratch_project(
                project_dir, toolchain, sample_tag=sample_tag
            )
            outs.append(
                _run_one(prompt, backend, workflow, project_root,
                         auth_mode, timeout, real_home, max_retries)
            )
        except SystemExit:
            raise
        except Exception as e:  # noqa: BLE001
            print(f"Exception in OpenGauss sample {i + 1}:", e)
            outs.append(f"ERROR [OpenGauss call failed: {e}]")
        finally:
            # Clean up the throwaway per-sample scratch project (keep user proj).
            if not reuse_shared and sample_tag is not None:
                samp = Path(project_dir).expanduser().resolve() / f"sample-{sample_tag}"
                shutil.rmtree(samp, ignore_errors=True)
    return outs


def ensure_opengauss_backend_ready() -> None:
    """Fail fast (with actionable messages) if prerequisites are missing."""
    repo = _env(ENV_REPO, str(Path.home() / "OpenGauss"))
    backend = _normalize_backend(_env(ENV_BACKEND, "codex"))
    if backend == "native":
        # None of the managed prerequisites apply: the native agent needs a
        # served endpoint and a built Mathlib, which it checks for itself.
        from opengauss_native_utils import ensure_native_backend_ready
        ensure_native_backend_ready()
        return

    _add_repo_to_path(repo)
    try:
        import gauss_cli.autoformalize  # noqa: F401
        import gauss_cli.project  # noqa: F401
    except Exception as e:  # noqa: BLE001
        raise SystemExit(
            f"ERROR: failed to import OpenGauss from {repo}: {e}"
        ) from None

    needed = ["git", "rg"]
    needed.append("uvx" if shutil.which("uvx") else "uv")
    needed.append("codex" if backend == "codex" else "claude")
    missing = [c for c in needed if shutil.which(c) is None]
    if "uv" in missing and shutil.which("uvx"):
        missing.remove("uv")
    if missing:
        hints = {
            "git": "git is required to stage lean4-skills.",
            "rg": "ripgrep (rg) is required for Lean local search.",
            "uv": "install uv (pip install --user uv) for the lean-lsp MCP server.",
            "uvx": "install uv (pip install --user uv) for the lean-lsp MCP server.",
            "codex": "install the OpenAI Codex CLI.",
            "claude": "install the Claude Code CLI.",
        }
        msg = "; ".join(f"{m}: {hints.get(m, '')}" for m in missing)
        raise SystemExit(f"ERROR: missing OpenGauss prerequisites -> {msg}")
