#!/usr/bin/env python3
"""Run one headless Claude Code session to turn a parent harness into a child.

CONTAMINATION HYGIENE IS THE POINT OF HALF THIS FILE
    Without `--setting-sources ""`, `--strict-mcp-config`, `--disable-slash-commands`, an empty
    `--plugin-dir` and `--agents {}`, the session inherits this repo's `CLAUDE.md`, the
    operator's own memory files, and whatever was said in an unrelated interactive session.
    The search then quietly stops being a harness search and becomes hand-design with extra
    steps -- and worse, it stops being reproducible, because the inherited context is not
    recorded anywhere.

WHAT THE LOOP OWNS AND THE MUTATOR DOES NOT
    The child node directory, its name, its position in the tree, its diff against its parent,
    and the workspace tag its rollouts will use. The mutator is handed two absolute paths and
    writes two files. That is what stops an untrusted writer from misplacing a node, forging a
    depth, or reparenting itself onto a better ancestor.

WHAT THIS CANNOT PREVENT
    The session runs as the same user, with Bash, unsandboxed. `provenance.py` DETECTS
    tampering with the memory tree, the grading code and the task set; it cannot prevent it.
    The process group is killed on timeout so a backgrounded grandchild cannot outlive the
    session and poll for the workspace tree, and the gold Lean is kept outside every directory
    the session is given -- but the residual risk is real and named in the README.
"""
from __future__ import annotations

import os
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from .config import Config
from .io_utils import HevoError, read_json, sha256_file, write_text
from .prompt_round import GUIDE, render_guide

MUTATION_MARKER = "MUTATION:"


@dataclass
class MutatorRun:
    ok: bool
    returncode: int
    slug: str | None
    elapsed_sec: float
    message: str
    prompt_path: Path
    events_path: Path
    read_gold: bool = False


def _argv(cfg: Config, *, prompt: str, cwd: Path, add_dirs: list[Path],
          empty_plugin_dir: Path, guide: str) -> list[str]:
    m = cfg.mutator
    argv = [
        m.cli, "--print", prompt,
        "--model", m.model,
        "--output-format", "stream-json", "--verbose",
        "--permission-mode", m.permission_mode,
        "--allowedTools", *m.allowed_tools,
        "--append-system-prompt", guide,
    ]
    if m.effort:
        argv += ["--effort", m.effort]
    for d in add_dirs:
        argv += ["--add-dir", str(d)]
    if m.isolate_settings:
        argv += [
            # No user/project settings, no CLAUDE.md inheritance, no MCP servers from the
            # ambient config, no skills, no plugins, no custom agents.
            "--setting-sources", "",
            "--strict-mcp-config",
            "--disable-slash-commands",
            "--plugin-dir", str(empty_plugin_dir),
            "--agents", "{}",
        ]
    return argv


def preflight(cfg: Config) -> None:
    """Assert the CLI exists and accepts the flags `_argv` is going to pass.

    Without this, one unsupported flag makes EVERY session exit non-zero on argument parsing,
    so all 15 rounds become MUTATION_FAILED in a row with an error buried in a per-attempt
    stderr file -- and the loop would keep going, spending nothing and learning nothing, until
    the operator noticed. `--effort` is the likely one: it is not present in every CLI version,
    and `mutator.cli` ships unpinned.

    Cheap: one `--help` invocation, string-matched. Raises rather than warning, because a
    mutator that cannot be invoked is not a degraded run, it is no run.
    """
    import shutil as _sh

    exe = _sh.which(cfg.mutator.cli) or (cfg.mutator.cli
                                         if Path(cfg.mutator.cli).is_file() else None)
    if not exe:
        raise HevoError(
            f"the Claude Code CLI {cfg.mutator.cli!r} is not on PATH and is not a file. Set "
            f"`mutator.cli` to an absolute, VERSION-PINNED path -- an auto-updating CLI "
            f"silently changes the search operator mid-experiment.")
    try:
        out = subprocess.run([exe, "--help"], capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.SubprocessError) as e:
        raise HevoError(f"could not run `{exe} --help`: {e}") from e
    help_text = (out.stdout or "") + (out.stderr or "")
    flags = ["--print", "--model", "--output-format", "--verbose", "--permission-mode",
             "--allowedTools", "--append-system-prompt", "--add-dir"]
    if cfg.mutator.effort:
        flags.append("--effort")
    if cfg.mutator.isolate_settings:
        flags += ["--setting-sources", "--strict-mcp-config", "--disable-slash-commands",
                  "--plugin-dir", "--agents"]
    missing = [f for f in flags if f not in help_text]
    if missing:
        raise HevoError(
            f"`{exe}` does not advertise {missing} in its --help. Every mutator session would "
            f"exit non-zero on argument parsing and all rounds would fail identically. Either "
            f"pin a CLI version that supports them, or drop the corresponding config setting "
            f"(`mutator.effort: \"\"`, `mutator.isolate_settings: false`).")
    print(f"[mutator] preflight OK: {exe} accepts every flag this loop passes", flush=True)


def cli_version(cfg: Config) -> dict:
    """Identify the CLI actually used. Recorded per round.

    The mutator IS the search operator, so its version belongs in the provenance the same way
    the grading code does. `mutator.cli` ships unpinned, so without this an auto-update between
    round 4 and round 5 is invisible -- and the later rounds were proposed by a different
    system than the earlier ones.
    """
    import shutil as _sh

    exe = _sh.which(cfg.mutator.cli) or cfg.mutator.cli
    ver = ""
    try:
        out = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=60)
        ver = ((out.stdout or "") + (out.stderr or "")).strip().splitlines()[:1]
        ver = ver[0] if ver else ""
    except (OSError, subprocess.SubprocessError, IndexError):
        ver = "unknown"
    return {"path": str(exe), "version": ver, "model": cfg.mutator.model,
            "effort": cfg.mutator.effort,
            "resolved_sha256_16": (sha256_file(Path(exe)) if Path(exe).is_file() else "n/a")}


def _env(cfg: Config) -> dict:
    env = dict(os.environ)
    tf = cfg.mutator.oauth_token_file
    if tf and tf.is_file():
        env["CLAUDE_CODE_OAUTH_TOKEN"] = tf.read_text().strip()
        # Subscription auth, not API auth, and not nested inside another Claude Code session:
        # inheriting these makes the session pick a different credential than intended, which
        # is a silent change of the search operator.
        for k in ("ANTHROPIC_API_KEY", "CLAUDECODE", "CLAUDE_CODE_SSE_PORT",
                  "CLAUDE_CODE_ENTRYPOINT"):
            env.pop(k, None)
    else:
        for k in ("CLAUDECODE", "CLAUDE_CODE_SSE_PORT", "CLAUDE_CODE_ENTRYPOINT"):
            env.pop(k, None)
    return env


def run(cfg: Config, *, prompt: str, child_dir: Path, log_dir: Path,
        attempt: int = 1) -> MutatorRun:
    """One session. Returns what happened; never raises on a mutator failure.

    A mutator failure is a normal outcome the round machine handles (retry, then record the
    round as failed without spending GPU time). Only a broken *invocation* -- a missing CLI --
    raises, because that is an operator error and retrying it is pointless.
    """
    log_dir.mkdir(parents=True, exist_ok=True)
    child_dir.mkdir(parents=True, exist_ok=True)
    prompt_path = write_text(log_dir / f"prompt_attempt{attempt}.md", prompt)
    guide = render_guide(cfg)
    write_text(log_dir / "guide.md", guide)      # exactly what the session was given
    events = log_dir / f"events_attempt{attempt}.jsonl"

    empty = log_dir / "_no_plugins"
    empty.mkdir(exist_ok=True)

    # The memory root ONLY. The gold Lean lives outside it on purpose, and the repo is not
    # added: a session given the whole repo can read the training corpus it is being evaluated
    # against.
    add_dirs = [cfg.paths.memory_root]
    argv = _argv(cfg, prompt=prompt, cwd=cfg.paths.memory_root, add_dirs=add_dirs,
                 empty_plugin_dir=empty, guide=guide)
    write_text(log_dir / f"argv_attempt{attempt}.txt",
               "\n".join(a if len(a) < 400 else a[:400] + f"... [+{len(a) - 400} chars]"
                         for a in argv))

    print(f"[mutator] attempt {attempt}: {cfg.mutator.model} effort={cfg.mutator.effort} "
          f"timeout={cfg.mutator.timeout}s -> {child_dir}", flush=True)
    t0 = time.time()
    stderr_path = log_dir / f"stderr_attempt{attempt}.txt"
    try:
        with events.open("w") as out, stderr_path.open("w") as err:
            proc = subprocess.Popen(argv, cwd=str(cfg.paths.memory_root), env=_env(cfg),
                                    stdout=out, stderr=err, stdin=subprocess.DEVNULL,
                                    # Its own process group, so a timeout kills everything the
                                    # session started. `subprocess.run(timeout=...)` kills only
                                    # the direct child, leaving a backgrounded grandchild alive
                                    # -- which could outlive the session and act after the
                                    # workspace nonce is generated.
                                    start_new_session=True)
            try:
                rc = proc.wait(timeout=cfg.mutator.timeout)
            except subprocess.TimeoutExpired:
                _kill_group(proc)
                rc = 124
    except FileNotFoundError as e:
        raise HevoError(
            f"the Claude Code CLI {cfg.mutator.cli!r} is not on PATH ({e}). Set "
            f"`mutator.cli` to an absolute, VERSION-PINNED path -- an auto-updating CLI "
            f"changes the search operator mid-experiment.") from e
    elapsed = time.time() - t0

    slug = _slug_from_events(events)
    read_gold = _touched_gold(cfg, events, stderr_path)
    ok = rc == 0
    msg = (f"session exited {rc} in {elapsed / 60:.1f} min"
           + (f", declared slug {slug!r}" if slug else ", declared no slug"))
    if rc == 124:
        msg = (f"session TIMED OUT after {cfg.mutator.timeout}s and its process group was "
               f"killed. Whatever it had written is on disk and will be validated as-is.")
    if read_gold:
        msg += ("  WARNING: the session referenced the gold Lean path. Its child is still "
                "validated normally, but treat any resulting mechanism as suspect.")
    print(f"[mutator] {msg}", flush=True)
    return MutatorRun(ok=ok, returncode=rc, slug=slug, elapsed_sec=elapsed, message=msg,
                      prompt_path=prompt_path, events_path=events, read_gold=read_gold)


def _kill_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        try:
            proc.wait(timeout=20)
            return
        except subprocess.TimeoutExpired:
            pass
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.kill()
        except OSError:
            pass


def _slug_from_events(events: Path) -> str | None:
    """The `MUTATION: <slug>` marker from the session's final assistant text.

    A completion marker, not a naming mechanism: the node directory name is fixed by the loop
    before the session starts. Its value is that it distinguishes "the session finished and
    believes it produced a child" from "the session was cut off mid-file", which decides
    whether a retry may reuse the directory or must wipe it.
    """
    if not events.is_file():
        return None
    found = None
    import json as _json
    for line in events.read_text(errors="replace").splitlines():
        line = line.strip()
        if not line or MUTATION_MARKER not in line:
            continue
        try:
            obj = _json.loads(line)
        except _json.JSONDecodeError:
            continue
        text = _json.dumps(obj)
        for part in text.split(MUTATION_MARKER)[1:]:
            token = part.strip().strip('"\\ ').split()[0] if part.strip() else ""
            token = token.strip('"\\,')
            if token:
                found = token
    return found


def _touched_gold(cfg: Config, *paths: Path) -> bool:
    """Did the session mention the gold Lean path anywhere in its transcript?

    Not a hard failure. It is deliberately a flag: the mutator legitimately greps for uuids,
    and a false positive that killed a round would be worse than a recorded suspicion. But a
    mechanism derived from ground truth is fitted to this corpus, so it must be visible in the
    round record rather than inferred later from a suspiciously specific diff.
    """
    if not cfg.mutator.flag_gold_access:
        return False
    needle = str(cfg.paths.gold_root)
    for p in paths:
        if p.is_file():
            try:
                if needle in p.read_text(errors="replace"):
                    return True
            except OSError:
                continue
    return False


def load_mutation(child_dir: Path) -> dict | None:
    """The mutator's own account. Missing file -> None (validation reports it)."""
    p = child_dir / "mutation.json"
    if not p.is_file():
        return None
    try:
        d = read_json(p, None)
    except HevoError:
        return None
    return d if isinstance(d, dict) else None
