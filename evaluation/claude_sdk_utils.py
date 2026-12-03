"""Shared Claude Agent SDK helpers for step1 inference and step2c semantic judge."""

from __future__ import annotations

import asyncio
import os
import shutil
import time

# Used by build_claude_code_options (step1 claude_code, step2c judge).
CLAUDE_CODE_EFFORT = "high"


def claude_subscription_env() -> dict[str, str]:
    """Prefer cached `claude login` credentials; drop API-key env vars."""
    return {
        k: v for k, v in os.environ.items()
        if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")
    }


def build_claude_chat_options(model: str, system_prompt: str):
    from claude_agent_sdk import ClaudeAgentOptions

    return ClaudeAgentOptions(
        model=model,
        tools=[],  # disable all built-in Claude Code tools (Read/Edit/Bash/...)
        max_turns=1,
        system_prompt=system_prompt,
        setting_sources=[],  # do not load local CLAUDE.md / project hooks
        env=claude_subscription_env(),
    )


# ---- AIProver plugin (opt-in: AIPROVER=1, see CONFIG.conf) ---------------------------------
AIPROVER_SYSTEM_SUFFIX = (
    "\n\nYou have the aiprover-autoformalize skill and the lean-lsp tools. Use that skill for "
    "this task and follow its procedure: delegate Lean writing to AIProver, judge all four "
    "properties (type-correct, complete, semantically correct, proof-faithful), and iterate "
    "until they all hold. Then give your final answer in exactly the format the task requests."
)


def aiprover_enabled() -> bool:
    return os.environ.get("AIPROVER", "0") == "1"


def _aiprover_plugin_dir() -> str:
    d = os.environ.get("AIPROVER_PLUGIN_DIR") or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "vendor",
        "AIProver-Harness", "AIProver_plugin")
    cc = os.path.join(os.path.abspath(d), "claude_code")
    if not os.path.isfile(os.path.join(cc, ".claude-plugin", "plugin.json")):
        raise SystemExit(f"ERROR: AIPROVER=1 but no Claude Code plugin at {cc}")
    return cc


def build_claude_code_options(model: str, max_turns: int, system_prompt: str):
    from claude_agent_sdk import ClaudeAgentOptions

    # This agent has Write/Edit/Bash and permission_mode="dontAsk", so with no
    # cwd it works in whatever directory step1 was started from -- fine for one
    # stream, but N sharded workers would then all scribble into the repo at
    # once. CLAUDE_CWD gives each worker its own scratch dir; unset keeps the
    # original single-stream behaviour exactly.
    cwd = os.getenv("CLAUDE_CWD", "").strip() or None
    if cwd:
        os.makedirs(cwd, exist_ok=True)
    if aiprover_enabled():
        return ClaudeAgentOptions(
            model=model,
            tools={"type": "preset", "preset": "claude_code"},
            plugins=[{"type": "local", "path": _aiprover_plugin_dir()}],
            # dontAsk DENIES every tool not listed here -- measured: without this list each
            # lean-lsp call and each non-read-only Bash command (e.g. `aiprover submit`) is refused.
            allowed_tools=["Bash", "Read", "Write", "Edit", "Glob", "Grep", "Skill",
                           "mcp__plugin_aiprover_lean-lsp"],
            max_turns=max(max_turns, int(os.environ.get("AIPROVER_MAX_TURNS", "400"))),
            effort=CLAUDE_CODE_EFFORT,
            permission_mode="dontAsk",
            system_prompt=system_prompt + AIPROVER_SYSTEM_SUFFIX,
            setting_sources=[],
            cwd=cwd,
            env=claude_subscription_env(),
        )

    return ClaudeAgentOptions(
        model=model,
        tools={"type": "preset", "preset": "claude_code"},
        max_turns=max_turns,
        effort=CLAUDE_CODE_EFFORT,
        permission_mode="dontAsk",
        system_prompt=system_prompt,
        setting_sources=[],
        cwd=cwd,
        env=claude_subscription_env(),
    )


def _result_message_usage(message) -> dict:
    """Flatten the SDK's end-of-turn ResultMessage into plain usage fields.

    ResultMessage.usage is the whole session's usage, already deduplicated by
    the CLI -- which is why we take it from here rather than summing
    AssistantMessage deltas: streaming re-emits the same message.id with the
    same cumulative usage, and summing those double-counts output tokens
    roughly 1.7x.
    """
    u = getattr(message, "usage", None) or {}
    per_model = {}
    for name, mu in (getattr(message, "model_usage", None) or {}).items():
        per_model[name] = mu if isinstance(mu, dict) else getattr(mu, "__dict__", str(mu))
    return {
        "session_id": getattr(message, "session_id", None),
        "num_turns": getattr(message, "num_turns", None),
        "duration_ms": getattr(message, "duration_ms", None),
        "duration_api_ms": getattr(message, "duration_api_ms", None),
        "is_error": getattr(message, "is_error", None),
        "subtype": getattr(message, "subtype", None),
        "stop_reason": getattr(message, "stop_reason", None),
        "terminal_reason": getattr(message, "terminal_reason", None),
        # None on partner-operated endpoints (the CLI does not price those), so
        # token_cost_report.py prices from the token counts instead.
        "total_cost_usd": getattr(message, "total_cost_usd", None),
        "input_tokens": u.get("input_tokens", 0),
        "output_tokens": u.get("output_tokens", 0),
        "cache_creation_input_tokens": u.get("cache_creation_input_tokens", 0),
        "cache_read_input_tokens": u.get("cache_read_input_tokens", 0),
        "model_usage": per_model or None,
    }


async def _claude_query_once(prompt: str, options, sample_index: int = 0) -> str:
    from claude_agent_sdk import query, AssistantMessage, TextBlock, ResultMessage

    import usage_accounting as UA

    parts = []
    started = time.time()
    result_seen = False
    async for message in query(prompt=prompt, options=options):
        if isinstance(message, AssistantMessage):
            for block in message.content:
                if isinstance(block, TextBlock):
                    parts.append(block.text)
        elif isinstance(message, ResultMessage) and UA.enabled():
            result_seen = True
            UA.record(
                backend="claude_code",
                sample_index=sample_index,
                wall_secs=round(time.time() - started, 3),
                **_result_message_usage(message),
            )
    if UA.enabled() and not result_seen:
        # A turn that ends without a ResultMessage (timeout, transport drop)
        # still consumed tokens we cannot see; record the gap explicitly so the
        # report can say how much of the run is unaccounted rather than
        # silently under-reporting.
        UA.record(
            backend="claude_code",
            sample_index=sample_index,
            wall_secs=round(time.time() - started, 3),
            missing_usage=True,
        )
    return "".join(parts).strip()


async def _query_claude_async(prompt: str, options, n_samples: int) -> list[str]:
    # Per-sample wall-clock cap so a hung agent session (SDK query() that never
    # returns) can't block the whole run forever. Default 900s is generous for
    # long proofs; a stuck sample is recorded as an error and pass@k tolerates a
    # fraction. Override with CLAUDE_SAMPLE_TIMEOUT (seconds; 0 disables).
    _default = os.getenv("AIPROVER_SAMPLE_TIMEOUT", "14400") if aiprover_enabled() else "900"
    try:
        _timeout = float(os.getenv("CLAUDE_SAMPLE_TIMEOUT", _default))
    except ValueError:
        _timeout = float(_default)
    outs = []
    for i in range(n_samples):
        if aiprover_enabled():
            # Each sample in its own directory: the skill writes problem/skeleton files into cwd,
            # and the pipeline's own directory must not collect them.
            import dataclasses
            import tempfile
            root = os.path.expanduser("~/.aiprover/agent_runs")
            os.makedirs(root, exist_ok=True)
            options = dataclasses.replace(options, cwd=tempfile.mkdtemp(prefix="claude-", dir=root))
        try:
            if _timeout > 0:
                text = await asyncio.wait_for(
                    _claude_query_once(prompt, options, i), timeout=_timeout
                )
            else:
                text = await _claude_query_once(prompt, options, i)
            if not text:
                outs.append("ERROR [Claude returned empty response]")
            else:
                outs.append(text)
        except asyncio.TimeoutError:
            print(f"Timeout in Claude sample {i + 1} after {_timeout:.0f}s")
            outs.append(f"ERROR [Claude call timed out after {_timeout:.0f}s]")
        except Exception as e:
            print(f"Exception in Claude sample {i + 1}:", e)
            outs.append(f"ERROR [Claude call failed: {e}]")
    return outs


def query_claude(prompt: str, options, n_samples: int = 1) -> list[str]:
    return asyncio.run(_query_claude_async(prompt, options, n_samples))


def ensure_claude_backend_ready() -> None:
    if shutil.which("claude") is None:
        raise SystemExit(
            "ERROR: `claude` CLI not found. Install with: npm install -g @anthropic-ai/claude-code"
        )
    try:
        import claude_agent_sdk  # noqa: F401
    except ImportError:
        raise SystemExit(
            "ERROR: claude-agent-sdk is not installed. Run: pip install claude-agent-sdk"
        ) from None
    if os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN"):
        print(
            "WARNING: ANTHROPIC_API_KEY / ANTHROPIC_AUTH_TOKEN is set; "
            "these are removed from the Claude subprocess env so cached "
            "`claude login` subscription auth is used instead."
        )
