"""Codex SDK helpers for step1 inference (codex_code backend).

Uses the OpenAI Codex Python SDK (`pip install openai-codex`). The provider and any
provider-specific options are read from `~/.codex/config.toml`; the SDK picks them up
automatically.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor


SANDBOX_PRESETS = ("read_only", "workspace_write", "full_access")
DEFAULT_PARALLEL_SAMPLES = 8


def _resolve_sandbox(name: str):
    from openai_codex import Sandbox

    mapping = {
        "read_only": Sandbox.read_only,
        "workspace_write": Sandbox.workspace_write,
        "full_access": Sandbox.full_access,
    }
    if name not in mapping:
        raise ValueError(
            f"unknown codex sandbox preset: {name!r} (expected one of {SANDBOX_PRESETS})"
        )
    return mapping[name]


def _wrap_with_system(prompt: str, system_prompt: str) -> str:
    if not system_prompt:
        return prompt
    return f"{system_prompt.strip()}\n\n{prompt}"


def _make_sample_workspace(root: str | None) -> str:
    """Return a fresh empty directory for one Codex sample.

    If `root` is provided, the sample workspace is `root/codex-<uuid>`;
    otherwise a system temp dir is used. The caller owns cleanup.
    """
    if root:
        os.makedirs(root, exist_ok=True)
        path = os.path.join(root, f"codex-{uuid.uuid4().hex[:8]}")
        os.makedirs(path, exist_ok=True)
        return path
    return tempfile.mkdtemp(prefix="codex-")


def _final_text_from_result(result) -> str:
    """Pull the agent's final answer text out of a TurnResult.

    `result.final_response` is unreliable when the agent goes through a long
    multi-turn reasoning loop (it can come back empty even though the run
    completed and `items[]` contains final-answer messages). Fall back to
    scanning `items[]` for the last AgentMessageThreadItem with
    phase=final_answer.
    """
    text = (getattr(result, "final_response", "") or "").strip()
    if text:
        return text
    items = getattr(result, "items", None) or []
    for it in reversed(items):
        inner = getattr(it, "root", it)
        cls_name = type(inner).__name__
        if cls_name != "AgentMessageThreadItem":
            continue
        phase = getattr(inner, "phase", None)
        phase_value = getattr(phase, "value", phase)
        if phase_value != "final_answer":
            continue
        t = (getattr(inner, "text", "") or "").strip()
        if t:
            return t
    return ""


def _turn_result_usage(result) -> dict:
    """Flatten TurnResult.usage (a ThreadTokenUsage) into plain fields.

    The SDK fills this from the thread/tokenUsage/updated notification and then
    the pipeline used to drop it on the floor -- the reason the first 771x4
    Codex run has no recoverable token count anywhere on disk. `.total` is the
    thread's cumulative usage, which for a one-turn thread is the whole sample.

    Two fields are subsets, not addends: `reasoning_output_tokens` is part of
    `output_tokens`, and -- unlike the Claude SDK, where the cache fields are
    disjoint from `input_tokens` -- `input_tokens` here is the WHOLE input and
    already contains `cached_input_tokens` and `cache_write_input_tokens`
    (`total_tokens == input_tokens + output_tokens` holds exactly). Recorded raw;
    token_cost_report.py does the disjoint split for pricing.
    """
    out = {
        "turn_id": getattr(result, "id", None),
        "status": getattr(getattr(result, "status", None), "value", getattr(result, "status", None)),
        "duration_ms": getattr(result, "duration_ms", None),
        "n_items": len(getattr(result, "items", []) or []),
    }
    usage = getattr(result, "usage", None)
    total = getattr(usage, "total", None) if usage is not None else None
    if total is None:
        out["missing_usage"] = True
        return out
    out.update(
        input_tokens=getattr(total, "input_tokens", 0),
        cached_input_tokens=getattr(total, "cached_input_tokens", 0),
        cache_write_input_tokens=getattr(total, "cache_write_input_tokens", 0) or 0,
        output_tokens=getattr(total, "output_tokens", 0),
        reasoning_output_tokens=getattr(total, "reasoning_output_tokens", 0),
        total_tokens=getattr(total, "total_tokens", 0),
        model_context_window=getattr(usage, "model_context_window", None),
    )
    return out


def query_codex(
    prompt: str,
    model: str,
    sandbox: str,
    n_samples: int = 1,
    system_prompt: str = "",
    workspace_root: str | None = None,
    keep_workspaces: bool = False,
    max_parallel: int = DEFAULT_PARALLEL_SAMPLES,
) -> list[str]:
    """Run n_samples independent Codex threads concurrently.

    Each sample runs in its own empty `cwd` directory, isolating any files the
    agent writes from the rest of the pipeline. Approvals are disabled
    (`deny_all`) so the agent never blocks waiting for a reviewer. Set
    `keep_workspaces=True` to preserve those directories for inspection.

    Note: Codex occasionally returns an empty response even though
    `status=completed`/`error=None`. Empty samples are recorded as
    errors; with NUM_SAMPLES_K independent samples per row, pass@k tolerates
    a fraction of empties without re-spending tokens on retries.
    """
    from openai_codex import Codex
    from openai_codex import ApprovalMode

    import usage_accounting as UA

    if os.environ.get("AIPROVER", "0") == "1":
        # AIProver needs the network (its SSH tunnel on 127.0.0.1) and ~/.aiprover; the
        # workspace_write sandbox allows neither. Skill + lean-lsp MCP come from
        # `vendor/AIProver-Harness/AIProver_plugin/setup.sh codex` (~/.agents/skills, ~/.codex/config.toml).
        if sandbox != "full_access":
            print(f"[aiprover] codex sandbox {sandbox} -> full_access (AIPROVER=1)")
        sandbox = "full_access"
        system_prompt = (system_prompt or "") + (
            "\n\nYou have the aiprover-autoformalize skill and the lean-lsp MCP tools. Use that "
            "skill for this task and follow its procedure: delegate Lean writing to AIProver, "
            "judge all four properties (type-correct, complete, semantically correct, "
            "proof-faithful), and iterate until they all hold. Then give your final answer in "
            "exactly the format the task requests.")
    sb = _resolve_sandbox(sandbox)
    full_prompt = _wrap_with_system(prompt, system_prompt)

    def _one(i: int) -> str:
        sample_cwd = _make_sample_workspace(workspace_root)
        started = time.time()
        try:
            with Codex() as codex:
                thread = codex.thread_start(
                    model=model,
                    sandbox=sb,
                    cwd=sample_cwd,
                    approval_mode=ApprovalMode.deny_all,
                )
                result = thread.run(full_prompt)
            if UA.enabled():
                UA.record(
                    backend="codex_code",
                    model=model,
                    sample_index=i,
                    wall_secs=round(time.time() - started, 3),
                    **_turn_result_usage(result),
                )
            text = _final_text_from_result(result)
            if not text:
                status = getattr(result, "status", None)
                err = getattr(result, "error", None)
                n_items = len(getattr(result, "items", []) or [])
                return (
                    f"ERROR [Codex returned empty response; "
                    f"status={status} items={n_items} error={err}]"
                )
            return text
        except Exception as e:
            print(f"Exception in Codex sample {i + 1}:", e)
            if UA.enabled():
                UA.record(
                    backend="codex_code",
                    model=model,
                    sample_index=i,
                    wall_secs=round(time.time() - started, 3),
                    missing_usage=True,
                    error=str(e)[:300],
                )
            return f"ERROR [Codex call failed: {e}]"
        finally:
            if not keep_workspaces:
                shutil.rmtree(sample_cwd, ignore_errors=True)

    workers = max(1, min(max_parallel, n_samples))
    if workers == 1 or n_samples == 1:
        return [_one(i) for i in range(n_samples)]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_one, range(n_samples)))


def ensure_codex_backend_ready() -> None:
    try:
        import openai_codex  # noqa: F401
    except ImportError:
        raise SystemExit(
            "ERROR: openai-codex is not installed. Run: pip install openai-codex"
        ) from None
    config_path = os.path.expanduser("~/.codex/config.toml")
    if not os.path.isfile(config_path):
        print(
            f"WARNING: {config_path} not found; Codex SDK will use its built-in "
            "defaults. Configure model_provider there for non-default providers."
        )
