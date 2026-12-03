"""Per-sample token / wall-clock / cost accounting for step1 agent backends.

Why this exists: the LoCoLib agentic arms (claude_code, codex_code) were run
once at 771 rows x 4 samples and nobody could afterwards say what they cost.
The output jsonl carries no usage, the step1 LOG carries no usage, and on the
Codex side the SDK's rollout files carry none either -- so the numbers were
simply gone. Both SDKs *do* hand back usage on every finished turn
(``ResultMessage.usage`` / ``TurnResult.usage``); the pipeline was throwing it
away. This module is the sink that keeps it.

Off by default. Nothing is written and nothing is imported eagerly unless
``USAGE_LOG`` names a file, so existing runs of every other backend are
unaffected. One JSON object per sample, appended under a lock (Codex runs its
samples in threads) with O_APPEND semantics so concurrent shard workers can
share a path without interleaving partial lines.

Read the result with ``token_cost_report.py``.
"""

from __future__ import annotations

import json
import os
import threading
import time

_LOCK = threading.Lock()
_CONTEXT: dict[str, object] = {}


def log_path() -> str | None:
    p = os.getenv("USAGE_LOG", "").strip()
    return p or None


def enabled() -> bool:
    return log_path() is not None


def set_context(**kv) -> None:
    """Set the row-level fields stamped onto every subsequent record()."""
    _CONTEXT.clear()
    _CONTEXT.update({k: v for k, v in kv.items() if v is not None})


def record(**fields) -> None:
    """Append one sample's usage record. Never raises into the caller."""
    path = log_path()
    if not path:
        return
    rec = {"ts": time.time(), **_CONTEXT, **fields}
    line = json.dumps(rec, ensure_ascii=False, default=str) + "\n"
    try:
        with _LOCK:
            # Separate open/append per record: a shard worker can be killed and
            # relaunched mid-run, and an inherited file handle would then write
            # at a stale offset.
            with open(path, "a", encoding="utf-8") as f:
                f.write(line)
                f.flush()
    except Exception as e:  # noqa: BLE001 - accounting must never kill a run
        print(f"[usage] WARNING: could not append usage record: {e}", flush=True)
