"""OpenAI Responses API helpers for step1 inference and the step2c judge (Judge2).

Credentials come from the environment (`OPENAI_API_KEY`); `OPENAI_BASE_URL` may point at any
OpenAI-compatible Responses endpoint. Nothing is read from a config file.

Retry policy mirrors anthropic_api_utils: transient failures (429, 5xx, timeouts, an empty
completion) are retried with exponential backoff plus jitter; hard errors fail fast.
"""

from __future__ import annotations

import random
import time
from concurrent.futures import ThreadPoolExecutor

REASONING_EFFORTS = ("none", "low", "medium", "high", "xhigh")
DEFAULT_REASONING_EFFORT = "high"
DEFAULT_PARALLEL_SAMPLES = 8

MAX_RETRIES = 8
RETRY_BASE_DELAY = 2.0  # seconds; doubles each attempt, capped
RETRY_MAX_DELAY = 60.0

_CLIENT = None


def _client():
    global _CLIENT
    if _CLIENT is None:
        from openai import OpenAI

        _CLIENT = OpenAI(timeout=1800.0, max_retries=2)
    return _CLIENT


def _is_transient(e: Exception) -> bool:
    msg = str(e).lower()
    if any(m in msg for m in ("invalid_api_key", "incorrect api key", "authentication",
                              "permission", "invalid_request")):
        return False
    return any(m in msg for m in ("throttl", "too many requests", "rate limit", "overloaded",
                                  "no text", "429", "500", "502", "503", "504", "timeout",
                                  "timed out", "connection reset", "connection aborted",
                                  "connection error"))


def _build_input(prompt: str, system_prompt: str) -> list[dict]:
    msgs: list[dict] = []
    if system_prompt:
        msgs.append({"role": "developer", "content": system_prompt})
    msgs.append({"role": "user", "content": prompt})
    return msgs


def _extract_final_text(resp) -> str:
    """The final assistant message's output_text blocks. `resp.output_text` concatenates every
    message item, which double-counts when a server returns progressive snapshots."""
    last_text = ""
    for item in getattr(resp, "output", []) or []:
        if getattr(item, "type", None) != "message":
            continue
        if getattr(item, "role", None) not in (None, "assistant"):
            continue
        parts = [getattr(b, "text", "") or "" for b in (getattr(item, "content", []) or [])
                 if getattr(b, "type", None) == "output_text"]
        parts = [p for p in parts if p]
        if parts:
            last_text = "".join(parts)
    return last_text


def converse_openai(prompt: str, model_id: str, system_prompt: str,
                    max_tokens: int | None = None,
                    reasoning_effort: str = DEFAULT_REASONING_EFFORT) -> str:
    if reasoning_effort not in REASONING_EFFORTS:
        raise ValueError(f"unknown reasoning_effort: {reasoning_effort!r} "
                         f"(expected one of {REASONING_EFFORTS})")
    kwargs: dict = {
        "model": model_id,
        "input": _build_input(prompt, system_prompt),
        "reasoning": {"effort": reasoning_effort},
        "store": False,
    }
    if max_tokens is not None:
        kwargs["max_output_tokens"] = max_tokens
    resp = _client().responses.create(**kwargs)
    text = _extract_final_text(resp).strip()
    if not text:
        raise RuntimeError(f"OpenAI returned no text. resp.id={getattr(resp, 'id', '?')}")
    return text


def query_openai(prompt: str, model_id: str, system_prompt: str, n_samples: int = 1,
                 max_tokens: int | None = None,
                 reasoning_effort: str = DEFAULT_REASONING_EFFORT,
                 max_parallel: int = DEFAULT_PARALLEL_SAMPLES) -> list[str]:
    """Run n_samples Responses-API calls concurrently (the API has no n>1)."""

    def _one(i: int) -> str:
        last_exc: Exception | None = None
        for attempt in range(MAX_RETRIES):
            try:
                return converse_openai(prompt, model_id, system_prompt, max_tokens=max_tokens,
                                       reasoning_effort=reasoning_effort)
            except Exception as e:  # noqa: BLE001 - classified below
                last_exc = e
                if attempt < MAX_RETRIES - 1 and _is_transient(e):
                    delay = min(RETRY_BASE_DELAY * (2 ** attempt), RETRY_MAX_DELAY)
                    delay *= 0.5 + random.random()
                    print(f"Transient OpenAI error on sample {i + 1} "
                          f"(attempt {attempt + 1}/{MAX_RETRIES}), retrying in {delay:.0f}s:", e)
                    time.sleep(delay)
                    continue
                break
        print(f"Exception in OpenAI sample {i + 1}:", last_exc)
        return f"ERROR [OpenAI call failed: {last_exc}]"

    workers = max(1, min(max_parallel, n_samples))
    if workers == 1 or n_samples == 1:
        return [_one(i) for i in range(n_samples)]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_one, range(n_samples)))
