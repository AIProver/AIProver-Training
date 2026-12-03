"""Anthropic Messages API helpers for step1 inference and the step2c judge.

Credentials come from the environment (`ANTHROPIC_API_KEY`, or a profile created with
`ant auth login`); `ANTHROPIC_BASE_URL` may point at a compatible proxy. Nothing is read from
a config file.

Retry policy: a throttled or transiently-failing sample is retried with exponential backoff
plus jitter rather than being written out as an `ERROR [...]` string, since a poisoned sample
silently depresses pass@k. Hard errors (bad request, authentication, permission) fail fast.

Thinking: current Claude models think adaptively by default. `ANTHROPIC_THINKING_EFFORT`
(low|medium|high|xhigh|max) bounds how much reasoning is spent per sample, which is what
controls wall-clock; `ANTHROPIC_DISABLE_THINKING=1` turns the feature off entirely.
"""

from __future__ import annotations

import os
import random
import time
from concurrent.futures import ThreadPoolExecutor

DEFAULT_MAX_TOKENS = 32000
DEFAULT_PARALLEL_SAMPLES = 4

MAX_RETRIES = 8
RETRY_BASE_DELAY = 2.0  # seconds; doubles each attempt, capped
RETRY_MAX_DELAY = 60.0

_CLIENT = None


def _client():
    """One shared client; the SDK client is thread-safe and retries 429/5xx itself."""
    global _CLIENT
    if _CLIENT is None:
        import anthropic

        _CLIENT = anthropic.Anthropic(timeout=1800.0, max_retries=2)
    return _CLIENT


def _is_transient(e: Exception) -> bool:
    import anthropic

    if isinstance(e, (anthropic.BadRequestError, anthropic.AuthenticationError,
                      anthropic.PermissionDeniedError, anthropic.NotFoundError)):
        return False
    if isinstance(e, (anthropic.RateLimitError, anthropic.APIConnectionError,
                      anthropic.APITimeoutError)):
        return True
    if isinstance(e, anthropic.APIStatusError):
        return e.status_code >= 500 or e.status_code == 429
    msg = str(e).lower()
    return any(m in msg for m in ("overloaded", "timeout", "timed out", "connection",
                                  "returned no text"))


def converse_anthropic(prompt, model_id, system_prompt, max_tokens=None):
    kwargs = {
        "model": model_id,
        "max_tokens": max_tokens or DEFAULT_MAX_TOKENS,
        "system": system_prompt,
        "messages": [{"role": "user", "content": prompt}],
    }
    if os.environ.get("ANTHROPIC_DISABLE_THINKING") == "1":
        kwargs["thinking"] = {"type": "disabled"}
    elif os.environ.get("ANTHROPIC_THINKING_EFFORT"):
        kwargs["thinking"] = {"type": "adaptive"}
        kwargs["output_config"] = {"effort": os.environ["ANTHROPIC_THINKING_EFFORT"]}
    # Streaming keeps a long completion from tripping the HTTP timeout; the final message is
    # identical to a non-streaming response.
    with _client().messages.stream(**kwargs) as stream:
        response = stream.get_final_message()
    if response.stop_reason == "refusal":
        raise RuntimeError(f"model refused the request ({response.stop_details})")
    text = "".join(block.text for block in response.content if block.type == "text")
    if not text.strip():
        # An empty completion is indistinguishable from a dropped response and would be scored
        # as a syntax failure; treat it as retryable.
        raise RuntimeError("Anthropic returned no text")
    return text


def query_anthropic(prompt, model_id, system_prompt, n_samples=1, max_tokens=None,
                    max_parallel=DEFAULT_PARALLEL_SAMPLES):
    """Run n_samples independent calls, each with its own backoff-retry budget."""

    def _one(i):
        last_exc = None
        for attempt in range(MAX_RETRIES):
            try:
                return converse_anthropic(prompt, model_id, system_prompt, max_tokens)
            except Exception as e:  # noqa: BLE001 - classified below
                last_exc = e
                if attempt < MAX_RETRIES - 1 and _is_transient(e):
                    delay = min(RETRY_BASE_DELAY * (2 ** attempt), RETRY_MAX_DELAY)
                    delay *= 0.5 + random.random()  # jitter, de-syncs shards
                    print(f"Transient Anthropic error on sample {i + 1} "
                          f"(attempt {attempt + 1}/{MAX_RETRIES}), retrying in {delay:.0f}s:", e)
                    time.sleep(delay)
                    continue
                break
        print(f"Exception in Anthropic sample {i + 1}:", last_exc)
        return f"ERROR [Anthropic call failed: {last_exc}]"

    workers = max(1, min(max_parallel, n_samples))
    if workers == 1 or n_samples == 1:
        return [_one(i) for i in range(n_samples)]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_one, range(n_samples)))


def anthropic_credentials_available() -> bool:
    """True when the SDK can resolve a credential (API key env var or a login profile)."""
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return True
    try:
        import anthropic

        anthropic.Anthropic()  # raises when no credential source resolves
        return True
    except Exception:  # noqa: BLE001
        return False
