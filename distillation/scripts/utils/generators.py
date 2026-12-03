"""Local HF model and OpenRouter API generation with usage tracking."""

from __future__ import annotations

import json
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from loguru import logger

from .constants import (
    CLAUDE_CLI_MAX_RETRIES,
    CLAUDE_CLI_MAX_USAGE_LIMIT_WAIT_S,
    CLAUDE_CLI_REQUEST_TIMEOUT_S,
    CLAUDE_CLI_RETRY_BACKOFF_S,
    CLAUDE_CLI_RETRYABLE_MARKERS,
    DEFAULT_LOCAL_MODEL,
    OPENROUTER_BASE_URL,
    OPENROUTER_MAX_RETRIES,
    OPENROUTER_RATE_LIMIT_BACKOFF_S,
    OPENROUTER_REQUEST_TIMEOUT_S,
    TEACHER_SYSTEM_PROMPT,
)
from .prompts import parse_teacher_output


# ── Usage helpers ─────────────────────────────────────────────────────────────

def _safe_float(value, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def _usage_obj_to_dict(usage_obj) -> dict:
    if usage_obj is None:
        return {}
    if isinstance(usage_obj, dict):
        return usage_obj
    for method in ("model_dump", "dict"):
        if hasattr(usage_obj, method):
            try:
                return getattr(usage_obj, method)()
            except Exception:
                pass
    if hasattr(usage_obj, "__dict__"):
        return {k: v for k, v in vars(usage_obj).items() if not k.startswith("_")}
    return {}


def _usage_from_response(resp) -> dict:
    usage = _usage_obj_to_dict(getattr(resp, "usage", None))
    if not usage:
        return {}
    return {
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
        "total_tokens": int(usage.get("total_tokens") or 0),
        "reasoning_tokens": int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0),
        "cached_tokens": int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0),
        "cache_write_tokens": int((usage.get("prompt_tokens_details") or {}).get("cache_write_tokens") or 0),
        "cost": _safe_float((usage.get("cost") or 0.0)),
        "upstream_inference_cost": _safe_float(
            (usage.get("cost_details") or {}).get("upstream_inference_cost") or 0.0
        ),
    }


def sum_usage_dicts(usages: list[dict]) -> dict:
    total: dict = {
        "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
        "reasoning_tokens": 0, "cached_tokens": 0, "cache_write_tokens": 0,
        "cost": 0.0, "upstream_inference_cost": 0.0,
    }
    for u in usages:
        for k in ("prompt_tokens", "completion_tokens", "total_tokens",
                  "reasoning_tokens", "cached_tokens", "cache_write_tokens"):
            total[k] += int(u.get(k) or 0)
        total["cost"] += _safe_float(u.get("cost") or 0.0)
        total["upstream_inference_cost"] += _safe_float(u.get("upstream_inference_cost") or 0.0)
    return total


# ── Local model ───────────────────────────────────────────────────────────────

def load_local_teacher(
    device: str = "cuda",
    model_id: str = DEFAULT_LOCAL_MODEL,
    load_in_4bit: bool = False,
):
    """Load a local causal teacher in bf16 (or 4-bit NF4) with optional flash-attention-2."""
    import importlib.util
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    tokenizer.padding_side = "left"

    try:
        has_flash_attn = importlib.util.find_spec("flash_attn") is not None
    except Exception:
        has_flash_attn = False

    extra: dict = {}
    if load_in_4bit:
        logger.info(f"Loading teacher model: {model_id} (4-bit NF4, compute=bf16)")
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_id, quantization_config=quant_config,
            device_map="auto", trust_remote_code=True, **extra,
        )
    else:
        logger.info(f"Loading teacher model: {model_id} (bf16)")
        if has_flash_attn:
            extra["attn_implementation"] = "flash_attention_2"
            logger.info("Flash Attention 2 enabled")
        else:
            logger.info("flash-attn not found — using default attention")
        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.bfloat16,
            device_map="auto", trust_remote_code=True, **extra,
        )

    model.eval()
    logger.info(f"Local teacher loaded (load_in_4bit={load_in_4bit})")
    return tokenizer, model


def generate_local_batch(
    tokenizer,
    model,
    prompts: list[str],
    num_samples: int = 1,
    max_new_tokens: int = 512,
) -> list[list[dict]]:
    import torch

    texts = [
        tokenizer.apply_chat_template(
            [
                {"role": "system", "content": TEACHER_SYSTEM_PROMPT},
                {"role": "user", "content": p},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        for p in prompts
    ]

    inputs = tokenizer(texts, return_tensors="pt", padding=True, truncation=True)
    input_ids = inputs["input_ids"].to(model.device)
    attention_mask = inputs["attention_mask"].to(model.device)
    prefix_len = input_ids.shape[1]

    batch_size = input_ids.shape[0]
    all_results: list[list[dict]] = [[] for _ in range(batch_size)]
    seen_by_item: list[set[str]] = [set() for _ in range(batch_size)]

    for _ in range(num_samples):
        with torch.inference_mode():
            output = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                temperature=0.6,
                top_p=0.95,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
                use_cache=True,
            )
        for i in range(batch_size):
            full_output = tokenizer.decode(output[i][prefix_len:], skip_special_tokens=True).strip()
            if not full_output or full_output in seen_by_item[i]:
                continue
            seen_by_item[i].add(full_output)
            parsed = parse_teacher_output(full_output)
            all_results[i].append({
                "formal_proof": parsed["formal_proof"],
                "formal_statement": parsed["formal_statement"],
                "formal_pair": parsed["formal_pair"],
                "chain_of_thought": parsed["chain_of_thought"],
                "score": 0.0,
                "full_output": full_output,
            })

    for i in range(batch_size):
        if not all_results[i]:
            all_results[i].append({"formal_proof": "", "score": 0.0, "full_output": ""})

    return all_results


# ── OpenRouter API ────────────────────────────────────────────────────────────

def generate_openrouter_batch(
    api_key: str,
    model_id: str,
    prompts: list[str],
    num_samples: int = 1,
    max_new_tokens: int = 512,
    workers: int = 1,
    base_url: str = OPENROUTER_BASE_URL,
    timeout_s: float = OPENROUTER_REQUEST_TIMEOUT_S,
) -> list[list[dict]]:
    """OpenAI-compatible chat completion batch. Despite the name, this hits
    whatever `base_url` is passed in -- OpenRouter by default, but reused
    as-is for the vllm_endpoint teacher (our own vLLM server) since both are
    plain OpenAI-schema chat APIs. Log messages below still say "OpenRouter"
    regardless of base_url; harmless cosmetic imprecision, not worth a larger
    rename/refactor for a second caller.

    timeout_s defaults to OpenRouter's own 240s ceiling, which is far too
    short for a self-hosted server under real concurrency -- confirmed
    2026-08-26: 16 concurrent requests against our own 4-node vLLM cluster
    regularly exceeded 240s and were logged as "Request timed out" rather
    than genuinely completing, contaminating quality metrics with
    infrastructure failures rather than real model output. The
    vllm_endpoint call sites pass a much longer value explicitly."""
    from openai import OpenAI, APITimeoutError, APIConnectionError, APIStatusError

    client = OpenAI(
        api_key=api_key,
        base_url=base_url,
        timeout=timeout_s,
        max_retries=OPENROUTER_MAX_RETRIES,
    )

    def _call_api(messages: list[dict], n: int = 1) -> tuple[list, dict]:
        """Single API call with 429 backoff. Returns (choices, usage_summary)."""
        usage_chunks: list[dict] = []
        for attempt, backoff in enumerate([0] + OPENROUTER_RATE_LIMIT_BACKOFF_S):
            if backoff:
                logger.warning(
                    f"OpenRouter 429 — backing off {backoff}s "
                    f"(attempt {attempt}/{len(OPENROUTER_RATE_LIMIT_BACKOFF_S)})"
                )
                time.sleep(backoff)
            try:
                resp = client.chat.completions.create(
                    model=model_id,
                    messages=messages,
                    temperature=0.6,
                    top_p=0.95,
                    max_tokens=max_new_tokens,
                    n=n,
                )
                usage_chunks.append(_usage_from_response(resp))
                return list(resp.choices or []), sum_usage_dicts(usage_chunks)
            except APIStatusError as e:
                if getattr(e, "status_code", None) == 429:
                    if attempt < len(OPENROUTER_RATE_LIMIT_BACKOFF_S):
                        continue
                    logger.error(f"OpenRouter 429 persisted after all retries for {model_id}")
                else:
                    logger.warning(f"OpenRouter HTTP {getattr(e, 'status_code', '?')} for {model_id}: {e}")
                return [], sum_usage_dicts(usage_chunks)
            except (APITimeoutError, APIConnectionError) as e:
                logger.warning(f"OpenRouter timeout/connection error for {model_id}: {e}")
                return [], sum_usage_dicts(usage_chunks)
            except Exception as e:
                logger.debug(f"OpenRouter unexpected error for {model_id}: {e}")
                return [], sum_usage_dicts(usage_chunks)
        return [], {}

    def _run_one_prompt(p: str) -> list[dict]:
        try:
            messages = [
                {"role": "system", "content": TEACHER_SYSTEM_PROMPT},
                {"role": "user", "content": p},
            ]
            choices, usage = _call_api(messages, n=max(1, num_samples))

            if not choices and num_samples > 1:
                logger.debug(f"Retrying {model_id} as individual n=1 calls")
                all_choices, all_usage = [], []
                for _ in range(max(1, num_samples)):
                    c, u = _call_api(messages, n=1)
                    all_choices.extend(c)
                    all_usage.append(u)
                choices, usage = all_choices, sum_usage_dicts(all_usage)

            candidates: list[dict] = []
            seen: set[str] = set()
            for c in choices:
                msg = getattr(c, "message", None)
                full_output = ((msg.content if msg else "") or "").strip()
                if not full_output or full_output in seen:
                    continue
                seen.add(full_output)
                parsed = parse_teacher_output(full_output)
                candidates.append({
                    "formal_proof": parsed["formal_proof"],
                    "formal_statement": parsed["formal_statement"],
                    "formal_pair": parsed["formal_pair"],
                    "chain_of_thought": parsed["chain_of_thought"],
                    "score": 0.0,
                    "full_output": full_output,
                    "openrouter_usage": usage,
                })

            if not candidates:
                fallback = ""
                if choices:
                    msg = getattr(choices[0], "message", None)
                    fallback = ((msg.content if msg else "") or "").strip()
                if not fallback:
                    r_tokens = usage.get("reasoning_tokens", 0)
                    c_tokens = usage.get("completion_tokens", 0)
                    if r_tokens and r_tokens >= c_tokens * 0.95:
                        logger.warning(
                            f"{model_id} returned empty output: ran out of tokens "
                            f"(reasoning={r_tokens}, completion={c_tokens}, max={max_new_tokens})"
                        )
                parsed = parse_teacher_output(fallback)
                candidates.append({
                    "formal_proof": parsed["formal_proof"],
                    "formal_statement": parsed["formal_statement"],
                    "formal_pair": parsed["formal_pair"],
                    "chain_of_thought": parsed["chain_of_thought"],
                    "score": 0.0,
                    "full_output": fallback,
                    "openrouter_usage": usage,
                })

            return candidates
        except Exception as e:
            logger.debug(f"OpenRouter prompt failed for {model_id}: {e}")
            return [{"formal_proof": "", "score": 0.0, "full_output": "", "openrouter_usage": {}}]

    if workers <= 1 or len(prompts) <= 1:
        return [_run_one_prompt(p) for p in prompts]

    all_results: list[list[dict]] = [[] for _ in range(len(prompts))]
    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(prompts)))) as ex:
        fut_to_idx = {ex.submit(_run_one_prompt, p): i for i, p in enumerate(prompts)}
        for fut in as_completed(fut_to_idx):
            i = fut_to_idx[fut]
            try:
                all_results[i] = fut.result()
            except Exception as e:
                logger.debug(f"OpenRouter worker failed for index {i}: {e}")
                all_results[i] = [{"formal_proof": "", "score": 0.0, "full_output": "", "openrouter_usage": {}}]

    return all_results


# ── Claude CLI (subscription auth) ──────────────────────────────────────────

def get_claude_cli_account_status(timeout: int = 30) -> dict | None:
    """Run `claude auth status --json` and return the parsed account info,
    or None if the CLI is missing, unauthenticated, or errors out."""
    try:
        proc = subprocess.run(
            ["claude", "auth", "status", "--json"],
            capture_output=True, text=True, timeout=timeout,
        )
    except (subprocess.TimeoutExpired, FileNotFoundError) as e:
        logger.warning(f"Could not check `claude auth status`: {e}")
        return None

    try:
        status = json.loads(proc.stdout)
    except json.JSONDecodeError:
        logger.warning(f"`claude auth status` returned non-JSON output: {proc.stdout[:300]}")
        return None

    if not status.get("loggedIn"):
        return None
    return status


def _usage_limit_wait_seconds(text: str) -> float | None:
    """Extract a wait from a usage-limit message that names a reset time.

    The CLI reports these as an epoch seconds timestamp (e.g.
    "Claude AI usage limit reached|1786320000"). Returns seconds to wait,
    clamped to CLAUDE_CLI_MAX_USAGE_LIMIT_WAIT_S, or None if no reset is named.
    """
    m = re.search(r"usage limit reached\|(\d{10,13})", text, flags=re.IGNORECASE)
    if not m:
        return None
    raw = int(m.group(1))
    reset_epoch = raw / 1000.0 if raw > 10_000_000_000 else float(raw)
    wait = reset_epoch - time.time()
    if wait <= 0:
        return 0.0
    return min(wait, CLAUDE_CLI_MAX_USAGE_LIMIT_WAIT_S)


def _classify_claude_cli_failure(text: str) -> bool:
    """True if the CLI's error text looks transient and worth retrying."""
    low = (text or "").lower()
    return any(marker in low for marker in CLAUDE_CLI_RETRYABLE_MARKERS)


def _invoke_claude_cli_once(
    prompt: str, model: str, timeout: int, effort: str = "", system_suffix: str = "",
) -> tuple[str, dict, str | None]:
    """One `claude -p` invocation.

    Returns (result_text, usage_dict, error_text). error_text is None on success.
    The CLI reports errors as JSON on *stdout* (with is_error=true) while exiting
    non-zero, so stdout is parsed regardless of return code.
    """
    cmd = [
        "claude", "-p",
        "--model", model,
        "--output-format", "json",
        "--tools", "",
        "--no-session-persistence",
        "--system-prompt", (
            f"{TEACHER_SYSTEM_PROMPT}\n\n{system_suffix}" if system_suffix else TEACHER_SYSTEM_PROMPT
        ),
    ]
    if effort and effort != "default":
        cmd += ["--effort", effort]
    try:
        proc = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return "", {}, f"claude CLI timed out after {timeout}s"
    except FileNotFoundError:
        return "", {}, "__fatal__ `claude` CLI not found on PATH"

    payload = None
    if proc.stdout.strip():
        try:
            payload = json.loads(proc.stdout)
        except json.JSONDecodeError:
            pass

    if payload is None:
        detail = (proc.stderr.strip() or proc.stdout.strip() or "no output")[:500]
        return "", {}, f"exit {proc.returncode}, unparseable output: {detail}"

    if proc.returncode != 0 or payload.get("is_error"):
        detail = str(payload.get("result") or payload.get("error") or proc.stderr.strip() or "unknown")[:500]
        api_status = payload.get("api_error_status")
        return "", {}, f"exit {proc.returncode}{f' (api_status={api_status})' if api_status else ''}: {detail}"

    usage = payload.get("usage") or {}
    usage_dict = {
        "prompt_tokens": int(usage.get("input_tokens") or 0),
        "completion_tokens": int(usage.get("output_tokens") or 0),
        "total_tokens": int((usage.get("input_tokens") or 0) + (usage.get("output_tokens") or 0)),
        "reasoning_tokens": 0,
        "cached_tokens": int(usage.get("cache_read_input_tokens") or 0),
        "cache_write_tokens": int(usage.get("cache_creation_input_tokens") or 0),
        "cost": _safe_float(payload.get("total_cost_usd") or 0.0),
        "upstream_inference_cost": 0.0,
    }
    return (payload.get("result") or "").strip(), usage_dict, None


def _run_claude_cli(
    prompt: str, model: str, timeout: int, effort: str = "", system_suffix: str = "",
) -> tuple[str, dict]:
    """Run one prompt through the local `claude` CLI, retrying transient failures.

    Uses whatever auth the CLI already has (Max/Pro OAuth session), so calls are
    billed against the subscription rather than a per-token API key. Rate limits
    and usage limits are retried with backoff (honouring a reported reset time
    when present); non-retryable errors fail fast.
    Returns (result_text, usage_dict); result_text is "" if all attempts failed.
    """
    last_error = ""
    for attempt in range(CLAUDE_CLI_MAX_RETRIES + 1):
        text, usage, error = _invoke_claude_cli_once(prompt, model, timeout, effort, system_suffix)
        if error is None:
            if attempt:
                logger.info(f"claude CLI succeeded after {attempt} retr{'y' if attempt == 1 else 'ies'}")
            return text, usage

        last_error = error
        if error.startswith("__fatal__"):
            logger.error(
                "`claude` CLI not found on PATH; install/log in to Claude Code "
                "to use --teacher claude_cli"
            )
            return "", {}

        if not _classify_claude_cli_failure(error):
            logger.warning(f"claude CLI failed (not retryable): {error}")
            return "", {}

        if attempt >= CLAUDE_CLI_MAX_RETRIES:
            break

        wait = _usage_limit_wait_seconds(error)
        if wait is None:
            wait = CLAUDE_CLI_RETRY_BACKOFF_S[min(attempt, len(CLAUDE_CLI_RETRY_BACKOFF_S) - 1)]
        elif wait <= 0:
            wait = 5.0
        else:
            logger.warning(f"claude CLI usage limit reached; waiting {wait / 60:.1f} min for reset")

        logger.warning(
            f"claude CLI transient failure (attempt {attempt + 1}/{CLAUDE_CLI_MAX_RETRIES + 1}), "
            f"retrying in {wait:.0f}s: {error[:200]}"
        )
        time.sleep(wait)

    logger.error(f"claude CLI failed after {CLAUDE_CLI_MAX_RETRIES + 1} attempts: {last_error[:300]}")
    return "", {}


def generate_claude_cli_batch(
    model_id: str,
    prompts: list[str],
    num_samples: int = 1,
    workers: int = 1,
    timeout: int = CLAUDE_CLI_REQUEST_TIMEOUT_S,
    effort: str = "",
    system_suffix: str = "",
) -> list[list[dict]]:
    """Generate via the local `claude` CLI (subscription auth, no API key).

    ``system_suffix`` is appended to the system prompt. Putting invariant content
    (e.g. few-shot examples) there rather than in each user message keeps it in a
    stable cache prefix that is reused across *different* problems, instead of
    being re-written to cache on every call.
    """

    def _run_one_prompt(p: str) -> list[dict]:
        candidates: list[dict] = []
        seen: set[str] = set()
        for _ in range(max(1, num_samples)):
            full_output, usage = _run_claude_cli(p, model_id, timeout, effort, system_suffix)
            if not full_output or full_output in seen:
                continue
            seen.add(full_output)
            parsed = parse_teacher_output(full_output)
            candidates.append({
                "formal_proof": parsed["formal_proof"],
                "formal_statement": parsed["formal_statement"],
                "formal_pair": parsed["formal_pair"],
                "chain_of_thought": parsed["chain_of_thought"],
                "score": 0.0,
                "full_output": full_output,
                "openrouter_usage": usage,
            })
        if not candidates:
            candidates.append({"formal_proof": "", "score": 0.0, "full_output": "", "openrouter_usage": {}})
        return candidates

    if workers <= 1 or len(prompts) <= 1:
        return [_run_one_prompt(p) for p in prompts]

    all_results: list[list[dict]] = [[] for _ in range(len(prompts))]
    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(prompts)))) as ex:
        fut_to_idx = {ex.submit(_run_one_prompt, p): i for i, p in enumerate(prompts)}
        for fut in as_completed(fut_to_idx):
            i = fut_to_idx[fut]
            try:
                all_results[i] = fut.result()
            except Exception as e:
                logger.debug(f"claude CLI worker failed for index {i}: {e}")
                all_results[i] = [{"formal_proof": "", "score": 0.0, "full_output": "", "openrouter_usage": {}}]

    return all_results
