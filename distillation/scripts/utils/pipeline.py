"""Core distillation pipeline: per-line generation, verification, repair, and caching."""

from __future__ import annotations

import collections
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from loguru import logger
from tqdm import tqdm


class TeeStream:
    """Write to both a log file and the original stderr (used for tqdm and loguru)."""
    def __init__(self, file_handle, original=None):
        self._file = file_handle
        self._orig = original or sys.stderr

    def write(self, s):
        self._file.write(s)
        self._file.flush()
        self._orig.write(s)
        return len(s)

    def flush(self):
        self._file.flush()
        self._orig.flush()

    def fileno(self):
        return self._orig.fileno()

from .cache import TraceCache
from .constants import (
    TEACHER_SYSTEM_PROMPT,
    DEFAULT_LOCAL_MODEL,
    VLLM_REQUEST_TIMEOUT_FLOOR_S,
    VLLM_SECONDS_PER_OUTPUT_TOKEN,
)
from .generators import (
    generate_claude_cli_batch,
    generate_local_batch,
    generate_openrouter_batch,
    sum_usage_dicts,
)
from .prompts import build_teacher_prompt, build_repair_prompt
from .verifier import PantographVerifier, validate_training_pair


def _vllm_timeout_s(max_new_tokens: int) -> float:
    """Per-request HTTP timeout for the self-hosted vLLM endpoint.

    Was a flat 900s, tuned when MAX_OUTPUT_TOKENS was 4096 (~0.22s/token
    under 128-way concurrent load on a multi-node deployment). Raising the cap to
    16384 without touching this left the timeout unchanged while worst-case
    generation time scaled ~4x with it -- confirmed 2026-08-31: every request
    on the foundations_logic arm started timing out at almost exactly 900s
    after launch, immediately after the cap was raised. Scale with the cap
    instead of hardcoding, so the next cap change can't silently reintroduce
    this.
    """
    return max(VLLM_REQUEST_TIMEOUT_FLOOR_S,
               max_new_tokens * VLLM_SECONDS_PER_OUTPUT_TOKEN)


def filter_failed_from_baseline(baseline_path: Path) -> list[str]:
    """Read a teacher_traces_all.jsonl; return remapped JSON lines for pass1=False entries.

    Field mapping (trace format → distill input format):
        informal_theorem             -> informal_statement
        gold_standard_formal_theorem -> formal_statement
        gold_standard_formal_proof   -> formal_proof
        informal_pair                -> input_nl-thm-proof-pair
    """
    failed_lines: list[str] = []
    pass1_count = 0

    with open(baseline_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            if (e.get("teacher_typecheck") or {}).get("pass1", False):
                pass1_count += 1
            else:
                failed_lines.append(json.dumps({
                    "uuid": e.get("uuid", ""),
                    "theorem_name": e.get("theorem_name", ""),
                    "informal_statement": e.get("informal_theorem", ""),
                    "informal_proof": e.get("informal_proof", ""),
                    "formal_statement": e.get("gold_standard_formal_theorem", ""),
                    "formal_proof": e.get("gold_standard_formal_proof", ""),
                    "input_nl-thm-proof-pair": e.get("informal_pair", ""),
                }))

    logger.info(
        f"Baseline {baseline_path.name}: {pass1_count} pass1=True kept, "
        f"{len(failed_lines)} pass1=False to re-run"
    )
    return failed_lines


def combine_baseline_with_new_traces(
    baseline_path: Path,
    new_cache_path: Path,
    output_path: Path,
) -> int:
    """Merge baseline results with new teacher results.

    pass1=True entries are kept from the baseline; pass1=False entries are
    replaced with the new teacher's result when available, otherwise kept as
    fallback. Order follows the baseline file.

    Returns the total number of combined entries written.
    """
    new_traces: dict[str, dict] = {}
    if new_cache_path.exists():
        with open(new_cache_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    e = json.loads(line)
                    key = e.get("uuid") or e.get("theorem_name", "")
                    if key:
                        new_traces[key] = e
                except json.JSONDecodeError:
                    continue
    else:
        logger.warning(f"New traces file not found: {new_cache_path}; output will be baseline-only")

    combined: list[dict] = []
    replaced = 0
    with open(baseline_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            if (e.get("teacher_typecheck") or {}).get("pass1", False):
                combined.append(e)
            else:
                key = e.get("uuid") or e.get("theorem_name", "")
                if key and key in new_traces:
                    combined.append(new_traces[key])
                    replaced += 1
                else:
                    combined.append(e)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        for entry in combined:
            f.write(json.dumps(entry) + "\n")

    pass1_count = sum(
        1 for e in combined if (e.get("teacher_typecheck") or {}).get("pass1", False)
    )
    logger.info(
        f"Combined {len(combined)} entries ({pass1_count} pass1=True, {replaced} replaced) "
        f"-> {output_path}"
    )
    return len(combined)


def distill_from_lines(
    domain: str,
    lines: list[str],
    tokenizer,
    model,
    teacher_type: str,
    num_samples: int,
    max_new_tokens: int,
    batch_size: int,
    quality_check_backend: str,
    verify_timeout: int,
    openrouter_api_key: str | None,
    openrouter_model: str,
    openrouter_workers: int,
    enable_repair: bool,
    require_cot: bool,
    local_model_id: str,
    cache: TraceCache | None,
    verifier: PantographVerifier,
    few_shot_examples: str = "",
    tqdm_file=None,
    claude_cli_model: str = "",
    claude_cli_workers: int = 1,
    claude_cli_effort: str = "",
    claude_cli_system_suffix: str = "",
    vllm_base_url: str = "",
    vllm_model: str = "",
    vllm_workers: int = 1,
) -> tuple[list[dict], dict]:
    """Run the full distillation loop over a list of JSON lines.

    Three phases per batch:
        1. Generate initial candidates and verify each proof.
        2. Batch-repair all failed slots in parallel, then re-verify.
        3. Build the final trace dict and write to cache.

    Returns (high_quality_traces, metrics_dict).
    """
    teacher_model_name = (
        openrouter_model if teacher_type == "openrouter"
        else (local_model_id or DEFAULT_LOCAL_MODEL) if teacher_type == "local"
        else claude_cli_model if teacher_type == "claude_cli"
        else teacher_type
    )

    traces: list[dict] = []
    skipped_cached = skipped_failed = skipped_low_quality = skipped_no_state = 0
    generated_examples = 0
    total_gen_seconds = total_verify_seconds = 0.0
    verified_examples = verified_pass_examples = verified_failed_examples = 0
    repair_attempted_examples = repair_success_examples = cot_present_examples = 0
    hq_gate_rejections: collections.Counter = collections.Counter()
    usage_totals = {
        "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
        "reasoning_tokens": 0, "cached_tokens": 0, "cache_write_tokens": 0,
        "cost": 0.0, "upstream_inference_cost": 0.0,
    }
    started_at = time.time()

    pbar = tqdm(total=len(lines), desc=f"Distilling {domain}", file=tqdm_file)
    idx = 0
    while idx < len(lines):
        batch_lines = lines[idx: idx + batch_size]
        idx += len(batch_lines)
        entries = [json.loads(l) for l in batch_lines]

        # ── Prepare prompts ────────────────────────────────────────────────────
        batch_prompts: list[str] = []
        metas: list[dict] = []
        for entry in entries:
            state = entry.get("state") or entry.get("goal", "")
            theorem_name = entry.get("theorem_name") or entry.get("uuid") or "unknown"
            entry_uuid = entry.get("uuid", "")
            raw_pair = (entry.get("input_nl-thm-proof-pair") or "").strip()
            informal_theorem = (entry.get("informal_statement") or "").strip()
            informal_proof = (entry.get("informal_proof") or "").strip()
            informal_pair = raw_pair or (
                f"<informal_statement>\n{informal_theorem}\n</informal_statement>\n\n"
                f"<informal_proof>\n{informal_proof}\n</informal_proof>"
                if informal_theorem or informal_proof else ""
            )

            gold_theorem = (entry.get("formal_statement") or "").strip()
            gold_proof = (
                (entry.get("formal_proof") or "").strip()
                or (entry.get("output_lean-thm-proof-pair") or "").strip()
            )

            if not state:
                # informal_statement is empty on unlabelled-style rows (the real
                # content lives in the combined input_nl-thm-proof-pair field
                # instead) -- fall back to that before giving up, same pattern
                # informal_pair above already uses. Without this, every row in
                # PartitionAndProve's unlabelled LoCoLib files was skipped as
                # no_state despite having real, usable content (confirmed
                # 2026-08-26: 200/200 calibration rows skipped this way).
                state = informal_theorem or raw_pair
                if not state:
                    skipped_no_state += 1
                    continue

            fingerprint = gold_theorem or state
            if cache and cache.has(theorem_name, fingerprint, entry_uuid):
                skipped_cached += 1
                continue

            prompt = build_teacher_prompt(entry, state, few_shot_examples=few_shot_examples)
            batch_prompts.append(prompt)
            metas.append({
                "uuid": entry_uuid,
                "theorem_name": theorem_name,
                "gold_standard_formal_theorem": gold_theorem,
                "gold_standard_formal_proof": gold_proof,
                "informal_theorem": informal_theorem or state,
                "informal_proof": informal_proof,
                "informal_pair": informal_pair,
                "teacher_user_prompt": prompt,
            })

        if not batch_prompts:
            pbar.update(len(batch_lines))
            continue

        # ── Phase 1: generate and verify ───────────────────────────────────────
        try:
            t0 = time.time()
            if teacher_type == "local":
                batch_results = generate_local_batch(
                    tokenizer, model, prompts=batch_prompts,
                    num_samples=num_samples, max_new_tokens=max_new_tokens,
                )
            elif teacher_type == "openrouter":
                if not openrouter_api_key:
                    raise RuntimeError("OpenRouter teacher selected but API key is missing")
                batch_results = generate_openrouter_batch(
                    api_key=openrouter_api_key, model_id=openrouter_model,
                    prompts=batch_prompts, num_samples=num_samples,
                    max_new_tokens=max_new_tokens, workers=openrouter_workers,
                )
            elif teacher_type == "claude_cli":
                batch_results = generate_claude_cli_batch(
                    model_id=claude_cli_model, prompts=batch_prompts,
                    num_samples=num_samples, workers=claude_cli_workers,
                    effort=claude_cli_effort, system_suffix=claude_cli_system_suffix,
                )
            elif teacher_type == "vllm_endpoint":
                # Our own vLLM server (e.g. a multi-node DeepSeek-V4-Flash
                # deployment) -- an OpenAI-compatible endpoint like OpenRouter, just
                # self-hosted with no API key. Reuses the same generator/parsing
                # logic via base_url override.
                batch_results = generate_openrouter_batch(
                    api_key="EMPTY", model_id=vllm_model,
                    prompts=batch_prompts, num_samples=num_samples,
                    max_new_tokens=max_new_tokens, workers=vllm_workers,
                    base_url=vllm_base_url, timeout_s=_vllm_timeout_s(max_new_tokens),
                )
            else:
                raise RuntimeError(f"Unsupported teacher type: {teacher_type}")
            elapsed = time.time() - t0
            generated_examples += len(batch_prompts)
            total_gen_seconds += elapsed
        except Exception as e:
            logger.debug(f"Batch generation failed at idx {idx - len(batch_lines)}: {e}")
            skipped_failed += len(batch_prompts)
            pbar.update(len(batch_lines))
            continue

        per_example_time = round(elapsed / max(1, len(batch_prompts)), 2)

        batch_state: list[dict | None] = []
        for meta, candidates in zip(metas, batch_results):
            theorem_name = meta["theorem_name"]
            entry_uuid = meta.get("uuid", "")

            if not candidates:
                skipped_failed += 1
                if cache:
                    cache.add(_make_failed_trace(meta, theorem_name, entry_uuid,
                                                 teacher_model_name, per_example_time))
                batch_state.append(None)
                continue

            if quality_check_backend == "pantograph":
                verified_candidates = []
                for cand in candidates:
                    formal_proof = (cand.get("formal_proof") or "").strip()
                    cand_cot = (cand.get("chain_of_thought") or "").strip()
                    if formal_proof:
                        v = verifier.verify_formal_proof(formal_code=formal_proof, timeout=verify_timeout)
                        total_verify_seconds += float(v.get("elapsed", 0.0))
                    else:
                        v = {"pass1": False, "valid": False, "lean_error_type": "no_formal_proof",
                             "output": (cand.get("full_output") or "")[:800], "elapsed": 0.0}
                    cand2 = dict(cand)
                    cand2["verify"] = v
                    cand2["high_quality"] = bool(v.get("pass1", False)) and (bool(cand_cot) or not require_cot)
                    verified_candidates.append(cand2)

                initial_usage = verified_candidates[0].get("openrouter_usage", {}) if verified_candidates else {}
                if initial_usage:
                    usage_totals = sum_usage_dicts([usage_totals, initial_usage])

                candidates = verified_candidates
                verified_examples += 1
                passing = [c for c in candidates if c.get("high_quality", False)]
                if passing:
                    selected = passing[0]
                    is_hq = True
                    verified_pass_examples += 1
                else:
                    selected = candidates[0]
                    is_hq = False
                    verified_failed_examples += 1
            else:
                selected = candidates[0]
                is_hq = bool(selected.get("high_quality", True))
                initial_usage = selected.get("openrouter_usage") or {}

            selected_verify = selected.get("verify") if isinstance(selected.get("verify"), dict) else {}
            batch_state.append({
                "meta": meta,
                "candidates": candidates,
                "selected": selected,
                "is_hq": is_hq,
                "verify": selected_verify,
                "initial_usage": initial_usage,
                "repair_usage": {},
                "repair_attempted": False,
                "repair_replaced": False,
                "first_attempt_cot": (selected.get("chain_of_thought") or ""),
                "initial_verify_time": float((selected_verify or {}).get("elapsed", 0.0)),
                "repair_gen_time": 0.0,
                "repair_verify_time": 0.0,
            })

        # ── Phase 2: batch-repair failed slots ────────────────────────────────
        if enable_repair and quality_check_backend == "pantograph":
            repair_slots = [(i, s) for i, s in enumerate(batch_state)
                            if s is not None and not s["is_hq"]]
            if repair_slots:
                repair_prompts = [
                    build_repair_prompt(
                        original_user_prompt=s["meta"].get("teacher_user_prompt", ""),
                        first_formal_proof=(s["selected"].get("formal_proof") or ""),
                        lean_error_output=s["verify"].get("output", "") if isinstance(s["verify"], dict) else "",
                    )
                    for _, s in repair_slots
                ]
                for _, s in repair_slots:
                    s["repair_attempted"] = True
                    repair_attempted_examples += 1

                try:
                    t_repair = time.time()
                    if teacher_type == "local":
                        repair_results = generate_local_batch(
                            tokenizer, model, prompts=repair_prompts,
                            num_samples=1, max_new_tokens=max_new_tokens,
                        )
                    elif teacher_type == "openrouter":
                        repair_results = generate_openrouter_batch(
                            api_key=openrouter_api_key, model_id=openrouter_model,
                            prompts=repair_prompts, num_samples=1,
                            max_new_tokens=max_new_tokens, workers=openrouter_workers,
                        )
                    elif teacher_type == "claude_cli":
                        repair_results = generate_claude_cli_batch(
                            model_id=claude_cli_model, prompts=repair_prompts,
                            num_samples=1, workers=claude_cli_workers,
                            effort=claude_cli_effort, system_suffix=claude_cli_system_suffix,
                        )
                    elif teacher_type == "vllm_endpoint":
                        repair_results = generate_openrouter_batch(
                            api_key="EMPTY", model_id=vllm_model,
                            prompts=repair_prompts, num_samples=1,
                            max_new_tokens=max_new_tokens, workers=vllm_workers,
                            base_url=vllm_base_url, timeout_s=_vllm_timeout_s(max_new_tokens),
                        )
                    else:
                        repair_results = [[] for _ in repair_prompts]
                    repair_elapsed = time.time() - t_repair
                    total_gen_seconds += repair_elapsed
                    repair_gen_per = round(repair_elapsed / max(1, len(repair_slots)), 2)
                except Exception as e:
                    logger.debug(f"Batch repair generation failed: {e}")
                    repair_results = [[] for _ in repair_prompts]
                    repair_gen_per = 0.0

                for (_, s), repair_cands in zip(repair_slots, repair_results):
                    s["repair_gen_time"] = repair_gen_per
                    if not repair_cands:
                        continue
                    r_cand = repair_cands[0]
                    r_usage = r_cand.get("openrouter_usage") or {}
                    if r_usage:
                        s["repair_usage"] = r_usage
                        usage_totals = sum_usage_dicts([usage_totals, r_usage])
                    r_proof = (r_cand.get("formal_proof") or "").strip()
                    if r_proof:
                        r_verify = verifier.verify_formal_proof(formal_code=r_proof, timeout=verify_timeout)
                        total_verify_seconds += float(r_verify.get("elapsed", 0.0))
                    else:
                        r_verify = {"pass1": False, "valid": False, "lean_error_type": "no_formal_proof",
                                    "output": (r_cand.get("full_output") or "")[:800], "elapsed": 0.0}
                    s["repair_verify_time"] = float(r_verify.get("elapsed", 0.0))

                    if r_verify.get("pass1", False):
                        r_cot = (r_cand.get("chain_of_thought") or "").strip()
                        if not require_cot or r_cot:
                            repair_success_examples += 1
                            verified_pass_examples += 1
                            if verified_failed_examples > 0:
                                verified_failed_examples -= 1
                            s["selected"] = r_cand
                            s["verify"] = r_verify
                            s["is_hq"] = True
                            s["repair_replaced"] = True

        # ── Phase 3: build and cache traces ───────────────────────────────────
        for s in batch_state:
            if s is None:
                continue

            meta = s["meta"]
            selected = s["selected"]
            is_hq = s["is_hq"]
            verify = s["verify"]
            repair_attempted = s["repair_attempted"]
            first_cot = s["first_attempt_cot"]

            initial_verify_time = round(float(s.get("initial_verify_time", 0.0)), 2)
            repair_gen_time = round(float(s.get("repair_gen_time", 0.0)), 2)
            repair_verify_time = round(float(s.get("repair_verify_time", 0.0)), 2)
            total_time = round(per_example_time + initial_verify_time + repair_gen_time + repair_verify_time, 2)

            initial_usage = s.get("initial_usage") or {}
            repair_usage = s.get("repair_usage") or {}
            selected_usage = sum_usage_dicts([initial_usage, repair_usage]) if repair_usage else initial_usage

            # Preserve first-attempt CoT even when repair succeeds.
            if require_cot and not (first_cot or "").strip() and is_hq:
                selected_cot = (selected.get("chain_of_thought") or "")
            else:
                selected_cot = first_cot
            if (selected_cot or "").strip():
                cot_present_examples += 1

            # Authoritative gate. Recomputed here rather than trusted from the
            # phase-1/phase-2 bookkeeping so that no code path can promote a
            # record that is not a usable (NL -> theorem + proof) training pair.
            hq_ok, hq_reason = validate_training_pair(
                formal_proof=(selected.get("formal_proof") or ""),
                chain_of_thought=selected_cot,
                informal_theorem=meta.get("informal_theorem", "") or meta.get("informal_pair", ""),
                verify=verify,
                require_cot=require_cot,
            )
            if is_hq and not hq_ok:
                logger.warning(
                    f"  {meta['theorem_name']}: dropped from high-quality set "
                    f"({hq_reason}) despite upstream accept"
                )
                hq_gate_rejections[hq_reason] += 1
            is_hq = hq_ok

            selected_full_output = (selected.get("full_output") or "")
            is_api_failure = (
                not selected_full_output
                and int((selected_usage or {}).get("completion_tokens") or 0) == 0
            )

            trace = {
                "theorem_name": meta["theorem_name"],
                "uuid": meta.get("uuid", ""),
                "gold_standard_formal_theorem": meta.get("gold_standard_formal_theorem", ""),
                "gold_standard_formal_proof": meta.get("gold_standard_formal_proof", ""),
                "informal_theorem": meta.get("informal_theorem", ""),
                "informal_proof": meta.get("informal_proof", ""),
                "informal_pair": meta.get("informal_pair", ""),
                "teacher_model": teacher_model_name,
                "teacher_input": {
                    "system_prompt": TEACHER_SYSTEM_PROMPT,
                    "user_prompt": meta.get("teacher_user_prompt", ""),
                },
                "teacher_output": {
                    "formal_statement": (selected.get("formal_statement") or ""),
                    "formal_proof": (selected.get("formal_proof") or ""),
                    "formal_pair": (selected.get("formal_pair") or ""),
                    "chain_of_thought": selected_cot,
                    "elapsed_time": per_example_time,
                    "raw_output": selected_full_output,
                },
                "teacher_typecheck": {
                    "pass1": bool(verify.get("pass1", False)),
                    "valid": bool(verify.get("valid", False)),
                    "lean_error_type": verify.get("lean_error_type", "other"),
                    "output": verify.get("output", ""),
                    "elapsed_time": float(verify.get("elapsed", 0.0) or 0.0),
                },
                "openrouter_usage": selected_usage,
                "gen_time": per_example_time,
                "verify_time": initial_verify_time,
                "repair_gen_time": repair_gen_time,
                "repair_verify_time": repair_verify_time,
                "total_time": total_time,
                "repair_attempted": repair_attempted,
                # True only when the repair candidate actually replaced the
                # selection. Previously `repair_attempted and is_hq`, which also
                # read False for a first attempt that compiled but lacked a CoT
                # block, contradicting the teacher_typecheck stored beside it.
                "repair_success": bool(s.get("repair_replaced", False)),
                # Persist the pipeline's own quality verdict. Downstream consumers
                # (cache.merge_shards) previously looked for a "high_quality" key
                # that was never written and silently fell back to pass1 alone,
                # so CoT-less proofs leaked into the high-quality split.
                "cot_present": bool((selected_cot or "").strip()),
                "is_high_quality": bool(is_hq),
                "hq_reject_reason": hq_reason,
                "require_cot": bool(require_cot),
            }

            logger.debug(
                f"  {meta['theorem_name']}: gen={per_example_time:.1f}s "
                f"ver={initial_verify_time:.1f}s rep={repair_gen_time + repair_verify_time:.1f}s "
                f"total={total_time:.1f}s hq={is_hq}"
            )

            # Don't cache zero-token API failures (e.g. exhausted 429 retries).
            if cache and not is_api_failure:
                cache.add(trace)
            elif is_api_failure:
                skipped_failed += 1

            if is_hq:
                traces.append(trace)
            elif not is_api_failure:
                skipped_low_quality += 1

        pbar.update(len(batch_lines))
        _last_ver = _last_rep_gen = _last_rep_ver = 0.0
        for _s in reversed(batch_state):
            if _s is not None:
                _last_ver = _s.get("initial_verify_time", 0.0)
                _last_rep_gen = _s.get("repair_gen_time", 0.0)
                _last_rep_ver = _s.get("repair_verify_time", 0.0)
                break
        pbar.set_postfix({
            "good": len(traces), "cached": skipped_cached, "lowq": skipped_low_quality,
            "gen": f"{elapsed:.0f}s", "ver": f"{_last_ver:.0f}s",
            "rep": f"{_last_rep_gen + _last_rep_ver:.0f}s",
            "tot": f"{elapsed + _last_ver + _last_rep_gen + _last_rep_ver:.0f}s",
        })

    total_examples = len(lines)
    usable_examples = max(0, total_examples - skipped_no_state)
    run_seconds = time.time() - started_at

    metrics = {
        "input_examples": total_examples,
        "usable_examples": usable_examples,
        "generated_examples": generated_examples,
        "high_quality_examples": len(traces),
        "cached_examples": skipped_cached,
        "failed_examples": skipped_failed,
        "low_quality_examples": skipped_low_quality,
        "no_state_examples": skipped_no_state,
        "high_quality_rate_overall": round(len(traces) / max(1, total_examples), 6),
        "high_quality_rate_generated": round(len(traces) / max(1, generated_examples), 6),
        "cache_hit_rate": round(skipped_cached / max(1, usable_examples), 6),
        "failure_rate_generated": round(skipped_failed / max(1, generated_examples), 6),
        "low_quality_rate_generated": round(skipped_low_quality / max(1, generated_examples), 6),
        "generation_seconds": round(total_gen_seconds, 3),
        "avg_gen_seconds": round(total_gen_seconds / max(1, generated_examples), 3),
        "verification_seconds": round(total_verify_seconds, 3),
        "avg_verify_seconds": round(total_verify_seconds / max(1, verified_examples), 3),
        "verified_examples": verified_examples,
        "verified_pass_examples": verified_pass_examples,
        "verified_failed_examples": verified_failed_examples,
        "repair_enabled": bool(enable_repair),
        "require_cot": bool(require_cot),
        "repair_attempted_examples": repair_attempted_examples,
        "repair_success_examples": repair_success_examples,
        "repair_success_rate": round(repair_success_examples / max(1, repair_attempted_examples), 6),
        "cot_present_examples": cot_present_examples,
        "cot_present_rate": round(cot_present_examples / max(1, generated_examples), 6),
        # Per-reason tally of records the training-pair gate rejected after an
        # upstream accept. Run-level, not per-trace: it was originally written
        # into the trace dict, which stamped a snapshot of the whole run's
        # running counter onto every cached row (meaningless per row, and the
        # diagnostic never reached distill_metrics.json where it belongs).
        "hq_gate_rejections": dict(hq_gate_rejections),
        "verification_backend": quality_check_backend,
        "run_seconds": round(run_seconds, 3),
        "throughput_examples_per_sec": round(generated_examples / max(1e-9, total_gen_seconds), 6),
        "openrouter_usage": {k: round(v, 8) if isinstance(v, float) else v
                             for k, v in usage_totals.items()},
    }

    logger.info(
        f"  {domain}: {len(traces)} high-quality traces "
        f"(cached={skipped_cached}, failed={skipped_failed}, "
        f"low_quality={skipped_low_quality}, no_state={skipped_no_state})"
    )
    logger.info(
        f"  {domain} metrics: HQ/generated={metrics['high_quality_rate_generated']:.3f}, "
        f"HQ/total={metrics['high_quality_rate_overall']:.3f}, "
        f"cache_hit={metrics['cache_hit_rate']:.3f}, "
        f"throughput={metrics['throughput_examples_per_sec']:.3f} ex/s"
    )
    logger.info(
        f"  {domain} timing: avg_gen={metrics['avg_gen_seconds']:.1f}s, "
        f"avg_verify={metrics['avg_verify_seconds']:.1f}s"
    )
    if usage_totals["total_tokens"] > 0 or usage_totals["cost"] > 0:
        logger.info(
            f"  {domain} OpenRouter usage: "
            f"prompt={usage_totals['prompt_tokens']}, "
            f"completion={usage_totals['completion_tokens']}, "
            f"total={usage_totals['total_tokens']}, "
            f"cost={usage_totals['cost']:.8f}, "
            f"upstream_cost={usage_totals['upstream_inference_cost']:.8f}"
        )
    return traces, metrics


def _make_failed_trace(
    meta: dict, theorem_name: str, entry_uuid: str,
    teacher_model_name: str, per_example_time: float,
) -> dict:
    return {
        "theorem_name": theorem_name,
        "uuid": entry_uuid,
        "gold_standard_formal_theorem": meta.get("gold_standard_formal_theorem", ""),
        "gold_standard_formal_proof": meta.get("gold_standard_formal_proof", ""),
        "informal_theorem": meta.get("informal_theorem", ""),
        "informal_proof": meta.get("informal_proof", ""),
        "informal_pair": meta.get("informal_pair", ""),
        "teacher_model": teacher_model_name,
        "teacher_input": {
            "system_prompt": TEACHER_SYSTEM_PROMPT,
            "user_prompt": meta.get("teacher_user_prompt", ""),
        },
        "teacher_output": {
            "formal_statement": "", "formal_proof": "", "formal_pair": "",
            "chain_of_thought": "", "elapsed_time": per_example_time, "raw_output": "",
        },
        "teacher_typecheck": {
            "pass1": False, "valid": False, "lean_error_type": "no_candidates",
            "output": "", "elapsed_time": 0.0,
        },
        "openrouter_usage": {},
        "gen_time": per_example_time,
    }
