#!/usr/bin/env python3
"""Generate teacher theorem-proof traces via distillation.

Supported teachers:
    --teacher local          Local HF model via --local-model-id
    --teacher openrouter     OpenRouter chat API
    --teacher claude_cli     Local `claude` CLI, subscription-authenticated (no API key)
"""

import argparse
import os
from datetime import datetime, timezone
from pathlib import Path
import sys
import time

from loguru import logger

logger.remove()
logger.add(sys.stderr, level="INFO")

from utils.external_input import collect_external_input_lines
from utils.constants import (
    CLAUDE_CLI_EFFORT_LEVELS,
    DEFAULT_CLAUDE_CLI_EFFORT,
    DEFAULT_CLAUDE_CLI_MODEL,
    DEFAULT_LOCAL_MODEL,
    DEFAULT_OPENROUTER_MODEL,
    OPENROUTER_MODEL_PRESETS,
)
from utils.verifier import PantographVerifier, pantograph_toolchain
from utils.cache import (
    TraceCache,
    cache_path_for_shard,
    compute_mirror_cache_dir,
    merge_shards,
    slice_lines_for_shard,
    write_distill_metrics,
)
from utils.prompts import load_few_shot_examples
from utils.generators import get_claude_cli_account_status, load_local_teacher
from utils.config import cfg_int, load_shell_config, resolve_openrouter_api_key
from utils.pipeline import (
    TeeStream,
    combine_baseline_with_new_traces,
    distill_from_lines,
    filter_failed_from_baseline,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRACES_DIR = Path((PROJECT_ROOT / "traces")).resolve()
# Two concurrent distillation processes pointed at the SAME mathlib4_dir each
# start their own persistent Pantograph server subprocess with cwd=project_path
# -- confirmed 2026-08-28 that running two such servers against the identical
# directory crashes the second one on its very first real check_compile call
# ("Cannot decode Json object from: <empty>", surviving 0 restarts), while a
# single instance against that same directory runs for 1000s of calls without
# issue. Root cause not fully isolated (likely Lake-level build-state/locking
# under .lake/), but the fix is simple: give concurrent runs independent
# directories via this override rather than share one.
MATHLIB4_DIR = Path(os.environ.get("LEANDISTILL_MATHLIB4_DIR", str(PROJECT_ROOT / "repos" / "mathlib4")))
SUPPORTED_TEACHERS = ["local", "openrouter", "claude_cli", "vllm_endpoint"]


def _detect_default_device() -> str:
    """CUDA/MPS/CPU default for --device. torch is only needed by the local teacher,
    so it's imported lazily here to keep non-local teachers usable without it."""
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _base_metrics(args) -> dict:
    return {
        "teacher": args.teacher,
        "device": args.device,
        "max_new_tokens": args.max_new_tokens,
        "num_samples": args.num_samples,
        "batch_size": args.batch_size,
        "quality_check_backend": args.quality_check_backend,
        "verify_timeout": args.verify_timeout,
        "openrouter_model": args.openrouter_model if args.teacher == "openrouter" else None,
        "openrouter_workers": args.openrouter_workers if args.teacher == "openrouter" else None,
        "repair_enabled": args.enable_repair,
        "require_cot": args.require_cot,
        "local_model_id": args.local_model_id if args.teacher == "local" else None,
        "claude_cli_model": args.claude_cli_model if args.teacher == "claude_cli" else None,
        "claude_cli_workers": args.claude_cli_workers if args.teacher == "claude_cli" else None,
        "claude_cli_effort": args.claude_cli_effort if args.teacher == "claude_cli" else None,
        "claude_cli_fewshot_in_system": args.claude_cli_fewshot_in_system if args.teacher == "claude_cli" else None,
        "vllm_base_url": args.vllm_base_url if args.teacher == "vllm_endpoint" else None,
        "vllm_model": args.vllm_model if args.teacher == "vllm_endpoint" else None,
        "vllm_workers": args.vllm_workers if args.teacher == "vllm_endpoint" else None,
        "few_shot_enabled": bool(args.few_shot_examples),
        "few_shot_file": args.few_shot_file,
        "few_shot_max_examples": args.few_shot_max_examples,
        "shard": args.shard,
        "num_shards": args.num_shards,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


def _distill(args, domain, all_lines, cache_dir, verifier, tokenizer, model,
             extra_metrics, output_stem=None) -> int:
    """Set up cache, run distillation, write metrics, and merge shards."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_path_for_shard(cache_dir, args.shard)
    cache = TraceCache(cache_path)

    log_path = cache_dir / (
        f"distill_shard{args.shard}.log" if args.shard is not None else "distill.log"
    )
    log_fh = open(log_path, "a")
    log_sink_id = logger.add(
        log_fh, level="INFO",
        format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level:<8} | {message}",
    )
    tqdm_tee = TeeStream(log_fh)
    logger.info(f"  Cache dir: {cache_dir}")
    logger.info(f"  Log file:  {log_path}")

    use_lines, shard_bounds = slice_lines_for_shard(all_lines, args.shard, args.num_shards)
    if shard_bounds is not None:
        start, end, n = shard_bounds
        logger.info(f"  Shard {args.shard}: [{start}:{end}] ({len(use_lines)} of {n})")

    traces, metrics = distill_from_lines(
        domain=domain, lines=use_lines, tokenizer=tokenizer, model=model,
        teacher_type=args.teacher, num_samples=args.num_samples,
        max_new_tokens=args.max_new_tokens, batch_size=args.batch_size,
        quality_check_backend=args.quality_check_backend, verify_timeout=args.verify_timeout,
        openrouter_api_key=args.openrouter_api_key, openrouter_model=args.openrouter_model,
        openrouter_workers=args.openrouter_workers, enable_repair=args.enable_repair,
        require_cot=args.require_cot, local_model_id=args.local_model_id,
        cache=cache, verifier=verifier, few_shot_examples=args.few_shot_examples,
        tqdm_file=tqdm_tee,
        claude_cli_model=args.claude_cli_model, claude_cli_workers=args.claude_cli_workers,
        claude_cli_effort=args.claude_cli_effort,
        claude_cli_system_suffix=args.claude_cli_system_suffix,
        vllm_base_url=args.vllm_base_url, vllm_model=args.vllm_model,
        vllm_workers=args.vllm_workers,
    )

    metrics.update({**_base_metrics(args), **extra_metrics})
    write_distill_metrics(cache_dir, args.shard, metrics)
    cache.close()
    logger.remove(log_sink_id)
    log_fh.close()

    if args.shard is not None:
        logger.info(f"  Shard {args.shard}: {len(traces)} HQ traces → {cache_path}")
        return len(traces)
    return merge_shards(TRACES_DIR, domain, cache_dir=cache_dir, output_stem=output_stem)


def main():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=str, default=str(PROJECT_ROOT / "CONFIG.conf"))
    pre_args, remaining = pre.parse_known_args()
    config_path = Path(pre_args.config).resolve()
    cfg = load_shell_config(config_path)

    default_teacher = cfg.get("TEACHER", "local")
    if default_teacher not in SUPPORTED_TEACHERS:
        default_teacher = "local"

    parser = argparse.ArgumentParser(description="Generate teacher theorem-proof traces")
    parser.add_argument("--config", type=str, default=str(config_path))

    # Input
    parser.add_argument("--input-file", type=str, default=None,
        help="Source JSONL/CSV file or directory of files")
    parser.add_argument("--input-glob", type=str, default=None,
        help="Shell glob matching source files (alternative to --input-file)")
    parser.add_argument("--input-format", choices=["auto", "jsonl", "csv"], default="auto")
    parser.add_argument("--baseline-file", type=str, default=None,
        help="Path to a prior teacher_traces_all.jsonl; re-runs teacher on pass1=False entries and writes a combined output")
    parser.add_argument("--combine-output", type=str, default=None,
        help="Output path for --baseline-file combined file (default: <baseline-dir>/teacher_traces_combined.jsonl)")
    parser.add_argument("--output-domain", type=str, default="external",
        help="Subdirectory name under traces/ for cache output")
    parser.add_argument("--max-examples", type=int, default=None)

    # Teacher
    parser.add_argument("--teacher", choices=SUPPORTED_TEACHERS, default=default_teacher)
    parser.add_argument("--local-model-id", type=str, default=cfg.get("LOCAL_MODEL_ID", DEFAULT_LOCAL_MODEL),
        help="HF model ID for --teacher local (e.g. AI-MO/Kimina-Prover-Distill-8B, deepseek-ai/DeepSeek-Prover-V2-7B, Goedel-LM/Goedel-Prover-V2-32B)")
    parser.add_argument("--openrouter-model", type=str, default=cfg.get("MODEL_ID", DEFAULT_OPENROUTER_MODEL))
    parser.add_argument("--openrouter-model-preset", type=str,
        choices=sorted(OPENROUTER_MODEL_PRESETS.keys()), default=None,
        help=f"Named preset: {', '.join(sorted(OPENROUTER_MODEL_PRESETS.keys()))}")
    parser.add_argument("--openrouter-api-key", type=str, default=None)
    parser.add_argument("--openrouter-token-path", type=str,
        default=cfg.get("OPENROUTER_TOKEN_PATH", "../.openai_token"))
    parser.add_argument("--openrouter-workers", type=int,
        default=cfg_int(cfg, "OPENROUTER_WORKERS", 1))
    parser.add_argument("--vllm-base-url", type=str, default=cfg.get("VLLM_BASE_URL", ""),
        help="OpenAI-compatible base URL for --teacher vllm_endpoint, e.g. "
             "http://localhost:8891/v1 (a self-hosted vLLM server, no API key needed)")
    parser.add_argument("--vllm-model", type=str, default=cfg.get("VLLM_MODEL_ID", ""),
        help="Model id to send in the request for --teacher vllm_endpoint "
             "(must match --served-model-name on the vLLM server)")
    parser.add_argument("--vllm-workers", type=int,
        default=cfg_int(cfg, "VLLM_WORKERS", 1),
        help="Parallel request workers for --teacher vllm_endpoint (the server's own "
             "continuous batching handles concurrency; this just controls how many "
             "in-flight requests this process sends at once)")
    parser.add_argument("--claude-cli-model", type=str,
        default=cfg.get("CLAUDE_CLI_MODEL", DEFAULT_CLAUDE_CLI_MODEL),
        help="Model alias/name for --teacher claude_cli (e.g. opus, sonnet, or a full model id). "
             "Runs the local `claude` CLI in print mode, authenticated via your Claude "
             "subscription (Max/Pro) instead of a billed API key.")
    parser.add_argument("--claude-cli-effort", type=str,
        choices=CLAUDE_CLI_EFFORT_LEVELS,
        default=(cfg.get("CLAUDE_CLI_EFFORT") or DEFAULT_CLAUDE_CLI_EFFORT),
        help="Reasoning effort for --teacher claude_cli. Default 'default' leaves the flag "
             "off entirely, matching how the existing claude_opus traces were generated. "
             "'low' is ~8x cheaper (the CLI default spends ~95%% of output tokens on invisible "
             "thinking) but changes generation behaviour — don't mix it into an existing run.")
    parser.add_argument("--claude-cli-fewshot-in-system", action="store_true",
        help="claude_cli only: send few-shot examples in the system prompt instead of "
             "inside each user message. Identical content, but it becomes a stable cache "
             "prefix reusable across different problems (~4.5k cached tokens/call saved) "
             "instead of a fresh cache write every call. Changes prompt structure, so "
             "don't mix runs with and without it in one evaluation.")
    parser.add_argument("--claude-cli-workers", type=int,
        default=cfg_int(cfg, "CLAUDE_CLI_WORKERS", 1),
        help="Parallel `claude` CLI subprocesses (claude_cli teacher only). "
             "Requires --batch-size >= this to actually run concurrently.")
    parser.add_argument("--claude-cli-expect-email", type=str, default=None,
        help="If set, abort before generating unless `claude auth status` reports this email "
             "(claude_cli teacher only) — a safety check for the right account on shared machines.")
    parser.add_argument("--load-in-4bit", action="store_true",
        help="Load local model in 4-bit NF4 quantization (~18GB for 32B models)")
    parser.add_argument("--device", default=_detect_default_device())

    # Generation
    parser.add_argument("--num-samples", type=int, default=cfg_int(cfg, "NUM_SAMPLES_K", 1))
    parser.add_argument("--max-new-tokens", type=int, default=cfg_int(cfg, "MAX_OUTPUT_TOKENS", 8192))
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--repair", action="store_true",
        help="Enable one-shot repair retry after failed verification")
    parser.add_argument("--few-shot-file", type=str, default=None)
    parser.add_argument("--few-shot-max-examples", type=int, default=3)

    # Verification
    parser.add_argument("--quality-check-backend", choices=["pantograph", "heuristic"],
        default="pantograph")
    parser.add_argument("--verify-timeout", type=int, default=120)
    parser.add_argument("--require-pantograph", action="store_true",
        help="Abort if the Pantograph server cannot start instead of falling back "
             "to a per-check lean subprocess (which is ~10x slower)")

    # Sharding
    parser.add_argument("--shard", type=int, default=None)
    parser.add_argument("--num-shards", type=int, default=None)
    parser.add_argument("--merge-shards", action="store_true",
        help="Skip generation; merge existing teacher_cache_shard_*.jsonl for this "
             "--input-file/--input-glob + --output-domain into consolidated trace files. "
             "Run after launching separate --shard/--num-shards processes in parallel.")

    args = parser.parse_args(remaining)
    args.config = str(config_path)
    args.enable_repair = bool(args.repair)
    args.require_cot = True

    if args.input_file and args.input_glob:
        parser.error("Use only one of --input-file or --input-glob")
    if (args.shard is not None) != (args.num_shards is not None):
        parser.error("--shard and --num-shards must be used together")
    if args.shard is not None and args.shard >= args.num_shards:
        parser.error(f"--shard ({args.shard}) must be < --num-shards ({args.num_shards})")
    if args.merge_shards and args.shard is not None:
        parser.error("--merge-shards runs after sharded processes finish; don't pass --shard/--num-shards with it")

    # ── Merge-only mode: consolidate shard caches from parallel runs, skip generation ──
    if args.merge_shards:
        if not (args.input_file or args.input_glob):
            parser.error("--merge-shards requires the same --input-file/--input-glob used for the sharded runs")
        domain = args.output_domain
        _, source_files = collect_external_input_lines(args.input_file, args.input_glob, args.input_format)
        cache_dir, output_stem = compute_mirror_cache_dir(source_files, TRACES_DIR, domain)
        total = merge_shards(TRACES_DIR, domain, cache_dir=cache_dir, output_stem=output_stem)
        logger.info(f"Merged shards for domain={domain}: {total} high-quality traces")
        return

    # Few-shot
    args.few_shot_examples = ""
    if args.few_shot_file:
        few_shot_path = Path(args.few_shot_file).expanduser().resolve()
        args.few_shot_file = str(few_shot_path)
        args.few_shot_examples = load_few_shot_examples(few_shot_path, max_examples=max(0, args.few_shot_max_examples))

    # Relocate few-shot into the system prompt (stable, cacheable across problems).
    args.claude_cli_system_suffix = ""
    if args.teacher == "claude_cli" and args.claude_cli_fewshot_in_system and args.few_shot_examples:
        args.claude_cli_system_suffix = args.few_shot_examples
        args.few_shot_examples = ""

    # OpenRouter model resolution (CLI > config preset > explicit model)
    openrouter_model_explicit = "--openrouter-model" in remaining
    openrouter_preset_explicit = "--openrouter-model-preset" in remaining
    if not openrouter_preset_explicit:
        cfg_preset = (cfg.get("MODEL_PRESET") or "").strip()
        if cfg_preset and cfg_preset in OPENROUTER_MODEL_PRESETS:
            args.openrouter_model_preset = cfg_preset
        elif cfg_preset:
            logger.warning(f"Unknown MODEL_PRESET={cfg_preset!r} in config; valid: {sorted(OPENROUTER_MODEL_PRESETS.keys())}")
    if getattr(args, "openrouter_model_preset", None) and (openrouter_preset_explicit or not openrouter_model_explicit):
        args.openrouter_model = OPENROUTER_MODEL_PRESETS[args.openrouter_model_preset]

    if args.teacher == "openrouter":
        args.openrouter_workers = max(1, int(args.openrouter_workers))
        args.openrouter_api_key = resolve_openrouter_api_key(
            cli_key=args.openrouter_api_key, cfg=cfg,
            token_path=args.openrouter_token_path, config_path=config_path,
        )
        if not args.openrouter_api_key:
            parser.error(
                "OpenRouter API key not found. Set --openrouter-api-key, "
                "OPENROUTER_API_KEY env var, or OPENROUTER_API_KEY in CONFIG.conf."
            )

    if args.teacher == "vllm_endpoint":
        args.vllm_workers = max(1, int(args.vllm_workers))
        if not args.vllm_base_url:
            parser.error(
                "--teacher vllm_endpoint requires --vllm-base-url "
                "(or VLLM_BASE_URL in CONFIG.conf), e.g. http://localhost:8891/v1"
            )
        if not args.vllm_model:
            parser.error(
                "--teacher vllm_endpoint requires --vllm-model "
                "(or VLLM_MODEL_ID in CONFIG.conf) matching the server's --served-model-name"
            )

    if cfg:
        logger.info(f"Loaded config from {config_path}")

    shard_label = f" (shard {args.shard}/{args.num_shards})" if args.shard is not None else ""
    logger.info(f"Teacher: {args.teacher} | Device: {args.device}{shard_label}")
    logger.info(f"Max new tokens: {args.max_new_tokens} | Batch: {args.batch_size} | Repair: {args.enable_repair}")
    if args.few_shot_examples:
        logger.info(f"Few-shot: {args.few_shot_file} (max={args.few_shot_max_examples})")
    if args.teacher == "openrouter":
        logger.info(f"OpenRouter: {args.openrouter_model} | Workers: {args.openrouter_workers}")
    if args.teacher == "vllm_endpoint":
        logger.info(f"vLLM endpoint: {args.vllm_base_url} | model: {args.vllm_model} | Workers: {args.vllm_workers}")
    if args.teacher == "local":
        logger.info(f"Local model: {args.local_model_id}")
    if args.teacher == "claude_cli":
        logger.info(
            f"Claude CLI: {args.claude_cli_model} | Workers: {args.claude_cli_workers} "
            f"| Effort: {args.claude_cli_effort} | few-shot in system: {args.claude_cli_fewshot_in_system}"
        )
        account = get_claude_cli_account_status()
        if not account:
            parser.error(
                "`claude auth status` reports no logged-in session. "
                "Run `claude login` (or `claude setup-token` for headless use) first."
            )
        logger.info(
            f"Claude account: {account.get('email')} | org: {account.get('orgName')} | "
            f"plan: {account.get('subscriptionType')} | auth: {account.get('authMethod')}"
        )
        if args.claude_cli_expect_email and account.get("email") != args.claude_cli_expect_email:
            parser.error(
                f"Logged in as {account.get('email')!r}, expected {args.claude_cli_expect_email!r}. "
                "Run `claude login` to switch accounts, or drop --claude-cli-expect-email."
            )

    verifier = PantographVerifier(MATHLIB4_DIR)
    if args.quality_check_backend == "pantograph":
        try:
            t0 = time.perf_counter()
            verifier.ensure_server(timeout=args.verify_timeout)
            logger.info(
                f"Pantograph verification backend ready in {time.perf_counter() - t0:.1f}s "
                f"(Lean {pantograph_toolchain() or 'unknown'})"
            )
        except Exception as e:
            if args.require_pantograph:
                parser.error(f"Pantograph failed to start and --require-pantograph is set: {e}")
            logger.error(
                f"Pantograph failed to start: {e}\n"
                "Falling back to a lean subprocess per check — expect ~10x slower "
                "verification. Re-run with --require-pantograph to make this fatal."
            )

    tokenizer, model = (
        load_local_teacher(args.device, args.local_model_id, args.load_in_4bit)
        if args.teacher == "local" else (None, None)
    )

    domain = args.output_domain

    # ── Baseline mode ─────────────────────────────────────────────────────────
    if args.baseline_file:
        baseline_path = Path(args.baseline_file).resolve()
        logger.info(f"Baseline mode: {baseline_path.name} → domain={domain}{shard_label}")

        all_lines = filter_failed_from_baseline(baseline_path)
        if args.max_examples is not None:
            all_lines = all_lines[:args.max_examples]

        # Mirror cache path: strip leading model-name from baseline parent
        # e.g. traces/goedel_prover_v2_32b/LoCoLib/train_number_theory
        #    → traces/<domain>/LoCoLib/train_number_theory
        try:
            parts = baseline_path.parent.relative_to(TRACES_DIR).parts[1:]
            cache_dir = TRACES_DIR / domain / Path(*parts) if parts else TRACES_DIR / domain
        except ValueError:
            cache_dir = TRACES_DIR / domain

        total = _distill(args, domain, all_lines, cache_dir, verifier, tokenizer, model,
                         extra_metrics={"input_mode": "baseline", "baseline_file": str(baseline_path)})

        if args.shard is None:
            combine_out = (
                Path(args.combine_output).resolve() if args.combine_output
                else baseline_path.parent / "teacher_traces_combined.jsonl"
            )
            n = combine_baseline_with_new_traces(baseline_path, cache_dir / "teacher_traces_all.jsonl", combine_out)
            logger.info(f"Combined: {n} entries → {combine_out}")

        logger.info(f"Total HQ traces: {total}")
        return

    # ── External file/glob mode ───────────────────────────────────────────────
    if args.input_file or args.input_glob:
        source_desc = args.input_file or args.input_glob
        logger.info(f"Distilling {source_desc} → domain={domain}{shard_label}")

        all_lines, source_files = collect_external_input_lines(
            args.input_file, args.input_glob, args.input_format
        )
        logger.info(f"  Loaded {len(all_lines)} rows from {len(source_files)} source file(s)")
        if args.max_examples is not None:
            all_lines = all_lines[:args.max_examples]

        cache_dir, output_stem = compute_mirror_cache_dir(source_files, TRACES_DIR, domain)
        total = _distill(args, domain, all_lines, cache_dir, verifier, tokenizer, model,
                         extra_metrics={
                             "input_mode": "glob" if args.input_glob else "file",
                             "input_source": source_desc,
                             "source_files": [str(p) for p in source_files],
                             "source_file_count": len(source_files),
                         },
                         output_stem=output_stem)

        logger.info(f"Total HQ traces: {total}")
        return

    parser.error("Specify --input-file, --input-glob, or --baseline-file")


if __name__ == "__main__":
    main()
