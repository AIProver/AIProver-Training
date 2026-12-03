#!/usr/bin/env python3
"""Re-verify proofs from a broken distillation run.

Finds cache entries where verification failed due to a subprocess error
(wrong mathlib4 path), re-verifies the actual proof with the corrected
lean path, and updates teacher_traces_all.jsonl + teacher_traces.jsonl.

Usage:
    python scripts/reverify_broken.py \
        --cache-dir traces/gpt-5.3-codex_algebraic_structures
"""

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

from loguru import logger

logger.remove()
logger.add(sys.stderr, level="INFO", format="{time:HH:mm:ss} | {level} | {message}")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MATHLIB4_DIR = PROJECT_ROOT / "repos" / "mathlib4"

sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from utils.verifier import PantographVerifier


def _is_broken(entry: dict) -> bool:
    out = (entry.get("teacher_typecheck") or {}).get("output", "")
    return "No such file" in out or ("subprocess error" in out and "repos/mathlib4" in out)


def _trace_score(entry: dict) -> int:
    tc = entry.get("teacher_typecheck") or {}
    score = 2 if tc.get("pass1", False) else 0
    cot = (entry.get("teacher_output") or {}).get("chain_of_thought", "")
    if (cot or "").strip():
        score += 1
    return score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", required=True,
                        help="Directory containing teacher_cache.jsonl and teacher_traces_all.jsonl")
    parser.add_argument("--timeout", type=int, default=300,
                        help="Per-proof lean timeout in seconds (default 300)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Count candidates without verifying")
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir).resolve()
    cache_path = cache_dir / "teacher_cache.jsonl"
    all_path   = cache_dir / "teacher_traces_all.jsonl"
    hq_path    = cache_dir / "teacher_traces.jsonl"
    log_path   = cache_dir / "reverify.log"

    logger.add(log_path, level="INFO", format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}")
    logger.info(f"reverify_broken: cache_dir={cache_dir}")

    # ── Load current best entries ──────────────────────────────────────────────
    best: dict[tuple, dict] = {}
    with open(all_path) as f:
        for line in f:
            e = json.loads(line)
            key = (e.get("theorem_name", ""), e.get("uuid", ""))
            best[key] = e

    # ── Collect candidates from cache ─────────────────────────────────────────
    # For each currently-failing theorem, gather its broken-run proof(s).
    by_key: dict[tuple, list[dict]] = defaultdict(list)
    with open(cache_path) as f:
        for line in f:
            e = json.loads(line)
            if not _is_broken(e):
                continue
            fp = (e.get("teacher_output") or {}).get("formal_proof", "").strip()
            if not fp:
                continue
            key = (e.get("theorem_name", ""), e.get("uuid", ""))
            if not (best.get(key, {}).get("teacher_typecheck") or {}).get("pass1", False):
                by_key[key].append(e)

    total = sum(len(v) for v in by_key.values())
    logger.info(f"Candidates: {len(by_key)} theorems, {total} proof attempts")
    if args.dry_run:
        logger.info("Dry run — exiting")
        return

    # ── Set up verifier ───────────────────────────────────────────────────────
    verifier = PantographVerifier(MATHLIB4_DIR)
    try:
        verifier.ensure_server(timeout=60)
        logger.info("Pantograph ready")
    except Exception as e:
        logger.warning(f"Pantograph unavailable ({e}); using lean subprocess")

    # ── Verify each candidate ─────────────────────────────────────────────────
    rescued = 0
    done = 0
    t_start = time.time()

    for key, candidates in by_key.items():
        # Try each proof; stop at first pass
        for cand in candidates:
            fp = (cand.get("teacher_output") or {}).get("formal_proof", "").strip()
            result = verifier.verify_formal_proof(formal_code=fp, timeout=args.timeout)
            done += 1

            if result.get("pass1"):
                # Update the entry with correct verification result
                cand["teacher_typecheck"] = {
                    "pass1": True,
                    "valid": True,
                    "lean_error_type": "none",
                    "output": result.get("output", ""),
                    "elapsed_time": float(result.get("elapsed", 0.0)),
                }
                best[key] = cand
                rescued += 1
                logger.info(f"  RESCUED {key[0]} ({done}/{total}, elapsed={time.time()-t_start:.0f}s)")
                break
            else:
                # Update the real error so we don't re-check a broken entry again
                cand["teacher_typecheck"] = {
                    "pass1": False,
                    "valid": result.get("valid", False),
                    "lean_error_type": result.get("lean_error_type", "other"),
                    "output": result.get("output", ""),
                    "elapsed_time": float(result.get("elapsed", 0.0)),
                }

        elapsed = time.time() - t_start
        remaining = total - done
        rate = done / max(elapsed, 1)
        eta = remaining / rate if rate > 0 else 0
        if done % 50 == 0:
            logger.info(
                f"Progress: {done}/{total} | rescued={rescued} | "
                f"elapsed={elapsed/60:.1f}min | ETA={eta/60:.1f}min"
            )

    logger.info(f"Done: {rescued} rescued out of {len(by_key)} theorems re-tried")

    # ── Write updated output files ─────────────────────────────────────────────
    all_entries = list(best.values())
    all_path.rename(all_path.with_suffix(".jsonl.pre_reverify"))
    with open(all_path, "w") as f:
        for e in all_entries:
            f.write(json.dumps(e) + "\n")

    hq_entries = [e for e in all_entries
                  if (e.get("teacher_typecheck") or {}).get("pass1", False)
                  and (e.get("teacher_output") or {}).get("chain_of_thought", "").strip()]
    hq_path.rename(hq_path.with_suffix(".jsonl.pre_reverify"))
    with open(hq_path, "w") as f:
        for e in hq_entries:
            f.write(json.dumps(e) + "\n")

    pass1_total = sum(1 for e in all_entries
                      if (e.get("teacher_typecheck") or {}).get("pass1", False))
    logger.info(f"teacher_traces_all.jsonl: {len(all_entries)} entries, {pass1_total} pass1=True")
    logger.info(f"teacher_traces.jsonl (HQ+CoT): {len(hq_entries)} entries")
    logger.info(f"Backups: *.jsonl.pre_reverify")


if __name__ == "__main__":
    main()
