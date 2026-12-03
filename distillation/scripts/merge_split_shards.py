#!/usr/bin/env python3
"""Merge teacher_cache_shard_*.jsonl files and split output by source dataset.

Produces per-dataset subdirectories mirroring the input source directory:
    traces/<domain>/train_algebraic_structures/teacher_traces.jsonl
    traces/<domain>/train_algebraic_structures/teacher_traces_all.jsonl
    traces/<domain>/train_foundations_logic/teacher_traces.jsonl
    ...

Usage (directory input):
    python merge_split_shards.py \\
        --input-dir data/locobench/train/ \\
        --traces-dir traces/<teacher>/

Usage via distill_teacher.py (equivalent):
    python distill_teacher.py \\
        --merge-split \\
        --input-file data/locobench/train/ \\
        --output-domain goedel_prover_v2_32b
"""

import argparse
import sys
from pathlib import Path

import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent))
_sys.path.insert(0, str(Path(__file__).resolve().parent / "utils"))

from loguru import logger
from utils.distill_core import merge_shards_split

logger.remove()
logger.add(sys.stderr, level="INFO")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge shard caches and split output by source dataset."
    )
    parser.add_argument(
        "--input-dir",
        required=True,
        help="Source dataset directory (e.g. .../datasets_training/LoCoLib/). "
             "All .jsonl files found here determine the output subdirectory names.",
    )
    parser.add_argument(
        "--traces-dir",
        required=True,
        help="Directory containing the teacher_cache_shard_*.jsonl files to merge "
             "(e.g. traces/<teacher>/).",
    )
    parser.add_argument(
        "--no-skip-existing",
        action="store_true",
        help="Overwrite output subdirectories that already contain teacher_traces_all.jsonl. "
             "By default, existing subdirectories are skipped to preserve dedicated single-file runs.",
    )
    args = parser.parse_args()

    input_path = Path(args.input_dir).resolve()
    traces_path = Path(args.traces_dir).resolve()

    if not input_path.is_dir():
        parser.error(f"--input-dir is not a directory: {input_path}")
    if not traces_path.is_dir():
        parser.error(f"--traces-dir is not a directory: {traces_path}")

    source_files = sorted(
        p for p in input_path.rglob("*")
        if p.is_file() and p.suffix.lower() in (".jsonl", ".csv")
    )
    if not source_files:
        parser.error(f"No .jsonl/.csv files found under {input_path}")

    logger.info(f"Input directory: {input_path}")
    logger.info(f"Traces directory: {traces_path}")
    logger.info(f"Source files: {[p.name for p in source_files]}")
    logger.info(f"Skip existing: {not args.no_skip_existing}")

    results = merge_shards_split(
        source_files=source_files,
        cache_dir=traces_path,
        skip_existing=not args.no_skip_existing,
    )

    total_hq = sum(results.values())
    logger.info(f"\nMerge-split complete: {total_hq} total high-quality entries")
    for stem, n in results.items():
        logger.info(f"  {stem}: {n} HQ entries")


if __name__ == "__main__":
    main()
