#!/usr/bin/env python3
"""Plan parallel step1 shards for the opengauss (or any loop_calls) backend.

Splits the REMAINING (not-yet-done) work across N workers as contiguous,
1-based-inclusive global row ranges, respecting dataset boundaries (a shard
never spans two datasets). Reads each dataset's canonical "..._output.jsonl"
to find which rows are already done so finished datasets/rows are not re-queued.

Emits one shard per line on stdout, TAB-separated:

    <dataset_path>\t<start_row>\t<end_row>\t<remaining_in_shard>

The orchestrator (step1_run_inference_sharded.sh) consumes these lines. This
script only PLANS; it never launches anything or touches outputs.
"""

import argparse
import glob
import json
import os
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--eval_dir", required=True)
    p.add_argument("--dataset_dir", required=True)
    p.add_argument("--prefix", required=True,
                   help="Output file prefix (SAFE_MODEL_NAME), e.g. "
                        "'us-anthropic-claude-opus-4-7-opengauss-claude-code'.")
    p.add_argument("--method_tag", required=True)
    p.add_argument("--workers", type=int, required=True)
    return p.parse_args()


def remaining_rows(dataset_path: str, eval_dir: str, prefix: str,
                   method_tag: str) -> tuple[int, list[int]]:
    """Return (total_rows, list_of_1based_not_done_row_indices) for a dataset."""
    stem = Path(dataset_path).stem
    canonical = os.path.join(eval_dir, f"{prefix}-{method_tag}-{stem}_output.jsonl")
    if os.path.exists(canonical):
        src = canonical
        done_key = True
    else:
        src = dataset_path
        done_key = False
    not_done = []
    total = 0
    with open(src, encoding="utf-8") as f:
        for i, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            total += 1
            if done_key:
                row = json.loads(line)
                if row.get("INFERENCE_DONE") == "yes":
                    continue
            not_done.append(i)
    return total, not_done


def split_contiguous(indices: list[int], n_chunks: int) -> list[tuple[int, int]]:
    """Split a sorted list of row indices into <= n_chunks contiguous global
    ranges (start, end), balanced by count. Interior already-done rows inside a
    range are skipped cheaply at run time."""
    if not indices or n_chunks <= 0:
        return []
    n_chunks = min(n_chunks, len(indices))
    per = len(indices) / n_chunks
    ranges = []
    for c in range(n_chunks):
        lo = int(round(c * per))
        hi = int(round((c + 1) * per)) if c < n_chunks - 1 else len(indices)
        if hi <= lo:
            continue
        group = indices[lo:hi]
        ranges.append((group[0], group[-1]))
    return ranges


def main():
    a = parse_args()
    datasets = sorted(glob.glob(os.path.join(a.dataset_dir, "*.jsonl")))
    # Per-dataset remaining work.
    work = []  # (dataset_path, not_done_indices)
    for d in datasets:
        _, nd = remaining_rows(d, a.eval_dir, a.prefix, a.method_tag)
        if nd:
            work.append((d, nd))
    if not work:
        return  # nothing to do

    total_remaining = sum(len(nd) for _, nd in work)
    # Allocate workers to datasets proportionally to remaining rows, >=1 each.
    allocs = []
    for d, nd in work:
        share = len(nd) / total_remaining
        allocs.append(max(1, round(a.workers * share)))
    # Reconcile to exactly a.workers (or fewer if more datasets than workers).
    target = max(a.workers, len(work)) if a.workers >= len(work) else len(work)
    # Shrink/grow biggest datasets to hit a.workers when possible.
    while sum(allocs) > a.workers and a.workers >= len(work):
        i = max(range(len(allocs)), key=lambda k: allocs[k])
        if allocs[i] > 1:
            allocs[i] -= 1
        else:
            break
    while sum(allocs) < a.workers:
        i = max(range(len(work)), key=lambda k: len(work[k][1]) / allocs[k])
        allocs[i] += 1

    for (d, nd), k in zip(work, allocs):
        for (s, e) in split_contiguous(nd, k):
            rem = sum(1 for x in nd if s <= x <= e)
            print(f"{d}\t{s}\t{e}\t{rem}")


if __name__ == "__main__":
    main()
