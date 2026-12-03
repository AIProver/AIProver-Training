#!/usr/bin/env python3
"""Merge step1 per-shard output files back into the canonical _output.jsonl.

The sharded runner (step1_run_inference_sharded.sh) writes one file per worker:

    {prefix}-{method_tag}-{stem}_output-rows{S}to{E}.jsonl

Each shard holds a contiguous slice of one dataset, where the rows it owned were
(re)generated and rows outside its range carry whatever baseline it was seeded
with. This script reconstructs the full canonical file per dataset stem:

    {prefix}-{method_tag}-{stem}_output.jsonl

Merge rule (per global row index): take the row from the shard that OWNED that
index (its [S,E] range covers it) and is marked INFERENCE_DONE=="yes"; fall back
to the existing canonical row; fall back to any shard row that has it done; else
keep the canonical/baseline row. This never loses already-done work and lets a
re-run with different shard boundaries still merge cleanly.

A timestamped .bak of the canonical file is written before overwriting.
By default shards are NOT deleted (pass --cleanup to remove them after a
verified merge).
"""

import argparse
import glob
import json
import os
import re
import shutil
from datetime import datetime
from pathlib import Path

SHARD_RE = re.compile(r"^(?P<base>.+)_output-rows(?P<s>\d+)to(?P<e>\d+|end)\.jsonl$")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eval_dir", required=True)
    p.add_argument("--prefix", required=True, help="SAFE_MODEL_NAME prefix.")
    p.add_argument("--method_tag", required=True)
    p.add_argument("--dataset_dir", required=True,
                   help="Used to size the canonical file when it doesn't exist yet.")
    p.add_argument("--cleanup", action="store_true",
                   help="Delete shard files after a successful merge.")
    p.add_argument("--dry_run", action="store_true",
                   help="Report what would be merged; write nothing.")
    return p.parse_args()


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def is_done(row):
    return isinstance(row, dict) and row.get("INFERENCE_DONE") == "yes"


def n_samples(row):
    """How many sample slots actually hold text.

    INFERENCE_DONE now has a third value, "partial": a row whose API calls returned
    fewer non-empty completions than requested (~25% of individual completions come back
    empty under reasoning_effort=high). Treating only "yes" as progress would discard a
    shard's partial work at merge time and re-generate it from scratch.
    """
    if not isinstance(row, dict):
        return 0
    return sum(1 for k in range(1, 33)
               if (row.get(f"LLM_Output#{k}") or "").strip())


def merge_samples(base, incoming):
    """Fill base's EMPTY sample slots from incoming; never overwrite a filled one.

    Sample-wise so two shards (or a shard and a previous run) that each got different
    completions for the same row combine instead of one replacing the other.
    """
    out = dict(base)
    for k in range(1, 33):
        key = f"LLM_Output#{k}"
        if key in incoming and not (out.get(key) or "").strip():
            if (incoming.get(key) or "").strip():
                out[key] = incoming[key]
    filled = sum(1 for k in range(1, 33) if (out.get(f"LLM_Output#{k}") or "").strip())
    out["INFERENCE_SAMPLES"] = filled
    if incoming.get("INFERENCE_DONE") == "yes" or base.get("INFERENCE_DONE") == "yes":
        out["INFERENCE_DONE"] = "yes"
    elif filled:
        out["INFERENCE_DONE"] = "partial"
    return out


def main():
    a = parse_args()
    pat = os.path.join(a.eval_dir, f"{a.prefix}-{a.method_tag}-*_output-rows*.jsonl")
    shard_paths = sorted(glob.glob(pat))
    if not shard_paths:
        print(f"No shard files match {pat}")
        return

    # Group shards by dataset stem (the "base" before _output).
    by_stem = {}  # stem -> list[(s, e, path)]
    for sp in shard_paths:
        m = SHARD_RE.match(os.path.basename(sp))
        if not m:
            continue
        base = m.group("base")  # e.g. "{prefix}-{tag}-{stem}"
        stem = base[len(f"{a.prefix}-{a.method_tag}-"):]
        s = int(m.group("s"))
        e = m.group("e")
        e = (1 << 60) if e == "end" else int(e)
        by_stem.setdefault(stem, []).append((s, e, sp))

    for stem, shards in sorted(by_stem.items()):
        canonical = os.path.join(
            a.eval_dir, f"{a.prefix}-{a.method_tag}-{stem}_output.jsonl")
        # Baseline = existing canonical, else the raw dataset sized to N rows.
        if os.path.exists(canonical):
            base_rows = load_jsonl(canonical)
        else:
            ds = os.path.join(a.dataset_dir, f"{stem}.jsonl")
            base_rows = load_jsonl(ds) if os.path.exists(ds) else []
        n = len(base_rows)

        merged = list(base_rows)
        # Pre-count done in baseline.
        base_done = sum(is_done(r) for r in base_rows)

        # Apply each shard over the rows it owned (1-based inclusive global idx).
        applied = 0
        for (s, e, sp) in sorted(shards):
            rows = load_jsonl(sp)
            # The shard file is a contiguous slice starting at global row s.
            for offset, row in enumerate(rows):
                gidx = s + offset  # 1-based global row number
                if gidx < 1 or gidx > n:
                    continue
                # Only overwrite when the shard owned this row AND finished it,
                # and the current merged row isn't already done.
                cur = merged[gidx - 1]
                if is_done(cur):
                    continue                      # already complete; nothing to add
                if is_done(row):
                    merged[gidx - 1] = row        # shard finished it outright
                    applied += 1
                elif n_samples(row) > 0 and n_samples(row) > n_samples(cur):
                    # Partial progress: combine sample-wise rather than discard it.
                    merged[gidx - 1] = merge_samples(cur, row)
                    applied += 1

        merged_done = sum(is_done(r) for r in merged)
        print(f"[{stem}] rows={n} baseline_done={base_done} "
              f"shards={len(shards)} newly_filled={applied} -> done={merged_done}")

        if a.dry_run:
            continue

        if os.path.exists(canonical):
            ts = datetime.now().strftime("%Y%m%d-%H%M%S")
            bak = f"{canonical}.bak-{ts}"
            shutil.copy2(canonical, bak)
            print(f"  backed up canonical -> {os.path.basename(bak)}")

        tmp = canonical + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            for r in merged:
                f.write(json.dumps(r) + "\n")
        os.replace(tmp, canonical)
        print(f"  wrote {canonical}")

        if a.cleanup:
            for (_, _, sp) in shards:
                os.remove(sp)
            print(f"  removed {len(shards)} shard file(s)")


if __name__ == "__main__":
    main()
