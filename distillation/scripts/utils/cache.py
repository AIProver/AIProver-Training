"""Trace caching, deduplication, shard utilities, and merge logic."""

from __future__ import annotations

import fcntl
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from loguru import logger


# ── TraceCache ────────────────────────────────────────────────────────────────

class TraceCache:
    """Append-only JSONL cache for resume-safe distillation.

    Holds an exclusive advisory lock on ``<cache_path>.lock`` for its lifetime
    so concurrent processes cannot interleave writes to the same file.
    """

    def __init__(self, cache_path: Path):
        self.cache_path = cache_path
        self._lock_path = cache_path.with_suffix(".lock")
        self.done: set[str] = set()
        self._fh = None
        self._lock_fh = None
        self._load()

    def _key(self, theorem_name: str, fingerprint: str, entry_uuid: str = "") -> str:
        if entry_uuid:
            return f"uuid::{entry_uuid}"
        return f"legacy::{theorem_name}::{hash(fingerprint)}"

    def _acquire_lock(self):
        self._lock_fh = open(self._lock_path, "w")
        fcntl.flock(self._lock_fh, fcntl.LOCK_EX)

    def _load(self):
        self._acquire_lock()
        # Seed `done` from every teacher_cache*.jsonl sibling in this directory, not
        # just this instance's own file — so a resumed or newly-sharded run picks up
        # where any prior run (sharded or not) in this cache_dir left off, instead of
        # redoing work another cache file already recorded.
        count = 0
        for cf in sorted(self.cache_path.parent.glob("teacher_cache*.jsonl")):
            with open(cf) as f:
                for line in f:
                    try:
                        entry = json.loads(line)
                        key = self._key(
                            entry.get("theorem_name", "unknown"),
                            entry.get("gold_standard_formal_theorem", entry.get("state", "")),
                            entry.get("uuid", ""),
                        )
                        self.done.add(key)
                        count += 1
                    except (json.JSONDecodeError, KeyError):
                        continue
        if count:
            logger.info(f"Loaded {count} cached traces from {self.cache_path.parent} (all shards)")
        self._fh = open(self.cache_path, "a", buffering=1)

    def has(self, theorem_name: str, fingerprint: str, entry_uuid: str = "") -> bool:
        return self._key(theorem_name, fingerprint, entry_uuid) in self.done

    def add(self, trace: dict):
        key = self._key(
            trace.get("theorem_name", "unknown"),
            trace.get("gold_standard_formal_theorem", trace.get("state", "")),
            trace.get("uuid", ""),
        )
        self.done.add(key)
        if self._fh is None:
            self._fh = open(self.cache_path, "a", buffering=1)
        self._fh.write(json.dumps(trace) + "\n")

    def close(self):
        if self._fh is not None:
            self._fh.close()
            self._fh = None
        if self._lock_fh is not None:
            fcntl.flock(self._lock_fh, fcntl.LOCK_UN)
            self._lock_fh.close()
            self._lock_fh = None


# ── Quality scoring ───────────────────────────────────────────────────────────

def _trace_quality_score(entry: dict) -> int:
    """Score an entry for deduplication priority (higher is better).

    +2  teacher_typecheck.pass1 is True
    +1  teacher_output.chain_of_thought is non-empty
    """
    score = 0
    verify = entry.get("teacher_typecheck")
    if isinstance(verify, dict) and verify.get("pass1", False):
        score += 2
    output = entry.get("teacher_output")
    cot = output.get("chain_of_thought", "") if isinstance(output, dict) else ""
    if (cot or "").strip():
        score += 1
    return score


# ── Deduplication and stripping ───────────────────────────────────────────────

def deduplicate_cache_file(cache_path: Path) -> tuple[int, int]:
    """Deduplicate a cache JSONL in-place, keeping the best trace per key.

    Priority: (1) verified pass1=True, (2) non-empty CoT. Ties go to first seen.
    Returns (original_count, deduplicated_count).
    """
    if not cache_path.exists():
        return 0, 0

    best: dict[str, dict] = {}
    order: list[str] = []

    original_count = 0
    with open(cache_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            original_count += 1

            entry_uuid = entry.get("uuid", "")
            if entry_uuid:
                key = f"uuid::{entry_uuid}"
            else:
                key = f"legacy::{entry.get('theorem_name', '')}::{hash(entry.get('gold_standard_formal_theorem', entry.get('state', '')))}"

            if key not in best:
                best[key] = entry
                order.append(key)
            elif _trace_quality_score(entry) > _trace_quality_score(best[key]):
                best[key] = entry

    tmp = cache_path.with_suffix(".dedup_tmp")
    with open(tmp, "w") as f:
        for key in order:
            f.write(json.dumps(best[key]) + "\n")
    tmp.replace(cache_path)

    dedup_count = len(order)
    logger.info(
        f"Deduplicated {cache_path.name}: {original_count} -> {dedup_count} "
        f"({original_count - dedup_count} duplicates removed)"
    )
    return original_count, dedup_count


def strip_no_cot_entries(cache_path: Path) -> tuple[int, int, int]:
    """Remove no-CoT entries and silent API-failure stubs from a cache JSONL in-place.

    Silent failures (zero completion tokens, no output, no_formal_proof error) are
    rate-limit artifacts that should be retried rather than kept as permanent misses.

    Returns (original_count, kept_count, removed_count).
    """
    if not cache_path.exists():
        return 0, 0, 0

    kept: list[dict] = []
    removed_no_cot = 0
    removed_rate_limit = 0

    original_count = 0
    with open(cache_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            original_count += 1

            output = entry.get("teacher_output")
            cot = (output.get("chain_of_thought", "") if isinstance(output, dict) else "").strip()
            usage = entry.get("openrouter_usage") or {}
            completion_tokens = int(usage.get("completion_tokens") or 0)
            error_type = (entry.get("teacher_typecheck") or {}).get("lean_error_type", "")

            is_rate_limit_stub = (
                completion_tokens == 0 and not cot and error_type == "no_formal_proof"
            )
            if is_rate_limit_stub:
                removed_rate_limit += 1
            elif not cot:
                removed_no_cot += 1
            else:
                kept.append(entry)

    tmp = cache_path.with_suffix(".strip_tmp")
    with open(tmp, "w") as f:
        for entry in kept:
            f.write(json.dumps(entry) + "\n")
    tmp.replace(cache_path)

    removed = removed_no_cot + removed_rate_limit
    logger.info(
        f"Stripped {cache_path.name}: {original_count} -> {len(kept)} "
        f"(removed {removed_rate_limit} rate-limit stubs + {removed_no_cot} no-CoT entries)"
    )
    return original_count, len(kept), removed


# ── Shard path helpers ────────────────────────────────────────────────────────

def cache_path_for_shard(cache_dir: Path, shard: int | None) -> Path:
    if shard is None:
        return cache_dir / "teacher_cache.jsonl"
    return cache_dir / f"teacher_cache_shard_{shard}.jsonl"


def slice_lines_for_shard(
    lines: list[str], shard: int | None, num_shards: int | None
) -> tuple[list[str], tuple[int, int, int] | None]:
    if shard is None:
        return lines, None
    n = len(lines)
    shard_size = n // (num_shards or 1)
    remainder = n % (num_shards or 1)
    start = shard * shard_size + min(shard, remainder)
    end = start + shard_size + (1 if shard < remainder else 0)
    return lines[start:end], (start, end, n)


def compute_mirror_cache_dir(
    source_files: list[Path],
    traces_dir: Path,
    domain: str,
) -> tuple[Path, str | None]:
    """Mirror input file structure under traces_dir/domain/.

    Single file  traces_dir/domain/<parent_stem>/<file_stem>/
    Multiple files  traces_dir/domain/<common_dir_name>/

    Returns (cache_dir, output_stem). output_stem is None when the default
    "teacher_traces" filename should be used.
    """
    if not source_files:
        return traces_dir / domain, None

    if len(source_files) == 1:
        common_dir = source_files[0].parent
    else:
        common_dir = Path(os.path.commonpath([str(p.parent) for p in source_files]))

    root = common_dir.parent
    try:
        rel_subdir = common_dir.relative_to(root)
    except ValueError:
        rel_subdir = Path(common_dir.name)

    if len(source_files) == 1:
        output_stem = source_files[0].stem
        cache_dir = traces_dir / domain / rel_subdir / output_stem
    else:
        output_stem = None
        cache_dir = traces_dir / domain / rel_subdir

    return cache_dir, output_stem


# ── Metrics and merge ─────────────────────────────────────────────────────────

def write_distill_metrics(cache_dir: Path, shard: int | None, metrics: dict) -> None:
    name = f"distill_metrics_shard_{shard}.json" if shard is not None else "distill_metrics.json"
    path = cache_dir / name
    import json as _json
    with open(path, "w") as f:
        _json.dump(metrics, f, indent=2)
    logger.info(f"  Distill metrics written to: {path}")


def merge_cache_entries(cache_files: list[Path]) -> list[dict]:
    """Entries from a set of cache shards, deduplicated, in first-seen order.

    Later shards win, so re-running a shard is idempotent. Distinct from
    ``merge_shards``, which resolves collisions by trace quality; the gate and
    judge stages record one verdict per row and simply want the newest.
    """
    best: dict[str, dict] = {}
    order: list[str] = []
    for cf in cache_files:
        for line in cf.read_text().splitlines():
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = entry.get("uuid") or f"{entry.get('theorem_name','')}::{len(order)}"
            if key not in best:
                order.append(key)
            best[key] = entry
    return [best[k] for k in order]


def merge_shards(
    traces_dir: Path,
    domain: str,
    cache_dir: Path | None = None,
    output_stem: str | None = None,
) -> int:
    """Merge all teacher_cache*.jsonl shards into consolidated output files.

    Writes <stem>_all.jsonl (all entries) and <stem>.jsonl (high-quality only).
    Returns the number of high-quality traces.
    """
    if cache_dir is None:
        cache_dir = traces_dir / domain
    cache_dir.mkdir(parents=True, exist_ok=True)

    cache_files = sorted(cache_dir.glob("teacher_cache*.jsonl"))
    if not cache_files:
        logger.warning(f"No cache files found in {cache_dir}")
        return 0

    best: dict[str, dict] = {}
    order: list[str] = []

    for cf in cache_files:
        count = 0
        with open(cf) as f:
            for line in f:
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue

                entry_uuid = entry.get("uuid", "")
                if entry_uuid:
                    key = f"uuid::{entry_uuid}"
                else:
                    key = f"legacy::{entry.get('theorem_name', '')}::{hash(entry.get('gold_standard_formal_theorem', entry.get('state', '')))}"

                if key not in best:
                    best[key] = entry
                    order.append(key)
                    count += 1
                elif _trace_quality_score(entry) > _trace_quality_score(best[key]):
                    best[key] = entry

        logger.info(f"  {cf.name}: {count} new unique entries")

    all_entries = [best[k] for k in order]
    # Honour the producer's verdict when it recorded one. The previous form
    # (`e.get("high_quality", False) or pass1`) read a key the pipeline never
    # wrote and then let `or pass1` override a recorded False either way, so the
    # CoT requirement was silently dropped at merge time.
    def _is_high_quality(e: dict) -> bool:
        if "is_high_quality" in e:
            return bool(e["is_high_quality"])
        if "high_quality" in e:
            return bool(e["high_quality"])
        return bool((e.get("teacher_typecheck") or {}).get("pass1", False))

    high_quality = [e for e in all_entries if _is_high_quality(e)]

    stem = output_stem or "teacher_traces"
    out_dir = cache_dir.parent if output_stem else cache_dir
    out_path = out_dir / f"{stem}.jsonl"
    out_all_path = out_dir / f"{stem}_all.jsonl"

    with open(out_all_path, "w") as f:
        for t in all_entries:
            f.write(json.dumps(t) + "\n")
    logger.info(f"  Merged: {len(all_entries)} total traces -> {out_all_path}")

    if high_quality:
        with open(out_path, "w") as f:
            for t in high_quality:
                f.write(json.dumps(t) + "\n")
        logger.info(f"  Merged: {len(high_quality)} high-quality traces -> {out_path}")
    else:
        logger.warning(f"  No high-quality traces found across {len(cache_files)} files")

    n_unique = len(order)
    logger.info(f"  Total unique cached: {n_unique}")

    merge_metrics_name = f"{stem}_merge_metrics.json" if output_stem else "merge_metrics.json"
    merge_metrics_path = out_dir / merge_metrics_name
    with open(merge_metrics_path, "w") as f:
        json.dump({
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "cache_files": len(cache_files),
            "unique_cached_entries": n_unique,
            "all_entries_file": str(out_all_path),
            "high_quality_entries": len(high_quality),
            "high_quality_rate": round(len(high_quality) / max(1, n_unique), 6),
        }, f, indent=2)
    logger.info(f"  Merge metrics written to: {merge_metrics_path}")

    return len(high_quality)
