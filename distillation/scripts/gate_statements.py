#!/usr/bin/env python3
"""Reference-free degeneracy gating for unlabeled (Mizar) distillation traces.

The labelled split is scored with BEq+ against ``gold_standard_formal_theorem``. Mizar
rows have no gold, so BEq+ cannot run and Lean compilation has been the only signal —
which is why rows like ``theorem foo : True := by trivial`` survive into the training
set. This driver applies the reference-free gates in ``scripts/utils/statement_gate.py``
to the teacher's *own* statement and certifies, via the Lean kernel, which rows are
degenerate (vacuous premises / trivially closable / outright false).

The verdict is one-sided: firing proves a row is junk, not firing proves nothing. The
headline number is therefore a *certified lower bound* on the junk rate, and the
certified set doubles as free ground truth for scoring an LLM judge on this split
(see scripts/judge_formalrx.py).

Only rows that compiled are gated — a non-compiling row is already excluded upstream by
``validate_training_pair``, and gating it would waste the expensive Lean passes.

Outputs (in --output-dir, default = input file's directory):
  <stem>_gated.jsonl          records + statement_gate block (merged across shards)
  <stem>_gate_metrics.json    verdict counts, certified rate, grounding descriptor
  <stem>_gate_certified.txt   certified-degenerate uuids + verdict, for review/judging

Usage:
    python scripts/gate_statements.py --input <dir>/train_number_theory_all.jsonl
    python scripts/gate_statements.py --input <file> --shard $i --num-shards 8
    python scripts/gate_statements.py --input <file> --merge-only
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from loguru import logger

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MATHLIB4_DIR = Path(os.environ.get("MATHLIB4_DIR", PROJECT_ROOT / "repos" / "mathlib4"))

sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from utils.dataset_layout import dataset_root, out_path as layout_path
from utils.cache import TraceCache, slice_lines_for_shard  # noqa: E402
from utils.statement_gate import (  # noqa: E402
    CERTIFIED_DEGENERATE,
    StatementGate,
)

logger.remove()
logger.add(sys.stderr, level="INFO", format="{time:HH:mm:ss} | {level} | {message}")


def _read_lines(path: Path) -> list[str]:
    return [ln for ln in path.read_text().splitlines() if ln.strip()]


def _compiled(rec: dict) -> bool:
    return bool((rec.get("teacher_typecheck") or {}).get("valid"))


def _gate(entry: dict) -> dict:
    return entry.get("statement_gate") or {}


def _domain(entry: dict) -> str:
    """Domain label. Mizar uuids look like `Mizar_NumberTheory_000230`; the records
    themselves carry no `domain` field, so derive it rather than reporting '?'."""
    d = entry.get("domain")
    if d:
        return str(d)
    uuid = entry.get("uuid") or ""
    parts = uuid.split("_")
    return parts[1] if len(parts) >= 3 and parts[0] == "Mizar" else "?"


def merge_and_report(out_dir: Path, stem: str) -> dict:
    """Merge gate_cache*.jsonl into <stem>_gated.jsonl + metrics + certified list."""
    cache_files = sorted(out_dir.glob(f"{stem}_gate_cache*.jsonl"))
    best: dict[str, dict] = {}
    order: list[str] = []
    for cf in cache_files:
        for line in cf.read_text().splitlines():
            if not line.strip():
                continue
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = e.get("uuid") or f"{e.get('theorem_name','')}::{len(order)}"
            if key not in best:
                order.append(key)
            best[key] = e  # later shard wins (idempotent re-runs)

    entries = [best[k] for k in order]
    by_verdict = Counter(_gate(e).get("verdict") for e in entries)
    certified = [e for e in entries if _gate(e).get("certified_degenerate")]
    # `unstatable`/`skipped` rows were never actually tested — our reconstruction of the
    # statement did not elaborate, or there was no statement to reconstruct. Pooling them
    # with genuine survivors would understate the certified rate for a reason that has
    # nothing to do with the data, so they get their own denominator.
    untested = [e for e in entries
                if _gate(e).get("verdict") in ("unstatable", "skipped")]
    testable = len(entries) - len(untested)
    by_domain = Counter(_domain(e) for e in entries)
    by_domain_cert = Counter(_domain(e) for e in certified)
    ungrounded = [e for e in entries if _gate(e).get("ungrounded")]
    # Rows that are *not* certified junk but still invent all their own vocabulary.
    ungrounded_surviving = [e for e in ungrounded
                            if not _gate(e).get("certified_degenerate")]
    n = len(entries)

    out_path = layout_path(out_dir, f"{stem}_gated.jsonl")
    with open(out_path, "w") as f:
        for e in entries:
            f.write(json.dumps(e) + "\n")

    cert_path = layout_path(out_dir, f"{stem}_gate_certified.txt")
    with open(cert_path, "w") as f:
        f.write(f"# {len(certified)} certified-degenerate of {n} gated records\n")
        f.write("# uuid\tverdict\tstatement_name\tn_declarations\n")
        for e in certified:
            g = _gate(e)
            f.write(f"{e.get('uuid','?')}\t{g.get('verdict')}\t"
                    f"{g.get('statement_name')}\t{g.get('n_declarations')}\n")

    metrics = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "input_stem": stem,
        "gated_records": n,
        "certified_degenerate": len(certified),
        # Headline: over rows we could actually test.
        "testable_records": testable,
        "certified_degenerate_rate": round(len(certified) / max(1, testable), 6),
        "certified_degenerate_rate_of_gated": round(len(certified) / max(1, n), 6),
        "untested_records": len(untested),
        "untested_rate": round(len(untested) / max(1, n), 6),
        "by_verdict": dict(by_verdict.most_common()),
        # Among certified-trivial rows: `reflexive` (closed by rfl/trivial alone, so it
        # cannot faithfully formalize a substantive theorem) vs `automation` (closed by
        # simp/omega/aesop, which could still faithfully formalize a trivial claim).
        "trivial_kind": dict(Counter(
            _gate(e).get("trivial_kind") for e in entries
            if _gate(e).get("verdict") == "trivial_statement").most_common()),
        "by_verdict_rate": {k: round(v / max(1, n), 6)
                            for k, v in by_verdict.most_common()},
        "by_domain_total": dict(by_domain),
        "by_domain_certified": dict(by_domain_cert),
        # Heuristic descriptor, NOT a certificate — reported separately so it can never
        # be read as part of the certified bound.
        "ungrounded_heuristic": len(ungrounded),
        "ungrounded_heuristic_rate": round(len(ungrounded) / max(1, n), 6),
        "ungrounded_among_surviving": len(ungrounded_surviving),
        "certificate_note": (
            "One-sided: a verdict in "
            f"{list(CERTIFIED_DEGENERATE)} is a Lean-kernel certificate that the row is "
            "degenerate. 'survives' is NOT a certificate of faithfulness — with no "
            "reference statement, faithfulness cannot be certified on this split. "
            "certified_degenerate_rate is a LOWER bound on the junk rate."),
        "cache_files_merged": len(cache_files),
    }
    with open(layout_path(out_dir, f"{stem}_gate_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    logger.info(f"Merged {n} records -> {out_path}")
    logger.info(f"  certified degenerate = {len(certified)}/{testable} testable "
                f"({metrics['certified_degenerate_rate']:.1%});  "
                f"untested = {len(untested)}")
    logger.info(f"  by verdict: {dict(by_verdict.most_common())}")
    logger.info(f"  ungrounded (heuristic) = {len(ungrounded)}; "
                f"of which not already certified = {len(ungrounded_surviving)}")
    logger.info(f"  certified list -> {cert_path}")
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="*_all.jsonl trace file to gate")
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--shard", type=int, default=None)
    ap.add_argument("--num-shards", type=int, default=None)
    ap.add_argument("--timeout", type=int, default=180,
                    help="per-Lean-pass timeout in seconds")
    ap.add_argument("--max-examples", type=int, default=None)
    ap.add_argument("--merge-only", action="store_true")
    args = ap.parse_args()

    input_path = Path(args.input).resolve()
    # `dataset_root` was narrowed to take a directory when the layout helper was
    # refactored; it no longer derives the parent of a file itself.
    out_dir = (Path(args.output_dir).resolve() if args.output_dir
               else dataset_root(input_path.parent))
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = input_path.stem

    if args.merge_only:
        merge_and_report(out_dir, stem)
        return

    lines = _read_lines(input_path)
    # Filter to compiled rows BEFORE sharding so shards stay balanced in real work.
    compiled = [ln for ln in lines if _compiled(json.loads(ln))]
    logger.info(f"{input_path.name}: {len(compiled)} compiled of {len(lines)} rows")

    shard_lines, span = slice_lines_for_shard(compiled, args.shard, args.num_shards)
    if span:
        logger.info(f"Shard {args.shard}/{args.num_shards}: [{span[0]}:{span[1]}] of {span[2]}")
    if args.max_examples:
        shard_lines = shard_lines[: args.max_examples]

    cache_path = out_dir / (f"{stem}_gate_cache.jsonl" if args.shard is None
                            else f"{stem}_gate_cache_shard_{args.shard}.jsonl")
    cache = TraceCache(cache_path)

    gate = StatementGate(MATHLIB4_DIR, timeout=args.timeout)
    try:
        gate.verifier.ensure_server(timeout=60)
        logger.info("Pantograph ready")
    except Exception as e:
        logger.warning(f"Pantograph unavailable ({e}); using lean subprocess (~10x slower)")

    done = cert = 0
    t_start = time.time()
    try:
        for line in shard_lines:
            rec = json.loads(line)
            uuid = rec.get("uuid", "")
            if uuid and cache.has(rec.get("theorem_name", ""), "", uuid):
                continue
            rec["statement_gate"] = gate.check(rec)
            cache.add(rec)
            done += 1
            cert += bool(rec["statement_gate"]["certified_degenerate"])
            if done % 25 == 0:
                el = time.time() - t_start
                logger.info(f"  {done}/{len(shard_lines)} | certified={cert} | "
                            f"{el/60:.1f}min | {el/max(1,done):.1f}s/rec")
    finally:
        cache.close()

    logger.info(f"Done: {done} gated, {cert} certified degenerate this run")
    if args.shard is None:
        merge_and_report(out_dir, stem)


if __name__ == "__main__":
    main()
