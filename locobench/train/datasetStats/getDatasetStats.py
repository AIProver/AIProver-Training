"""
Summarize LoCoLib train/val JSONL files (per domain, train and val separately):
counts, source_subset mix, NL length stats, and heuristic Lean tactic-style
counts on the proof tail (not a full Lean parser).

Run from LoCoLib:
  python datasetStats/getDatasetStats.py

Why tactic heuristics are often small (median 1–2): many rows are short proofs
(`:= rfl`, `by exact ...`, or a single `simp` line). The counter only bumps on
indented script lines or lines starting with a small set of tactic keywords; term
proofs and some styles add few or no such lines, so min/max/mean show the long tail.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

KNOWN_DOMAINS: tuple[str, ...] = (
    "algebraic_structures",
    "foundations_logic",
    "number_theory",
)

# table column widths
_METRIC_W = 62
_NUM_W = 10


def loco_lib_dir() -> Path:
    return Path(__file__).resolve().parents[3] / "data" / "locobench" / "train"


def repo_root_dir() -> Path:
    return Path(__file__).resolve().parents[3]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def proof_body(formal_proof: str, formal_statement: str) -> str:
    """Text after the theorem header (statement ends where the proof begins)."""
    fp = formal_proof or ""
    fs = formal_statement or ""
    if fs and fp.startswith(fs):
        return fp[len(fs) :].lstrip("\n")
    return fp


def tactic_steps_heuristic(proof_tail: str) -> tuple[int, int]:
    """
    Rough counts for tactic-style proofs (not exact Lean semantics).

    Returns:
      tactic_lines: non-empty lines that look like script steps (leading whitespace,
        not a full-line /-- block comment /- -/).
      tactic_tokens: split lines on ';' outside of strings is fragile; we add
        max(0, line.count(';')) for lines that look like tactic lines (extra steps
        on the same line).

    Term-mode one-liners: unindented `rfl` / `sorry` on the proof tail (same line as
    `:=` or first line after) are counted as one step (see second branch below).
    """
    # Proof lines that look like a top-level term or tactic step without indent
    _TOP = re.compile(
        r"^(by|exact|apply|rw|simp|cases|have|let|suffices|"
        r"rfl|sorry|fun\b|intro|induction|obtain)\b"
    )
    lines = proof_tail.splitlines()
    tactic_lines = 0
    extra_semicolon = 0
    in_block_comment = False
    for line in lines:
        s = line.strip()
        if not s:
            continue
        if "/-" in s:
            in_block_comment = True
        if in_block_comment:
            if "-/" in s:
                in_block_comment = False
            continue
        if s.startswith("--"):
            continue
        if s.startswith("/-"):
            continue
        if line.startswith(("\t", " ")) and not s.startswith("#"):
            tactic_lines += 1
            extra_semicolon += s.count(";")
        elif _TOP.match(s):
            tactic_lines += 1
            extra_semicolon += s.count(";")

    est_steps = tactic_lines + extra_semicolon
    return tactic_lines, est_steps


def nl_lengths(rec: dict[str, Any]) -> dict[str, int]:
    st = rec.get("informal_statement") or ""
    pr = rec.get("informal_proof") or ""
    return {
        "stmt_chars": len(st),
        "proof_chars": len(pr),
        "stmt_proof_chars": len(st) + len(pr),
    }


# Added to heuristic tactic counts so every row has at least 1 (treats any non-empty proof as one step).
_LEAN_TACTIC_OFFSET = 1


def lean_lengths(rec: dict[str, Any]) -> dict[str, int]:
    fp = rec.get("formal_proof") or ""
    fs = rec.get("formal_statement") or ""
    tail = proof_body(fp, fs)
    tlines, est_steps = tactic_steps_heuristic(tail)
    return {
        "formal_proof_chars": len(fp),
        "formal_statement_chars": len(fs),
        "tactic_script_lines_heuristic": tlines + _LEAN_TACTIC_OFFSET,
        "tactic_steps_est_heuristic": est_steps + _LEAN_TACTIC_OFFSET,
    }


def _stats(xs: list[float]) -> tuple[str, str, str, str]:
    if not xs:
        return ("—", "—", "—", "—")
    return (
        f"{min(xs):>{_NUM_W}.1f}",
        f"{max(xs):>{_NUM_W}.1f}",
        f"{statistics.mean(xs):>{_NUM_W}.1f}",
        f"{statistics.median(xs):>{_NUM_W}.1f}",
    )


def _stats_intish(xs: list[float]) -> tuple[str, str, str, str]:
    """For counts that are integers; still show mean/median with one decimal."""
    if not xs:
        return ("—", "—", "—", "—")
    return (
        f"{int(min(xs)):>{_NUM_W}d}",
        f"{int(max(xs)):>{_NUM_W}d}",
        f"{statistics.mean(xs):>{_NUM_W}.1f}",
        f"{statistics.median(xs):>{_NUM_W}.1f}",
    )


def _print_table(title: str, row_defs: list[tuple[str, list[float], bool]]) -> None:
    """
    row_defs: (label, values, use_int_min_max)
    """
    print(f"  [{title}]")
    sep = (
        f"  {'-' * _METRIC_W}-+-{'-' * _NUM_W}-+-{'-' * _NUM_W}-+-{'-' * _NUM_W}-+-{'-' * _NUM_W}"
    )
    hdr = (
        f"  {'metric':<{_METRIC_W}} | {'min':>{_NUM_W}} | {'max':>{_NUM_W}} | "
        f"{'mean':>{_NUM_W}} | {'median':>{_NUM_W}}"
    )
    print(hdr)
    print(sep)
    for label, xs, as_int in row_defs:
        if as_int:
            mn, mx, mu, md = _stats_intish(xs)
        else:
            mn, mx, mu, md = _stats(xs)
        lab = label if len(label) <= _METRIC_W else label[: _METRIC_W - 3] + "..."
        print(f"  {lab:<{_METRIC_W}} | {mn} | {mx} | {mu} | {md}")
    print()


def summarize_rows(label: str, rows: list[dict[str, Any]]) -> None:
    print(f"{'=' * 80}")
    print(f" {label}  (n = {len(rows)})")
    print(f"{'=' * 80}")
    if not rows:
        print("  (empty)\n")
        return

    by_domain: Counter[str] = Counter()
    subset_by_domain: dict[str, Counter[str]] = {d: Counter() for d in KNOWN_DOMAINS}

    nl_stmt: list[float] = []
    nl_pr: list[float] = []
    nl_both: list[float] = []
    lean_fp: list[float] = []
    lean_fs: list[float] = []
    tac_lines: list[float] = []
    tac_est: list[float] = []

    for rec in rows:
        dom = rec.get("domain") or ""
        by_domain[dom] += 1
        sub = (rec.get("source_subset") or "").strip() or "(empty)"
        if dom in subset_by_domain:
            subset_by_domain[dom][sub] += 1

        nl = nl_lengths(rec)
        nl_stmt.append(float(nl["stmt_chars"]))
        nl_pr.append(float(nl["proof_chars"]))
        nl_both.append(float(nl["stmt_proof_chars"]))

        L = lean_lengths(rec)
        lean_fp.append(float(L["formal_proof_chars"]))
        lean_fs.append(float(L["formal_statement_chars"]))
        tac_lines.append(float(L["tactic_script_lines_heuristic"]))
        tac_est.append(float(L["tactic_steps_est_heuristic"]))

    print("  [counts]")
    print(f"    rows by domain field:")
    for k, v in sorted(by_domain.items(), key=lambda x: (-x[1], x[0])):
        print(f"      {k!r}: {v}")
    print("    source_subset (within domain labels that appear in this file):")
    for dom in KNOWN_DOMAINS:
        c = subset_by_domain[dom]
        if not c:
            continue
        parts = ", ".join(f"{s}: {n}" for s, n in sorted(c.items(), key=lambda x: (-x[1], x[0])))
        print(f"      {dom}: {parts}")
    print()

    _print_table(
        "Natural language — character lengths",
        [
            ("informal_statement", nl_stmt, False),
            ("informal_proof", nl_pr, False),
            ("informal_statement + informal_proof", nl_both, False),
        ],
    )

    _print_table(
        "Lean — character lengths (JSON fields)",
        [
            (
                "formal_proof — full snippet (imports + theorem + proof)",
                lean_fp,
                False,
            ),
            (
                "formal_statement — prefix through := / := by (imports + theorem)",
                lean_fs,
                False,
            ),
        ],
    )

    _print_table(
        "Lean — tactic heuristics (proof tail only; +1 per row; not AST-accurate)",
        [
            ("script lines (heuristic + 1)", tac_lines, True),
            ("est. steps (heuristic + 1)", tac_est, True),
        ],
    )


def main() -> None:
    default_train = loco_lib_dir()
    default_val = repo_root_dir() / "data" / "locobench" / "val"

    parser = argparse.ArgumentParser(description="Stats for LoCoLib train_*.jsonl and val_*.jsonl")
    parser.add_argument(
        "--train_dir",
        type=Path,
        default=default_train,
        help=f"Directory with train_<domain>.jsonl (default: {default_train})",
    )
    parser.add_argument(
        "--val_dir",
        type=Path,
        default=default_val,
        help=f"Directory with val_<domain>.jsonl (default: {default_val})",
    )
    args = parser.parse_args()

    train_dir = args.train_dir.resolve()
    val_dir = args.val_dir.resolve()

    print("LoCoLib dataset statistics")
    print(f"  train_dir: {train_dir}")
    print(f"  val_dir:   {val_dir}")
    print()

    for dom in KNOWN_DOMAINS:
        tr = load_jsonl(train_dir / f"train_{dom}.jsonl")
        va = load_jsonl(val_dir / f"val_{dom}.jsonl")
        summarize_rows(f"TRAIN · {dom}", tr)
        summarize_rows(f"VAL · {dom}", va)

    print("-" * 80)
    print(
        "Notes:\n"
        "  • Tactic counts are heuristics (see module docstring). Medians are often small because\n"
        "    many proofs are short; use max / mean to see long-tail proofs.\n"
        "  • min can still be 0 when: (1) proof tail is empty; (2) `formal_statement` is not a prefix\n"
        "    of `formal_proof`, so the tail is mis-parsed and mostly imports/opens; (3) the proof\n"
        "    uses only tokens not in the keyword list (rare).\n"
        "  • min/max for tactic script lines are integers; mean/median may be fractional."
    )


if __name__ == "__main__":
    main()
