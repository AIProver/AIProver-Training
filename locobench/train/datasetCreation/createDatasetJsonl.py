"""
Build per-domain train / validation JSONL files from rawFiles_leanAndNL/dataset_* folders.

Invoke from LoCoLib: python datasetCreation/createDatasetJsonl.py

Train:   data/locobench/train/train_<domain>.jsonl
Val:     data/locobench/val/val_<domain>.jsonl

Split: per domain, shuffle (seeded) then assign val_fraction_per_domain of rows to validation (rounded),
       the rest to train.

Default: incremental — read existing train/val JSONL, skip UUIDs already present,
       split only new rows using val_fraction_per_domain, append new lines at the end of the files.
       Use --full to rewrite all six JSONL files from scratch.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path


def extract_between_tags(text: str, tag: str) -> str:
    start = f"<{tag}>"
    end = f"</{tag}>"
    if start not in text or end not in text:
        return ""
    return text.split(start, 1)[1].split(end, 1)[0].strip()


def extract_raw_source_path(lean: str) -> str:
    """Path from a trailing `-- path/to/File.lean` style comment."""
    for line in reversed(lean.strip().splitlines()):
        s = line.strip()
        if s.startswith("--") and ("/" in s or s.endswith(".lean")):
            return s[2:].strip()
    return ""


def strip_trailing_source_path_comment(lean: str) -> str:
    """Remove the final `-- path/to/Source.lean` line if present."""
    text = lean.rstrip()
    if not text:
        return lean
    lines = text.splitlines()
    if not lines:
        return lean
    last = lines[-1].strip()
    if not (last.startswith("--") and ("/" in last or last.endswith(".lean"))):
        return lean
    out = "\n".join(lines[:-1])
    if lean.endswith("\n"):
        return out + "\n"
    return out


# Domain labels: Mathlib folder immediately under Mathlib/ (source_subset) → domain.
# - algebraic_structures: ring & group theory
# - foundations_logic: set theory, model theory, logic, computability, bounded arithmetic
# - number_theory: number theory only
_DOMAIN_BY_SOURCE_SUBSET: dict[str, str] = {
    "RingTheory": "algebraic_structures",
    "GroupTheory": "algebraic_structures",
    "SetTheory": "foundations_logic",
    "ModelTheory": "foundations_logic",
    "Logic": "foundations_logic",
    "Computability": "foundations_logic",
    "Arithmetic": "foundations_logic",
    "NumberTheory": "number_theory",
}

KNOWN_DOMAINS: tuple[str, ...] = (
    "algebraic_structures",
    "foundations_logic",
    "number_theory",
)


def domain_from_source_subset(source_subset: str) -> str:
    if not source_subset:
        return ""
    return _DOMAIN_BY_SOURCE_SUBSET.get(source_subset, "")


def source_subset_from_raw_path(raw_path: str) -> str:
    """e.g. .lake/packages/mathlib/Mathlib/ModelTheory/Fraisse.lean -> ModelTheory"""
    raw_path = raw_path.strip()
    if not raw_path:
        return ""
    parts = [p for p in raw_path.replace("\\", "/").split("/") if p]
    if "Mathlib" in parts:
        i = parts.index("Mathlib")
        if i + 1 < len(parts):
            return parts[i + 1]
    if len(parts) >= 2:
        return parts[-2]
    return ""


def _formal_statement(lean: str) -> str:
    """
    Everything before the proof body: headers + theorem/lemma line through `:=` or `:= by`
    on the declaration line, or through `:=` when the proof is on the same line.
    """
    lines = lean.splitlines(keepends=True)
    theorem_line_idx = None
    for i, line in enumerate(lines):
        if re.search(r"\b(theorem|lemma|example)\b", line):
            theorem_line_idx = i
            break
    if theorem_line_idx is None:
        return lean.rstrip()

    for i in range(theorem_line_idx, len(lines)):
        line = lines[i]
        if ":=" not in line:
            continue
        if re.search(r":=\s*by\s*$", line):
            return "".join(lines[: i + 1]).rstrip()
        if re.search(r":=\s*$", line):
            return "".join(lines[: i + 1]).rstrip()
        m = re.search(r":=\s*", line)
        if m:
            return ("".join(lines[:i]) + line[: m.end()]).rstrip()
    return lean.rstrip()


def source_name_from_dataset_folder(folder_name: str) -> str:
    if folder_name.startswith("dataset_"):
        return folder_name[len("dataset_") :]
    return folder_name


def file_number_from_stem(stem: str) -> str:
    if "_" in stem:
        return stem.rsplit("_", 1)[-1]
    return stem


def build_input_nl(txt_content: str) -> str:
    return (
        txt_content.replace("<informal_theorem>", "<informal_statement>")
        .replace("</informal_theorem>", "</informal_statement>")
    )


def collect_pairs(raw_root: Path) -> list[tuple[Path, Path, str]]:
    """(lean_path, txt_path, dataset_folder_name) sorted."""
    pairs: list[tuple[Path, Path, str]] = []
    for child in sorted(raw_root.iterdir()):
        if not child.is_dir() or not child.name.startswith("dataset_"):
            continue
        for lean_path in sorted(child.glob("*.lean")):
            txt_path = lean_path.with_suffix(".txt")
            if not txt_path.is_file():
                continue
            pairs.append((lean_path, txt_path, child.name))
    pairs.sort(key=lambda x: (x[2], str(x[0])))
    return pairs


def row_to_record(
    lean_path: Path,
    txt_path: Path,
    dataset_folder: str,
) -> dict:
    lean_raw = lean_path.read_text(encoding="utf-8", errors="replace")
    txt = txt_path.read_text(encoding="utf-8", errors="replace")

    raw_path = extract_raw_source_path(lean_raw)
    lean = strip_trailing_source_path_comment(lean_raw)

    stem = lean_path.stem
    num = file_number_from_stem(stem)
    source_name = source_name_from_dataset_folder(dataset_folder)
    source_subset = source_subset_from_raw_path(raw_path)
    domain = domain_from_source_subset(source_subset)

    uuid = f"{dataset_folder}_{source_subset}_{num}" if source_subset else f"{dataset_folder}_{source_name}_{num}"

    informal_statement = extract_between_tags(txt, "informal_theorem")
    informal_proof = extract_between_tags(txt, "informal_proof")

    return {
        "uuid": uuid,
        "input_nl-thm-proof-pair": build_input_nl(txt),
        "output_lean-thm-proof-pair": lean,
        "domain": domain,
        "raw_source_path": raw_path,
        "source_name": source_name,
        "source_subset": source_subset,
        "informal_statement": informal_statement,
        "informal_proof": informal_proof,
        "formal_statement": _formal_statement(lean),
        "formal_proof": lean,
    }


def loco_lib_dir() -> Path:
    """LoCoBench training directory inside the data submodule."""
    return Path(__file__).resolve().parents[3] / "data" / "locobench" / "train"


def repo_root_dir() -> Path:
    """Repository root."""
    return Path(__file__).resolve().parents[3]


def train_val_split_fraction(
    by_domain: dict[str, list[dict]],
    val_fraction_per_domain: float,
    seed: int,
) -> tuple[dict[str, list[dict]], dict[str, list[dict]]]:
    """Per domain: shuffle records, then put round(n * val_fraction_per_domain) in val, rest in train."""
    rng = random.Random(seed)
    train_out: dict[str, list[dict]] = {d: [] for d in KNOWN_DOMAINS}
    val_out: dict[str, list[dict]] = {d: [] for d in KNOWN_DOMAINS}

    for dom in KNOWN_DOMAINS:
        items = list(by_domain.get(dom, []))
        rng.shuffle(items)
        n = len(items)
        n_val = max(0, min(n, int(round(n * val_fraction_per_domain))))
        val_out[dom] = items[:n_val]
        train_out[dom] = items[n_val:]

    return train_out, val_out


def load_existing_uuids(train_dir: Path, val_dir: Path) -> set[str]:
    """UUIDs already present in train_*.jsonl and val_*.jsonl (if files exist)."""
    uuids: set[str] = set()
    for dom in KNOWN_DOMAINS:
        for path in (
            train_dir / f"train_{dom}.jsonl",
            val_dir / f"val_{dom}.jsonl",
        ):
            if not path.is_file():
                continue
            with path.open(encoding="utf-8", errors="replace") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                        uid = rec.get("uuid")
                        if uid is not None:
                            uuids.add(str(uid))
                    except json.JSONDecodeError:
                        continue
    return uuids


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def append_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main() -> None:
    default_train_dir = loco_lib_dir()
    default_val_dir = repo_root_dir() / "data" / "locobench" / "val"

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--raw_root",
        type=Path,
        default=loco_lib_dir() / "rawFiles_leanAndNL",
        help="Directory containing dataset_* folders (default: data/locobench/train/rawFiles_leanAndNL)",
    )
    parser.add_argument(
        "--train_dir",
        type=Path,
        default=default_train_dir,
        help=f"Directory for train_*.jsonl (default: {default_train_dir})",
    )
    parser.add_argument(
        "--val_dir",
        type=Path,
        default=default_val_dir,
        help=f"Directory for val_*.jsonl (default: {default_val_dir})",
    )
    parser.add_argument(
        "--val_fraction_per_domain",
        "--val_fraction",
        type=float,
        default=0.1,
        dest="val_fraction_per_domain",
        metavar="F",
        help="Within each domain: fraction of rows that go to validation after shuffle (default: 0.1). "
        "Not a single global train/val ratio across all domains. Ignored if --val_per_domain is set. "
        "Alias --val_fraction is deprecated.",
    )
    parser.add_argument(
        "--val_per_domain",
        type=int,
        default=None,
        metavar="N",
        help="If set, use exactly N validation rows per domain (fixed count) instead of --val_fraction_per_domain.",
    )
    parser.add_argument(
        "--full",
        dest="incremental",
        action="store_false",
        help="Rewrite all six train/val JSONL files from scratch (default is incremental append).",
    )
    parser.set_defaults(incremental=True)
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="RNG seed for shuffling before split (default: 42)",
    )
    args = parser.parse_args()

    if args.val_per_domain is None:
        if not 0.0 <= args.val_fraction_per_domain <= 1.0:
            raise SystemExit(
                "--val_fraction_per_domain must be between 0 and 1 (or use --val_per_domain)."
            )

    raw_root = args.raw_root.resolve()
    if not raw_root.is_dir():
        raise SystemExit(f"raw_root is not a directory: {raw_root}")

    train_dir = args.train_dir.resolve()
    val_dir = args.val_dir.resolve()

    pairs = collect_pairs(raw_root)
    by_name: Counter[str] = Counter()
    by_subset: Counter[str] = Counter()
    by_domain: Counter[str] = Counter()
    by_domain_records: dict[str, list[dict]] = defaultdict(list)
    skipped_no_domain = 0

    for lean_p, txt_p, dataset_folder in pairs:
        rec = row_to_record(lean_p, txt_p, dataset_folder)
        by_name[rec["source_name"]] += 1
        by_subset[rec["source_subset"]] += 1
        dom = rec["domain"]
        by_domain[dom or "(empty)"] += 1
        if dom in KNOWN_DOMAINS:
            by_domain_records[dom].append(rec)
        else:
            skipped_no_domain += 1

    existing: set[str] = set()
    if args.incremental:
        existing = load_existing_uuids(train_dir, val_dir)
        print(f"Incremental mode: {len(existing)} UUIDs already in train/val files")

    def split_fn(
        bd: dict[str, list[dict]],
    ) -> tuple[dict[str, list[dict]], dict[str, list[dict]]]:
        if args.val_per_domain is not None:
            rng = random.Random(args.seed)
            train_o: dict[str, list[dict]] = {d: [] for d in KNOWN_DOMAINS}
            val_o: dict[str, list[dict]] = {d: [] for d in KNOWN_DOMAINS}
            for dom in KNOWN_DOMAINS:
                items = list(bd.get(dom, []))
                rng.shuffle(items)
                n_val = min(args.val_per_domain, len(items))
                val_o[dom] = items[:n_val]
                train_o[dom] = items[n_val:]
            return train_o, val_o
        return train_val_split_fraction(bd, args.val_fraction_per_domain, args.seed)

    if args.incremental:
        new_by_domain: dict[str, list[dict]] = defaultdict(list)
        for dom in KNOWN_DOMAINS:
            for rec in by_domain_records[dom]:
                if rec["uuid"] not in existing:
                    new_by_domain[dom].append(rec)
        n_new = sum(len(new_by_domain[d]) for d in KNOWN_DOMAINS)
        print(f"New records to assign: {n_new}")
        if n_new == 0:
            print("Nothing to append.")
        else:
            split_desc = (
                f"{args.val_per_domain} per domain (fixed)"
                if args.val_per_domain is not None
                else f"val_fraction_per_domain={args.val_fraction_per_domain}"
            )
            print(f"Split (new rows only): {split_desc}, seed={args.seed}")
            print()
            train_split, val_split = split_fn(dict(new_by_domain))
            for dom in KNOWN_DOMAINS:
                train_path = train_dir / f"train_{dom}.jsonl"
                val_path = val_dir / f"val_{dom}.jsonl"
                tr, va = train_split[dom], val_split[dom]
                if tr:
                    append_jsonl(train_path, tr)
                if va:
                    append_jsonl(val_path, va)
                print(
                    f"{dom}: appended train {len(tr):5d} | val {len(va):5d} "
                    f"-> {train_path} / {val_path}"
                )
    else:
        train_split, val_split = split_fn(dict(by_domain_records))
        if skipped_no_domain:
            print(
                f"Skipped from train/val split (unknown or empty domain): {skipped_no_domain}"
            )
        split_desc = (
            f"{args.val_per_domain} per domain (fixed)"
            if args.val_per_domain is not None
            else f"val_fraction_per_domain={args.val_fraction_per_domain}"
        )
        print(f"Split: {split_desc}, seed={args.seed}")
        print()

        for dom in KNOWN_DOMAINS:
            train_path = train_dir / f"train_{dom}.jsonl"
            val_path = val_dir / f"val_{dom}.jsonl"
            write_jsonl(train_path, train_split[dom])
            write_jsonl(val_path, val_split[dom])
            print(
                f"{dom}: train {len(train_split[dom]):5d} -> {train_path} | "
                f"val {len(val_split[dom]):5d} -> {val_path}"
            )

    print()
    print(f"Total records (raw scan): {len(pairs)}")
    if skipped_no_domain:
        print(
            f"Skipped from train/val split (unknown or empty domain): {skipped_no_domain}"
        )
    print()
    print("source_name counts (all raw records):")
    for name, n in sorted(by_name.items(), key=lambda x: (-x[1], x[0])):
        print(f"  {name!r}: {n}")
    print()
    print("source_subset counts:")
    for sub, n in sorted(by_subset.items(), key=lambda x: (-x[1], x[0])):
        label = "(empty)" if sub == "" else repr(sub)
        print(f"  {label}: {n}")
    print()
    print("domain counts (all raw records):")
    for dom, n in sorted(by_domain.items(), key=lambda x: (-x[1], x[0])):
        print(f"  {dom!r}: {n}")


if __name__ == "__main__":
    main()
