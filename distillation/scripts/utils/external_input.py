"""External dataset loading helpers for distillation."""

import csv
import glob
import json
import sys
from pathlib import Path


def set_csv_field_size_limit() -> None:
    """Raise csv field limit so large theorem/state cells can be parsed."""
    max_size = sys.maxsize
    while True:
        try:
            csv.field_size_limit(max_size)
            return
        except OverflowError:
            max_size //= 10


def load_external_lines(input_path: Path, input_format: str = "auto") -> list[str]:
    """Load external dataset entries as JSON lines."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input dataset file not found: {input_path}")

    fmt = input_format
    if fmt == "auto":
        suffix = input_path.suffix.lower()
        if suffix == ".jsonl":
            fmt = "jsonl"
        elif suffix == ".csv":
            fmt = "csv"
        else:
            raise ValueError(f"Cannot infer input format from extension: {input_path}")

    if fmt == "jsonl":
        with open(input_path) as f:
            return [line for line in f if line.strip()]

    if fmt == "csv":
        lines: list[str] = []
        set_csv_field_size_limit()
        with open(input_path, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                lines.append(json.dumps(row))
        return lines

    raise ValueError(f"Unsupported input format: {fmt}")


def collect_external_input_lines(
    input_file: str | None,
    input_glob: str | None,
    input_format: str,
) -> tuple[list[str], list[Path]]:
    """Load external data from one file, a directory, or multiple files via glob."""
    if bool(input_file) == bool(input_glob):
        raise ValueError("Specify exactly one of --input-file or --input-glob")

    if input_file:
        path = Path(input_file)
        if path.is_dir():
            matched_files = sorted(
                p for p in path.rglob("*")
                if p.is_file() and p.suffix.lower() in (".jsonl", ".csv")
            )
            if not matched_files:
                raise FileNotFoundError(f"No .jsonl or .csv files found under directory: {path}")
            all_lines: list[str] = []
            for p in matched_files:
                all_lines.extend(load_external_lines(p, input_format))
            return all_lines, matched_files
        return load_external_lines(path, input_format), [path]

    matched_paths = [Path(p) for p in sorted(glob.glob(input_glob or ""))]
    matched_files = [p for p in matched_paths if p.is_file()]
    if not matched_files:
        raise FileNotFoundError(f"No files matched --input-glob: {input_glob}")

    all_lines: list[str] = []
    for p in matched_files:
        all_lines.extend(load_external_lines(p, input_format))
    return all_lines, matched_files
