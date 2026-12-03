#!/usr/bin/env python3
"""Concat step2a per-shard eval JSONL and syntax logs into one file per dataset stem."""

import argparse
import glob
import json
import os
import re
import sys

SHARD_JSONL_RE = re.compile(r"^(.+)_syntaxEval-(\d+)\.jsonl$")
SHARD_SYNTAX_LOG_RE = re.compile(r"^(.+)_evalSyntaxLOG-(\d+)\.txt$")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Concat step2a eval shards into one JSONL + one syntax log per dataset stem"
    )
    parser.add_argument("--eval_dir", type=str, required=True)
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--method_tag", type=str, required=True)
    return parser.parse_args()


def group_shards(paths: list[str], pattern: re.Pattern[str]) -> dict[str, list[tuple[int, str]]]:
    groups: dict[str, list[tuple[int, str]]] = {}
    for path in paths:
        base = os.path.basename(path)
        m = pattern.match(base)
        if not m:
            continue
        stem, idx = m.group(1), int(m.group(2))
        groups.setdefault(stem, []).append((idx, path))
    for stem in groups:
        groups[stem].sort(key=lambda x: x[0])
    return dict(sorted(groups.items()))


def count_jsonl_rows(path: str) -> int:
    rows = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows += 1
    return rows


def concat_jsonl_shards(shard_paths: list[str], out_path: str) -> int:
    rows = 0
    with open(out_path, "w", encoding="utf-8") as out_f:
        for shard in shard_paths:
            with open(shard, encoding="utf-8") as in_f:
                for line in in_f:
                    line = line.strip()
                    if not line:
                        continue
                    json.loads(line)  # validate
                    out_f.write(line + "\n")
                    rows += 1
    return rows


def concat_text_shards(shard_paths: list[str], out_path: str) -> None:
    with open(out_path, "w", encoding="utf-8") as out_f:
        for i, shard in enumerate(shard_paths):
            if i:
                out_f.write(f"\n{'=' * 80}\n")
                out_f.write(f"=== shard source: {os.path.basename(shard)} ===\n")
                out_f.write(f"{'=' * 80}\n\n")
            with open(shard, encoding="utf-8", errors="replace") as in_f:
                out_f.write(in_f.read())


def verify_combined_jsonl(
    stem: str,
    out_jsonl: str,
    shard_paths: list[str],
    eval_dir: str,
    expected_rows: int,
) -> None:
    combined_rows = count_jsonl_rows(out_jsonl)
    shard_rows = sum(count_jsonl_rows(p) for p in shard_paths)
    if combined_rows != expected_rows:
        raise RuntimeError(
            f"{stem}: combined file has {combined_rows} rows, expected {expected_rows} from concat"
        )
    if combined_rows != shard_rows:
        raise RuntimeError(
            f"{stem}: combined rows ({combined_rows}) != shard sum ({shard_rows})"
        )

    output_jsonl = os.path.join(eval_dir, f"{stem}_output.jsonl")
    if os.path.isfile(output_jsonl):
        output_rows = count_jsonl_rows(output_jsonl)
        if combined_rows != output_rows:
            raise RuntimeError(
                f"{stem}: combined rows ({combined_rows}) != step1 output "
                f"({output_rows}); step2a may be incomplete"
            )

    with open(out_jsonl, encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    f"{stem}: invalid JSON on line {line_no} of {out_jsonl}: {exc}"
                ) from exc


def verify_combined_log(out_log: str, log_paths: list[str]) -> None:
    if not log_paths:
        return
    if not os.path.isfile(out_log):
        raise RuntimeError(f"combined syntax log missing: {out_log}")
    if os.path.getsize(out_log) == 0:
        raise RuntimeError(f"combined syntax log is empty: {out_log}")


def remove_shard_files(jsonl_shards: list[str], log_shards: list[str]) -> None:
    for path in jsonl_shards + log_shards:
        os.remove(path)


def main() -> int:
    args = parse_args()
    prefix = f"{args.model_name}-{args.method_tag}-"
    eval_dir = args.eval_dir

    jsonl_glob = os.path.join(eval_dir, f"{prefix}*_syntaxEval-*.jsonl")
    log_glob = os.path.join(eval_dir, f"{prefix}*_evalSyntaxLOG-*.txt")

    jsonl_groups = group_shards(glob.glob(jsonl_glob), SHARD_JSONL_RE)
    log_groups = group_shards(glob.glob(log_glob), SHARD_SYNTAX_LOG_RE)

    if not jsonl_groups:
        print(f"No eval shards found matching {jsonl_glob}", file=sys.stderr)
        return 1

    pending_cleanup: list[tuple[str, list[str], list[str]]] = []

    for stem, indexed_shards in jsonl_groups.items():
        shard_paths = [p for _, p in indexed_shards]
        log_paths = [p for _, p in log_groups.get(stem, [])]
        out_jsonl = os.path.join(eval_dir, f"{stem}_syntaxEval.jsonl")
        out_log = os.path.join(eval_dir, f"{stem}_evalSyntaxLOG.txt")

        row_count = concat_jsonl_shards(shard_paths, out_jsonl)
        print(f"[concat] {stem}: {len(shard_paths)} shards -> {out_jsonl} ({row_count} rows)")

        if log_paths:
            concat_text_shards(log_paths, out_log)
            print(f"[concat] {stem}: {len(log_paths)} syntax logs -> {out_log}")
        else:
            print(f"[warn] {stem}: no evalSyntaxLOG shards found")

        try:
            verify_combined_jsonl(stem, out_jsonl, shard_paths, eval_dir, row_count)
            verify_combined_log(out_log, log_paths)
        except RuntimeError as exc:
            print(f"[verify] FAILED {exc}", file=sys.stderr)
            return 1

        print(f"[verify] OK {stem}: {row_count} rows")
        pending_cleanup.append((stem, shard_paths, log_paths))

    for stem, jsonl_shards, log_shards in pending_cleanup:
        remove_shard_files(jsonl_shards, log_shards)
        print(
            f"[cleanup] {stem}: removed {len(jsonl_shards)} eval shards "
            f"and {len(log_shards)} syntax log shards"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
