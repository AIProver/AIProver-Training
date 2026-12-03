#!/usr/bin/env python3
"""Filesystem and serialisation primitives. No domain knowledge lives here.

Everything in this module exists because the memory tree IS the experiment's state: a
half-written `fitness.json` or a truncated `eval.jsonl` is not a recoverable inconvenience,
it is a node whose fitness can never be recomputed. So every write is atomic and every read
is explicit about what "absent" means.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable, Iterator


class HevoError(RuntimeError):
    """Every deliberate failure in this package. Distinguishes "we detected a problem" from
    a bug, so the CLI can print one line instead of a traceback."""


# ===========================================================================
# ATOMIC WRITES
# ===========================================================================
def write_text(path: Path, text: str) -> Path:
    """Write via a temp file in the SAME directory, then rename.

    Same directory matters: `rename(2)` is only atomic within a filesystem, and on this
    cluster `/tmp` and the project tree are different ones. A crash therefore leaves either
    the old file or the new one, never a truncated hybrid -- which is what makes every phase
    in the loop safely re-runnable.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return path


def write_json(path: Path, obj: Any, *, indent: int = 2) -> Path:
    return write_text(path, json.dumps(obj, indent=indent, ensure_ascii=False,
                                       sort_keys=False) + "\n")


def write_jsonl(path: Path, rows: Iterable[Any]) -> Path:
    return write_text(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


# ===========================================================================
# READS
# ===========================================================================
def read_json(path: Path, default: Any = None) -> Any:
    """Parse a JSON file. A MISSING file returns `default`; a CORRUPT one raises.

    The asymmetry is deliberate. "Not written yet" is a normal phase state the loop must
    handle. "Written but unparseable" means a node's record is damaged, and continuing past
    it would compute a fitness from partial evidence -- so it stops the run.
    """
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise HevoError(f"{path}: corrupt JSON ({e}). Refusing to proceed on damaged "
                        f"evidence; fix or delete the file.") from e


def read_jsonl(path: Path, *, missing_ok: bool = False) -> list[dict]:
    if not path.is_file():
        if missing_ok:
            return []
        raise HevoError(f"{path}: does not exist")
    out: list[dict] = []
    # `split("\n")`, NEVER `splitlines()`.
    #
    # `str.splitlines()` also breaks on \v \f \x1c \x1d \x1e \x85 \u2028 \u2029, and
    # `write_jsonl` serialises with `ensure_ascii=False`, so any of those the agent emits sits
    # RAW inside a record. One U+2028 therefore cuts a record in half and BOTH halves fail to
    # parse -- as a truncated string, so the error points at a byte offset deep inside a line
    # that looks fine on disk afterwards.
    #
    # Measured, job 960143: 4 stray U+2028 turned 32 records into 36 lines with 5 parse
    # failures, `grade_scattered` raised, and a 256-rollout step -- 5.5 hours of real
    # rollouts -- was discarded with no gradient step. Re-read with `split("\n")`: 32 records,
    # 0 failures, nothing else changed.
    #
    # `iter_jsonl` below always did the right thing because iterating a file handle breaks on
    # \n alone. These two readers disagreed, and only one of them was ever correct.
    for i, line in enumerate(path.read_text(encoding="utf-8", errors="replace").split("\n"), 1):
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError as e:
            raise HevoError(f"{path}:{i}: not valid JSON ({e})") from e
    return out


def iter_jsonl(path: Path) -> Iterator[dict]:
    """Stream a jsonl. Rollout records embed whole agent trajectories, so a 300-problem file
    is tens of megabytes and reading it whole three times in one report is measurable."""
    if not path.is_file():
        return
    with path.open(encoding="utf-8", errors="replace") as fh:
        for i, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                raise HevoError(f"{path}:{i}: not valid JSON ({e})") from e


# ===========================================================================
# HASHES
# ===========================================================================
def sha256_bytes(data: bytes, *, n: int = 16) -> str:
    return hashlib.sha256(data).hexdigest()[:n]


def sha256_text(text: str, *, n: int = 16) -> str:
    return sha256_bytes(text.encode("utf-8", errors="replace"), n=n)


def sha256_file(path: Path, *, n: int = 16) -> str:
    """Hash a file, streamed. Returns the sentinel `"absent"` rather than raising, because
    the integrity check needs to distinguish "changed" from "deleted" in its report."""
    if not path.is_file():
        return "absent"
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def sha256_obj(obj: Any, *, n: int = 16) -> str:
    """Hash a JSON-able object CANONICALLY: sorted keys, no incidental whitespace.

    Used for the fitness fingerprint, so two configs that mean the same thing hash the same
    and a reordered YAML mapping does not invalidate a run.
    """
    return sha256_text(json.dumps(obj, sort_keys=True, separators=(",", ":")), n=n)


# ===========================================================================
# MISC
# ===========================================================================
def slugify(text: str, *, maxlen: int = 48, fallback: str = "unnamed") -> str:
    """A safe directory-name component: lowercase, `[a-z0-9_]`, bounded.

    Node directory names come from a mutator-supplied mechanism name, which is untrusted
    input used to build a path -- so `../`, spaces, unicode and 300-character names all have
    to be impossible rather than merely unlikely.
    """
    out = []
    for ch in (text or "").strip().lower():
        if ch.isalnum() and ch.isascii():
            out.append(ch)
        elif ch in " -_/.":
            out.append("_")
    s = "_".join(filter(None, "".join(out).split("_")))[:maxlen].strip("_")
    return s or fallback


def unified_diff(old: str, new: str, *, old_name: str, new_name: str) -> str:
    """A unified diff, with a trailing newline guaranteed on both sides.

    difflib emits a `\\ No newline at end of file`-less diff that cannot be applied when one
    side lacks a final newline, and Python source files routinely do.
    """
    import difflib

    a = old if old.endswith("\n") or not old else old + "\n"
    b = new if new.endswith("\n") or not new else new + "\n"
    return "".join(difflib.unified_diff(a.splitlines(keepends=True),
                                        b.splitlines(keepends=True),
                                        fromfile=old_name, tofile=new_name, n=3))


def diff_stats(diff_text: str) -> dict:
    """Added/removed line counts and hunk count from a unified diff."""
    added = removed = hunks = 0
    for line in diff_text.splitlines():
        if line.startswith("@@"):
            hunks += 1
        elif line.startswith("+") and not line.startswith("+++"):
            added += 1
        elif line.startswith("-") and not line.startswith("---"):
            removed += 1
    return {"added": added, "removed": removed, "hunks": hunks}


def substantive_diff_lines(diff_text: str) -> int:
    """Changed lines that are not pure whitespace edits.

    `min_diff_lines` guards against a no-op child, so counting raw +/- lines would let a
    reindentation or a stripped trailing space satisfy it -- exactly the kind of "mutation"
    that costs a full evaluation and teaches nothing.

    So added and removed lines are compared by their STRIPPED content as multisets: a line
    that appears on both sides with only whitespace differing is not a change. What is left is
    the real edit.
    """
    from collections import Counter

    added: Counter[str] = Counter()
    removed: Counter[str] = Counter()
    for line in diff_text.splitlines():
        if line.startswith("+++") or line.startswith("---") or line.startswith("@@"):
            continue
        if line.startswith("+"):
            added[" ".join(line[1:].split())] += 1
        elif line.startswith("-"):
            removed[" ".join(line[1:].split())] += 1
    # Blank-after-stripping lines are never substantive on their own.
    added.pop("", None)
    removed.pop("", None)
    net_added = added - removed
    net_removed = removed - added
    return sum(net_added.values()) + sum(net_removed.values())


def human_bytes(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f}{unit}" if unit == "B" else f"{n:.1f}{unit}"
        n /= 1024.0
    return f"{n:.1f}GB"
