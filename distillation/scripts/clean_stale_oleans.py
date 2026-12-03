#!/usr/bin/env python3
"""Remove Lean build artifacts left behind by a different toolchain.

Switching a Lean project's toolchain does not clean ``.lake/build``: ``lake exe
cache get`` overwrites the ``.olean`` files it knows about but leaves orphaned
modules and every ``.olean.server`` / ``.olean.private`` sidecar from the old
build in place. Lean then aborts on import with

    uncaught exception: failed to read file '.../Mathlib.olean.server', incompatible header

which Pantograph only surfaces as a missing ready signal, so the pipeline
silently degrades to the slow per-check ``lean`` subprocess fallback.

Every olean-family file carries its producing Lean version in its header, so the
stale ones can be identified exactly. This deletes only files whose header does
not match the project's ``lean-toolchain``, plus their ``.hash``/``.trace``
siblings, so ``lake exe cache get`` re-fetches anything still needed.

    python scripts/clean_stale_oleans.py --dry-run
    python scripts/clean_stale_oleans.py repos/mathlib4 repos/lean_mathlib_env
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROJECTS = [ROOT / "repos" / "mathlib4", ROOT / "repos" / "lean_mathlib_env"]

# Sidecars deleted alongside a stale olean so lake treats the module as absent.
SIBLING_SUFFIXES = (".hash", ".trace", ".ilean", ".c", ".extra")


def normalize_toolchain(text: str) -> str:
    """``leanprover/lean4:v4.23.0`` -> ``4.23.0``."""
    tc = (text or "").strip()
    if ":" in tc:
        tc = tc.split(":", 1)[1]
    return tc.lstrip("v")


def olean_version(path: Path) -> str | None:
    """Lean version recorded in an olean header, or None if not an olean."""
    try:
        header = path.open("rb").read(24)
    except OSError:
        return None
    if not header.startswith(b"olean"):
        return None
    return header[7:24].split(b"\x00")[0].decode("utf8", "replace")


def build_roots(project: Path) -> list[Path]:
    """The project's own build tree plus every dependency package's.

    Dependencies under ``.lake/packages`` are built by the same toolchain and go
    stale the same way — Mathlib importing cleanly is no help if Batteries does
    not.
    """
    roots = [project / ".lake" / "build" / "lib" / "lean"]
    packages = project / ".lake" / "packages"
    if packages.is_dir():
        roots += sorted(p / ".lake" / "build" / "lib" / "lean" for p in packages.iterdir() if p.is_dir())
    return [r for r in roots if r.is_dir()]


def clean_project(project: Path, dry_run: bool) -> tuple[int, int]:
    """Return ``(stale_found, files_removed)`` for one Lean project."""
    expected = normalize_toolchain((project / "lean-toolchain").read_text())
    roots = build_roots(project)
    if not roots:
        print(f"{project}: no build directories — nothing to clean")
        return 0, 0

    print(f"{project}: expecting Lean {expected} ({len(roots)} build trees)")

    stale: list[Path] = []
    kept = 0
    for root in roots:
        for pattern in ("*.olean", "*.olean.server", "*.olean.private"):
            for path in root.rglob(pattern):
                version = olean_version(path)
                if version is None or version == expected:
                    kept += 1
                    continue
                stale.append(path)
                for suffix in SIBLING_SUFFIXES:
                    sibling = path.with_name(path.name + suffix)
                    if sibling.exists():
                        stale.append(sibling)

    if not stale:
        print(f"  clean — {kept} artifacts all built by Lean {expected}")
        return 0, 0

    versions = sorted({olean_version(p) or "sidecar" for p in stale})
    print(f"  {len(stale)} stale files (built by {', '.join(versions)}); {kept} kept")
    for path in stale[:5]:
        print(f"    {path.relative_to(project)}")
    if len(stale) > 5:
        print(f"    ... and {len(stale) - 5} more")

    if dry_run:
        print("  --dry-run: nothing deleted")
        return len(stale), 0

    removed = 0
    for path in stale:
        try:
            path.unlink()
            removed += 1
        except OSError as e:
            print(f"    could not remove {path}: {e}")
    print(f"  removed {removed} files — run `lake exe cache get` in {project} to refill")
    return len(stale), removed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("projects", nargs="*", type=Path, default=DEFAULT_PROJECTS,
                        help="Lean project directories (default: repos/mathlib4, repos/lean_mathlib_env)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Report what would be deleted without deleting it")
    args = parser.parse_args()

    total_stale = 0
    for project in args.projects:
        project = Path(project).resolve()
        if not (project / "lean-toolchain").exists():
            print(f"{project}: no lean-toolchain — skipping")
            continue
        stale, _ = clean_project(project, args.dry_run)
        total_stale += stale

    if args.dry_run and total_stale:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
