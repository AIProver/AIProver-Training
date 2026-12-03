"""Published-dataset directory layout.

One place defining where each artifact of a distilled dataset lives, so the
several scripts that write into a dataset directory (judge_roundtrip,
judge_formalrx, the beq/ tools, the summarizers) all agree.

Layout::

    <root>/
      README.md
      train_<domain>.jsonl                  <- the dataset
      train_<domain>_results_summary.json   <- per-domain result summary
      <cross-domain summaries>.json|.md
      all_attempts/
        train_<domain>_all.jsonl            <- every attempt, with verdicts
      stages/
        train_<domain>_roundtrip.jsonl
        train_<domain>_formalrx.jsonl
        train_<domain>_beqplus.jsonl
        train_<domain>_gate_certified.txt
      metrics/
        train_<domain>_*_metrics.json

Rationale: someone handed one of these directories should see the datasets and
their summaries immediately, with intermediate stage outputs and per-stage
metrics filed out of the way rather than interleaved alphabetically among them.

Historically everything sat flat in one directory. `resolve` therefore accepts
either shape, so existing commands that name a file directly keep working
against previously-published directories.
"""

from __future__ import annotations

from pathlib import Path

ALL_ATTEMPTS = "all_attempts"
STAGES = "stages"
METRICS = "metrics"

SUBDIRS = (ALL_ATTEMPTS, STAGES, METRICS)

_STAGE_SUFFIXES = (
    "_gated.jsonl",
    "_roundtrip.jsonl",
    "_formalrx.jsonl",
    "_beqplus.jsonl",
    "_gate_certified.txt",
)


def subdir_for(filename: str) -> str:
    """Subdirectory a given artifact belongs in ("" means the dataset root)."""
    name = Path(filename).name
    if name.endswith("_metrics.json"):
        return METRICS
    if name.endswith("_all.jsonl"):
        return ALL_ATTEMPTS
    if any(name.endswith(s) for s in _STAGE_SUFFIXES):
        return STAGES
    return ""


# Output of the removed statement-gate stage. Files named this way still exist in
# published directories, so judges keep accepting them as input.
_LEGACY_STAGE_MARKER = "_gated"


def domain_stem(path: Path) -> str:
    """Domain stem for an input file, with attempt/stage markers stripped.

    ``<stem>_all.jsonl`` is the normal judge input and ``<stem>_all_gated.jsonl``
    the legacy gated one; both name the same domain, and every artifact the
    downstream stages write is keyed on that domain. The rule for recovering it
    lives here once rather than being restated by each consumer.
    """
    stem = path.stem
    for marker in (_LEGACY_STAGE_MARKER, "_all"):
        if stem.endswith(marker):
            stem = stem[: -len(marker)]
    return stem


def dataset_root(directory: Path) -> Path:
    """Dataset root for a directory that may itself be a known subdirectory.

    Writers default their output directory to the input file's parent. Once
    ``*_all.jsonl`` lives in ``all_attempts/`` that parent is no longer the
    dataset root, which would scatter every downstream artifact into it — so
    step back out of a known subdirectory.
    """
    return directory.parent if directory.name in SUBDIRS else directory


def out_path(root: Path, filename: str) -> Path:
    """Where to write ``filename`` under ``root``, creating the subdir."""
    target = root / subdir_for(filename) / Path(filename).name
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def resolve(root: Path, filename: str) -> Path | None:
    """Locate an existing artifact under either the current or the flat layout."""
    for candidate in (root / subdir_for(filename) / Path(filename).name,
                      root / Path(filename).name):
        if candidate.exists():
            return candidate
    return None


def find_all_attempt_files(root: Path) -> list[Path]:
    """Every ``*_all.jsonl`` under a dataset, in either layout."""
    found = sorted((root / ALL_ATTEMPTS).glob("*_all.jsonl")) if (root / ALL_ATTEMPTS).is_dir() else []
    return found or sorted(root.glob("*_all.jsonl"))
