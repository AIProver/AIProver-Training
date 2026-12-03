"""SAM: semantic-alignment post-training of a language model for autoformalization.

The repo root goes on sys.path so the shared graders (harness_runner/) and the baseline
scorer (evaluation/) import as-is. Nothing in this package re-implements a check
that exists elsewhere in the repo.
"""

import os
import sys
from pathlib import Path


def find_repo_root(start=None):
    """The nearest ancestor holding the corpora and the shared graders.

    Walks up instead of counting parents, so this folder can sit anywhere in the repo.
    SAM_DATA_ROOT overrides it for a checkout that keeps the corpora elsewhere.
    """
    env = os.environ.get("SAM_DATA_ROOT")
    if env:
        return Path(env).resolve()
    here = (start or Path(__file__)).resolve()
    for p in [here] + list(here.parents):
        if (p / "data" / "locobench").is_dir() and (p / "harness_runner").is_dir():
            return p
    raise RuntimeError("repo root not found: no ancestor of this file holds both "
                       "data/locobench/ and harness_runner/; set SAM_DATA_ROOT")


REPO = find_repo_root()
for p in (str(REPO), str(REPO / "evaluation")):
    if p not in sys.path:
        sys.path.insert(0, p)
