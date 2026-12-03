"""Corpus layout, run paths, and the two strings every prompt shares."""

import os
from dataclasses import dataclass, field
from pathlib import Path

from . import REPO


@dataclass(frozen=True)
class Config:
    domains: tuple = ("algebraic_structures", "foundations_logic", "number_theory")

    # Asserted at load: a truncated sync otherwise trains fine and reports nothing useful.
    expected_gold: dict = field(default_factory=lambda: {
        "algebraic_structures": 10151, "foundations_logic": 5911, "number_theory": 2695})
    expected_test: dict = field(default_factory=lambda: {
        "algebraic_structures": 200, "foundations_logic": 471, "number_theory": 100})

    # A: Mathlib, NL + gold Lean -> train/val.  C: Mizar, NL only -> TEST. Never train on C.
    train_dir: Path = REPO / "data" / "locobench" / "train"
    # B: Mizar NL (the same rows as train_*_unlabelled*.jsonl) + DeepSeek-V4-Flash Lean that
    # compiles. Opt-in via train.py --train-source.
    mizar_dir: Path = REPO / "data" / "distilled" / "mizar_dsv4flash"
    # Curated files (train_<domain>.jsonl): compiled + real theorem + non-vacuous + has CoT.
    expected_mizar: dict = field(default_factory=lambda: {
        "algebraic_structures": 3241, "foundations_logic": 1485, "number_theory": 2073})
    # Judged files (train_<domain>_judged.jsonl), rows with judged==True: compiled + the
    # FormalRx-8B judge marked the statement Aligned. This is the typechecked + judge-verified
    # set the arms train on. Counts are a soft check; data_sha256 pins the exact bytes.
    expected_mizar_judged: dict = field(default_factory=lambda: {
        "algebraic_structures": 1282, "foundations_logic": 472, "number_theory": 2996})
    test_dir: Path = REPO / "data" / "locobench" / "val"

    # Split by uuid hash, not shuffle: membership depends on the uuid alone.
    val_frac: float = 0.10
    split_salt: str = "sam-align-v1"

    # The [PRED] anchor. tekken reserves 1000 special slots and uses 28, so Leanstral's row
    # exists and needs no resize. For a model without a free reserved token, SAM_PRED_TOKEN
    # names a new one (e.g. "[PRED]"), which is added to the vocabulary, and `merge.py` writes
    # the trained row and the extended tokenizer into the merged checkpoint.
    pred_token: str = "<SPECIAL_999>"

    # Stated in TRAINING and in every eval, including the untrained bar: a model asked to
    # formalize and a model handed a bare theorem are not doing the same task.
    instruction: str = (
        "Translate the following theorem and its proof into Lean 4. "
        "Reply with a complete Lean 4 file and nothing else: the imports it needs, then "
        "the theorem statement and its proof.")

    run_root: Path = Path(os.environ.get("SAM_RUN_ROOT", REPO / "runs"))
    lean_project: str = os.environ.get("SAM_LEAN_PROJECT", "")

    def train_file(self, domain):
        return self.train_dir / f"train_{domain}.jsonl"

    def mizar_file(self, domain, judged=False):
        return self.mizar_dir / f"train_{domain}{'_judged' if judged else ''}.jsonl"

    def test_file(self, domain):
        return self.test_dir / f"val_{domain}_unlabelled.jsonl"


CONFIG = Config()
