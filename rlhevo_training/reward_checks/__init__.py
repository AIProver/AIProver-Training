"""The reward, as four checks plus the one place they are combined.

    from reward_checks import build_from_evidence, consolidate, certificate

Each check answers ONE question and returns a scalar AND the verifier's own words.
`consolidate` turns them into `reward.Signals`, asks `rlhevo_training/reward.py` for the
outcome and its value, and concatenates the texts into one delimited certificate.

The ladder lives in `reward.py` and NOT here, deliberately: it is shared with harness evolution
and `config.py` cross-asserts its rung names, so a second table here would be a second source of
truth for what a rung is worth.

THE MODULE IS `combine`, THE FUNCTION IS `consolidate`. They were both called `consolidate`
until the package re-export bound `reward_checks.consolidate` to the FUNCTION and shadowed the
submodule of the same name -- so `import reward_checks.consolidate` returned something with no
module attributes at all.
"""
from .base import CheckResult, unavailable
from .combine import (Consolidated, beq_directions, brevity_of, build_from_evidence,
                      certificate, checks_from_record, consolidate, grade)

__all__ = ["CheckResult", "unavailable", "Consolidated", "beq_directions", "brevity_of",
           "build_from_evidence", "certificate", "checks_from_record", "consolidate",
           "grade"]
