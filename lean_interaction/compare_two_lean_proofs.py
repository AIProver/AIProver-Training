"""Calculate the checkpoint-alignment score between two complete Lean proofs."""

from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path

from pantograph.server import Server

from faithful_score import (
    BEqPlusGoalComparator,
    PremisesGoal,
    calculate_score,
    create_compare_table,
    extract_line_states,
)


PROJECT_PATH = Path("/Users/vietbachhoang/PyPantograph/examples/Example")


async def extract_states_from_lean_proof(
    pantograph_server: Server,
    lean_proof: str,
    imports: tuple[str, ...],
) -> list[PremisesGoal]:
    """Extract the tactic checkpoints from one complete Lean declaration.

    ``lean_proof`` should contain exactly one theorem/lemma declaration with a
    tactic proof, for example ``theorem example ... := by ...``. Import commands
    are added from ``imports`` and should not be included in ``lean_proof``. The
    first extracted state is the initial theorem statement, so it becomes the
    mandatory ``table[0][0]`` comparison in ``calculate_score``.
    """
    header = "\n".join(f"import {module}" for module in imports)
    source = f"{header}\n\n{lean_proof.strip()}\n"

    with tempfile.TemporaryDirectory(prefix="lean-proof-comparison-") as tmp:
        lean_file = Path(tmp) / "Proof.lean"
        lean_file.write_text(source, encoding="utf-8")
        compilation_units = await pantograph_server.tactic_invocations_async(
            lean_file
        )

    tactic_units = [
        unit for unit in compilation_units if unit.invocations
    ]
    if not tactic_units:
        raise ValueError(
            "The input contains no tactic proof. Supply a complete declaration "
            "whose proof starts with `:= by`."
        )
    if len(tactic_units) != 1:
        raise ValueError(
            "Each input must contain exactly one theorem or lemma with tactic "
            f"invocations; found {len(tactic_units)}."
        )

    return extract_line_states(tactic_units[0])


async def calculate_score_between_lean_proofs(
    lean_proof_1: str,
    lean_proof_2: str,
    *,
    project_path: Path = PROJECT_PATH,
    imports: tuple[str, ...] = ("Mathlib", "Example"),
    pantograph_timeout: int = 2000,
    beq_timeout_per_proof: int = 60,
) -> list[tuple[int, float]]:
    """Return your anchored scores for two complete Lean tactic proofs.

    The returned value is exactly the output of your unchanged
    ``calculate_score`` function.  Entry ``(k, score)`` is the best cumulative
    score using ``k`` order-preserving checkpoints, with the statement pair at
    ``table[0][0]`` serving as the mandatory first checkpoint.
    """
    pantograph_server = await Server.create(
        imports=list(imports),
        project_path=project_path,
        timeout=pantograph_timeout,
    )

    states_1 = await extract_states_from_lean_proof(
        pantograph_server,
        lean_proof_1,
        imports,
    )
    states_2 = await extract_states_from_lean_proof(
        pantograph_server,
        lean_proof_2,
        imports,
    )

    beq_comparator = BEqPlusGoalComparator(
        project_path,
        imports=imports,
        timeout_per_proof=beq_timeout_per_proof,
    )
    comparison_table = create_compare_table(
        states_1,
        states_2,
        beq_comparator,
    )

    print("Proof 1 checkpoints:", len(states_1))
    print("Proof 2 checkpoints:", len(states_2))
    print("BEq+ comparison table:")
    for row in comparison_table:
        print(row)

    return calculate_score(comparison_table)


LEAN_PROOF_1 = r"""
example
    (p q r : Prop)
    (hpq : p → q)
    (hqr : q → r) :
    p → r := by
  intro hp
  have hq : q := hpq hp
  exact hqr hq
"""


LEAN_PROOF_2 = r"""
example
    (p q r : Prop)
    (hpq : p → q)
    (hqr : q → r) :
    p → r := by
  intro hp
  by_contra hnr
  have hnq : ¬q := by
    intro hq
    exact hnr (hqr hq)
  have hnp : ¬p := by
    intro hp'
    exact hnq (hpq hp')
  exact hnp hp
"""

async def main() -> None:
    scores = await calculate_score_between_lean_proofs(
        LEAN_PROOF_1,
        LEAN_PROOF_2,
    )
    print("Anchored checkpoint scores:", scores)


if __name__ == "__main__":
    asyncio.run(main())
