"""Compare Lean proof checkpoints with the symbolic BEq+ metric.

Keep ``run_beq_plus.py`` (the supplied BEq+ implementation) importable from
this file's directory or from ``PYTHONPATH``.

Important: BEq+ is a theorem-statement equivalence metric.  A tactic-state
checkpoint therefore has to be reconstructed as a standalone theorem whose
binders are the checkpoint's local premises and whose conclusion is its goal.
"""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from lean_interact import AutoLeanServer, Command, LeanREPLConfig
from lean_interact.project import LocalProject
from pantograph.server import Server

from run_beq_plus import BEqCPUResult, check_theorem_equivalence


PROJECT_PATH = Path("/Users/vietbachhoang/PyPantograph/examples/Example")


@dataclass(frozen=True)
class PremisesGoal:
    step: int
    tactic: str
    premises: tuple[str, ...]
    goal: str
    raw_state: str


def parse_single_goal_state(state: str) -> tuple[tuple[str, ...], str]:
    """Split a single visible Lean tactic state into premises and goal."""
    state = state.strip()
    turnstiles = list(re.finditer(r"(?m)^\s*⊢\s*", state))

    if not turnstiles:
        raise ValueError(f"No goal found in state:\n{state}")
    if len(turnstiles) > 1:
        raise ValueError(
            "This state contains multiple visible goals. The string "
            "representation does not provide a reliable machine-readable "
            "boundary between goals."
        )

    turnstile = turnstiles[0]
    context_text = state[: turnstile.start()].strip()
    goal = state[turnstile.end() :].strip()
    premises = tuple(
        line.strip()
        for line in context_text.splitlines()
        if line.strip() and not line.strip().startswith("case ")
    )
    return premises, goal


def extract_line_states(compilation_unit) -> list[PremisesGoal]:
    results: list[PremisesGoal] = []
    for step, invocation in enumerate(compilation_unit.invocations or [], start=1):
        tactic_head = invocation.tactic.splitlines()[0].strip()
        premises, goal = parse_single_goal_state(invocation.before)
        results.append(
            PremisesGoal(
                step=step,
                tactic=tactic_head,
                premises=premises,
                goal=goal,
                raw_state=invocation.before,
            )
        )
    return results


def proof_state_to_theorem(state: PremisesGoal, name: str = "checkpoint") -> str:
    """Turn ``Γ ⊢ goal`` into ``theorem name (Γ) : goal := by sorry``.

    For example, the state

        p q : Prop
        h : p ∧ q
        ⊢ q

    becomes

        theorem checkpoint
          (p q : Prop)
          (h : p ∧ q)
          : q := by
          sorry
    """
    binders = "\n".join(f"  ({premise})" for premise in state.premises)
    if binders:
        binders += "\n"
    return f"theorem {name}\n{binders}  : {state.goal} := by\n  sorry"


class BEqPlusGoalComparator:
    """Own one LeanInteract process and reuse it for every checkpoint pair."""

    def __init__(
        self,
        project_path: Path,
        *,
        imports: tuple[str, ...] = ("Mathlib", "Example"),
        cache_dir: Path | None = None,
        timeout_per_proof: int = 60,
        env_timeout: int = 600,
        auto_build: bool = True,
        validate_states: bool = True,
    ) -> None:
        self.timeout_per_proof = timeout_per_proof
        self.validate_states = validate_states
        self._pair_cache: dict[tuple[str, str], float] = {}
        self._validated_theorems: set[str] = set()

        if cache_dir is None:
            cache_dir = project_path / ".beq_plus_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)

        config = LeanREPLConfig(
            project=LocalProject(directory=project_path, auto_build=auto_build),
            cache_dir=cache_dir,
            verbose=False,
        )
        self.server = AutoLeanServer(
            config=config,
            max_total_memory=1.5,
            max_process_memory=None,
        )

        base_code = "\n".join(
            [*(f"import {module}" for module in imports),
             "set_option maxRecDepth 10000"]
        )
        base_out = self.server.run(
            Command(cmd=base_code),
            timeout=env_timeout,
            add_to_session_cache=True,
        )
        self.context_env = getattr(base_out, "env", None)
        if self.context_env is None:
            raise RuntimeError(f"Failed to initialize the BEq+ Lean environment: {base_out}")

    def _validate_theorem(self, theorem: str) -> None:
        """Ensure reconstruction failure is not mistaken for inequivalence."""
        if not self.validate_states or theorem in self._validated_theorems:
            return
        result = check_theorem_equivalence(
            theorem,
            theorem,
            self.server,
            self.context_env,
            self.timeout_per_proof,
        )
        if not result.beq_plus():
            raise ValueError(
                "A reconstructed checkpoint was not BEq+-equivalent to itself. "
                "Its pretty-printed local context could not be reconstructed "
                "as a standalone theorem:\n\n"
                f"{theorem}"
            )
        self._validated_theorems.add(theorem)

    def compare_goals(
        self,
        state1: PremisesGoal,
        state2: PremisesGoal,
        *,
        directional: bool = False,
    ) -> float:
        """Return a BEq+-based checkpoint similarity.

        By default this is the published, binary BEq+ verdict:

          * 1.0: each checkpoint theorem is provable from the other;
          * 0.0: bidirectional BEq+ was not established.

        With ``directional=True``, return 0.0, 0.5, or 1.0 according to how
        many implication directions BEq+ establishes.  That graded variant is
        useful experimentally, but it is not the headline binary BEq+ metric.
        """
        # The BEq+ helper renames each input declaration internally, so both
        # reconstructed statements can use the same neutral source name.  This
        # also makes the cache genuinely symmetric when arguments are swapped.
        theorem1 = proof_state_to_theorem(state1, "checkpoint")
        theorem2 = proof_state_to_theorem(state2, "checkpoint")
        self._validate_theorem(theorem1)
        self._validate_theorem(theorem2)

        # Bidirectional equivalence is symmetric, so canonicalize the cache key.
        key = tuple(sorted((theorem1, theorem2)))
        cache_key = (f"directional={directional}", "\n---\n".join(key))
        if cache_key in self._pair_cache:
            return self._pair_cache[cache_key]

        result: BEqCPUResult = check_theorem_equivalence(
            theorem1,
            theorem2,
            self.server,
            self.context_env,
            self.timeout_per_proof,
        )
        if directional:
            score = sum(
                proof is not None for proof in result.beq_plus_unidirections
            ) / 2.0
        else:
            score = float(result.beq_plus())

        self._pair_cache[cache_key] = score
        return score


def compare_goals(
    state1: PremisesGoal,
    state2: PremisesGoal,
    comparator: BEqPlusGoalComparator,
) -> float:
    """Drop-in comparison function used by ``create_compare_table``."""
    return comparator.compare_goals(state1, state2)


def create_compare_table(
    states1: list[PremisesGoal],
    states2: list[PremisesGoal],
    comparator: BEqPlusGoalComparator,
) -> list[list[float]]:
    """Build the checkpoint-pair matrix using one shared BEq+ server."""
    return [
        [compare_goals(state1, state2, comparator) for state2 in states2]
        for state1 in states1
    ]


def calculate_score (table: list[list[float]]) -> list[tuple[int, float]]:
    """

    """
    for i in range(len(table)):
        if len(table[i]) != len(table[0]):
            raise ValueError("table must be rectangular")
    if not table:
        return []
    len_state1 = len(table)
    len_state2 = len(table[0]) if table[0] else 0
    if len_state2 == 0:
        return []
    # score = np.ones(checkpoints) * (table[0][0])
    checkpoints = min(len_state1, len_state2)
    total_score = np.full(
        (checkpoints, len_state1, len_state2),
        -np.inf,
        dtype=float,
    )
    for i in range(checkpoints):
        for j in range(len_state1):
            for k in range(len_state2):
                if i == 0:
                    total_score[i][j][k] = table[0][0]
                else:
                    if i <= j and i <= k:
                        total_score[i][j][k] = max(
                            total_score[i - 1][j - 1][k - 1] + table[j][k],
                            total_score[i][j - 1][k],
                            total_score[i][j][k - 1]
                        )
    final_score = [(i + 1, float(np.max(total_score[i]))) for i in range(checkpoints)]
    return final_score


async def main() -> None:
    pantograph_server = await Server.create(
        imports=["Mathlib", "Example"],
        project_path=PROJECT_PATH,
        timeout=2000,
    )
    tactic_units = await pantograph_server.tactic_invocations_async(
        PROJECT_PATH / "Example.lean"
    )

    states1 = extract_line_states(tactic_units[4])
    states2 = extract_line_states(tactic_units[5])

    comparator = BEqPlusGoalComparator(PROJECT_PATH)
    table = create_compare_table(states1, states2, comparator)
    print(table)
    print(calculate_score(table))


if __name__ == "__main__":
    asyncio.run(main())
