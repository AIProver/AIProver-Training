# lean_interaction -- the Lean side shared by every pipeline

| file | what |
|---|---|
| `checkLEAN.py` | Builds (once) a Lean 4.23.0 + Mathlib project with the Lean REPL under `tmpFolder/<uuid>/TmpProjDir` (or `../autoformalization-lean/tmpFolder/`), and exposes `write_basic_lean` / `check_repl` to type-check a candidate. Used by `evaluation/evaluate.py` (step 2a) and the graders. |
| `setupFolders_beforeLEANtypecheck.sh` | Runs `checkLEAN.py` once and, when `LEAN_PROJECT_HOME` is set, moves the project there. Takes a few minutes and ~6 GB (Mathlib cache). |
| `testSingleLeanCode.py` | Type-checks one snippet through the same path; prints `OK` when the setup works. |
| `run_beq_plus.py` | BEq+ (Poiroux et al.): tries to prove `gold => candidate` and `candidate => gold` in Lean with the published tactic cascade. Vendored verbatim; the semantic-correctness check (`harness_runner/grade_semantic_equivalence.py`, `rlhevo_training/reward_checks/semantic.py`) imports it. |
| `build_beq_inputs.py`, `merge_beq_plus.py` | The 3-step BEq+ batch pipeline (build shards -> run -> merge rates), for scoring a whole corpus. |
| `faithful_score.py`, `compare_two_lean_proofs.py`, `compare_two_lean_proofs_llm.py` | Proof-checkpoint alignment between two Lean proofs (symbolic via BEq+, or via an LLM). Experimental; not used by the reported numbers. |
| `herald_getLeanDAG.py` | Early utility for the Herald dataset; kept for provenance. |
| `examples/` | Small `.lean` files for smoke tests. |

Setup (from the repository root):

```bash
source ~/lean_env/bin/activate          # Python 3.11 venv, see the top-level README
curl https://elan.lean-lang.org/elan-init.sh -sSf | sh && source ~/.elan/env
elan default leanprover/lean4:4.23.0
bash lean_interaction/setupFolders_beforeLEANtypecheck.sh
cd lean_interaction && python testSingleLeanCode.py   # prints OK
```
