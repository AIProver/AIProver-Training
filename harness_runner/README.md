# harness_runner -- roll a harness out over a dataset, and the two graders

The harness (`harness_initial/lean_harness.py`, or any evolved descendant such as
`rlhevo_training/step0evolved_best_harness.py`) solves ONE problem in ONE workspace. This
directory runs it over many problems and grades the results. HarnessEvolve, the interleaved RL
loop, SAM's evaluation and the AIProver plugin all import from here; nothing in it depends on
them.

| file | what |
|---|---|
| `runner.py` | Drives a harness over a dataset: one workspace per problem (`problem.txt` -> `proj/Work.lean`, `solution.lean`, `result.json`), atomic claims so several processes share a run, resume, a worker pool, and the combined `rollouts_*.jsonl` record. Runs the harness inside `apptainer`; without a container use `rlhevo_training/harness_evolution/tools/apptainer-local` (a drop-in that runs the same command on the host). |
| `grade_type_correctness.py` | Check (1) type-correctness and (2) completeness: recompiles the answer with the pinned Lean toolchain, rejects vacuous files (`sorry`, `True`, no declaration), audits axioms. Owned by the runner, never by the harness, so the harness can be evolved freely. |
| `grade_semantic_equivalence.py` | Check (3) semantic correctness: BEq+ statement equivalence of the generated theorem against the gold theorem (needs a Mathlib-loaded REPL; runs once per round over all rollouts). |
| `run_step1.py`, `to_eval.py` | Enter the `evaluation` pipeline with a harness: roll out over the validation split and convert the record into the `*_output.jsonl` shape step 2a expects, so a harness is scored exactly like every raw-model baseline. |
| `run_eval_local.sh` | Steps 2a/2b/(2c)/3 of `evaluation` on a single host with bounded concurrency. |
| `keeper.sh` | Keeps a multi-day rollout alive across server restarts and tunnel drops. |
| `export_costrun_step1.py` | Rebuilds step-1 usage/log artifacts from the workspaces of a runner.py tag (cost accounting for the AIProver-standalone arm). |
| `test_statement_extraction.py`, `test_beq_golden.py`, `test_grading_path.py`, `testdata/` | Tests. `test_statement_extraction.py` needs neither Lean nor a corpus. |
| `tree_viz/` | A browser view of a HarnessEvolve memory tree (`build_tree_data.py` -> `data.json`, rendered by `index.html`). |
| `*.sbatch` | Slurm wrappers used on the clusters (selftest, smoke, model server). Site-specific values are placeholders. |

```bash
# one problem, from text
python3 harness_runner/runner.py text --api-base http://127.0.0.1:8000/v1 \
    --harness harness_initial/lean_harness.py -t "<informal_theorem>...</informal_theorem><informal_proof>...</informal_proof>"
# a dataset, K rollouts per problem
python3 harness_runner/runner.py dataset --api-base http://127.0.0.1:8000/v1 \
    --harness harness_initial/lean_harness.py --dataset data/locobench/val --rollouts 4
```

Environment the harness expects (all overridable; the cluster defaults inside the files are
placeholders): `AGENT_MATHLIB` (built Lean project), `AGENT_ELAN` (`~/.elan`), `AGENT_VIBE_HOST`
(venv with `mistral-vibe==2.24.2`), `AGENT_MCP_HOST` (venv with `lean-lsp-mcp==0.30.0`),
`AGENT_MODEL`, `AGENT_TEMPERATURE`, `AGENT_THINKING`. `vendor/AIProver-Harness/AIProver_plugin/setup.sh deps` builds all
of them.
