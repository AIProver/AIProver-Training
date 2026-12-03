# Ablations: what each component of the system is actually worth

Every condition below is scored by the **same** `llm_inferAndEval` pipeline on the **same**
**771 LoCoLib validation rows at pass@4**. That is the entire discipline of this folder:
the harness used to carry its
own compile checker (`verify_all.py`) while the raw model was scored by
`llm_inferAndEval`, which produced two numbers that could not be compared to each other.

## The shared problem set

All **771** LoCoLib validation rows, i.e. the three files in
`datasets_validation/LoCoLib/val_*_unlabelled.jsonl` (200 + 471 + 100), which is the set
the raw-model baselines in `results_LoCoLib/` already use. The harness reads them
concatenated as `ablations/common/dataset/devset771.jsonl`.

An earlier revision of this folder scored a 147-problem subset — the set the harness
happened to have run — which would have produced numbers not comparable to any existing
baseline. Using the full 771 costs more compute and lands the results against figures
already trusted.

## Conditions

| dir | condition | tools available to the model |
|---|---|---|
| `A_model_only/` | Leanstral alone, single prompt, no agent loop | none |
| `B_seed_harness_regex/` | + container harness, one container per problem, graded on a file | `compile_solution`, `lean_search_mathlib` (grep), `read/write_file`, `bash` |
| `C_seed_harness_all_tools/` | + harness with every bound tool | above + 8 deepagents built-ins |
| *(planned)* `D_state_encoder/` | + proof-state premise retrieval | above + `search_premises_by_goal` |
| *(planned)* `E_query_encoder/` | + trained query encoder replacing grep | semantic search instead of grep |
| *(planned)* `F_scratch_compile/` | + `check_lean(code)`: compile a snippet without committing it as the answer | above + `check_lean` |
| *(planned)* `G_empty_turn_guard/` | + middleware that patches an empty assistant turn instead of letting it 400 the next request | unchanged |

### Why F and G exist: measured from B's rollout 1, first 216 runs

Two failure modes are scaffolding, not the model, and each is a single variable:

| mode | evidence | share |
|---|---|---|
| the agent uses `solution.lean` as a REPL | 36 runs rejected for declaring no theorem; the graded file holds `import Mathlib` + `#check` probes. `write_solution` 7.4x and `compile_solution` 5.2x per run, `write_file` **0.0x** -- there is a way to write a scratch file but no way to compile one, so probing a name means overwriting the answer. The pre-container harness had `lean_run_code` for exactly this and it was dropped when moving to the file contract. | 36/216 = 17% |
| one empty completion kills the run | 12 runs died with `BadRequestError 400: Invalid assistant message: role='assistant' content='' tool_calls=None`. Leanstral occasionally returns an empty turn; that turn then makes the NEXT request invalid, so the run ends. Recorded as `infra_failure`, so it is excluded from the model's rate rather than counted against it. | 12/216 = 6% |

Together ~23% of runs, against an accept rate of 17%. Neither is a judgement about Lean.

Do not fix these by editing `harness.py` during a live rollout: `/scripts` is a **live** bind
mount, so an edit changes behaviour for every container started afterwards. That happened
once already -- the `.attempts` layout changed mid-run, leaving 177 workspaces flat and 16
numbered. Grading fields stayed identical so B's verdicts remain comparable, but a change to
tools or prompt would split the condition in half.

## Metrics, and what each one does and does not mean

| metric | means |
|---|---|
| `INFERENCE_DONE` | the condition emitted **something**. Not a result — count it first, or every rate below is silently diluted |
| **produced** | non-empty Lean text. **Not a pass rate.** Includes output containing `sorry`, and text scraped from the model's last ```lean fence |
| **syntax / compiles** | the Lean actually type-checks. The honest pass rate |
| **semantics** | an external judge decides the theorem matches the informal statement. Needed because a proof can compile and prove something trivial or unrelated |

`compiles` is an upper bound on correctness; `semantics` is the number that matters.

## Sample-count asymmetry — read before comparing

The raw-model runs generate **K=4** samples per problem (pass@4). A harness produces **one**
answer per problem. Comparing pass@4 against pass@1 flatters the raw model. All harness
conditions are scored with `NUM_SAMPLES_K=1`; to compare fairly, take the raw model's
pass@1, not its headline.

## How to run a condition

Each condition is launched by its own `run*.sbatch`, which self-resubmits in ~2 h chunks
and finishes by archiving itself. Nothing needs to be driven by hand.

```bash
sbatch ablations/B_seed_harness_regex/run.sbatch      # harness, 771 x 4 rollouts
# on completion it converts, finalizes, and then submits:
sbatch ablations/A_model_only/run_sharded.sbatch      # raw model, 771 x K=4, 16 shards
```

The pieces they call:

| script | job |
|---|---|
| `harness_runner/to_eval.py` | rollout k -> `LLM_Output#k`, so pass@4 is four independent harness runs (lives with the runner that produces the input) |
| `common/finalize.py` | strip resume bookkeeping, set `INFERENCE_DONE=yes`, **assert the key set matches an existing model's file**, place it in the condition folder |
| `common/run_eval.sh` | step2a (syntax) -> step2b (merge) -> step3 (metrics) for a condition |

**Sharding is invisible in the result.** Condition A runs 16 row-range shards
(`--start_row/--end_row`) writing separate `_output-rows{S}to{E}.jsonl` files, which
`concat_step1_shards.py --cleanup` merges into the canonical file and then deletes. The
archived file is in exactly the format every other model in `results_LoCoLib/` uses: 12
non-LLM keys, 6 `LLM_*` families, `INFERENCE_DONE` only ever `"yes"`.

**`finalize.py` refuses to archive an incomplete condition.** A short file that looks
finished is how the deleted metrics run came to report pass@k = 0.0000.

`step2c` (semantics) is run separately because it needs an external judge API.

Two pipeline details worth knowing:

- `CONFIG.conf` gained `ABLATION_DATASET_DIR` / `ABLATION_EVAL_DIR` / `METHOD_TAG` /
  `NUM_SAMPLES_K` override hooks. Every step script does `source CONFIG.conf`, which
  otherwise clobbers exported variables and would write every condition to one filename.
  **Defaults are unchanged**, so the normal LoCoLib runs behave exactly as before.
- `step2a_run_evaluate_syntax_SLURM.sh` cannot be submitted on this cluster — its header
  names a site allocation and no partition.
  `run_eval.sh` wraps the `nonSLURM` variant in a correct Stampede3 job instead, which also
  satisfies the requirement that Lean compiles never run on a login node (the 8 GB cap kills
  a Mathlib REPL mid-load and it then reports spurious errors like unknown constant `Unit`).

## A void result that was on disk, and why it is gone

`results_LoCoLib/Leanstral-1-5-119B-A6B-zeroShot_metrics.txt` (2026-08-18 19:25) reported
`pass@1 = pass@2 = pass@4 = 0.0000` over `N=573`. It was deleted, not kept as a baseline.

It was not a finding about the model. Only **210 of 771 rows** were inferred (and only
**629 of 3,084 samples**), so step3 scored mostly-empty rows and everything failed. Its own
row counts disagreed with the datasets (`val_algebraic_structures: 2 rows` against a
200-row split), which is the tell.

The lesson is the one recorded in the pipeline notes: **count the completion flag before
computing any metric, per sample and not just per row** — a row can be
`INFERENCE_DONE: yes` and still have empty `LLM_Output#k`. Confident-looking zeros are the
characteristic output of skipping that check.

```bash
python3 -c "
import json,glob,collections
for f in sorted(glob.glob('results_LoCoLib/<MODEL>*_output.jsonl')):
    rows=[json.loads(l) for l in open(f)]
    print(f, collections.Counter(r.get('INFERENCE_DONE') for r in rows),
          'samples', sum(1 for r in rows for k in range(1,5) if (r.get(f'LLM_Output#{k}') or '').strip()))"
```

## Status

All conditions are scored on **all 771 LoCoLib validation rows at pass@4**, matching the
established `llm_inferAndEval` protocol, so results land against numbers already trusted.

| condition | inference | syntax | semantics | metrics |
|---|---|---|---|---|
| A model only | **210/771 rows, 629/3084 samples** — incomplete; job queued | — | — | — |
| B seed harness (regex) | 147 of 771 done (1 rollout) — needs 771 x 4 | — | — | — |
| C harness, all tools | 146 of 771 done (1 rollout) | — | — | — |

**Cost, measured.** The harness runs at ~3-6 problems/min on 32 workers, so 771 x 4 =
3,084 rollouts is **~10-16 h**. The raw model is ~460 s per row single-threaded, hence the
16-way sharding.

**A and B are run SEQUENTIALLY, not concurrently.** Sharing the server made the raw model's
single request exceed the OpenAI SDK's 600 s read timeout — a row needs ~460 s alone, and
~32 concurrent harness generations pushed it past the limit — so rows failed outright
rather than merely running slow, and 8 consecutive failures abandon a whole split. The
timeout is now 1800 s (`INFERENCE_TIMEOUT_SEC`), and the conditions no longer overlap.

**pass@4 means something different per condition.** The raw model draws 4 samples from one
prompt. A harness emits one answer per run, so its pass@4 requires 4 independent harness
rollouts — a more expensive and not-identical procedure. State this next to any comparison.

Recorded per condition in its own `NOTES.md` as results land.
