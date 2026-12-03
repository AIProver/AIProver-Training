# evaluation -- inference + evaluation pipeline (LoCoBench and miniF2F)

The same three-step pipeline scored every row of the paper's result tables: step 1 produces
k=4 formalizations per problem with any of several interchangeable backends, step 2 grades them
(Lean type-check, then two LLM judges), step 3 aggregates pass@k. Run every step from this
directory, sequentially.

## STEP 0: configure

Edit `CONFIG.conf`. The main switches are:

```bash
DATASET_DIR="../data/locobench/val"   # every *.jsonl inside is processed
INFERENCE_BACKEND="openrouter"        # see the list below
```

`DATASET_DIR` selects the input directory and `EVAL_DIR` the results directory
(`../results` by default). `INFERENCE_BACKEND` selects how step 1 gets its samples:

| backend | what it drives | credential |
|---|---|---|
| `local_gpu` | a vLLM server started on this machine (`MODEL_ID` = HF repo, `NUM_GPUS`, `VLLM_EXTRA_ARGS`) | none |
| `modal` | a vLLM deployment on Modal (`./step0_deploy_modal.sh`) | `modal setup` |
| `openrouter` | OpenRouter's OpenAI-compatible API (`MODEL_ID` = `provider/model`) | `OPENROUTER_API_KEY` |
| `anthropic_api` | the Anthropic Messages API, official SDK (`MODEL_ID` = e.g. `claude-opus-5`) | `ANTHROPIC_API_KEY` |
| `openai_api` | the OpenAI Responses API, official SDK (`MODEL_ID` = e.g. `gpt-5.5`; `OPENAI_REASONING_EFFORT`) | `OPENAI_API_KEY` |
| `aristotle` | Harmonic's Aristotle formalization API | `ARISTOTLE_API_KEY` |
| `claude_chat` / `claude_code` | Claude with no tools / the full Claude Code agent, via `claude-agent-sdk` | `claude login` (or `CLAUDE_CODE_OAUTH_TOKEN`) |
| `codex_code` | the Codex agent via `openai-codex` (provider from `~/.codex/config.toml`) | `codex login` |
| `numina_code` | Numina-Lean-Agent editing a `.lean` file inside a built Lake project | `claude login` + the Numina repo |
| `opengauss` | OpenGauss as the harness: its native tool-calling agent on a vLLM endpoint, or its managed Claude Code / Codex workflow (`OPENGAUSS_BACKEND`) | as above |

Setting `AIPROVER=1` with `claude_code` or `codex_code` loads the skill in `vendor/AIProver-Harness/AIProver_plugin` into
the agent (turn and time budgets are raised, outputs get an `-aiprover` suffix). That is how the
`AIProver + Claude Code` and `AIProver + Codex` arms were produced.

Other knobs: `NUM_SAMPLES_K` (4), `MAX_OUTPUT_TOKENS`, `TEMPERATURE`, `REASONING_EFFORT`,
`METHOD_TAG` (`zeroShot`), `EVAL_ROWS_PER_SHARD`, and the judge models `JUDGE_MODEL_ID`
(Claude) / `JUDGE2_MODEL_ID` (GPT). Output file names use `SAFE_MODEL_NAME`, derived from
`MODEL_ID` and the backend.

**API keys go in the shell, never in `CONFIG.conf`.**

## STEP 1: inference

```bash
./step1_run_inference.sh            # or: sbatch ./step1_run_inference.sh
./step1_run_inference_sharded.sh    # the same, over N row-range workers (agent backends)
```

Writes `${SAFE_MODEL_NAME}-${METHOD_TAG}-${DATASET_STEM}_output.jsonl` per input file: the
dataset row plus `LLM_Output#1..k`. `plan_step1_shards.py` / `step1_concat_shards.sh` /
`concat_step1_shards.py` manage sharded runs.

## STEP 2: evaluation

| step | script | does | writes |
|---|---|---|---|
| 2a | `step2a_run_evaluate_syntax_nonSLURM.sh` (or `_SLURM.sh` as an array job) | Lean REPL type-check of each sample's ```` ```lean4 ```` block (needs the Lean project from `lean_interaction/`) | `*_syntaxEval-NNNNNN.jsonl` shards |
| 2b | `step2b_concat_eval_shards.sh` | merges the shards, verifies row counts | `*_syntaxEval.jsonl` |
| 2c | `step2c_run_evaluate_semantics_nonSLURM.sh` (or `_parallel.sh`) | two independent LLM judges per sample: FL-FL (candidate vs formal source: `full` / `partial` / `no`) and NL-NL (informalize the candidate, compare with the NL: `yes` / `no`) | `*_semanticEval.jsonl` |

Judge1 is a Claude model through the Anthropic API (`ANTHROPIC_API_KEY`), falling back to the
Claude subscription (`CLAUDE_CODE_OAUTH_TOKEN`) when no key resolves; Judge2 is a GPT model
through the OpenAI API (`OPENAI_API_KEY`). Set `JUDGE2_MODEL_ID=""` to run Judge1 alone. Step 2c
is resumable: finished `(row, judge)` pairs are skipped on re-run, and an API failure saves the
finished work and exits with code 3.

`LLM_Syntax?#k` is `yes` only when the REPL reports no error: bad imports, type errors and
failed proofs all count as `no`.

## STEP 3: metrics

```bash
./step3_run_getMetrics.sh
```

`metrics.py` prints pass@k for k in {1, 2, 4} at three cumulative tiers -- type-correct;
type-correct + semantically-correct theorem (placeholder proof allowed); type-correct +
semantically-correct theorem + real proof -- overall, per dataset file, and per `source_subset`,
separately for each judge, their consensus, and `or_fl_and_nl`, the scorer of the results
tables, which accepts a sample when either judge accepts the formal comparison and both accept
the informal one. The scorers live in `scoring.py`. `token_cost_report.py` turns
the per-sample usage records written by `usage_accounting.py` into the token/time/USD report
used for the cost tables.

## Files

`gpu_inference.py` (step 1), `evaluate.py` (steps 2a and 2c), `metrics.py` and `scoring.py` (step 3),
`concat_eval_shards.py` (2b); backend adapters `anthropic_api_utils.py`, `openai_api_utils.py`,
`claude_sdk_utils.py`, `codex_sdk_utils.py`, `numina_sdk_utils.py`, `opengauss_utils.py`,
`opengauss_native_utils.py`; `modal_vllm_serverSetup.py` + `step0_deploy_modal.sh` +
`step1_check_modal_status.sh` for Modal; `OPENGAUSS_SETUP.md` for the OpenGauss backend.
