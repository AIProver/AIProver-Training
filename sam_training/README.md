# SAM: semantic alignment model

Stage 1 of the pipeline. Tunes Leanstral-1.5-119B-A6B, the default, or another base model on
informal/formal pairs with

    L = CE(Lean | NL) + λ · InfoNCE(z_NL, z_FL)

and `merge.py` folds the result into the base, which is the starting policy of the RL stage
(`rlhevo_training/`). λ = 0 is the SFT ablation on the same code path, data, and batch order.

```
sam/            data, prompts, model, loss, trainer
train.py        training entry point
merge.py        merges a finished run into its base, for the RL stage
scripts/        env.sh (machine settings), train.sh (the recipe), train.sbatch (Slurm job),
                make_tiny_leanstral.py (tiny model for the tests)
latent/         latent-space tests (Table 2) and figures
results/        graded outputs behind the paper's SAM appendix, with scripts that print the tables
tests/          unit tests (no GPU, no Lean)
unpack_experts_for_vllm.py   converts a merged Leanstral checkpoint to the per-expert layout vLLM loads
```

## Recipe

`scripts/train.sh` holds every hyperparameter; its defaults are the paper's arms.

- **Data.** Mathlib and CSLib pairs of LoCoBench-Train (gold Lean) and Mizar pairs whose
  distilled Lean compiles and is judged aligned by FormalRx-8B, 23,507 pairs, 10% held out by a
  hash of the identifier. No training pair shares an identifier with a test problem.
- **Sequence.** Chat template with `reasoning_effort="none"`, the informal pair, then `[PRED]`,
  then the gold Lean. Only the Lean tokens are supervised. `[PRED]` is Leanstral's reserved token
  `<SPECIAL_999>`; for another model `SAM_PRED_TOKEN` names a token, which is added to the
  vocabulary when it is absent.
- **Model.** Frozen bf16 base. LoRA r = 32, α = 64, dropout 0.05 on Leanstral's five
  latent-attention projections (`SAM_TARGETS` overrides the pattern); the `[PRED]` embedding
  row; a two-layer projection head from the hidden size (4096) to 512.
- **Loss.** z_NL is read at `[PRED]`, z_FL at the last token of a separate pass over the Lean
  alone. Symmetric InfoNCE at τ = 0.07 over the batch.
- **Optimization.** AdamW, lr 1e-4, cosine with 3% warmup, no weight decay, clip 1.0; batches of
  up to 32 pairs packed to 24,576 tokens, sequences capped at 8,192; 2 epochs; seed 42.

## Running

```
# .env at the repo root: HF_API_KEY, WANDB_API_KEY, WANDB_ENTITY
export SAM_MODEL=<fused Mistral3 Leanstral checkpoint> SAM_RUN_ROOT=<run dir>
SAM_LAM=1 SAM_TP=1 SAM_NAME=both_l1 sbatch -N 8 scripts/train.sbatch    # SAM, as run (8 x 1 GPU)
SAM_LAM=0 SAM_TP=1 SAM_NAME=both_l0 sbatch -N 8 scripts/train.sbatch    # SFT (λ = 0)
python merge.py $SAM_RUN_ROOT/both_l1 <merged dir>    # the RL stage's policy.path
python -m unittest tests.test_all
```

On one node with 8 GPUs, `SAM_NPROC=8 sbatch -N 1 --gpus-per-node=8` runs the same tensor
parallelism. A model other than Leanstral, such as Nemotron, sets three more variables: its
checkpoint as `SAM_MODEL`, `SAM_PRED_TOKEN="[PRED]"` (added to its vocabulary), and
`SAM_TARGETS` to its attention projections, for which `sam.model.ANY_ATTN_PATTERN` covers the
standard and latent-attention names. `SAM_TINY=<small model>` adds a CPU round trip of that path
to the tests.

`train.py --resume` continues from the run's `state/`. The run directory holds `adapter/`,
`heads.pt` (`{"proj", "pred_embed"}`), `config.json`, and `metrics.jsonl`. `merge.py` loads the
base in host memory, so it runs on a node with RAM for the bf16 weights.

## Evaluation

Generation and grading use the repo's own pipelines, unchanged: `evaluation/` for direct
generation and `harness_runner/` for the harnesses, with the merged checkpoint served by vLLM.
`results/` holds the graded outputs and prints the paper's tables from them. The latent tests
build their texts with `latent/build_texts.py`, embed them with `latent/embed_texts.py`
(`latent/run_latent.sbatch`), and score them with `latent/table2_latent.py`.
