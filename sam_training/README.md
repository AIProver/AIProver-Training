# SAM: semantic alignment of Leanstral

Stage 1 of the pipeline. Tunes Leanstral-1.5-119B-A6B on informal/formal pairs with

    L = CE(Lean | NL) + λ · InfoNCE(z_NL, z_FL)

and hands `adapter/` and `heads.pt` to the RL stage (`rlhevo_training/`). λ = 0 is the SFT
ablation on the same code path, data, and batch order.

```
sam/            data, prompts, model, loss, trainer
train.py        training entry point
scripts/        env.sh (machine settings), train.sh (the recipe), train.sbatch (Slurm job),
                make_tiny_leanstral.py (tiny model for the tests)
latent/         latent-space tests (Table 2) and figures
results/        graded outputs behind the paper's SAM appendix, with scripts that print the tables
tests/          unit tests (no GPU, no Lean)
unpack_experts_for_vllm.py   converts a merged checkpoint to the per-expert layout vLLM loads
```

## Recipe

`scripts/train.sh` holds every hyperparameter; its defaults are the paper's arms.

- **Data.** Mathlib and CSLib pairs of LoCoBench-Train (gold Lean) and Mizar pairs whose
  distilled Lean compiles and is judged aligned by FormalRx-8B, 23,507 pairs, 10% held out by a
  hash of the identifier. No training pair shares an identifier with a test problem.
- **Sequence.** Chat template with `reasoning_effort="none"`, the informal pair, then `[PRED]`
  (the reserved token `<SPECIAL_999>`), then the gold Lean. Only the Lean tokens are supervised.
- **Model.** Frozen bf16 base. LoRA r = 32, α = 64, dropout 0.05 on the five attention
  projections; the `[PRED]` embedding row; a two-layer projection head 4096 → 512.
- **Loss.** z_NL is read at `[PRED]`, z_FL at the last token of a separate pass over the Lean
  alone. Symmetric InfoNCE at τ = 0.07 over the batch.
- **Optimization.** AdamW, lr 1e-4, cosine with 3% warmup, no weight decay, clip 1.0; batches of
  up to 32 pairs packed to 24,576 tokens, sequences capped at 8,192; 2 epochs; seed 42.

## Running

```
# .env at the repo root: HF_API_KEY, WANDB_API_KEY, WANDB_ENTITY
export SAM_MODEL=<fused Mistral3 Leanstral checkpoint> SAM_RUN_ROOT=<run dir>
SAM_LAM=1 SAM_TP=1 SAM_NAME=both_l1 sbatch -N 8 scripts/train.sbatch    # SAM
SAM_LAM=0 SAM_TP=1 SAM_NAME=both_l0 sbatch -N 8 scripts/train.sbatch    # SFT (λ = 0)
python -m pytest tests/test_all.py -q
```

`train.py --resume` continues from the run's `state/`. The run directory holds `adapter/`,
`heads.pt` (`{"proj", "pred_embed"}`), `config.json`, and `metrics.jsonl`.

## Evaluation

Generation and grading use the repo's own pipelines, unchanged: `evaluation/` for direct
generation and `harness_runner/` for the harnesses, with the merged checkpoint served by vLLM.
`results/` holds the graded outputs and prints the paper's tables from them. The latent tests
build their texts with `latent/build_texts.py`, embed them with `latent/embed_texts.py`
(`latent/run_latent.sbatch`), and score them with `latent/table2_latent.py`.
