# Logbook

## Todo

- Recover the final metrics of the rows marked `missing` or `differs` in `results/README.md`: the
  three AIProver rows of Table 3, Numina-Lean-Agent with Codex and with Claude Code, OpenGauss
  with Codex (GPT-5.5 and GPT-5.6-Sol) and with Claude Code (Opus 5), StepFun to Goedel, and
  row (e) of Table 4.
- Recover the AIProver with Claude Code results of Sec. 5.4 on ShadowBench, MathAtlas-Test, and
  MathAtlas-Hard, and its pass@32 run on the 20 hardest MathAtlas-Hard theorems; only the
  baselines have metrics in `results/ood/`.
- Recover the human-audit record of App. C (120 candidates); `results/judge_audit/` holds the
  100-item AI audit.
- Copy the run records that exist only on the cluster: the `hevo_mixed_v1` memory tree behind
  the evolved harness, and the interleaved RLSF and HarnessEvolve run (gate scores, accepted
  rounds, per-round adapters).
- Bring the code in line with the paper on Issues 2 to 7 and 9, and port the parts that exist
  only outside this repository.
- Replace the cluster-specific job scripts in `rlhevo_training/RL_hevo_interleaved/cluster/`
  and `harness_runner/*.sbatch` with generic versions.
- Add the CriticLeanGPT-checked informalization loop of App. A.2.3, or correct the appendix.
- Add the CriticLeanGPT-checked informalization loop of App. A.2.3, or correct the appendix.
- Add license terms for the Mizar Mathematical Library, the bounded-arithmetic textbook,
  ShadowBench, and MathAtlas to the data repository, or drop the derived external files.
- Rewrite the cost and pass@k analysis scripts of the rebuttal without machine-specific paths.

## Done

- Assembled the training repository from the anonymized release of PartitionAndProve, the
  distillation pipeline of LeanDistill, the final baseline metrics of the `akashresults`
  branch, and the rebuttal experiments.
- Moved all data to the AIProver-Data repository, mounted as the `data/` submodule, and
  verified its row counts against the paper (18,757, 39,385, 771, 16,570, 12,500, 6,799, and
  9,428 with 4,750 judged).
- Placed the evolved harness of all reported AIProver results in `harness_evolved/`; it differs
  from the champion `hevo_mixed_v1/d01_r04` only in default paths.
- Released the data as the Hugging Face dataset `AIProver/AIProver-Data` and the model weights
  as `AIProver/aiprover-119b`.
- Released the data as the Hugging Face dataset `AIProver/AIProver-Data` and the model weights
  as `AIProver/aiprover-119b`.
- Scored the pass@k curve of MathAtlas-Hard with the `or_fl_and_nl` rule of Table 3; both it
  and `evaluation/metrics.py` now read the scorers from `evaluation/scoring.py`.
- Passed the GPU-free test suites: HarnessEvolve, the RLSF driver, the reward checks (57), SAM
  (48), and statement extraction.

## Decisions

- The paper is the reference, and the code is brought in line with it. The exception is semantic
  correctness: the code keeps `or_fl_and_nl`, which produced every reported number, and App.
  A.4.1 is reworded in the camera-ready version to define SC by that rule.
- The data lives in a Hugging Face dataset repository, mounted as the `data/` submodule, since
  its 3.5 GB exceed the GitHub LFS quota and the Hub serves it with a dataset viewer.
- AIProver-Harness is a submodule for the coding-agent skill, whereas the evolved harness of
  the paper is kept in this repository, since the public harness has changed since.

## Issues

The code departs from the rebuttal version in the following points. Item 1 is corrected in
the paper, whereas items 2 to 9 are corrected in the code or require artifacts from the runs.

1. Semantic correctness on LoCoBench-Val. App. A.4.1 defines SC as the conjunction of all four
   judge verdicts, whereas every reported number uses `or_fl_and_nl`, which accepts a candidate
   when either judge accepts the formal comparison and both judges accept the informal one. The
   camera-ready version adopts the latter definition; the conjunction, the `consensus` scorer,
   gives lower numbers, for example 14.9 instead of 23.1 for Claude-Opus-5.
2. Reward. Table 1 credits a one-direction BEq+ match (rungs 0.325 and 0.60), whereas the
   reward passes a single match verdict for both directions, so a half match scores as a miss.
3. RLSF adapters. App. A.1 places LoRA on all linear layers, whereas the run targets the
   attention projections and the shared experts.
4. BEq+ timeout. App. A.4.2 gives 30 s per attempt, whereas the RLSF run used 60 s.
5. Rounds. Sec. 5.3 reports four interleaved rounds, whereas the run configuration sets nine
   epochs with six HarnessEvolve rounds per call.
6. Evolved harness. App. A.1 describes HarnessEvolve on 300 problems drawn from a pool of
   1,000, whereas the released champion comes from 10 rounds on 509 problems (App. G.3).
7. SAM hardware. App. A.1 reports 8 H100 GPUs, whereas the training script requests 8 nodes.
8. Human audit. App. C reports 120 audited candidates, whereas the repository holds 100.
9. Informalization. App. A.2.3 describes a Claude Code (Opus 4.8) writer whose drafts
   CriticLeanGPT checks until accepted, whereas `locobench/` calls Claude Sonnet 4.6 through
   OpenRouter for the Lean sources and GPT-OSS-120B by default for the Mizar sources, and no
   CriticLeanGPT loop exists in any branch.
9. Informalization. App. A.2.3 describes a Claude Code (Opus 4.8) writer whose drafts
   CriticLeanGPT checks until accepted, whereas `locobench/` calls Claude Sonnet 4.6 through
   OpenRouter for the Lean sources and GPT-OSS-120B by default for the Mizar sources, and no
   CriticLeanGPT loop exists in any branch.
