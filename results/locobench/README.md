# Results

This directory holds the evidence behind the tables and figures of the paper. Every metrics
file is the step-3 report of `evaluation/metrics.py`: pass@1, pass@2, and pass@4 at three
nested tiers, namely type-correct (TC), type-correct with a semantically correct theorem
(TC+SC, placeholders allowed), and TC+SC with a complete proof, reported overall, per field, and
per source. Each block is repeated for four semantic scorers, and the paper reports pass@4
under `or_fl_and_nl`, which accepts a candidate when at least one judge accepts the formal
comparison and both judges accept the informal comparison.

| Directory | Contents | Paper |
|---|---|---|
| `locobench/` | Metrics of every system on LoCoBench-Val; `costrun_*` files are the partial cost-accounting reruns | Table 3, Fig. 4 |
| `ablations/` | Seed harness and HarnessEvolve with Leanstral-1.5 | Table 4 |
| `ood/` | ShadowBench, MathAtlas-Test, and MathAtlas-Hard metrics with cost ledgers | Sec. 5.4, Fig. 5 |
| `judge_audit/` | Blinded audit items, key, and verdicts of the SC judge | App. C |
| `papers/` | Per-arm results of the three research-paper formalizations | Table 5, App. D |

The SAM results of App. F are in `sam_training/results/`, together with the scripts that print
their tables.

## Reconciliation with the rebuttal version

The table below compares the overall pass@4 of Table 3 and Table 4 (TC, TC+SC, full proofs)
with the metrics file of each system. A status of `missing` means that no final metrics file
exists in this repository, and `differs` that the file reports other numbers.

| System | Paper | Metrics file | File | Status |
|---|---|---|---|---|
| Kimina-Autoformalizer-7B | 58.9 4.9 0.0 | `locobench/Kimina-Autoformalizer-7B-nativePromptProof_metrics.txt` | 58.9 4.9 0.0 | match |
| StepFun-Formalizer-7B | 16.7 5.7 0.0 | `locobench/StepFun-Formalizer-7B-zeroShot_metrics.txt` | 16.7 5.7 0.0 | match |
| Goedel-Prover-V2-32B | 45.0 0.4 0.4 | `locobench/Goedel-Prover-V2-32B-zeroShot_metrics.txt` | 45.0 0.4 0.4 | match |
| DeepSeek-Prover-V2-7B | 11.3 0.1 0.1 | `locobench/DeepSeek-Prover-V2-7B-zeroShot_metrics.txt` | 11.3 0.1 0.1 | match |
| Kimina-Prover-Distill-8B | 14.5 1.9 1.9 | `locobench/Kimina-Prover-Distill-8B-zeroShot_metrics.txt` | 14.5 1.9 1.9 | match |
| Kimina-Prover-RL-1.7B | 2.3 1.0 1.0 | `locobench/Kimina-Prover-RL-1-7B-zeroShot_metrics.txt` | 2.3 1.0 1.0 | match |
| Kimina-Autoformalizer -> Goedel | 22.8 1.7 1.7 | `locobench/Goedel-Prover-V2-32B-afps2KiminaProof_metrics.txt` | 22.8 1.7 1.7 | match |
| Kimina-Autoformalizer -> DeepSeek | 22.4 1.9 1.8 | `locobench/DeepSeek-Prover-V2-7B-afps2KiminaProof_metrics.txt` | 22.4 1.9 1.8 | match |
| Kimina-Autoformalizer -> Kimina-Distill | 21.0 2.3 2.3 | `locobench/Kimina-Prover-Distill-8B-afps2KiminaProof_metrics.txt` | 21.0 2.3 2.3 | match |
| StepFun -> Goedel | 8.7 2.9 2.3 | `locobench/Goedel-Prover-V2-32B-afps2StepFun_metrics.txt` | - | missing |
| StepFun -> DeepSeek | 18.5 5.7 0.1 | `locobench/StepFun-DeepSeek-Prover-V2-7B-inheritSC_metrics.txt` | 18.6 5.7 0.1 | rounding |
| StepFun -> Kimina-Distill | 18.5 5.7 1.2 | `locobench/StepFun-Kimina-Prover-Distill-8B-inheritSC_metrics.txt` | 18.6 5.7 1.2 | rounding |
| StepFun -> Axiom AXLE | 21.1 6.0 3.2 | `locobench/StepFun-AXLE-zeroShot_metrics.txt` | 21.1 6.0 3.2 | match |
| StepFun -> Hilbert | 18.3 5.7 3.9 | `locobench/StepFun-Hilbert-zeroShot_metrics.txt` | 18.3 5.7 3.9 | match |
| Leanstral-1.5 (no tools) | 18.4 3.5 3.0 | `locobench/Leanstral-1-5-119B-A6B-zeroShot_metrics.txt` | 18.4 3.5 3.0 | match |
| Leanstral-1.5 (w/ tools) | 27.4 12.6 12.6 | `locobench/Leanstral-1.5-119B-A6B-agent_metrics.txt` | 27.4 12.6 12.6 | match |
| Aristotle | 43.2 18.5 18.4 | `locobench/aristotle-zeroShot_metrics.txt` | 43.2 18.6 18.4 | rounding |
| OpenGauss (Leanstral-1.5) | 57.3 22.2 21.5 | `locobench/Leanstral-1-5-119B-A6B-opengauss-native-zeroShot_metrics.txt` | 57.3 22.2 21.5 | match |
| OpenGauss + Codex (GPT-5.5) | 94.7 20.5 20.4 | `-` | - | missing |
| OpenGauss + Codex (GPT-5.6-Sol) | 98.8 42.2 41.9 | `locobench/opengauss-gpt-5-6-sol-zeroShot_metrics.txt` | - | missing |
| OpenGauss + Claude Code (Opus 4.7) | 99.2 29.2 27.4 | `locobench/us-anthropic-claude-opus-4-7-opengauss-claude-code-zeroShot_metrics.txt` | 99.2 29.2 27.4 | match |
| OpenGauss + Claude Code (Opus 5) | 99.0 54.5 54.3 | `-` | - | missing |
| Numina-Lean-Agent + Codex (GPT-5.6-Sol) | 100.0 44.6 44.5 | `locobench/costrun_gpt-5-6-sol-numina-zeroShot_metrics.txt` | 99.9 71.7 71.7 | differs |
| Numina-Lean-Agent + Claude Code (Opus 5) | 100.0 72.6 72.5 | `locobench/costrun_claude-opus-5-numina-zeroShot_metrics.txt` | 100.0 79.8 79.6 | differs |
| Qwen3-Coder-30B-A3B | 1.0 0.3 0.1 | `locobench/qwen-qwen3-coder-30b-a3b-v1:0-zeroShot_metrics.txt` | 1.0 0.3 0.1 | match |
| Gemma-3-27B | 1.3 0.1 0.1 | `locobench/google-gemma-3-27b-it-zeroShot_metrics.txt` | 1.3 0.1 0.1 | match |
| Qwen3-Coder-Next | 1.6 0.3 0.3 | `locobench/qwen-qwen3-coder-next-zeroShot_metrics.txt` | 1.6 0.3 0.3 | match |
| Llama-4-Maverick | 3.5 1.3 1.3 | `locobench/us-meta-llama4-maverick-17b-instruct-v1:0-zeroShot_metrics.txt` | 3.5 1.3 1.3 | match |
| DeepSeek-V3.2 | 4.8 2.2 2.2 | `locobench/deepseek-v3-2-zeroShot_metrics.txt` | 4.8 2.2 2.2 | match |
| GPT-OSS-20B | 49.9 3.1 3.0 | `locobench/gpt-oss-20b:free-zeroShot_metrics.txt` | 49.9 3.1 3.0 | match |
| GPT-OSS-120B | 34.0 3.6 3.5 | `locobench/gpt-oss-120b:free-zeroShot_metrics.txt` | 34.0 3.6 3.5 | match |
| GPT-5.5 | 73.8 25.0 25.0 | `locobench/openai-gpt-5-5-zeroShot_metrics.txt` | 73.8 25.0 25.0 | match |
| GPT-5.6-Sol | 63.7 25.2 25.2 | `locobench/openai-gpt-5-6-sol-zeroShot_metrics.txt` | 63.7 25.2 25.2 | match |
| Claude-Opus-4.7 | 88.8 14.3 11.3 | `locobench/us-anthropic-claude-opus-4-7-zeroShot_metrics.txt` | 88.8 14.3 11.3 | match |
| Claude-Opus-5 | 89.4 23.1 23.0 | `locobench/us-anthropic-claude-opus-5-zeroShot_metrics.txt` | 89.4 23.1 23.0 | match |
| Codex (GPT-5.5) | 70.3 23.1 22.8 | `locobench/openai-gpt-5-5-codex-zeroShot_metrics.txt` | 70.3 23.1 22.8 | match |
| Codex (GPT-5.6-Sol) | 97.0 34.6 34.1 | `locobench/gpt-5-6-sol-codex-zeroShot_metrics.txt` | 97.0 34.6 34.1 | match |
| Claude Code (Opus 4.7) | 93.3 18.0 14.8 | `locobench/claude-opus-4-7-code-zeroShot_metrics.txt` | 93.3 18.0 14.8 | match |
| Claude Code (Opus 5) | 92.2 41.9 41.9 | `locobench/claude-opus-5-code-zeroShot_metrics.txt` | 92.2 41.9 41.9 | match |
| AIProver (standalone) | 94.8 39.0 36.7 | `locobench/costrun_leanstral-1-5-119b-a6b-aiprover-standalone-zeroShot_metrics.txt` | 20.5 7.6 7.1 | differs |
| AIProver + Codex (GPT-5.6-Sol) | 98.7 62.4 62.4 | `locobench/costrun_gpt-5-6-sol-codex-aiprover-zeroShot_metrics.txt` | 18.7 6.7 6.7 | differs |
| AIProver + Claude Code (Opus 5) | 100.0 79.8 79.8 | `locobench/costrun_claude-opus-5-code-aiprover-zeroShot_metrics.txt` | 39.6 27.0 27.0 | differs |
| Table 4 (c) seed harness H0 | 57.6 19.8 15.7 | `ablations/Leanstral-1-5-119B-A6B-initHarness_metrics.txt` | 57.6 19.8 15.7 | match |
| Table 4 (d) HarnessEvolve | 84.4 28.7 22.6 | `ablations/Leanstral-1-5-119B-A6B-bestHarness_metrics.txt` | 84.4 28.7 22.6 | match |
| Table 4 (e) RLSF and HarnessEvolve, Leanstral | 91.3 33.5 29.3 | `-` | - | missing |
