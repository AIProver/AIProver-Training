# SAM results

Evaluation summaries behind the SAM appendix, on LoCoBench-Val (771 problems, 4 samples each).

| folder | paper | contents |
|---|---|---|
| `1_harness/` | Table 5 | SAM in the seed and evolved harnesses |
| `2_direct_matched/` | Table 3 | SAM and Leanstral, direct generation, reasoning off |
| `3_direct_high_reasoning/` | Table 4 | SFT (λ=0) and SAM (λ=1), direct generation, high reasoning |
| `4_latent/` | Table 2 | latent-space results (`table2_latent.log`) |
| `5_analysis/` | | scripts that print Tables 3-5 from the graded per-row files |

`*_metrics.txt` is the evaluation pipeline's step-3 summary for each arm: pass@1/2/4 at the three
nested criteria (type-correct; type-correct + semantically-correct theorem; the same with a full
proof), overall, per field and per `source_subset`, for each judge and for the paper's
`or_fl_and_nl` rule (a sample counts when either judge's FL-FL is full or partial and neither
judge's NL-NL is no; a problem passes if any of its 4 samples does).

The `5_analysis/` scripts read the per-row graded files (`*_semanticEval.jsonl`, one line per
problem with `LLM_Output#k`, `LLM_Syntax?#k` and the judge fields for k = 1..4) that
`evaluation/` writes, placed in the corresponding folder. `../latent/table2_latent.py`
produced `4_latent/table2_latent.log` from hidden states that are not released.
