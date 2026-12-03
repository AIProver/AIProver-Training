# External benchmarks

These files support the out-of-distribution evaluation of Sec. 5.4. `make_datasets.py` rebuilds
ShadowBench (98 problems that carry an informal proof and whose imports exist in Mathlib for
Lean 4.23.0) and MathAtlas-Test (142 theorem and proof pairs, two per textbook) from their
public releases, in the row schema of LoCoBench, and writes them to `data/external/`. The
MathAtlas-Hard statements (102 and 226 rows, 328 in total) and the 20 hardest of them used for
pass@32 are stored in `data/external/` as well. The evaluation pipeline then runs unchanged
with `DATASET_DIR=../data/external`.

`passk_curve.py` computes the unbiased pass@k estimate of Chen et al. (2021) from a
`*_semanticEval.jsonl` file, as plotted in Fig. 5b, and counts a sample as semantically
correct under the `or_fl_and_nl` rule of Table 3.
