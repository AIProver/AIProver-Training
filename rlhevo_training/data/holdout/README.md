# Held-out uuids

`locolib_test_100.uuids.txt` is the 100-problem LoCoLib test set MoME held out during
distillation. `config.yaml`'s `paths.excluded_uuids` names it, and `splits.load` removes
every uuid in it from the corpus BEFORE cutting `rl_train` / `harness_dev` / `joint_dev`.

**It is tracked here, in the pipeline, on purpose.** It used to be read from
`OLD/step3_distillation_MoME/holdout/`, which the 2026-09 restructure moved to the repo root
and left UNTRACKED -- so the one file that keeps the run from training on its own test set
was a `git clean` away from vanishing, and `interleave.py verify` failed on the dangling
path. A missing exclusion list does not fail loudly at training time; it silently contaminates
every later comparison.
