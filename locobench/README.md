# LoCoBench construction

These scripts build LoCoBench (Sec. 5.1, App. A.2) from the source files of the data submodule;
extract those first as described in `data/README.md`. The training split pairs Mathlib and
CSLib theorems with their Lean and adds informalized Mizar theorems without Lean, whereas the
validation split holds the 100 longest-proof Mizar theorems of each of seven domains, drawn
from articles disjoint from the training split, and the 71 theorems of a bounded-arithmetic
textbook.

| Script | Step |
|---|---|
| `train/datasetCreation/createDatasetJsonl.py` | Builds the per-field training files from the extracted Lean and Mizar sources |
| `train/informalization/generateInformalization.py` | Informalizes the Lean sources (Lean to NL) |
| `train/informalization/informalize.sh` | Runs the informalization as a Slurm array |
| `val/informalization/generateInformalization_mizar_openrouter.py` | Informalizes the Mizar sources (Mizar to NL) |
| `val/datasetCreation/createValidationJsonl.py` | Selects the validation theorems and routes them to fields by article title |
| `train/datasetStats/getDatasetStats.py` | Prints the length statistics of Fig. 3 |

All scripts run from the repository root and read and write `data/locobench/`. The
informalization scripts read `OPENROUTER_API_KEY` from the environment.
