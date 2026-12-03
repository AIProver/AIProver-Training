# Synthetic data generation

This directory generates the distilled Lean traces of App. E. A teacher model receives an
informal theorem and proof with up to three few-shot examples (`few_shot_examples.txt`) and
returns a chain of thought and a Lean 4 file. The pipeline then parses the file tolerantly,
compiles it with Pantograph against Lean 4.23.0 and Mathlib, and, when compilation fails,
returns the Lean error to the teacher for one repair attempt; a repaired generation replaces
the original only when it improves the verification outcome. Compiled files are finally
filtered semantically, by BEq+ against the gold statement when one exists and otherwise by the
FormalRx-8B judge. Every attempt is cached by instance identifier, so an interrupted run
resumes where it stopped. The released outputs are in `data/distilled/` of the data submodule.

| Split | Teacher | Attempted | Compiled | Semantic filter |
|---|---|---:|---:|---|
| Mathlib and CSLib | Claude Opus 5, low effort (`claude_cli`) | 18,747 | 16,570 | BEq+ equivalent: 12,500 |
| Mizar | DeepSeek-V4-Flash on vLLM (`vllm_endpoint`) | 39,123 | 9,428 | FormalRx aligned: 4,750 |

## Setup

```bash
make lean        # elan, Lean 4.23.0, and Mathlib v4.23.0 in repos/mathlib4 (about 6 GB)
make env         # Python requirements, including the pinned PyPantograph
make check       # Mathlib and the Pantograph REPL must report the same Lean version
```

`CONFIG.conf` holds the defaults; every value can also be passed as a flag. The teacher
samples at temperature 0.6 and top-p 0.95 with a budget of 16,384 output tokens.

## Running the pipeline

The commands below run from this directory and reproduce the two splits; traces are written
to `traces/<output-domain>/`.

```bash
# Mathlib and CSLib split, one domain at a time.
python scripts/distill_teacher.py --teacher claude_cli --claude-cli-effort low \
  --input-file ../data/locobench/train/train_number_theory.jsonl \
  --output-domain mathlib_number_theory --repair

# Mizar split, against an OpenAI-compatible vLLM server.
python scripts/distill_teacher.py --teacher vllm_endpoint \
  --vllm-base-url http://localhost:8000/v1 --vllm-model <served-model-name> \
  --input-file ../data/locobench/train/train_number_theory_unlabelled.jsonl \
  --output-domain mizar_number_theory --repair \
  --few-shot-file few_shot_examples.txt --few-shot-max-examples 3
```

The semantic filters and the release steps follow generation.

| Step | Script | Applies to |
|---|---|---|
| BEq+ against the gold statement | `scripts/beq/build_beq_inputs.py`, `run_beq_plus.py`, `merge_beq_plus.py` | Mathlib |
| FormalRx-8B statement-alignment judge | `scripts/judge_formalrx.py` | both |
| Round-trip informalization check | `scripts/judge_roundtrip.py` | both |
| Reference-free degeneracy gate | `scripts/gate_statements.py` | Mizar |
| Training-pair validator (theorem declared, compiles, non-vacuous, chain of thought) | `scripts/audit_training_pairs.py` | both |
| Merge of the two Mizar runs, best attempt per instance | `scripts/merge_mizar_v2.py` | Mizar |
| Per-domain summaries and judge reports | `scripts/summarize_mizar.py`, `scripts/judge_report.py` | both |
| Size-matched compile-gated and BEq+-gated pools | `scripts/build_gate_pools.py` | Mathlib |
