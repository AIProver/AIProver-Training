#!/usr/bin/env python3
"""Convert `runner.py`'s combined rollout file into `evaluation`'s `*_output.jsonl`.

WHY THIS EXISTS
    A harness scored by its own compile checker produces a number comparable to nothing.
    `evaluation` is where every raw-model baseline in `results/` was scored, so a
    harness condition has to enter that pipeline at the same door the models do -- step1's
    `*_output.jsonl` -- and then go through the identical step2a/2b/2c/3 code.

    `runner.py` writes a rollout-shaped record (one row per problem, a list of K rollouts, each
    the container-authored `result.json`). Step2a expects a sample-shaped row: the dataset's own
    fields plus `LLM_Output#k` families. This translates the one thing that differs.

THE SHAPE THIS EMITS, AND WHY IT IS EXACTLY THIS
    Read off an already-finished model's file rather than invented here (see `--reference`):

        12 non-LLM keys : INFERENCE_DONE + the 11 dataset fields
        6 LLM families  : LLM_Output, LLM_Syntax?, LLM_SyntaxError,
                          LLM_Semantics?, LLM_SemanticsScore, LLM_SemanticsError

    The five eval-filled families are written EMPTY. Step2a fills `LLM_Syntax?#k` /
    `LLM_SyntaxError#k`; step2c writes its own `*_semanticEval.jsonl` and never touches this
    file. Pre-creating the keys keys the row shape to the baselines' rather than letting step2a
    decide it.

ONE ANSWER PER RUN
    A harness emits ONE answer per rollout, so `--rollout-count 1` (pass@1) is the honest
    default; the raw-model baselines draw K=4 from one prompt. Comparing a harness's pass@1
    against a model's pass@4 flatters the model -- take the model's pass@1. `--rollout-count K`
    maps rollout k -> `LLM_Output#k`, which for a harness means K INDEPENDENT harness runs, a
    more expensive and not-identical procedure. State that next to any pass@K comparison.

REFUSES TO WRITE A SHORT FILE
    A file that looks finished but is 20% populated is how a metrics run once reported
    pass@k = 0.0000 across the board. Completion is counted PER SAMPLE, not per row: a row can
    have every rollout present and still carry an empty `solution_lean`. `--allow-partial`
    downgrades the refusal to a warning and marks the affected rows.

USAGE
    python3 to_eval.py --rollouts <combined.jsonl> --dataset-dir ../../data/locobench/val \\
        --out-dir <EVAL_DIR> --model-name Leanstral-1-5-119B-A6B --method-tag harnessInit
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# `runner.py`'s contract, named here once so a change upstream is a one-line edit.
ID = "uuid"

# The five families step2a/step2c fill in. Pre-created empty so the row shape is the
# baselines', not whatever the first eval step happens to write.
EVAL_FAMILIES = ("LLM_Syntax?", "LLM_SyntaxError",
                 "LLM_Semantics?", "LLM_SemanticsScore", "LLM_SemanticsError")

# What step2a's `extract_lean_from_llm_output` looks for: ```lean4 ... ```. The
# <formal_proof> wrapper is what every other backend in the pipeline emits, so a harness
# answer is indistinguishable in shape from a model completion.
def wrap(lean: str) -> str:
    lean = (lean or "").strip()
    if not lean:
        return ""
    return f"<formal_proof>\n```lean4\n{lean}\n```\n</formal_proof>"


def load_rollouts(path: Path) -> dict[str, list[dict]]:
    """uuid -> the rollout list, from `runner.py combine`'s output."""
    by_uuid: dict[str, list[dict]] = {}
    with path.open() as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                sys.exit(f"{path}:{ln}: not valid JSON: {e}")
            u = row.get(ID)
            if not u:
                sys.exit(f"{path}:{ln}: row has no {ID!r}")
            if u in by_uuid:
                sys.exit(f"{path}:{ln}: duplicate {ID} {u!r} -- two rows would silently "
                         "overwrite one answer")
            by_uuid[u] = row.get("rollouts") or []
    return by_uuid


def reference_shape(out_dir: Path, exclude: str) -> tuple[set[str], set[str]] | None:
    """The key set of an already-finished model's file in the same directory.

    'The format' is read from the repo rather than hard-coded here, so this cannot drift away
    from the baselines it is meant to be comparable to.
    """
    for f in sorted(out_dir.glob("*_output.jsonl")):
        if exclude and exclude in f.name:
            continue
        try:
            row = json.loads(f.open().readline())
        except (json.JSONDecodeError, OSError):
            continue
        base = {k for k in row if not k.startswith("LLM_")}
        fams = {k.split("#")[0] for k in row if k.startswith("LLM_")}
        if base and fams:
            return base, fams
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rollouts", type=Path, required=True,
                    help="runner.py's combined jsonl (its --results path)")
    ap.add_argument("--dataset-dir", type=Path, required=True,
                    help="the directory step2a will glob; one output file per *.jsonl in it")
    ap.add_argument("--out-dir", type=Path, required=True, help="EVAL_DIR")
    ap.add_argument("--model-name", required=True, help="SAFE_MODEL_NAME")
    ap.add_argument("--method-tag", required=True, help="METHOD_TAG, e.g. harnessInit")
    ap.add_argument("--rollout-count", type=int, default=1, help="K; rollout k -> LLM_Output#k")
    ap.add_argument("--allow-partial", action="store_true",
                    help="warn instead of refusing when samples are missing")
    ap.add_argument("--reference", type=Path,
                    help="a finished model's *_output.jsonl to assert the key set against "
                         "(default: any other one already in --out-dir)")
    a = ap.parse_args()

    if not a.rollouts.is_file():
        sys.exit(f"no rollout file: {a.rollouts}")
    if not a.dataset_dir.is_dir():
        sys.exit(f"not a directory: {a.dataset_dir}")
    K = a.rollout_count
    if K < 1:
        sys.exit("--rollout-count must be >= 1")

    by_uuid = load_rollouts(a.rollouts)
    a.out_dir.mkdir(parents=True, exist_ok=True)

    splits = sorted(a.dataset_dir.glob("*.jsonl"))
    if not splits:
        sys.exit(f"no *.jsonl in {a.dataset_dir}")

    # Counted across every split before anything is written, so the refusal below fires on the
    # whole condition rather than after three files are already on disk.
    written: list[tuple[Path, int]] = []
    tot_rows = tot_samples = have_samples = missing_rollout = empty_lean = unmatched = 0
    per_file: list[str] = []

    for split in splits:
        stem = split.stem
        out_path = a.out_dir / f"{a.model_name}-{a.method_tag}-{stem}_output.jsonl"
        tmp = out_path.with_suffix(".jsonl.tmp")
        n_rows = n_full = 0
        with split.open() as fin, tmp.open("w") as fout:
            for line in fin:
                line = line.strip()
                if not line:
                    continue
                src = json.loads(line)
                u = src.get(ID)
                rolls = by_uuid.get(u)
                if rolls is None:
                    unmatched += 1
                    rolls = []
                # The 11 dataset fields, verbatim and in dataset order. Copied rather than
                # reconstructed: step2c reads `raw_source_path` / `formal_statement` off this
                # row to find its gold, and `source_subset` is what step3 partitions on.
                row: dict = dict(src)
                n_present = 0
                for k in range(1, K + 1):
                    res = next((r for r in rolls if r.get("rollout") == k), None)
                    if res is None:
                        missing_rollout += 1
                        lean = ""
                    else:
                        lean = res.get("solution_lean") or ""
                        if not lean.strip():
                            empty_lean += 1
                    out = wrap(lean)
                    if out:
                        n_present += 1
                    row[f"LLM_Output#{k}"] = out
                    for fam in EVAL_FAMILIES:
                        row[f"{fam}#{k}"] = ""
                # Counted per SAMPLE. A row with K rollouts present and K empty answers is
                # not a finished row, and calling it one is how confident zeros happen.
                row["INFERENCE_DONE"] = "yes" if n_present == K else (
                    "partial" if n_present else "no")
                n_full += (n_present == K)
                tot_samples += K
                have_samples += n_present
                n_rows += 1
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
        written.append((out_path, n_rows))
        tot_rows += n_rows
        per_file.append(f"  {out_path.name:<70} {n_rows:>4} rows, {n_full:>4} complete")
        # Deliberately left as `.tmp` until every split has converted. The completeness
        # refusal below is a property of the WHOLE condition, so a failure must leave nothing
        # half-written for step2a to glob and score.

    print(f"[to_eval] {a.rollouts}")
    print(f"[to_eval] rollout records : {len(by_uuid)}")
    print(f"[to_eval] dataset rows    : {tot_rows} across {len(splits)} split(s)")
    print(f"[to_eval] samples present : {have_samples}/{tot_samples}"
          f"  ({100.0 * have_samples / tot_samples:.1f}%)" if tot_samples else "")
    if unmatched:
        print(f"[to_eval] rows with NO rollout record : {unmatched}")
    if missing_rollout:
        print(f"[to_eval] missing rollout slots       : {missing_rollout}")
    if empty_lean:
        print(f"[to_eval] rollouts with empty answer  : {empty_lean}")
    print("\n".join(per_file))

    incomplete = have_samples != tot_samples
    if incomplete and not a.allow_partial:
        for p, _ in written:
            p.with_suffix(".jsonl.tmp").unlink(missing_ok=True)
        sys.exit(
            f"REFUSING to write: {tot_samples - have_samples} of {tot_samples} samples are "
            f"missing or empty.\n"
            f"  A short file that looks finished is how a metrics run reports pass@k = 0.0000.\n"
            f"  Finish the rollouts (runner.py is resumable on the same --tag), or pass "
            f"--allow-partial to accept this.")
    if incomplete:
        print(f"[to_eval] WARNING: incomplete, written anyway (--allow-partial). "
              f"{tot_samples - have_samples} sample(s) empty; those rows are INFERENCE_DONE != yes.")

    for p, _ in written:
        p.with_suffix(".jsonl.tmp").replace(p)

    ref = None
    if a.reference and a.reference.is_file():
        row = json.loads(a.reference.open().readline())
        ref = ({k for k in row if not k.startswith("LLM_")},
               {k.split("#")[0] for k in row if k.startswith("LLM_")})
    else:
        ref = reference_shape(a.out_dir, exclude=f"-{a.method_tag}-")
    if ref:
        base_ref, fam_ref = ref
        row = json.loads(written[0][0].open().readline())
        base = {k for k in row if not k.startswith("LLM_")}
        fams = {k.split("#")[0] for k in row if k.startswith("LLM_")}
        if base != base_ref or fams != fam_ref:
            print(f"[to_eval] WARNING: key set differs from the reference file.\n"
                  f"  non-LLM only here : {sorted(base - base_ref)}\n"
                  f"  non-LLM only ref  : {sorted(base_ref - base)}\n"
                  f"  families only here: {sorted(fams - fam_ref)}\n"
                  f"  families only ref : {sorted(fam_ref - fams)}")
        else:
            print(f"[to_eval] key set matches the reference file "
                  f"({len(base)} non-LLM keys, {len(fams)} LLM families)")

    print(f"[to_eval] wrote {len(written)} file(s) to {a.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
