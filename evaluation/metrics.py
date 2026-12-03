from __future__ import annotations  # PEP 563: keep `int | None` etc. valid on Python 3.9 (lean_env)

import json
import glob
import re
import os
import sys
import argparse
from collections import defaultdict
from datetime import datetime

from scoring import judge_semantic_score, consensus_semantic_score, or_fl_and_nl_score

INFERENCE_LOG_START_MARKER = "INFERENCE_RUN_START:"
INFERENCE_LOG_END_MARKER = "INFERENCE_RUN_END:"
INFERENCE_LOG_START_RE = re.compile(
    rf"^{re.escape(INFERENCE_LOG_START_MARKER)}\s*(.+)$", re.MULTILINE
)
INFERENCE_LOG_END_RE = re.compile(
    rf"^{re.escape(INFERENCE_LOG_END_MARKER)}\s*(.+)$", re.MULTILINE
)
INFERENCE_LOG_STEM_RE = re.compile(
    r"^.+-.+-(.+)_LOG\.txt$"
)

# ---------------- Helper function ----------------
def log(msg):
    print(msg, flush=True)  # print to console
    log_f.write(msg + "\n")  # write to file

# ---------------- Argparse ----------------
def parse_args():
    parser = argparse.ArgumentParser(description="Aggregate pass@k metrics")

    parser.add_argument(
        "--eval_dir",
        type=str,
        required=True,
        help="Directory containing eval JSONL files"
    )

    parser.add_argument(
        "--model_name",
        type=str,
        required=True,
        help="Model name used in file prefix"
    )

    parser.add_argument(
        "--method_tag",
        type=str,
        required=True,
        help="Method tag used in file prefix"
    )

    parser.add_argument(
        "--num_samples_k",
        type=int,
        required=True,
        help="Maximum number of samples per instance"
    )

    return parser.parse_args()


args = parse_args()

# ---------------- Collect all files ----------------
# Source priority per dataset stem (highest first):
#   1. {model}-{method}-{stem}_semanticEval.jsonl   (step2c: syntax + semantics)
#   2. {model}-{method}-{stem}_syntaxEval.jsonl     (step2b: syntax only -> TC)
#   3. {model}-{method}-{stem}_syntaxEval-{NNN}.jsonl (raw step2a shards)
# We pick ONE file per stem so a stem is never double-counted; semantic wins.
def _stem_of(path, suffix):
    base = os.path.basename(path)
    return base[: -len(suffix)] if base.endswith(suffix) else None


semantic_files = {
    s: f
    for f in glob.glob(os.path.join(
        args.eval_dir, f"{args.model_name}-{args.method_tag}-*_semanticEval.jsonl"))
    if (s := _stem_of(f, "_semanticEval.jsonl")) is not None
}
syntax_files = {
    s: f
    for f in glob.glob(os.path.join(
        args.eval_dir, f"{args.model_name}-{args.method_tag}-*_syntaxEval.jsonl"))
    if (s := _stem_of(f, "_syntaxEval.jsonl")) is not None
}

# One chosen file per stem (semantic preferred over syntax-only).
chosen_by_stem = dict(syntax_files)
chosen_by_stem.update(semantic_files)
combined_jsonl_files = sorted(chosen_by_stem.values())

# Fallback: raw per-shard step2a files {model}-{method}-{stem}_syntaxEval-{NNNNNN}.jsonl
shard_pattern = os.path.join(
    args.eval_dir,
    f"{args.model_name}-{args.method_tag}-*_syntaxEval-*.jsonl",
)
shard_jsonl_files = sorted(
    glob.glob(shard_pattern),
    key=lambda x: (
        re.sub(r"_syntaxEval-\d+\.jsonl$", "", os.path.basename(x)),
        int(re.search(r"syntaxEval-(\d+)\.jsonl", x).group(1)),
    ),
)

use_combined = bool(combined_jsonl_files)
all_jsonl_files = combined_jsonl_files if use_combined else shard_jsonl_files
assert all_jsonl_files, (
    f"No eval JSONL found. Tried combined semantic/syntax for "
    f"{args.model_name}-{args.method_tag}-* and shards: {shard_pattern}"
)

# Step1 inference LOG files ({model}-{method}-{dataset-stem}_LOG.txt)
all_inference_LOG_files = glob.glob(
    os.path.join(
        args.eval_dir,
        f"{args.model_name}-{args.method_tag}-*_LOG.txt",
    )
)
all_inference_LOG_files = sorted(all_inference_LOG_files)

print(
    f"Found {len(all_jsonl_files)} eval JSONL files "
    f"({'combined step2b' if use_combined else 'step2a shards'}) and "
    f"{len(all_inference_LOG_files)} inference LOG files "
    f"for model {args.model_name} and method {args.method_tag}."
)

# ---------------- Log file ----------------
log_file = os.path.join(args.eval_dir, f"{args.model_name}-{args.method_tag}_metrics.txt")
log_f = open(log_file, "w")
log(f"\nOutputs redirected to: {log_file}\n")

# ---------------- Read JSONL, group by dataset stem ----------------
# Each row's dataset stem comes from the eval filename.
COMBINED_STEM_RE = re.compile(
    rf"^{re.escape(args.model_name)}-{re.escape(args.method_tag)}-(.+)_(?:semantic|syntax)Eval\.jsonl$"
)
DATASET_STEM_RE = re.compile(
    rf"^{re.escape(args.model_name)}-{re.escape(args.method_tag)}-(.+)_syntaxEval-\d+\.jsonl$"
)

def dataset_stem_of(path: str) -> str:
    base = os.path.basename(path)
    m = COMBINED_STEM_RE.match(base) or DATASET_STEM_RE.match(base)
    return m.group(1) if m else "unknown"

all_dicts = []
per_stem_dicts = defaultdict(list)
for filename in all_jsonl_files:
    stem = dataset_stem_of(filename)
    with open(filename, "r") as f:
        for line in f:
            rec = json.loads(line)
            all_dicts.append(rec)
            per_stem_dicts[stem].append(rec)

log(f"Total number of instances: {len(all_dicts)}")
log(f"Dataset stems detected ({len(per_stem_dicts)}):")
for stem, rows in per_stem_dicts.items():
    log(f"  {stem}: {len(rows)} rows")

# ---------------- Write combined JSONL when reading shards only ----------------
if not use_combined:
    for stem, rows in per_stem_dicts.items():
        combined_file = os.path.join(
            args.eval_dir, f"{args.model_name}-{args.method_tag}-{stem}_syntaxEval.jsonl"
        )
        with open(combined_file, "w") as out_f:
            for item in rows:
                out_f.write(json.dumps(item) + "\n")
        log(f"Combined syntax JSONL written to: {combined_file}")
else:
    log("Using existing combined eval JSONL from step2b/step2c (no re-concat).")

# ---------------- pass@k values ----------------
pass_k_values = []
k = 1
while k <= args.num_samples_k:
    pass_k_values.append(k)
    k *= 2
if pass_k_values[-1] != args.num_samples_k:
    pass_k_values.append(args.num_samples_k)

log(f"pass@k values: {pass_k_values}")


def inference_log_stem(path: str) -> str:
    base = os.path.basename(path)
    prefix = f"{args.model_name}-{args.method_tag}-"
    if base.startswith(prefix) and base.endswith("_LOG.txt"):
        return base[len(prefix):-len("_LOG.txt")]
    m = INFERENCE_LOG_STEM_RE.match(base)
    return m.group(1) if m else os.path.basename(path)


def parse_inference_log_runs(path: str) -> list[tuple[str, str]]:
    """Return (start_ts, end_ts) for each step1 run in a LOG file (supports append)."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            text = f.read()
    except OSError:
        return []

    starts = [
        (m.start(), m.group(1).strip())
        for m in INFERENCE_LOG_START_RE.finditer(text)
    ]
    ends = [
        (m.start(), m.group(1).strip())
        for m in INFERENCE_LOG_END_RE.finditer(text)
    ]
    if not starts:
        return []

    runs: list[tuple[str, str]] = []
    end_idx = 0
    for start_pos, start_ts in starts:
        while end_idx < len(ends) and ends[end_idx][0] <= start_pos:
            end_idx += 1
        if end_idx >= len(ends):
            break
        runs.append((start_ts, ends[end_idx][1]))
        end_idx += 1
    return runs


def elapsed_seconds(start: str, end: str) -> int | None:
    try:
        delta = datetime.fromisoformat(end) - datetime.fromisoformat(start)
    except ValueError:
        return None
    total_secs = int(delta.total_seconds())
    return total_secs if total_secs >= 0 else None


def format_duration(total_secs: int) -> str:
    hours, rem = divmod(total_secs, 3600)
    minutes, seconds = divmod(rem, 60)
    if hours:
        return f"{hours}h {minutes}m {seconds}s"
    if minutes:
        return f"{minutes}m {seconds}s"
    return f"{seconds}s"


def format_elapsed(start: str | None, end: str | None) -> str:
    if not start or not end:
        return "n/a"
    secs = elapsed_seconds(start, end)
    return format_duration(secs) if secs is not None else "n/a"


def sum_run_elapsed(runs: list[tuple[str, str]]) -> int:
    total = 0
    for start_ts, end_ts in runs:
        secs = elapsed_seconds(start_ts, end_ts)
        if secs is not None:
            total += secs
    return total


def report_inference_run_times():
    log("\n" + "=" * 60)
    log("INFERENCE RUN TIMES (from step1 *_LOG.txt; summed across appended runs)")
    log("=" * 60)
    if not all_inference_LOG_files:
        log("  n/a (no inference LOG files found)")
        return

    overall_elapsed_secs = 0
    any_runs = False
    for path in all_inference_LOG_files:
        stem = inference_log_stem(path)
        runs = parse_inference_log_runs(path)
        if not runs:
            log(f"  dataset={stem}: n/a (no timestamps)")
            continue
        any_runs = True
        file_total_secs = sum_run_elapsed(runs)
        overall_elapsed_secs += file_total_secs
        log(f"  dataset={stem}: {len(runs)} run(s), total elapsed {format_duration(file_total_secs)}")
        for i, (start_ts, end_ts) in enumerate(runs, start=1):
            log(f"    run {i}: {start_ts} -> {end_ts} ({format_elapsed(start_ts, end_ts)})")

    if any_runs:
        log("  OVERALL (sum of all runs in all inference LOG files):")
        log(f"    total elapsed: {format_duration(overall_elapsed_secs)}")
    else:
        log("  OVERALL: n/a (no timestamps in inference LOG files)")


report_inference_run_times()


def detect_num_judges(instances) -> int:
    """How many Judge{J} groups are present in the data (>=1)."""
    max_j = 0
    pat = re.compile(r"^LLM_Judge(\d+)-FL-FL\?#\d+$")
    for inst in instances:
        for k in inst:
            m = pat.match(k)
            if m:
                max_j = max(max_j, int(m.group(1)))
    return max_j or 1


def sorted_sample_nums(instance, prefix: str):
    keys = [k for k in instance if re.match(rf"^{re.escape(prefix)}\d+$", k)]
    return sorted(int(k.split("#")[1]) for k in keys)


def classify_sample_tier(instance, sample_num: int, scorer) -> str:
    """
    Mutually exclusive 5-tier classification for one sample, where `scorer`
    is a callable (instance, sample_num) -> 1.0/0.5/-1.0/None:
      full           — syntax ok, theorem equiv + real proof (score 1)
      partial        — syntax ok, theorem equiv + placeholder proof (score 0.5)
      not_equiv      — syntax ok, theorem not equivalent (score -1)
      type_correct   — syntax ok but no semantic judgement available (no gold)
      syntax_fail    — not type-correct (syntax no)
    """
    if str(instance.get(f"LLM_Syntax?#{sample_num}", "")).lower() != "yes":
        return "syntax_fail"
    score = scorer(instance, sample_num)
    if score == 1.0:
        return "full"
    if score == 0.5:
        return "partial"
    if score == -1.0:
        return "not_equiv"
    return "type_correct"


STAGE_LABELS = [
    ("type_correct", "type-correct"),
    ("partial", "type-correct + semantically-correct theorem but placeholder proof(s)"),
    ("full", "type-correct + semantically-correct theorem + real proof(s)"),
]

# Best tier wins when aggregating pass@k at instance level (lower = better).
TIER_PRIORITY = {"full": 0, "partial": 1, "not_equiv": 2, "type_correct": 3, "syntax_fail": 4}


def best_tier_in_first_k(instance, sample_nums, k_val: int, scorer) -> str:
    tiers = [classify_sample_tier(instance, n, scorer) for n in sample_nums[:k_val]]
    if not tiers:
        return "syntax_fail"
    return min(tiers, key=lambda t: TIER_PRIORITY[t])


# ---------------- Pass@k aggregation helper ----------------
def report_pass_at_k(label, instances, scorer):
    """
    Print pass@k results per instance with 3 cumulative stages (best tier among first k samples).

    Each stage shows the % of instances that achieved AT LEAST that level:
      1. type-correct              (syntax compiles in Lean 4)
      2. + semantically-correct theorem but placeholder proof(s)  (>= partial)
      3. + semantically-correct theorem + real proof(s)           (= full)
    """
    instance_best_tier_counts = defaultdict(lambda: defaultdict(int))

    for instance in instances:
        sample_nums = sorted_sample_nums(instance, "LLM_Output#")
        if not sample_nums:
            sample_nums = sorted_sample_nums(instance, "LLM_Syntax?#")

        for k_val in pass_k_values:
            best = best_tier_in_first_k(instance, sample_nums, k_val, scorer)
            instance_best_tier_counts[k_val][best] += 1

    total = len(instances)
    log(f"\n[{label}] N={total}")

    log("  pass@k (cumulative % of instances, best-of-k):")
    for k_val in pass_k_values:
        tier_counts = instance_best_tier_counts[k_val]
        denom = sum(tier_counts.values())
        if denom == 0:
            log(f"    pass@{k_val}: n/a (no instances)")
            continue
        log(f"    pass@{k_val} (instances={denom}):")

        n_full = tier_counts["full"]
        n_partial = tier_counts["partial"]
        n_not_equiv = tier_counts["not_equiv"]
        n_type_correct = tier_counts["type_correct"]

        cum_type_correct = n_type_correct + n_not_equiv + n_partial + n_full
        cum_partial = n_partial + n_full
        cum_full = n_full

        for stage_key, stage_label in STAGE_LABELS:
            if stage_key == "type_correct":
                val = cum_type_correct
            elif stage_key == "partial":
                val = cum_partial
            else:
                val = cum_full
            log(f"      {stage_label}: {val}/{denom} = {val/denom:.4f}")


def cumulative_pass_at_k(instances, scorer, k_val: int):
    """Return (TC, TC+SC w/ or w/o sorry, TC+SC full) as fractions of N,
    best-of-k at instance level. Matches the 3 columns of the results table."""
    counts = defaultdict(int)
    for instance in instances:
        sample_nums = sorted_sample_nums(instance, "LLM_Output#")
        if not sample_nums:
            sample_nums = sorted_sample_nums(instance, "LLM_Syntax?#")
        counts[best_tier_in_first_k(instance, sample_nums, k_val, scorer)] += 1
    denom = sum(counts.values())
    if denom == 0:
        return denom, None, None, None
    n_full = counts["full"]
    cum_partial = counts["partial"] + n_full
    cum_tc = counts["type_correct"] + counts["not_equiv"] + cum_partial
    return denom, cum_tc / denom, cum_partial / denom, n_full / denom


# ---------------- Scorers: one per judge + a conservative consensus --------
NUM_JUDGES = detect_num_judges(all_dicts)
JUDGE_LABELS = {1: "Judge1-claude", 2: "Judge2-gpt"}


def make_judge_scorer(j):
    return lambda inst, num: judge_semantic_score(inst, num, j)


SCORERS = [
    (f"{JUDGE_LABELS.get(j, f'Judge{j}')}", make_judge_scorer(j))
    for j in range(1, NUM_JUDGES + 1)
]
if NUM_JUDGES > 1:
    SCORERS.append(
        ("consensus", lambda inst, num: consensus_semantic_score(inst, num, NUM_JUDGES))
    )
    SCORERS.append(
        ("or_fl_and_nl", lambda inst, num: or_fl_and_nl_score(inst, num, NUM_JUDGES))
    )

log(f"\nSemantic judges detected: {NUM_JUDGES}")
log("Reporting pass@k separately for: " + ", ".join(name for name, _ in SCORERS))


def report_all_scorers(label, instances):
    for scorer_name, scorer in SCORERS:
        report_pass_at_k(f"{label} | semantics={scorer_name}", instances, scorer)


# ---------------- Overall metrics ----------------
log("\n" + "=" * 60)
log("OVERALL")
log("=" * 60)
report_all_scorers("OVERALL", all_dicts)

# ---------------- Per-dataset-stem metrics ----------------
log("\n" + "=" * 60)
log("PER DATASET FILE")
log("=" * 60)
for stem in sorted(per_stem_dicts):
    report_all_scorers(f"dataset={stem}", per_stem_dicts[stem])

# ---------------- Per-source_subset (partition) metrics ----------------
per_subset_dicts = defaultdict(list)
for rec in all_dicts:
    subset = rec.get("source_subset", "")
    if not subset:
        subset = "(no source_subset)"
    per_subset_dicts[subset].append(rec)

log("\n" + "=" * 60)
log("PER source_subset PARTITION")
log("=" * 60)
for subset in sorted(per_subset_dicts):
    report_all_scorers(f"source_subset={subset}", per_subset_dicts[subset])

# ---------------- Results-table summary (OR-FL & AND-NL SC, pass@k) -------
# Compact block matching tab:main_results: 3 columns per domain
#   TC | TC+SC (w/ or w/o sorry) | TC+SC (full proofs)
# Table SC = OR-FL & AND-NL (see or_fl_and_nl_score) when >1 judge; falls back
# to the single available scorer when only one judge is present.
TABLE_SCORER_NAME, TABLE_SCORER = next(
    ((n, s) for n, s in SCORERS if n == "or_fl_and_nl"), SCORERS[-1]
)
TABLE_K = args.num_samples_k  # the table reports pass@4

# Domains in the table's column order; each maps to a dataset stem substring.
TABLE_DOMAINS = [
    ("Algebraic Structures", "algebraic_structures"),
    ("Foundations, Logic & Complexity", "foundations_logic"),
    ("Number Theory", "number_theory"),
]


def _stem_rows(stem_substr):
    rows = []
    for stem, recs in per_stem_dicts.items():
        if stem_substr in stem:
            rows.extend(recs)
    return rows


log("\n" + "=" * 60)
log(f"RESULTS TABLE SUMMARY (SC = {TABLE_SCORER_NAME}, pass@{TABLE_K})")
log("=" * 60)
log("Columns: TC | TC+SC (w/ or w/o sorry) | TC+SC (full proofs)  [% of instances]")
log(f"Model: {args.model_name}   Method: {args.method_tag}")
log("-" * 60)


def _fmt(frac):
    return "  n/a " if frac is None else f"{100 * frac:6.2f}"


for disp, stem_substr in TABLE_DOMAINS:
    rows = _stem_rows(stem_substr)
    denom, tc, sc_any, sc_full = cumulative_pass_at_k(rows, TABLE_SCORER, TABLE_K)
    log(f"  {disp} (n={denom}):")
    log(f"      TC={_fmt(tc)}   TC+SC(w/wo sorry)={_fmt(sc_any)}   TC+SC(full)={_fmt(sc_full)}")

# Overall across all instances
denom, tc, sc_any, sc_full = cumulative_pass_at_k(all_dicts, TABLE_SCORER, TABLE_K)
log(f"  Overall (n={denom}):")
log(f"      TC={_fmt(tc)}   TC+SC(w/wo sorry)={_fmt(sc_any)}   TC+SC(full)={_fmt(sc_full)}")

# LaTeX-ready row: 12 numbers in table column order
# (alg: TC SC_any SC_full | found: ... | num: ... | overall: ...)
cells = []
for _, stem_substr in TABLE_DOMAINS:
    _, tc, sc_any, sc_full = cumulative_pass_at_k(_stem_rows(stem_substr), TABLE_SCORER, TABLE_K)
    cells += [tc, sc_any, sc_full]
_, tc, sc_any, sc_full = cumulative_pass_at_k(all_dicts, TABLE_SCORER, TABLE_K)
cells += [tc, sc_any, sc_full]
latex = " & ".join("--" if c is None else f"{100 * c:.1f}" for c in cells)
log("-" * 60)
log("  LaTeX row (TC SC SCfull per domain; alg | found | num | overall):")
log(f"  {args.model_name} & {latex} \\\\")

log_f.close()
