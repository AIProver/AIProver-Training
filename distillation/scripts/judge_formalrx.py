#!/usr/bin/env python3
"""FormalRx-8B as a *comparison column* for the unlabeled (Mizar) split.

FormalRx (Wang et al., arXiv:2607.04655) is a Qwen3-8B diagnostic model that judges
whether a Lean 4 statement faithfully formalizes a natural-language problem, and — unlike
every symbolic method available to us — names the error type from a 28-category taxonomy
and localizes it. That diagnosis is the reason to run it.

It is NOT a certificate and is never used as a curation gate here, for three reasons the
paper's own results support:

  * It is a learned heuristic. Its reported 0.88 verdict F1 is in-distribution on
    FormalRx-Test; the authors state its "advantage narrows out of distribution", and
    Mizar-derived abstract algebra is squarely out of distribution.
  * It judges against the *informalized English*, which on this split is itself LLM
    output. It structurally cannot see an informalization error — if the English drifted
    from the Mizar source, a faithful Lean statement looks misaligned and vice versa.
  * The model shipped with no model card and ~4 downloads, so nothing independent
    validates it.

What makes this column worth reporting anyway is that we can score it *without human
labels*: rows the statement gate certified degenerate have a known-correct verdict, so a
judge calling them "Aligned" is provably wrong.

Prompt and output format are reproduced from Appendix J.1 of the paper (the model has no
published model card). Statements are fed as `… := sorry` because the model was trained
on statements, not proofs.

Usage:
    python scripts/judge_formalrx.py --input <stem>_all.jsonl --model LARK-Lab/FormalRx-8b
    python scripts/judge_formalrx.py --input <file> --dry-run      # print prompts, no model
    python scripts/judge_formalrx.py --input <file> --shard 0 --num-shards 4
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from loguru import logger

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from utils.dataset_layout import (  # noqa: E402
    dataset_root,
    domain_stem,
    out_path as layout_path,
)
from utils.cache import TraceCache, merge_cache_entries, slice_lines_for_shard  # noqa: E402
from utils.statement_parse import parse_main_statement  # noqa: E402

logger.remove()
logger.add(sys.stderr, level="INFO", format="{time:HH:mm:ss} | {level} | {message}")

# ── Appendix J.1, verbatim ───────────────────────────────────────────────────
SYSTEM_PROMPT = """Role: You are an expert in evaluating alignment between informal mathematical problems and formal Lean4 statements.
Task:
   - Determine if the formal statement correctly represents the informal problem
   - If misaligned, identify the error type and location
Output format (strictly follow):
[ANSWER_BEGIN]
Semantic Alignment: [Aligned/Misaligned]
Error Type: ["exact error type name from list" or "N/A"]
Error Location: ["minimal code snippet" or "N/A"]
Corrected Statement:
[Complete corrected formal statement]
[ANSWER_END]

Valid Error Types (MUST use exact names):
Semantic-Critical Error: Quantifier Strengthening, Quantifier Weakening, Logical Connective Misuse, Object Type Error, Function Confusion, Coefficient/Constant Error, Partial Order Confusion, Operator Confusion, Index/Subscript Error, Exponent/Power Error, Infinity Misinterpretation, Extremum Concept Error, Cardinality Error, Unit Confusion, Integration/Differentiation Confusion, Geometric Relationship/Object Error
Implementation Error: Truncation Error, Operator Precedence Error
Constraint Error: Positivity Constraint Error, Bound Constraint Error, Domain Constraint Error, Variable Constraint Error, Range Shift, Range Error, Missing Premise, Redundant Premise, Incorrect Premise, Conclusion Error, Auxiliary Construction Error
Critical Requirements:
    - Output ONLY exact error type name (e.g., "Quantifier Strengthening")
    - DO NOT include category prefixes, IDs, or modifications
    - If Aligned, use "N/A" for Error Type

Output Field Guidelines:
Semantic Alignment: "Aligned" if correct; "Misaligned" if error exist
Error Type: Exact name from list above, or "N/A" if aligned
Error Location: Minimal code snippet containing error; use premise section/goal section for missing items; "N/A" if aligned
Corrected Statement: If aligned, output original as-is; if misaligned, output complete corrected Lean4 statement"""

USER_TEMPLATE = """Informal Problem.
{informal}

Formal Statement.
```lean4
{formal}
```"""

VALID_ERROR_TYPES = {
    "Quantifier Strengthening", "Quantifier Weakening", "Logical Connective Misuse",
    "Object Type Error", "Function Confusion", "Coefficient/Constant Error",
    "Partial Order Confusion", "Operator Confusion", "Index/Subscript Error",
    "Exponent/Power Error", "Infinity Misinterpretation", "Extremum Concept Error",
    "Cardinality Error", "Unit Confusion", "Integration/Differentiation Confusion",
    "Geometric Relationship/Object Error", "Truncation Error",
    "Operator Precedence Error", "Positivity Constraint Error",
    "Bound Constraint Error", "Domain Constraint Error", "Variable Constraint Error",
    "Range Shift", "Range Error", "Missing Premise", "Redundant Premise",
    "Incorrect Premise", "Conclusion Error", "Auxiliary Construction Error", "N/A",
}


def informal_statement(rec: dict) -> str:
    """The natural-language theorem, stripped of the pipeline's XML wrapper tags.

    Records carry `informal_theorem` as `<informal_theorem>…</informal_theorem>` and may
    append an `<informal_proof>` block; the judge must see the statement only.
    """
    raw = (rec.get("informal_theorem") or "").strip()
    if not raw:
        raw = (rec.get("informal_pair") or "").strip()
    m = re.search(r"<informal_theorem>(.*?)</informal_theorem>", raw, re.DOTALL)
    if m:
        return m.group(1).strip()
    return re.split(r"<informal_proof>", raw, maxsplit=1)[0].replace(
        "<informal_theorem>", "").strip()


def formal_statement(rec: dict) -> str | None:
    """The teacher's main statement as `… := sorry`, with its own definitional context.

    FormalRx was trained on statements, not proofs, so the proof body is dropped. The
    context (invented `structure`/`def` blocks) is kept: without it the statement
    references undefined names and the judge would be scoring an unreadable fragment.
    """
    proof = ((rec.get("teacher_output") or {}).get("formal_proof") or "")
    parsed = parse_main_statement(proof)
    if parsed is None:
        return None
    parts = []
    if parsed["context"].strip():
        parts.append(parsed["context"].strip())
    parts.append(f"theorem {parsed['name']} {parsed['binders_type']} := sorry")
    return "\n\n".join(parts)


def build_prompt(rec: dict) -> tuple[str, str] | None:
    fs = formal_statement(rec)
    nl = informal_statement(rec)
    if not fs or not nl:
        return None
    return SYSTEM_PROMPT, USER_TEMPLATE.format(informal=nl, formal=fs)


def parse_answer(text: str) -> dict:
    """Parse the `[ANSWER_BEGIN] … [ANSWER_END]` block into its four fields.

    A parse failure is recorded as `verdict=None` / `parse_ok=False` and is NEVER
    silently coerced to a verdict. (The BEq repo's own LLM grader defaults to "same" on
    repeated parse failure — a lenient bias that inflates its agreement; we refuse to
    reproduce it, and report unparseable rows as their own bucket.)
    """
    out = {"verdict": None, "error_type": None, "error_location": None,
           "corrected": None, "parse_ok": False, "raw": text[:2000]}
    # Qwen3 may emit a reasoning block before the answer; drop it.
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    m = re.search(r"\[ANSWER_BEGIN\](.*?)\[ANSWER_END\]", text, re.DOTALL)
    body = m.group(1) if m else text
    v = re.search(r"Semantic Alignment:\s*\[?(Aligned|Misaligned)\]?", body, re.I)
    if not v:
        return out
    out["verdict"] = v.group(1).capitalize()
    out["parse_ok"] = True
    et = re.search(r"Error Type:\s*\[?\"?(.*?)\"?\]?\s*$", body, re.M)
    if et:
        cand = et.group(1).strip()
        out["error_type"] = cand if cand in VALID_ERROR_TYPES else f"UNRECOGNIZED:{cand}"
    el = re.search(r"Error Location:\s*\[?\"?(.*?)\"?\]?\s*$", body, re.M)
    if el:
        out["error_location"] = el.group(1).strip()
    cs = re.search(r"Corrected Statement:\s*\n(.*)", body, re.DOTALL)
    if cs:
        out["corrected"] = cs.group(1).strip()[:4000]
    return out


def build_generate(model_id: str, max_new_tokens: int):
    """FormalRx generation via the shared loader (see utils/hf_judge.py)."""
    from utils.hf_judge import build_chat_generate
    chat = build_chat_generate(model_id, max_new_tokens=max_new_tokens,
                               enable_thinking=False)

    def gen(system: str, user: str) -> str:
        return chat([{"role": "system", "content": system},
                     {"role": "user", "content": user}])
    return gen


def merge_and_report(out_dir: Path, stem: str, model: str) -> dict:
    cache_files = sorted(out_dir.glob(f"{stem}_formalrx_cache*.jsonl"))
    entries = merge_cache_entries(cache_files)
    j = [e.get("formalrx") or {} for e in entries]
    n = len(entries)
    metrics = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "input_stem": stem,
        "model": model,
        "judged_records": n,
        "verdict_counts": dict(Counter(x.get("verdict") for x in j).most_common()),
        "parse_failures": sum(1 for x in j if not x.get("parse_ok")),
        "error_type_counts": dict(Counter(
            x.get("error_type") for x in j if x.get("verdict") == "Misaligned").most_common()),
        "note": ("Learned heuristic, not a certificate; judged against LLM-informalized "
                 "English so informalization error is invisible to it. Comparison "
                 "column only — never a curation gate."),
        "cache_files_merged": len(cache_files),
    }
    with open(layout_path(out_dir, f"{stem}_formalrx.jsonl"), "w") as f:
        for e in entries:
            f.write(json.dumps(e) + "\n")
    with open(layout_path(out_dir, f"{stem}_formalrx_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"Merged {n} judged records; verdicts={metrics['verdict_counts']} "
                f"parse_failures={metrics['parse_failures']}")
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="<stem>_all.jsonl trace file")
    ap.add_argument("--model", default="LARK-Lab/FormalRx-8b")
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--shard", type=int, default=None)
    ap.add_argument("--num-shards", type=int, default=None)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--max-examples", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true",
                    help="print the first prompt and exit; loads no model")
    ap.add_argument("--merge-only", action="store_true")
    ap.add_argument("--all-rows", action="store_true",
                    help="judge every row, not just those whose proof compiled")
    args = ap.parse_args()

    input_path = Path(args.input).resolve()
    out_dir = (Path(args.output_dir).resolve() if args.output_dir
               else dataset_root(input_path.parent))
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = domain_stem(input_path)

    if args.merge_only:
        merge_and_report(out_dir, stem, args.model)
        return

    lines = [ln for ln in input_path.read_text().splitlines() if ln.strip()]
    # Runs standalone on a raw `<stem>_all.jsonl`: no gated file required. Non-compiling
    # rows are excluded by default because they are already dropped upstream by
    # `validate_training_pair`, and judging them would waste GPU time on rows no
    # pipeline keeps.
    if not args.all_rows:
        n_before = len(lines)
        lines = [ln for ln in lines
                 if (json.loads(ln).get("teacher_typecheck") or {}).get("valid")]
        if len(lines) != n_before:
            logger.info(f"{input_path.name}: {len(lines)} compiled of {n_before} rows")
    shard_lines, span = slice_lines_for_shard(lines, args.shard, args.num_shards)
    if span:
        logger.info(f"Shard {args.shard}/{args.num_shards}: [{span[0]}:{span[1]}] of {span[2]}")
    if args.max_examples:
        shard_lines = shard_lines[: args.max_examples]

    if args.dry_run:
        shown = 0
        for line in shard_lines:
            p = build_prompt(json.loads(line))
            if not p:
                continue
            print("=" * 78 + "\nSYSTEM (truncated):\n" + p[0][:300] + "\n...\n")
            print("USER:\n" + p[1][:1800])
            shown += 1
            if shown >= (args.max_examples or 1):
                break
        logger.info(f"dry-run: {shown} prompt(s) shown, no model loaded")
        return

    cache_path = out_dir / (f"{stem}_formalrx_cache.jsonl" if args.shard is None
                            else f"{stem}_formalrx_cache_shard_{args.shard}.jsonl")
    cache = TraceCache(cache_path)
    gen = build_generate(args.model, args.max_new_tokens)

    done = misaligned = 0
    t0 = time.time()
    try:
        for line in shard_lines:
            rec = json.loads(line)
            uuid = rec.get("uuid", "")
            if uuid and cache.has(rec.get("theorem_name", ""), "", uuid):
                continue
            p = build_prompt(rec)
            if p is None:
                rec["formalrx"] = {"verdict": None, "parse_ok": False,
                                   "raw": "", "skipped": "no_statement_or_nl"}
            else:
                rec["formalrx"] = parse_answer(gen(*p))
            cache.add(rec)
            done += 1
            misaligned += (rec["formalrx"].get("verdict") == "Misaligned")
            if done % 25 == 0:
                el = time.time() - t0
                logger.info(f"  {done}/{len(shard_lines)} | misaligned={misaligned} | "
                            f"{el/60:.1f}min | {el/max(1,done):.1f}s/rec")
    finally:
        cache.close()

    logger.info(f"Done: {done} judged, {misaligned} misaligned this run")
    if args.shard is None:
        merge_and_report(out_dir, stem, args.model)


if __name__ == "__main__":
    main()
