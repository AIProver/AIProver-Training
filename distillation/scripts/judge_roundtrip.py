#!/usr/bin/env python3
"""Round-trip back-translation judge — the second, non-certifying comparison column.

This is the BEq paper's own LLM grader (Poiroux/Liu et al., `equivalence/llm_grader_qwen.py`
in Purewhite2019/rethinking_autoformalization), adapted to the unlabeled split.

**Why it needed adapting.** The published grader back-translates *two Lean statements*
to one-line English and asks a model "same or different?". It therefore needs a gold
statement — the same thing the Mizar split lacks, and the same reason BEq+ cannot run
here. `scripts/beq/run_grader.py` runs the original unmodified and cannot be used on
this data.

**The adaptation.** Only the P side changes: instead of back-translating a gold Lean
statement into English, we use the English the record already has (`informal_theorem`,
the informalized `.miz` source). The Q side and the comparison are the published
prompts, used verbatim — both templates are read straight out of the cloned repo at
runtime (via AST, so no vllm import is needed) rather than retyped, so this column
cannot drift from the method it claims to reproduce.

**One deliberate deviation.** The original retries `try_num` times on an unparseable
verdict and then defaults to `is_success=True` ("same"). That leniency inflates its
agreement rate. We keep the retries and then record the row as a parse failure, in its
own bucket, never coerced to a verdict.

Like FormalRx, this is a learned heuristic scored against LLM-informalized English —
a comparison column, never a curation gate. What makes it scoreable without human
labels is scripts/crosstab_gate_judge.py, which cross-tabulates this column against
the kernel statement gate; BEq+ needs a gold statement and cannot run on this split.

Usage:
    python scripts/judge_roundtrip.py --input <stem>_all.jsonl --model Qwen/Qwen2.5-7B-Instruct
    python scripts/judge_roundtrip.py --input <file> --dry-run
"""
from __future__ import annotations

import argparse
import ast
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
from judge_formalrx import formal_statement, informal_statement  # noqa: E402
from utils.dataset_layout import (  # noqa: E402
    dataset_root,
    domain_stem,
    out_path as layout_path,
)
from utils.cache import TraceCache, merge_cache_entries, slice_lines_for_shard  # noqa: E402

logger.remove()
logger.add(sys.stderr, level="INFO", format="{time:HH:mm:ss} | {level} | {message}")

GRADER_REL = Path("repos/rethinking_autoformalization/equivalence/llm_grader_qwen.py")
WANTED = ("BACKTRANSLATION_PROMPT_TEMPLATE", "EQUIV_DETERMINATION_PROMPT_TEMPLATE")


def load_templates(grader_py: Path) -> dict[str, str]:
    """Read the two published prompt templates out of the grader source.

    Parsed with `ast` rather than imported: the module imports vllm/fastapi/torch at
    top level, which we neither have nor need. Reading the literals keeps the prompts
    byte-identical to the published ones.
    """
    if not grader_py.exists():
        raise SystemExit(
            f"grader source not found at {grader_py}\n"
            "Clone it first:\n"
            "  git clone --depth 1 https://github.com/Purewhite2019/rethinking_autoformalization.git "
            "repos/rethinking_autoformalization")
    tree = ast.parse(grader_py.read_text())
    found: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id in WANTED:
                    found[t.id] = node.value.value
    missing = set(WANTED) - set(found)
    if missing:
        raise SystemExit(f"could not extract {missing} from {grader_py}")
    return found


def parse_verdict(text: str) -> str | None:
    """The grader's own rule: exactly one of **same**/**different** in the last line."""
    final = text.strip().split("\n")[-1]
    same = len(re.findall(r"\*\*same\*\*", final, re.I))
    diff = len(re.findall(r"\*\*different\*\*", final, re.I))
    if same + diff != 1:
        return None
    return "same" if same > diff else "different"


def merge_and_report(out_dir: Path, stem: str, model: str) -> dict:
    cache_files = sorted(out_dir.glob(f"{stem}_roundtrip_cache*.jsonl"))
    entries = merge_cache_entries(cache_files)
    j = [e.get("roundtrip") or {} for e in entries]
    metrics = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "input_stem": stem,
        "model": model,
        "judged_records": len(entries),
        "verdict_counts": dict(Counter(x.get("verdict") for x in j).most_common()),
        "parse_failures": sum(1 for x in j if x.get("verdict") is None),
        "note": ("Adapted BEq LLM grader: P side is the dataset's informalized English "
                 "(no gold Lean exists on this split), Q side is a back-translation of "
                 "the teacher statement using the published prompts verbatim. Parse "
                 "failures are reported, NOT defaulted to 'same' as the original does."),
        "cache_files_merged": len(cache_files),
    }
    with open(layout_path(out_dir, f"{stem}_roundtrip.jsonl"), "w") as f:
        for e in entries:
            f.write(json.dumps(e) + "\n")
    with open(layout_path(out_dir, f"{stem}_roundtrip_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"Merged {len(entries)}; verdicts={metrics['verdict_counts']} "
                f"parse_failures={metrics['parse_failures']}")
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="<stem>_all.jsonl")
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--grader-repo", default=str(PROJECT_ROOT / GRADER_REL))
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--shard", type=int, default=None)
    ap.add_argument("--num-shards", type=int, default=None)
    ap.add_argument("--try-num", type=int, default=4,
                    help="retries on an unparseable verdict (grader default: 4)")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--max-examples", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--merge-only", action="store_true")
    ap.add_argument("--all-rows", action="store_true",
                    help="judge every row, not just those whose proof compiled")
    args = ap.parse_args()

    templates = load_templates(Path(args.grader_repo))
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
        for line in shard_lines[: (args.max_examples or 1)]:
            rec = json.loads(line)
            fs, nl = formal_statement(rec), informal_statement(rec)
            if not fs or not nl:
                continue
            bt = templates["BACKTRANSLATION_PROMPT_TEMPLATE"].replace("{THM_CODE}", fs)
            print("=" * 78 + "\nBACK-TRANSLATION PROMPT (tail):\n" + bt[-900:])
            print("\nCOMPARISON PROMPT (with a placeholder Q):\n" +
                  templates["EQUIV_DETERMINATION_PROMPT_TEMPLATE"]
                  .replace("{THM_1}", nl[:400])
                  .replace("{THM_2}", "<back-translation of the Lean statement>"))
        logger.info("dry-run: no model loaded")
        return

    from utils.hf_judge import build_chat_generate
    gen = build_chat_generate(args.model, max_new_tokens=args.max_new_tokens)

    cache_path = out_dir / (f"{stem}_roundtrip_cache.jsonl" if args.shard is None
                            else f"{stem}_roundtrip_cache_shard_{args.shard}.jsonl")
    cache = TraceCache(cache_path)
    done = diff = 0
    t0 = time.time()
    try:
        for line in shard_lines:
            rec = json.loads(line)
            uuid = rec.get("uuid", "")
            if uuid and cache.has(rec.get("theorem_name", ""), "", uuid):
                continue
            fs, nl = formal_statement(rec), informal_statement(rec)
            if not fs or not nl:
                rec["roundtrip"] = {"verdict": None, "skipped": "no_statement_or_nl"}
            else:
                bt = gen([{"role": "user", "content":
                           templates["BACKTRANSLATION_PROMPT_TEMPLATE"]
                           .replace("{THM_CODE}", fs)}]).strip()
                verdict, raw = None, ""
                if len(bt) >= 10:  # the grader's own minimum-length guard
                    cmp_prompt = (templates["EQUIV_DETERMINATION_PROMPT_TEMPLATE"]
                                  .replace("{THM_1}", nl).replace("{THM_2}", bt))
                    for _ in range(max(1, args.try_num)):
                        raw = gen([{"role": "user", "content": cmp_prompt}])
                        verdict = parse_verdict(raw)
                        if verdict is not None:
                            break
                rec["roundtrip"] = {"verdict": verdict, "backtranslation": bt[:1000],
                                    "raw": raw[:1500]}
            cache.add(rec)
            done += 1
            diff += (rec["roundtrip"].get("verdict") == "different")
            if done % 25 == 0:
                el = time.time() - t0
                logger.info(f"  {done}/{len(shard_lines)} | different={diff} | "
                            f"{el/60:.1f}min | {el/max(1,done):.1f}s/rec")
    finally:
        cache.close()

    logger.info(f"Done: {done} judged, {diff} 'different' this run")
    if args.shard is None:
        merge_and_report(out_dir, stem, args.model)


if __name__ == "__main__":
    main()
