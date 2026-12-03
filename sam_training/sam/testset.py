"""The test set is scored by the repo's own pipeline, exactly like the 18 baselines.

SAM's only job here is to write its generations in the pipeline's step1 format:

    <eval_dir>/<SAFE_MODEL_NAME>-<METHOD_TAG>-val_<domain>_unlabelled_output.jsonl

one row per dataset row, every original column kept, plus INFERENCE_DONE, INFERENCE_SAMPLES
and LLM_Output#k. Then evaluation's step2a (Lean REPL syntax), step2b (concat),
step2c (Judge1 = Claude, FL-FL and NL-NL) and step3 (metrics.py: five tiers, pass@k) run
unchanged, driven by their own CONFIG.conf through environment overrides.
"""

import json
import os
import re
import subprocess
from pathlib import Path

from . import REPO, data
from .graders import for_scorer

PIPELINE = REPO / "evaluation"
EVAL_COLUMNS = ("LLM_Output#", "LLM_Syntax?#", "LLM_SyntaxError#", "LLM_Semantics?#",
                "LLM_SemanticsScore#", "LLM_SemanticsError#")


def output_path(eval_dir, safe_name, method_tag, domain):
    return Path(eval_dir) / f"{safe_name}-{method_tag}-val_{domain}_unlabelled_output.jsonl"


def write_outputs(gens_by_uuid, eval_dir, safe_name, method_tag, k, domains=data.CONFIG.domains):
    """gens_by_uuid: uuid -> list[Generation] (k of them). -> {domain: path}.

    Rows without generations are written with INFERENCE_DONE="no", which step2a skips and
    step3 counts as failures -- so a partial run scores as a partial run, never as a full one.
    """
    eval_dir = Path(eval_dir)
    eval_dir.mkdir(parents=True, exist_ok=True)
    paths, missing = {}, 0
    for domain in domains:
        rows = []
        for r in data.test_rows(domain):
            r = dict(r)
            r.setdefault("INFERENCE_DONE", "no")
            for i in range(1, k + 1):
                for col in EVAL_COLUMNS:
                    r.setdefault(f"{col}{i}", "")
            gens = gens_by_uuid.get(r["uuid"], [])
            for i, g in enumerate(gens[:k], 1):
                r[f"LLM_Output#{i}"] = for_scorer(g.text)
                r[f"SAM_RawOutput#{i}"] = g.text
                r[f"SAM_HitMax#{i}"] = bool(g.hit_max)
            r["SAM_PromptTruncated"] = bool(gens and gens[0].prompt_truncated)
            n_filled = sum(1 for i in range(1, k + 1) if (r.get(f"LLM_Output#{i}") or "").strip())
            # A row with some samples is "partial" and step 2a grades the samples it has;
            # only a row with no generations is missing.
            r["INFERENCE_DONE"] = "yes" if n_filled >= k else ("partial" if n_filled else "no")
            r["INFERENCE_SAMPLES"] = str(min(len(gens), k))
            missing += n_filled == 0
            rows.append(r)
        p = output_path(eval_dir, safe_name, method_tag, domain)
        with p.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        paths[domain] = p
    return paths, missing


def _env(eval_dir, safe_name, method_tag, k, judge_model="", rows_per_shard=4,
         max_parallel=16, judge_shards=8):
    env = dict(os.environ)
    env.update({
        "SAFE_MODEL_NAME": safe_name, "METHOD_TAG": method_tag, "DATASET": "LoCoLib",
        "ABLATION_EVAL_DIR": str(Path(eval_dir).resolve()),
        "NUM_SAMPLES_K": str(k),
        "EVAL_ROWS_PER_SHARD": str(rows_per_shard),
        "STEP2A_MAX_PARALLEL": str(max_parallel),
        "PARALLEL_SHARDS": str(judge_shards),
        "JUDGE2_MODEL": "",                        # Judge1 (Claude) only; no OpenAI judge here
    })
    if judge_model:
        env["JUDGE_CLAUDE_MODEL"] = judge_model
    return env


def run_step(script, env, log_path):
    """One of the pipeline's step scripts, from its own directory, output to a log."""
    with open(log_path, "a", encoding="utf-8") as log:
        log.write(f"\n===== {script} =====\n")
        log.flush()
        r = subprocess.run(["bash", script], cwd=PIPELINE, env=env, stdout=log,
                           stderr=subprocess.STDOUT)
    if r.returncode != 0:
        raise RuntimeError(f"{script} exited {r.returncode}; see {log_path}")


STEPS = {"2a": "step2a_run_evaluate_syntax_nonSLURM.sh", "2b": "step2b_concat_eval_shards.sh",
         "2c": "step2c_run_evaluate_semantics_nonSLURM_parallel.sh", "3": "step3_run_getMetrics.sh"}


def score(eval_dir, safe_name, method_tag, k, judge=False, judge_model="", log_path=None,
          max_parallel=16, judge_shards=8, rows_per_shard=4, steps=("2a", "2b", "2c", "3")):
    """The pipeline's steps, in order. -> path of the metrics file (None if step 3 not run).

    `steps` lets one run split across machines: 2a needs Lean (a compute node), 2c needs
    internet, 2b and 3 run anywhere. Each step is the
    pipeline's own resumable script, so re-running is safe. `rows_per_shard` is step2a's
    EVAL_ROWS_PER_SHARD (the baselines used 4).
    """
    eval_dir = Path(eval_dir)
    log_path = Path(log_path or eval_dir / "pipeline.log")
    env = _env(eval_dir, safe_name, method_tag, k, judge_model, rows_per_shard=rows_per_shard,
               max_parallel=max_parallel, judge_shards=judge_shards)
    for step in steps:
        if step == "2c" and not judge:
            continue
        run_step(STEPS[step], env, log_path)
    return metrics_path(eval_dir, safe_name, method_tag) if "3" in steps else None


def metrics_path(eval_dir, safe_name, method_tag):
    cands = sorted(Path(eval_dir).glob(f"{safe_name}-{method_tag}*_metrics.txt"))
    if not cands:
        raise FileNotFoundError(f"metrics.py wrote no {safe_name}-{method_tag}*_metrics.txt in {eval_dir}")
    return cands[-1]


_TABLE = ("algebraic_structures", "foundations_logic", "number_theory", "overall")
_COLS = ("tc", "sc", "sc_full")


def headline(metrics_txt):
    """The results-table row metrics.py prints (TC | TC+SC | TC+SC full, per domain and
    overall, in percent), read from its own LaTeX line. Missing values are None."""
    text = Path(metrics_txt).read_text(encoding="utf-8", errors="replace")
    m = re.search(r"^\s*LaTeX row.*\n\s*(.+?)\s*\\\\\s*$", text, re.M)
    if not m:
        return {}
    cells = [c.strip() for c in m.group(1).split("&")][1:]
    out = {}
    for dom, trio in zip(_TABLE, [cells[i:i + 3] for i in range(0, len(cells), 3)]):
        for col, val in zip(_COLS, trio):
            out[f"{col}/{dom}"] = None if val == "--" else float(val) / 100.0
    return out
