#!/usr/bin/env python3
"""Export an AIProver-standalone runner.py tag into the cost-run's step1 artifacts.

The cost run (results_costrun/ + LOGS/usage_costrun/) compares arms that ran through
evaluation's step1, which writes per-sample usage records (usage_accounting.py) and a
per-split `_LOG.txt`. The standalone arm ran through runner.py instead, so neither exists.
This rebuilds both from the workspaces; `to_eval.py` produces the `_output.jsonl` files.

  usage records : LOGS/usage_costrun/usage_<arm>.jsonl, one per FINISHED rollout, in the
                  field names token_cost_report.py already reads (Claude-style disjoint
                  input / cache fields). Tokens come from the vibe session metas
                  (`stats.session_prompt_tokens` etc.), sub-agent sessions included.
  step1 logs    : results_costrun/<prefix>-<split>_LOG.txt, same block layout as
                  the other arms (NUMi / Generated output# k/K / modelOut / parsedModelOut).

A workspace keeps the session logs of every attempt (a killed or infra-failed attempt is
re-run in the same directory), so tokens are split into the FINAL attempt (the one that
wrote result.json; what the per-sample numbers mean) and ALL attempts (what the servers
actually spent). Only the former goes into the standard fields.

Leanstral is self-hosted (vLLM on HPC ClusterA), so there is no per-token price:
token_cost_report.py prints the USD line as UNKNOWN, which is correct.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
ID = "uuid"
COLUMN = "input_nl-thm-proof-pair"


def iso_ts(s: str | None) -> float | None:
    if not s:
        return None
    try:
        return datetime.fromisoformat(s).timestamp()
    except ValueError:
        return None


def session_metas(ws: Path) -> list[dict]:
    """Every vibe session meta in a workspace: top-level sessions and their sub-agents."""
    root = ws / ".vibe" / "logs" / "session"
    out = []
    if not root.is_dir():
        return out
    for meta in list(root.glob("session_*/meta.json")) + list(root.glob("session_*/agents/*/meta.json")):
        try:
            m = json.loads(meta.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        st = m.get("stats") or {}
        out.append({
            "start": iso_ts(m.get("start_time")),
            "sub": "/agents/" in str(meta),
            "prompt": int(st.get("session_prompt_tokens") or 0),
            "completion": int(st.get("session_completion_tokens") or 0),
            "cached": int(st.get("session_cached_tokens") or 0),
            "steps": int(st.get("steps") or 0),
        })
    return out


def tally(sessions: list[dict]) -> dict:
    p = sum(s["prompt"] for s in sessions)
    c = sum(s["cached"] for s in sessions)
    return {"prompt": p, "cached": c, "uncached": max(0, p - c),
            "completion": sum(s["completion"] for s in sessions),
            "steps": sum(s["steps"] for s in sessions),
            "sessions": len(sessions),
            "top_sessions": sum(1 for s in sessions if not s["sub"])}


def last_assistant_text(res: dict) -> str:
    for ev in reversed(res.get("events") or []):
        if ev.get("role") == "assistant" and (ev.get("text") or "").strip():
            return ev["text"].strip()
    return ""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ws", type=Path, required=True, help="AGENT_WS_ROOT/<tag>")
    ap.add_argument("--dataset-dir", type=Path, default=REPO / "data/locobench/val")
    ap.add_argument("--prefix", required=True, help="<model-name>-<method-tag>, as to_eval.py")
    ap.add_argument("--arm", default="aiprover_standalone", help="usage file / backend name")
    ap.add_argument("--model", default="mistralai/Leanstral-1.5-119B-A6B")
    ap.add_argument("--method-tag", default="zeroShot")
    ap.add_argument("--rollouts", type=int, default=4)
    ap.add_argument("--started-at", type=float, required=True, help="unix ts of run launch")
    ap.add_argument("--usage-dir", type=Path, default=REPO / "LOGS/usage_costrun")
    ap.add_argument("--log-dir", type=Path, default=REPO / "results_costrun")
    a = ap.parse_args()

    K = a.rollouts
    snap = time.time()
    snap_iso = datetime.fromtimestamp(snap).isoformat(timespec="seconds")
    a.usage_dir.mkdir(parents=True, exist_ok=True)
    usage_path = a.usage_dir / f"usage_{a.arm}.jsonl"
    (a.usage_dir / f"started_at_{a.arm}.txt").write_text(f"{int(a.started_at)}\n")

    n_rec = n_miss = 0
    all_tok = {"prompt": 0, "completion": 0, "sessions": 0}
    with usage_path.open("w") as uf:
        for split in sorted(a.dataset_dir.glob("*.jsonl")):
            stem = split.stem
            rows = [json.loads(l) for l in split.open() if l.strip()]
            log_path = a.log_dir / f"{a.prefix}-{stem}_LOG.txt"
            with log_path.open("w", encoding="utf-8") as lf:
                lf.write(f"INFERENCE_RUN_START: {datetime.fromtimestamp(a.started_at).isoformat(timespec='seconds')}\n")
                lf.write(f"SNAPSHOT: {snap_iso}  (runner.py rollouts still in progress; "
                         f"unfinished samples are marked NOT FINISHED)\n")
                for i, src in enumerate(rows, 1):
                    u = src[ID]
                    lf.write(f"==================NUM{i}==================\n\n")
                    lf.write(f"{COLUMN}: \n{src.get(COLUMN, '')}\n")
                    for k in range(1, K + 1):
                        ws = a.ws / f"rollout{k}" / u
                        rj = ws / "result.json"
                        lf.write(f"Generated output# {k - 1}/{K}:\n")
                        res = None
                        if rj.is_file():
                            try:
                                res = json.loads(rj.read_text())
                            except (OSError, json.JSONDecodeError):
                                res = None
                        if res is None:
                            lf.write("modelOut: [NOT FINISHED at snapshot]\nparsedModelOut: \n")
                            continue
                        lean = (res.get("solution_lean") or "").strip()
                        wrapped = f"<formal_proof>\n```lean4\n{lean}\n```\n</formal_proof>" if lean else ""
                        lf.write(f"modelOut: {last_assistant_text(res)}\n\n{wrapped}\n")
                        lf.write(f"parsedModelOut: {lean}\n")

                        end_t = rj.stat().st_mtime
                        wall = float(res.get("elapsed_sec") or 0.0)
                        sess = session_metas(ws)
                        # The final attempt started at most `wall` before result.json was
                        # written; 300 s of slack for container start and grading.
                        cut = end_t - wall - 300
                        final = [s for s in sess if s["start"] is not None and s["start"] >= cut]
                        fin, tot = tally(final), tally(sess)
                        miss = not final
                        n_miss += miss
                        end_reason = ("INFRA_FAILURE" if res.get("infra_failure") else
                                      "AGENT_ERROR" if res.get("agent_error") else
                                      (res.get("stop_reason") or "COMPLETE"))
                        lf.write(f"[harness] self_check_compiles={res.get('compiles')} "
                                 f"rejected_because={res.get('rejected_because')} "
                                 f"elapsed={wall:.0f}s turns={fin['steps']} "
                                 f"attempts_in_ws={tot['top_sessions']}\n")
                        rec = {
                            "ts": end_t, "dataset": stem, "row": i, "uuid": u,
                            "model": a.model, "method_tag": a.method_tag,
                            "worker": "runner", "backend": a.arm, "sample_index": k - 1,
                            "wall_secs": round(wall, 3), "end_reason": end_reason,
                            "missing_usage": miss,
                            "error": res.get("agent_error") or res.get("infra_failure"),
                            # Claude-style disjoint fields (token_cost_report.py's default path).
                            "input_tokens": fin["uncached"],
                            "output_tokens": fin["completion"],
                            "cache_read_input_tokens": fin["cached"],
                            "cache_creation_input_tokens": 0,
                            "num_turns": fin["steps"],
                            "total_cost_usd": None,
                            "self_check_compiles": res.get("compiles"),
                            "final_attempt_sessions": fin["sessions"],
                            "all_attempts_prompt_tokens": tot["prompt"],
                            "all_attempts_completion_tokens": tot["completion"],
                            "all_attempts_sessions": tot["sessions"],
                            "all_attempts_top_level_sessions": tot["top_sessions"],
                        }
                        uf.write(json.dumps(rec) + "\n")
                        n_rec += 1
                        all_tok["prompt"] += tot["prompt"]
                        all_tok["completion"] += tot["completion"]
                        all_tok["sessions"] += tot["sessions"]
                    lf.write("Wrote all LLM outputs!!\n=====================================\n")
                # metrics.py times step1 from a START/END pair; the snapshot is this run's end.
                lf.write(f"INFERENCE_RUN_END: {snap_iso}\n")
            print(f"[export] wrote {log_path}")
    print(f"[export] wrote {usage_path}: {n_rec} records ({n_miss} with no final-attempt session)")
    print(f"[export] all attempts incl. discarded: prompt={all_tok['prompt']:,} "
          f"completion={all_tok['completion']:,} sessions={all_tok['sessions']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
