#!/usr/bin/env python3
"""Aggregate step1 per-sample usage records into a tokens / time / USD report.

Input: one or more JSONL files written by usage_accounting.py (USAGE_LOG).
Output: a human-readable report on stdout, and optionally the same text to
--out plus the aggregate as JSON to --json.

Pricing. No rate is discovered at runtime; rates live in RATES below (the providers'
list prices at the time of the runs) and can be overridden per run without editing this
file:

    RATE_<KEY>_IN / _OUT / _CACHE_WRITE / _CACHE_READ   (USD per 1M tokens)

where <KEY> is the upper-cased, non-alphanumeric-stripped model key, e.g.
RATE_CLAUDE_OPUS_5_OUT=25. Every dollar figure printed is labelled with the
rate source so nobody mistakes it for a billed amount.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
from collections import defaultdict

MILLION = 1_000_000


def _key(model: str) -> str:
    return re.sub(r"[^A-Z0-9]+", "_", (model or "unknown").upper()).strip("_")


# USD per 1M tokens. "src" documents where the number came from; it is printed.
_OPUS5 = {
    "in": 5.00, "out": 25.00, "cache_write": 6.25, "cache_read": 0.50,
    "src": "Anthropic list price, $5/$25 per 1M (cache write 1.25x in, "
           "cache read 0.1x in); agrees with the SDK's own total_cost_usd",
}
# GPT-5.6 Sol list price at the time of the runs: $4 in / $20 out; cache reads at a 90%
# discount, writes at 1.25x the uncached input rate. Set RATE_OPENAI_GPT_5_6_SOL_* to price
# the run at any other rate.
_SOL = {
    "in": 4.00, "out": 20.00, "cache_write": 5.00, "cache_read": 0.40,
    "src": "provider list price, $4/$20 per 1M (cache write 1.25x in, cache read 0.9 discount)",
}

RATES = {
    "CLAUDE_OPUS_5": dict(_OPUS5),
    "US_ANTHROPIC_CLAUDE_OPUS_5": dict(_OPUS5),
    "OPENAI_GPT_5_6_SOL": dict(_SOL),
    "GPT_5_6_SOL": dict(_SOL),
    "US_OPENAI_GPT_5_6_SOL": dict(_SOL),
}


def rates_for(model: str) -> dict:
    k = _key(model)
    base = dict(RATES.get(k, {"in": None, "out": None, "cache_write": None,
                              "cache_read": None, "src": "UNKNOWN - model not in RATES"}))
    overridden = []
    for field, env in (("in", "IN"), ("out", "OUT"),
                       ("cache_write", "CACHE_WRITE"), ("cache_read", "CACHE_READ")):
        v = os.getenv(f"RATE_{k}_{env}")
        if v is not None:
            base[field] = float(v)
            overridden.append(field)
    if overridden:
        base["src"] = f"env override ({', '.join(overridden)}); base: {base['src']}"
    return base


def load(paths: list[str]) -> list[dict]:
    recs = []
    for p in paths:
        for f in sorted(glob.glob(p)):
            with open(f, encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        recs.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
    return recs


def summarize(recs: list[dict]) -> dict:
    """Fold records into one bucket per (backend, model).

    The two SDKs name the same quantities differently, so both are normalised
    onto: uncached input / cache write / cache read / output.

    The input-side convention is OPPOSITE between them, and getting it wrong
    inflates the Codex bill ~3x:
      * Claude's `input_tokens` EXCLUDES the cache fields -- the three are
        disjoint and add up to the input side.
      * Codex's `input_tokens` is the WHOLE input, INCLUDING the cached and
        cache-write portions. Verified on live records: `total_tokens ==
        input_tokens + output_tokens` holds exactly, while
        input+cached+cache_write+output never does, and
        `input - cached - cache_write` is a small positive remainder. So the
        genuinely-uncached part is that remainder, and cached/cache_write are
        billed at their own rates.

    `reasoning_output_tokens` is a subset of `output_tokens` (tracked
    separately, never added).
    """
    buckets: dict[tuple, dict] = defaultdict(lambda: {
        "samples": 0, "missing_usage": 0, "errors": 0,
        "in": 0, "cache_write": 0, "cache_read": 0, "out": 0, "reasoning_out": 0,
        "wall_secs": 0.0, "api_secs": 0.0, "turns": 0,
        "sdk_cost_usd": 0.0, "sdk_cost_samples": 0,
        "rows": set(), "workers": set(), "ts_min": None, "ts_max": None,
    })
    for r in recs:
        b = buckets[(r.get("backend", "?"), r.get("model", "?"))]
        b["samples"] += 1
        if r.get("row") is not None:
            b["rows"].add((r.get("dataset"), r.get("row")))
        if r.get("worker"):
            b["workers"].add(r["worker"])
        ts = r.get("ts")
        if isinstance(ts, (int, float)):
            b["ts_min"] = ts if b["ts_min"] is None else min(b["ts_min"], ts)
            b["ts_max"] = ts if b["ts_max"] is None else max(b["ts_max"], ts)
        b["wall_secs"] += float(r.get("wall_secs") or 0)
        if r.get("duration_api_ms"):
            b["api_secs"] += float(r["duration_api_ms"]) / 1000.0
        b["turns"] += int(r.get("num_turns") or 0)
        if r.get("error"):
            b["errors"] += 1
        if r.get("missing_usage"):
            b["missing_usage"] += 1
            continue
        if r.get("backend") == "codex_code":
            cr = int(r.get("cached_input_tokens") or 0)
            cw = int(r.get("cache_write_input_tokens") or 0)
            # input_tokens is inclusive of cr and cw (see docstring), so the
            # plain-uncached part is what's left. max(0, ...) guards against a
            # provider that ever reports these as already-disjoint.
            b["in"] += max(0, int(r.get("input_tokens") or 0) - cr - cw)
            b["cache_read"] += cr
            b["cache_write"] += cw
            b["out"] += int(r.get("output_tokens") or 0)
            b["reasoning_out"] += int(r.get("reasoning_output_tokens") or 0)
        else:
            b["in"] += int(r.get("input_tokens") or 0)
            b["cache_write"] += int(r.get("cache_creation_input_tokens") or 0)
            b["cache_read"] += int(r.get("cache_read_input_tokens") or 0)
            b["out"] += int(r.get("output_tokens") or 0)
        c = r.get("total_cost_usd")
        if isinstance(c, (int, float)) and c > 0:
            b["sdk_cost_usd"] += float(c)
            b["sdk_cost_samples"] += 1
    return buckets


def priced(b: dict, rt: dict) -> tuple[float | None, list[str]]:
    total, missing = 0.0, []
    for field, tok in (("in", "in"), ("out", "out"),
                       ("cache_write", "cache_write"), ("cache_read", "cache_read")):
        rate = rt.get(field)
        if rate is None:
            if b[tok]:
                missing.append(field)
            continue
        total += b[tok] * rate / MILLION
    return (None if missing else total), missing


def fmt_hms(secs: float) -> str:
    secs = int(secs)
    return f"{secs // 3600}h{(secs % 3600) // 60:02d}m{secs % 60:02d}s"


def render(buckets: dict, wall_clock_secs: float | None) -> str:
    L = []
    add = L.append
    add("=" * 78)
    add("STEP1 TOKEN / TIME / COST REPORT")
    add("=" * 78)
    grand = 0.0
    grand_known = True
    for (backend, model), b in sorted(buckets.items()):
        rt = rates_for(model)
        cost, missing = priced(b, rt)
        input_side = b["in"] + b["cache_write"] + b["cache_read"]
        add("")
        add(f"--- {backend}  model={model} " + "-" * max(0, 40 - len(backend) - len(model)))
        add(f"  rows covered            : {len(b['rows'])}")
        add(f"  samples recorded        : {b['samples']}"
            + (f"   (missing usage: {b['missing_usage']}, errors: {b['errors']})"
               if b["missing_usage"] or b["errors"] else ""))
        add(f"  shard workers           : {len(b['workers']) or 'n/a'}")
        add("")
        add(f"  output tokens           : {b['out']:>15,}")
        if b["reasoning_out"]:
            add(f"    of which reasoning    : {b['reasoning_out']:>15,}  (subset, not an addend)")
        add(f"  uncached input tokens   : {b['in']:>15,}")
        add(f"  cache write tokens      : {b['cache_write']:>15,}")
        add(f"  cache read tokens       : {b['cache_read']:>15,}")
        add(f"  total input-side tokens : {input_side:>15,}")
        add(f"  grand total tokens      : {input_side + b['out']:>15,}")
        add("")
        add(f"  summed sample wall time : {fmt_hms(b['wall_secs'])}"
            f"   ({b['wall_secs'] / max(1, b['samples']):.1f}s mean/sample)")
        if b["api_secs"]:
            add(f"  summed API time         : {fmt_hms(b['api_secs'])}")
        if b["turns"]:
            add(f"  agent turns             : {b['turns']:,} "
                f"({b['turns'] / max(1, b['samples']):.1f} mean/sample)")
        if b["ts_min"] and b["ts_max"]:
            add(f"  first->last record span : {fmt_hms(b['ts_max'] - b['ts_min'])}")
        add("")
        add(f"  rate source             : {rt['src']}")
        if cost is None:
            grand_known = False
            add(f"  USD cost                : UNKNOWN - no rate for: {', '.join(missing)}")
            add(f"                            set RATE_{_key(model)}_"
                f"{{IN,OUT,CACHE_WRITE,CACHE_READ}} (USD per 1M tokens) to price it")
        else:
            grand += cost
            add(f"  USD cost (from tokens)  : ${cost:,.2f}"
                f"   (${cost / max(1, b['samples']):.4f}/sample)")
        if b["sdk_cost_samples"]:
            add(f"  USD cost (SDK-reported) : ${b['sdk_cost_usd']:,.2f}"
                f"   over {b['sdk_cost_samples']}/{b['samples']} samples")
        else:
            add("  USD cost (SDK-reported) : not reported "
                "(the CLI does not price every endpoint)")
    add("")
    add("=" * 78)
    if wall_clock_secs:
        add(f"RUN WALL CLOCK (launch -> now/finish): {fmt_hms(wall_clock_secs)}")
    if grand_known:
        add(f"TOTAL USD ACROSS ARMS (token-priced) : ${grand:,.2f}")
    else:
        add(f"TOTAL USD: ${grand:,.2f} for the priced arms only; "
            "at least one arm has no known rate (see above).")
    add("Token counts are measured. Dollar figures are computed from the rates")
    add("shown, NOT read from an invoice; the provider's billing console is the only")
    add("authoritative source.")
    add("=" * 78)
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+", help="usage JSONL path(s) or glob(s)")
    ap.add_argument("--out", default="", help="also write the report text here")
    ap.add_argument("--json", default="", help="write the aggregate as JSON here")
    ap.add_argument("--started_at", type=float, default=0.0,
                    help="unix ts of run launch, for true wall clock")
    a = ap.parse_args()

    recs = load(a.logs)
    if not recs:
        raise SystemExit(f"no usage records found in: {a.logs}")
    buckets = summarize(recs)

    wall = None
    if a.started_at:
        wall = max(b["ts_max"] or 0 for b in buckets.values()) - a.started_at
    else:
        lo = min(b["ts_min"] or 0 for b in buckets.values())
        hi = max(b["ts_max"] or 0 for b in buckets.values())
        wall = hi - lo if lo and hi else None

    text = render(buckets, wall)
    print(text)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
        print(f"\n[report] wrote {a.out}")
    if a.json:
        payload = {}
        for (backend, model), b in buckets.items():
            rt = rates_for(model)
            cost, missing = priced(b, rt)
            d = {k: v for k, v in b.items() if k not in ("rows", "workers")}
            d.update(rows=len(b["rows"]), workers=sorted(b["workers"]),
                     rate_source=rt["src"], usd_from_tokens=cost,
                     unpriced_fields=missing)
            payload[f"{backend}|{model}"] = d
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, sort_keys=True)
        print(f"[report] wrote {a.json}")


if __name__ == "__main__":
    main()
