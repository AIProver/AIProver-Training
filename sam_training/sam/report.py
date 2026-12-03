"""Write eval results in a form you can audit.

    <tag>_records.jsonl   every problem in full: prompt, every sample's raw output,
                          extracted Lean, grader error, vacuity reason, BEq+ certificate
    <tag>_summary.json    the aggregates
    <tag>_report.md       one complete worked example first (prompt -> Lean -> verdicts),
                          then the category histogram and examples from EACH category, so
                          a nonsensical verdict is visible by reading rather than by trusting
"""

import json

from .collate import render_prompt
from .evaluate import CATEGORIES


def _clip(s, n):
    s = (s or "").strip()
    return s if len(s) <= n else s[:n] + f"\n... [+{len(s) - n} chars]"


def example_text(rec, pair, tok=None, instruction="", clip=3000):
    """The one example a reader asks for: what went in, what came out, what it scored."""
    prompt = render_prompt(tok, pair.nl, instruction) if tok is not None else pair.nl
    s = rec["samples"][0] if rec.get("samples") else rec
    lines = [f"### example `{rec.get('uuid')}` ({rec.get('domain')}) -> `{rec.get('category')}`",
             "", "**prompt**", "", "```", _clip(prompt, clip), "```", "",
             "**raw output**" + (" (hit max_new: cut off)" if s.get("hit_max") else ""),
             "", "```", _clip(s.get("raw"), clip), "```", "",
             f"**extracted Lean** (status `{s.get('status')}`)", "", "```lean",
             _clip(s.get("lean"), clip), "```", "",
             f"- compiles: `{s.get('compiles')}`  ok: `{s.get('ok')}`  "
             f"vacuous: `{s.get('vacuous')}`  beq: `{s.get('beq')}`"]
    if s.get("error"):
        lines += ["", "Lean error:", "", "```", _clip(s["error"], 600), "```"]
    if s.get("beq_cert"):
        lines += ["", f"BEq+ certificate: `{json.dumps(s['beq_cert'])[:400]}`"]
    if pair.fl:
        lines += ["", "**gold Lean**", "", "```lean", _clip(pair.fl, clip), "```"]
    return "\n".join(lines)


def write(recs, agg, out_dir, tag, pairs, tok=None, instruction="", per_cat=3, clip=1200):
    """-> path to the markdown report."""
    out_dir.mkdir(parents=True, exist_ok=True)
    by_uuid = {p.uuid: p for p in pairs}

    with (out_dir / f"{tag}_records.jsonl").open("w", encoding="utf-8") as fh:
        for r in recs:
            p = by_uuid.get(r["uuid"])
            fh.write(json.dumps({**r,
                                 "prompt": render_prompt(tok, p.nl, instruction) if (p and tok) else (p.nl if p else None),
                                 "gold_fl": p.fl if p else None}, ensure_ascii=False) + "\n")
    (out_dir / f"{tag}_summary.json").write_text(json.dumps(agg, indent=2))

    n = max(len(recs), 1)
    out = [f"# eval: {tag}", ""]
    out += [f"- **{k}**: {v:.4g}" if isinstance(v, float) else f"- **{k}**: {v}"
            for k, v in agg.items()]
    # The worked example: the best-scoring record, so the reader sees a success when one
    # exists, and the least-bad failure otherwise.
    best = max(recs, key=lambda r: CATEGORIES.index(r.get("category", "empty"))) if recs else None
    if best is not None and best["uuid"] in by_uuid:
        out += ["", "## worked example", "", example_text(best, by_uuid[best["uuid"]], tok, instruction)]
    out += ["", "## outcomes", "",
            "`compile` elaborates · `ok` also non-vacuous · `faithful` statement BEq+-equivalent "
            "to gold. `ok` and `faithful` are independent.", "",
            "| category | n | % |", "|---|---|---|"]
    for name in CATEGORIES:
        c = sum(r.get("category") == name for r in recs)
        out.append(f"| `{name}` | {c} | {c / n * 100:.1f}% |")
    out += ["", "## samples per category", "", "_Check the classification is sane._", ""]
    for name in CATEGORIES:
        got = [r for r in recs if r.get("category") == name]
        out.append(f"### {name} ({len(got)})")
        if not got:
            out += ["", "_none_", ""]
            continue
        for r in got[:per_cat]:
            p = by_uuid.get(r["uuid"])
            s = r["samples"][0] if r.get("samples") else r
            out += ["", f"**{r['uuid']}** · compiles=`{r.get('compiles')}` · ok=`{r.get('ok')}` · "
                        f"vacuous=`{r.get('vacuous')}` · beq=`{r.get('beq')}` · status=`{s.get('status')}`", ""]
            if r.get("raw") and r.get("raw") != r.get("lean"):
                out += ["<details><summary>raw output</summary>", "", "```", _clip(r["raw"], clip), "```", "</details>", ""]
            out += ["```lean", _clip(r.get("lean"), clip), "```", ""]
            if r.get("error"):
                out += ["Lean error:", "", "```", _clip(r["error"], 400), "```", ""]
            if p is not None and p.fl:
                out += ["<details><summary>gold Lean</summary>", "", "```lean", _clip(p.fl, clip), "```", "</details>", ""]
    path = out_dir / f"{tag}_report.md"
    path.write_text("\n".join(out), encoding="utf-8")
    return path


def write_alignment(rows, agg, out_dir, tag="align", n_show=5, clip=400):
    """Per-pair alignment audit: the pairs the model separates and the ones it confuses."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{tag}_pairs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out_dir / f"{tag}_summary.json").write_text(json.dumps(agg, indent=2))

    def clipped(t):
        t = (t or "").strip()
        return t[:clip] + (" ..." if len(t) > clip else "")

    by_margin = sorted(rows, key=lambda r: r["margin"])
    L = [f"# alignment: {tag}", ""]
    L += [f"- **{k}**: {v:.4g}" if isinstance(v, float) else f"- **{k}**: {v}" for k, v in agg.items()]
    L += ["", "`margin` = gold cosine minus the best WRONG candidate; negative means the model "
          "prefers another pair's Lean.", "",
          f"`rank==1` for {sum(r['rank'] == 1 for r in rows)}/{len(rows)} pairs; "
          f"margin negative for {sum(r['margin'] < 0 for r in rows)}.", ""]
    for title, sel in (("worst separated", by_margin[:n_show]), ("best separated", by_margin[-n_show:][::-1])):
        L += [f"## {title}", ""]
        for r in sel:
            t0 = r["top"][0]
            L += [f"### `{r['uuid']}` · {r['domain']}",
                  f"- cos(matched) **{r['cos_matched']:.3f}** · cos(hardest wrong) "
                  f"**{r['cos_hardest_negative']:.3f}** (`{r['hardest_uuid']}`) · margin "
                  f"**{r['margin']:+.3f}** · rank **{r['rank']}** (fl2nl {r['rank_fl2nl']})", "",
                  "<details><summary>NL</summary>", "", "```", clipped(r["nl"]), "```", "</details>", "",
                  "<details><summary>gold FL vs top-1 retrieved</summary>", "", "```lean", clipped(r["fl"]),
                  "```", "", f"top-1 (`{t0['uuid']}`, cos {t0['cos']:.3f}, gold={t0['is_gold']}):", "",
                  "```lean", clipped(t0["fl"]), "```", "</details>", ""]
    p = out_dir / f"{tag}_report.md"
    p.write_text("\n".join(L))
    return p
