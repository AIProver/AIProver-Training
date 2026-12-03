#!/usr/bin/env python3
"""Curate a HARD, DOMAIN-BALANCED, LEAK-FREE corpus from Mathlib + verified distilled Mizar.

    python3 build_hard_corpus.py --out <dir> [--per-domain 2000] [--mizar-share 0.5]

OUTPUT IS IN LOCOLIB'S OWN SCHEMA (`train_<domain>.jsonl`), so the pipeline's tested split code
carves it -- `splits.build` gives a DISJOINT harness_dev (hevo's search set) and rl_train (RL's),
plus shared held-out joint_dev / locolib_test. Writing a second data path for the standalone runs
would be one more untested seam; this adds none.

SOURCES
  Mathlib  LoCoLib train_<domain>.jsonl, source_name == mathlib. Human-written Lean gold.
  Mizar    distilled train_<domain>_judged.jsonl, STRICTEST tier only:
           judged (FormalRx-8B: statement aligned) AND is_high_quality AND teacher_typecheck.
           Gold = teacher_output.formal_proof. Model-GENERATED and judge-checked, NOT human
           gold -- a weaker reference for BEq+, recorded per row as `gold_provenance`.

DIFFICULTY  `curation/difficulty.py`, VALIDATED: the 99 benchmark-hardest Mathlib rows land at a
            median 99.1st percentile of all 18,757 Mathlib rows (98/99 in the top 10%). Every
            row, Mizar included, is scored on that ONE Mathlib reference (see `main`).

ADMISSION   `curation/admit_golds.py`: a gold is drawn only if the reward can pay full marks
            against it -- no sorry/admit/native_decide, no type declarations of its own, and
            grade(gold, gold) with real Lean + BEq+ is `solved`. Pass its cache as --admission.

HELD OUT -- never trained on, by uuid AND by normalised statement text:
  * data/locobench/faithfulness_hard99 (the 99-instance benchmark)
  * data/locobench/val/val_*               (the zero-shot evaluation set)
  * the ORIGINAL production splits' joint_dev + locolib_test, which ablation C was measured on
  * data/holdout/locolib_test_100.uuids.txt (the pipeline's fixed test holdout)
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE.parents[1]))
from curation import difficulty as D                                   # noqa: E402

D.FEATURES = tuple(k for k in D.FEATURES if k != "n_combinators")     # 9/99 reproduce; dropped
DOMAINS = ("algebraic_structures", "foundations_logic", "number_theory")
MIZAR = REPO / "data/distilled/mizar_dsv4flash"


def norm_stmt(lean: str) -> str:
    """Statement text, normalised, for catching the same theorem under a different uuid."""
    sig, _ = D.split(lean or "")
    s = re.sub(r"--[^\n]*|/-.*?-/", "", sig, flags=re.S)
    return re.sub(r"\s+", " ", s).strip().lower()


def held_out() -> tuple[set[str], set[str]]:
    uuids: set[str] = set()
    stmts: set[str] = set()
    fs = REPO / "data/locobench/faithfulness_hard99/faithfulness_hard99_results.jsonl"
    for l in fs.open():
        r = json.loads(l)
        uuids.add(r["uuid"])
        stmts.add(norm_stmt(r.get("gold_fl_thm_proof_pair") or ""))
    for f in (REPO / "data/locobench/val").glob("val_*.jsonl"):
        for l in f.open():
            uuids.add(json.loads(l)["uuid"])
    for split in ("joint_dev", "locolib_test"):
        p = Path("/home/USER/rlhevo_prod1/splits") / f"{split}.uuids.txt"
        if p.is_file():
            uuids.update(x.strip() for x in p.read_text().split() if x.strip())
    # The pipeline's own fixed test holdout. `splits.build` refuses to cut a corpus that still
    # contains it only if NONE are present; 34 of these 100 were in curated_hard_v1/rl.
    hold = HERE.parents[1] / "data/holdout/locolib_test_100.uuids.txt"
    uuids.update(x.strip() for x in hold.read_text().split() if x.strip())
    stmts.discard("")
    return uuids, stmts


def _block(text: str, tag: str) -> str:
    """The contents of `<tag>...</tag>`, tags removed and stripped. Empty if absent."""
    m = re.search(rf"<{tag}>(.*?)</{tag}>", text or "", re.S)
    return m.group(1).strip() if m else ""


def nl_pair(theorem: str, proof: str) -> str:
    """The DEPLOYMENT tag layout the harness is evolved against: <informal_theorem>/<informal_proof>."""
    def body(s, tag):
        m = re.search(rf"<{tag}>(.*?)</{tag}>", s or "", re.S)
        return (m.group(1) if m else (s or "")).strip()
    t = body(theorem, "informal_theorem") or body(theorem, "informal_statement")
    p = body(proof, "informal_proof")
    return f"<informal_theorem>\n{t}\n</informal_theorem>\n<informal_proof>\n{p}\n</informal_proof>"


def mathlib_rows(dom: str):
    for l in (REPO / f"data/locobench/train/train_{dom}.jsonl").open():
        r = json.loads(l)
        gold = r.get("output_lean-thm-proof-pair") or ""
        if (r.get("source_name") or "").lower() != "mathlib" or not D.split(gold)[1].strip():
            continue
        yield {**r, "domain": dom, "source": "mathlib", "gold_provenance": "mathlib-human",
               "input_nl-thm-proof-pair": r.get("input_nl-thm-proof-pair")
               or nl_pair(r.get("informal_statement", ""), r.get("informal_proof", "")),
               "output_lean-thm-proof-pair": gold}


def mizar_rows(dom: str):
    f = MIZAR / f"train_{dom}_judged.jsonl"
    if not f.is_file():
        return
    for l in f.open():
        r = json.loads(l)
        if not (r.get("judged") and r.get("is_high_quality") and r.get("teacher_typecheck")):
            continue
        to = r.get("teacher_output") or {}
        if isinstance(to, str):
            try:
                to = json.loads(to)
            except json.JSONDecodeError:
                continue
        gold = (to.get("formal_proof") if isinstance(to, dict) else "") or ""
        if not D.split(gold)[1].strip():
            continue
        # THE MIZAR PROOF IS EMBEDDED IN `informal_theorem`. The separate `informal_proof` field is
        # EMPTY in 100% of the usable tier (3,583 of 3,583 rows), and `informal_pair` is a copy of
        # `informal_theorem`: the whole NL pair lives in that one field, as tagged blocks. Read
        # naively, every Mizar row has "no informal proof", and `splits._usable`,
        # `Task.from_row` and hevo's `normalise` all reject it -- which is what the first build
        # did, silently discarding all 1,918 Mizar picks. The blocks are parsed out and their TAGS
        # STRIPPED, because `Task.from_row` wraps the text in tags itself; passing it pre-tagged
        # would give the agent `<informal_theorem><informal_theorem>...`.
        blob = r.get("informal_theorem") or ""
        stmt = _block(blob, "informal_theorem") or _block(blob, "informal_statement")
        proof = (r.get("informal_proof") or "").strip() or _block(blob, "informal_proof")
        if not stmt or not proof:
            continue
        yield {"uuid": r["uuid"], "domain": dom, "source": "mizar",
               "gold_provenance": "deepseek-v4-flash, FormalRx-aligned, high-quality, typechecked",
               "source_name": "mizar", "informal_statement": stmt, "informal_proof": proof,
               "input_nl-thm-proof-pair": nl_pair(stmt, proof),
               "output_lean-thm-proof-pair": gold, "formal_proof": gold}


def build_pools() -> dict[tuple[str, str], list[dict]]:
    """Every usable, non-held-out row per (domain, source), hardest first, on ONE Mathlib scale."""
    bad_uuid, bad_stmt = held_out()
    print(f"held out: {len(bad_uuid)} uuids, {len(bad_stmt)} statements", flush=True)
    ref = D.reference([D.features(r["output_lean-thm-proof-pair"])
                       for dom in DOMAINS for r in mathlib_rows(dom)])
    pools: dict[tuple[str, str], list[dict]] = {}
    for dom in DOMAINS:
        for src, gen in (("mizar", mizar_rows), ("mathlib", mathlib_rows)):
            rows = []
            for r in gen(dom):
                if r["uuid"] in bad_uuid:
                    continue
                k = norm_stmt(r["output_lean-thm-proof-pair"])
                if not k or k in bad_stmt:
                    continue
                r["difficulty"] = round(D.score(D.features(r["output_lean-thm-proof-pair"]), ref), 4)
                r["_stmt"] = k
                rows.append(r)
            rows.sort(key=lambda r: -r["difficulty"])
            pools[(dom, src)] = rows
    return pools


def main() -> int:
    """TWO disjoint sets on ONE validated difficulty scale.

    hevo  SMALL and VERY HARD. An evolution round re-runs every problem, so the set is paid for
          every round; it is kept small, and only the hardest survive, because a harness that
          clears easy problems has not been shown to be strong.
    rl    LARGE and HARD-LEANING, drawn after hevo's picks are removed. Deliberately not "only the
          hardest": GRPO learns from within-problem reward SPREAD, and a problem the policy fails on
          all K rollouts contributes exactly zero gradient -- the mirror image of the trivial-task
          smoke, where every rollout succeeded and gradient_fraction was 0.0.

    DIFFICULTY IS SCORED ON THE MATHLIB REFERENCE FOR EVERY ROW, Mizar included. That is the
    population the scale was validated on (the 99 benchmark-hardest rows land at a median 99.1st
    percentile). Scoring each source against itself made "hardest half of Mizar" incomparable with
    "hardest half of Mathlib" and admitted near-every Mizar row in two domains.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--hevo-per-domain", type=int, default=100)
    ap.add_argument("--hevo-floor", type=float, default=0.85)
    ap.add_argument("--rl-per-domain", type=int, default=2000)
    ap.add_argument("--rl-floor", type=float, default=0.60)
    ap.add_argument("--mizar-share", type=float, default=0.5)
    ap.add_argument("--admission", default=None,
                    help="admission.jsonl from admit_golds.py; only ADMITTED golds are drawn")
    a = ap.parse_args()
    out = Path(a.out)
    pools = build_pools()
    admitted = None
    if a.admission:
        from curation.admit_golds import load_verdicts
        admitted = {u for u, v in load_verdicts(Path(a.admission)).items() if v["admitted"]}

    used_uuid: set[str] = set()
    used_stmt: set[str] = set()
    report: dict = {"scale": "Mathlib reference (validated)", "sets": {}}

    def draw(name: str, per_domain: int, floor: float) -> None:
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        rep = report["sets"][name] = {"per_domain": per_domain, "floor": floor, "domains": {}}
        for dom in DOMAINS:
            picked: list[dict] = []
            mz_quota = round(per_domain * a.mizar_share)
            for src, quota in (("mizar", mz_quota), ("mathlib", None)):
                want = quota if quota is not None else per_domain - len(picked)
                took = 0
                for r in pools[(dom, src)]:
                    if took >= want:
                        break
                    if r["difficulty"] < floor:
                        break                      # sorted: nothing below here clears the bar
                    if r["uuid"] in used_uuid or r["_stmt"] in used_stmt:
                        continue                   # DISJOINT across the two sets, and deduplicated
                    if admitted is not None and r["uuid"] not in admitted:
                        continue                   # the gold failed admission, or was never graded
                    used_uuid.add(r["uuid"]); used_stmt.add(r["_stmt"])
                    picked.append(r); took += 1
                rep["domains"].setdefault(dom, {})[src] = took
            rep["domains"][dom]["total"] = len(picked)
            rep["domains"][dom]["difficulty_min"] = min((r["difficulty"] for r in picked), default=None)
            with (d / f"train_{dom}.jsonl").open("w") as fh:
                for r in picked:
                    fh.write(json.dumps({k: v for k, v in r.items() if k != "_stmt"},
                                        ensure_ascii=False) + "\n")

    draw("hevo", a.hevo_per_domain, a.hevo_floor)   # FIRST: the hardest go to evolution
    draw("rl", a.rl_per_domain, a.rl_floor)         # then RL, from what remains

    (out / "CURATION_REPORT.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
