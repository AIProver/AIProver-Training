#!/usr/bin/env python3
"""Build the two external benchmarks of the rebuttal in LoCoLib's row schema.

    python3 evaluation/external_benchmarks/make_datasets.py          # from the repo root (needs pyarrow)

WHY LoCoLib'S SCHEMA
    Every consumer downstream already reads LoCoLib rows: harness_runner/runner.py keys on
    `uuid` and prompts with `input_nl-thm-proof-pair`, to_eval.py maps rollouts back by `uuid`,
    step2a/2c read the rest, and metrics.py groups by `source_subset`. Emitting exactly
    LoCoLib's 11 fields means every system (AIProver on the VM, the baselines elsewhere) reads
    byte-identical inputs through unchanged pipeline code.

OUTPUTS
    data/external/shadowbench_test.jsonl      the problems WITH a proof
        Hugging Face DicoTiar/ShadowBench, split `test` (Han et al., EMNLP 2026; arXiv
        2608.29270): research-level theorems, 8 areas, levels L2-L4. The NL text is the
        repo's data/<area>/<level>/<id>/text.md (ldilab/shadowbench; "the theorem to formalize,
        with the surrounding definitions and the informal proof"), which carries a proof for
        ~120 problems where the HF field carries one for ~103; the rest are statement-only by
        design (meta `types`). Two filters, applied identically for every system:
          (1) the task here is NL theorem + NL proof -> Lean, so ONLY problems whose NL text
              contains an informal proof (a `\begin{proof}` block or a `Proof.` paragraph);
          (2) everything runs on the repo's Lean v4.23.0 + Mathlib (README, paper App. B), so
              problems whose required imports do not exist there are dropped: Mathlib modules
              added after v4.23 (ShadowBench pins v4.26.0) and the private `ABM.*` library.
        Published leaderboard numbers are over all 178 and are not directly comparable. The task as ShadowBench defines it -- "given a natural-language proof, a list of
        allowed Lean 4 imports, and formalization rules, produce a Lean 4 snippet that states
        the canonical theorem and proves it" -- so the imports and the per-problem rules
        (which fix the target declaration's name) are part of the input every system sees.
        Gold and the shadow checkers are private: SA-Pass is computed by the hosted leaderboard,
        which compiles with ITS toolchain (v4.26.0), so a v4.23 output can also fail there on a
        Mathlib rename -- the same risk for every system.
    data/external/mathatlas_tp.jsonl                 142 rows
        Hugging Face MathAtlas/MathAtlas, split `test` (arXiv 2605.14061, 2026): entities
        extracted from 103 graduate textbooks, where each `proof` entity links to its theorem
        (`proof_link`). Of the 6,615 resolvable theorem-proof pairs (72 textbooks), TWO per
        textbook are drawn with a fixed seed after a length filter, so every book counts the
        same. A theorem's linked definition entities are prepended so the statement is
        self-contained. No gold Lean exists: TC by Lean 4.23.0, SC by the pipeline's judges
        against the informal statement, as for LoCoBench.

    `formal_statement` / `formal_proof` are empty: neither benchmark publishes gold Lean.
"""
from __future__ import annotations

import ast
import hashlib
import json
import random
import re
import sys
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DV = REPO / "data" / "external"
FIELDS = ("uuid", "input_nl-thm-proof-pair", "output_lean-thm-proof-pair", "domain",
          "raw_source_path", "source_name", "source_subset", "informal_statement",
          "informal_proof", "formal_statement", "formal_proof")
SHADOW_URL = "https://huggingface.co/datasets/DicoTiar/ShadowBench/resolve/main/test.jsonl"
SHADOW_GH = "https://raw.githubusercontent.com/ldilab/shadowbench/main/"
SHADOW_TREE = "https://api.github.com/repos/ldilab/shadowbench/git/trees/main?recursive=1"
ATLAS_URL = "https://huggingface.co/datasets/MathAtlas/MathAtlas/resolve/main/data/test-00000-of-00001.parquet"
# The repo's Lean project (README: Lean 4.23.0), as LEAN_interaction/checkLEAN.py resolves it.
MATHLIB = (REPO / "tmpFolder" /
           "8d9a729d-dec6-452d-bb90-d63be139ee52" / "TmpProjDir" / ".lake" / "packages" / "mathlib")
ATLAS_SEED = 20261106
ATLAS_PER_BOOK = 2


def nl_pair(stmt: str, proof: str) -> str:
    # Byte-for-byte the layout of LoCoLib's `input_nl-thm-proof-pair`.
    return (f"<informal_theorem>\n{stmt}\n</informal_theorem>\n\n"
            f"<informal_proof>\n{proof}\n</informal_proof>\n")


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=300) as r:
        return r.read()


def write(rows: list[dict], path: Path) -> None:
    if len({r["uuid"] for r in rows}) != len(rows):
        sys.exit(f"duplicate uuids in {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({k: r[k] for k in FIELDS}, ensure_ascii=False) + "\n")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    print(f"wrote {path.relative_to(REPO)}: {len(rows)} rows, sha256 {sha}..., "
          f"subsets {dict(Counter(r['source_subset'] for r in rows))}")


def split_proof(text: str) -> tuple[str, str]:
    """Statement part (definitions + theorem) and proof part, at the first proof marker."""
    m = re.search(r"\\begin\{proof\}|^\s*\**\s*(\\textit\{|\\emph\{|\\textbf\{)?Proof[.:]", text, re.M)
    return (text[:m.start()].strip(), text[m.start():].strip()) if m else (text.strip(), "")


def shadowbench_texts() -> dict[str, str]:
    """HF idx -> the repo's text.md. The repo numbers levels L1-L3 where HF uses L2-L4."""
    tree = json.loads(fetch(SHADOW_TREE))["tree"]
    out = {}
    for e in tree:
        if not e["path"].endswith("/meta.json"):
            continue
        meta = json.loads(fetch(SHADOW_GH + e["path"]))
        area, lvl, pid = meta["id"].split("/")
        up = "L" + str(int(lvl[1:]) + 1)
        out[f"{area}/{up}/" + re.sub(r"_L[0-9]_", f"_{up}_", pid)] = \
            fetch(SHADOW_GH + e["path"].replace("meta.json", "text.md")).decode()
    return out


def importable(module: str) -> bool:
    """Does `import <module>` resolve in the repo's Lean v4.23.0 project?"""
    root = module.split(".")[0]
    if root in ("Mathlib",):
        return (MATHLIB / (module.replace(".", "/") + ".lean")).is_file()
    return root in ("Aesop", "Batteries", "Qq", "Plausible", "Lean", "Init", "Std")


def shadowbench() -> list[dict]:
    if not MATHLIB.is_dir():
        sys.exit(f"Mathlib v4.23.0 not found at {MATHLIB} (needed to filter ShadowBench imports)")
    rows, no_proof, no_import = [], 0, []
    texts = shadowbench_texts()
    for line in fetch(SHADOW_URL).decode().splitlines():
        if not line.strip():
            continue
        o = json.loads(line)
        stmt, proof = split_proof(texts.get(o["idx"], o["informal_proof"]))
        if not proof:
            stmt, proof = split_proof(o["informal_proof"])
        if not proof:
            no_proof += 1               # statement-only problem: not part of this evaluation
            continue
        imps = o["imports"]
        imps = ast.literal_eval(imps) if isinstance(imps, str) else imps
        missing = [i.split()[-1] for i in imps if not importable(i.split()[-1])]
        if missing:
            no_import.append((o["idx"], missing))
            continue
        req = ("Lean requirements (ShadowBench). Start the file with "
               "exactly these imports:\n" + "\n".join(imps) +
               "\n\nFollow these formalization rules (they fix the target declaration's name):\n"
               + o["formalization_rules"].strip())
        area, level, slug = o["idx"].split("/")
        rows.append({
            "uuid": "ShadowBench__" + "__".join((area, level, slug)),
            "input_nl-thm-proof-pair": nl_pair(stmt + "\n\n" + req, proof),
            "output_lean-thm-proof-pair": "",
            "domain": "research_math",
            "raw_source_path": "",
            "source_name": "ShadowBench",
            "source_subset": area,
            "informal_statement": stmt,
            "informal_proof": proof,
            "formal_statement": "",
            "formal_proof": "",
        })
    print(f"ShadowBench: kept {len(rows)} of 178 test problems; dropped {no_proof} without an "
          f"informal proof and {len(no_import)} whose imports are not in Mathlib v4.23.0:")
    for idx, miss in no_import:
        print(f"    {idx}: {', '.join(miss)}")
    return rows


def mathatlas() -> list[dict]:
    import io
    import pyarrow.parquet as pq
    t = pq.read_table(io.BytesIO(fetch(ATLAS_URL))).to_pylist()
    by_uuid = {r["uuid"]: r for r in t}
    by_key = {(r["file_id"], r["identifier"]): r for r in t}
    pairs = defaultdict(list)
    for p in t:
        if p["type"] != "proof" or not p["proof_link"]:
            continue
        th = by_uuid.get(p["proof_link"]) or by_key.get((p["file_id"], p["proof_link"]))
        if th is None or th["type"] != "theorem":
            continue
        # Length filter: drop one-line stubs and multi-page proofs (median pair: 261 / 762 chars).
        if not (80 <= len(th["text"]) <= 2000 and 150 <= len(p["text"]) <= 4000):
            continue
        if all(th["uuid"] != t0["uuid"] for t0, _ in pairs[th["file_id"]]):
            pairs[th["file_id"]].append((th, p))      # one proof per theorem
    rng = random.Random(ATLAS_SEED)
    rows = []
    for book in sorted(pairs):
        cand = sorted(pairs[book], key=lambda tp: tp[0]["uuid"])
        for th, p in rng.sample(cand, min(ATLAS_PER_BOOK, len(cand))):
            defs = []
            for link in th["entity_links"] or []:
                d = by_uuid.get(link) or by_key.get((th["file_id"], link))
                if d is not None and d["type"] == "definition":
                    defs.append(d["text"].strip())
            stmt = th["text"].strip()
            if defs:
                stmt = "Definitions used:\n\n" + "\n\n".join(defs) + "\n\n" + stmt
            proof = re.sub(r"^\s*\**\s*Proof\.?\s*\**\s*", "", p["text"].strip())
            rows.append({
                "uuid": "MathAtlas__" + th["uuid"],
                "input_nl-thm-proof-pair": nl_pair(stmt, proof),
                "output_lean-thm-proof-pair": "",
                "domain": "graduate_math",
                "raw_source_path": "",
                "source_name": "MathAtlas",
                "source_subset": book,
                "informal_statement": stmt,
                "informal_proof": proof,
                "formal_statement": "",
                "formal_proof": "",
            })
    print(f"MathAtlas: {sum(map(len, pairs.values()))} theorem-proof pairs after the length "
          f"filter, {len(pairs)} textbooks")
    return rows


if __name__ == "__main__":
    write(shadowbench(), DV / "shadowbench_test.jsonl")
    write(mathatlas(), DV / "mathatlas_tp.jsonl")
