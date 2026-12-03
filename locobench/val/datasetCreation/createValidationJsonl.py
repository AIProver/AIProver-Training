"""Build per-domain validation JSONL files from Mizar + JiatuBook sources.

Mirrors the schema of `locobench/train/datasetCreation/createDatasetJsonl.py`.
The full Mizar source is not embedded in each record — `raw_source_path` already
points at the original `.miz` file (e.g. `Mizar_code/ring_theory/theorem_074193.miz`).

When `--train_dir DIR` is given (default = the LoCoLib training folder), the
classified Mizar candidates that were NOT picked for validation are appended
to the matching `train_<domain>_unlabelled.jsonl` files (UUID-dedup). The
unclassified `logic_and_computation/` files are NOT added (they have no
source_subset). Mizar leftovers carry an empty `output_lean-thm-proof-pair`,
so they belong in the unlabelled training split (not in `train_<domain>.jsonl`,
which now holds only labelled rows).

Outputs (three files, written into `--val_dir`, default = the LoCoLib validation root):
    val_algebraic_structures_unlabelled.jsonl
    val_foundations_logic_unlabelled.jsonl
    val_number_theory_unlabelled.jsonl

Sources & source_subsets (8 total, mapped to 3 domains):
    Mizar_code/ring_theory/       -> RingTheory       -> algebraic_structures
    Mizar_code/group_theory/      -> GroupTheory      -> algebraic_structures
    Mizar_code/number_theory/     -> NumberTheory     -> number_theory
    Mizar_code/logic_and_computation/  -> split by article-title keywords into
        SetTheory, ModelTheory, Logic, Computability  (all -> foundations_logic)
    JiatuBook/extracted_theorems/ -> BoundedArithmetic -> foundations_logic

Selection for the 7 Mizar source_subsets: 100 files each, picked by an
"article round-robin, longest-first" algorithm — see select_per_subset().
All 71 JiatuBook theorems are kept (no selection).
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------


def loco_lib_val_dir() -> Path:
    """LoCoBench validation directory inside the data submodule."""
    return Path(__file__).resolve().parents[3] / "data" / "locobench" / "val"


def default_train_dir() -> Path:
    """data/locobench/train (sibling of data/locobench/val)."""
    return Path(__file__).resolve().parents[3] / "data" / "locobench" / "train"


# ----------------------------------------------------------------------------
# Domain mapping (mirrors the training-side _DOMAIN_BY_SOURCE_SUBSET)
# ----------------------------------------------------------------------------

DOMAIN_BY_SUBSET: dict[str, str] = {
    "RingTheory": "algebraic_structures",
    "GroupTheory": "algebraic_structures",
    "SetTheory": "foundations_logic",
    "ModelTheory": "foundations_logic",
    "Logic": "foundations_logic",
    "Computability": "foundations_logic",
    "BoundedArithmetic": "foundations_logic",
    "NumberTheory": "number_theory",
}

KNOWN_DOMAINS: tuple[str, ...] = (
    "algebraic_structures",
    "foundations_logic",
    "number_theory",
)


# ----------------------------------------------------------------------------
# Mizar helpers
# ----------------------------------------------------------------------------

_BRACE_TAG = re.compile(r"\{([^{}]+)\}")
_BEGIN_LINE = re.compile(r"^begin\b")


def normalize_article_title(line: str) -> str:
    """First `::`-comment line of a .miz file -> human-readable MML article title."""
    t = line.lstrip(":").strip()
    t = _BRACE_TAG.sub(r"\1", t)  # {M}izar -> Mizar
    return t


def parse_miz(path: Path) -> tuple[str, str, int]:
    """Return (article_title, full_content, proof_lines).

    proof_lines = number of non-blank lines from the first `begin`-line to EOF.
    Falls back to total non-blank-non-comment lines if no `begin` is found.
    """
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    title = "(no title)"
    for line in lines:
        s = line.strip()
        if not s:
            continue
        if s.startswith("::"):
            t = normalize_article_title(s)
            if t:
                title = t
            break
        else:
            break
    begin_idx = None
    for i, line in enumerate(lines):
        if _BEGIN_LINE.match(line):
            begin_idx = i
            break
    if begin_idx is not None:
        body = lines[begin_idx + 1 :]
        proof_lines = sum(1 for line in body if line.strip())
    else:
        proof_lines = sum(
            1 for line in lines if line.strip() and not line.strip().startswith("::")
        )
    return title, text, proof_lines


# ----------------------------------------------------------------------------
# logic_and_computation -> {SetTheory, ModelTheory, Logic, Computability}
# First match (in this list order) wins. Anything that matches none is skipped.
# Patterns are matched case-insensitively as substrings of the article title.
# ----------------------------------------------------------------------------

LC_RULES: list[tuple[str, list[str]]] = [
    (
        "SetTheory",
        [
            "zf theory",
            "zf set",
            "set theory",
            "rough sets",
            "mostowski",
            "reflection theorem",
            "properties of zf models",
            "mizar concepts",
            "mizar types",
            "enumerated sets",
            "armstrong's axioms",
            "model of zf set theory language",
        ],
    ),
    (
        "ModelTheory",
        [
            "model checking",
            "model of",
            "models and satisfiability",
            "satisfiability",
            "interpretation",
            "definable functions",
            "term context",
            "term algebra",
            "free term algebra",
            "free algebra",
            "free universal algebra",
            "many sorted",
            "many-sorted",
            "order sorted",
            "order-sorted",
            "universal algebra",
            "stable equational",
            "transition of consistency",
            "godel completeness",
            "g\\\"odel",  # LaTeX-quoted form e.g. `G\"odel's Completeness Theorem`
            "weak completeness",
            "hall marriage",
        ],
    ),
    (
        "Logic",
        [
            "propositional",
            "predicate calculus",
            "predicate logic",
            "sequent",
            "first order",
            "first-order",
            "modal",
            "temporal logic",
            "hilbert",
            "grzegorczyk",
            "calculus of quantifiers",
            "calculus of propositions",
            "polish notation",
            "kleene algebra",
            "heyting",
            "boolean algebra",
            "robbins",
            "sheffer",
            "ortholattice",
            "fuzzy negation",
            "intuitionistic",
            "boolean valued",
            "inference system",
            "logical equivalence",
            "axiomatization",
            "deduction",
            "quantifier",
            "subformula",
            "formula",
            "formulae",
            "formulas",
            "coincidence lemma",
            "substitution lemma",
            "logic gates",
            "consequences of the sequent",
            "contraction lemma",
        ],
    ),
    (
        "Computability",
        [
            "scmpds",
            "scm+fsa",
            "scm_fsa",
            "scmfsa",
            "scm",
            "turing",
            "automat",
            "sort",
            "bin packing",
            "subset sum",
            "network flow",
            "dijkstra",
            "euclid's algorithm",
            "shortest path",
            "spanning",
            "macroinstruction",
            "macro instruction",
            "instruction",
            "compiler",
            "machine",
            "computer",
            "memory",
            "circuit",
            "adder",
            "subtracter",
            "gfas",
            "compressor",
            "petri",
            "encryption",
            "encoding standard",
            "genetic algorithm",
            "abstract reduction",
            "reduction relations",
            "rewriting",
            "knuth bendix",
            "polynomial reduction",
            "algorithm",
            "program",
            "modulo calculation",
            "primitive recursive",
            "binary arithmetic",
            "binary representation",
            "stack",
            "for-loop",
            "while macro",
            "nondeterministic",
            "deterministic",
            "minimization",
            "floyd-hoare",
            "halting",
            "execution",
            "state transition",
            "composition of machines",
            "compiling programs",
        ],
    ),
]


def classify_lc_title(title: str) -> str | None:
    t = title.lower()
    for subset, patterns in LC_RULES:
        for pat in patterns:
            if pat in t:
                return subset
    return None


# ----------------------------------------------------------------------------
# Diversity + difficulty selector
# ----------------------------------------------------------------------------


def select_per_subset(records: list[dict], n_target: int) -> list[dict]:
    """Article round-robin, longest-first.

    1. Group records by `mml_article` (the MML article title).
    2. Sort each article's records by `proof_lines` desc, filename asc.
    3. Order articles by (#files desc, title asc).
    4. Round-robin over the article list: in round k take the k-th record
       (1-indexed) from each article that still has one, until we have
       n_target records or no article has any left.
    """
    by_article: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_article[r["mml_article"]].append(r)

    for arts in by_article.values():
        arts.sort(key=lambda r: (-r["proof_lines"], r["mizar_filename"]))

    article_order = sorted(
        by_article.keys(),
        key=lambda a: (-len(by_article[a]), a),
    )

    out: list[dict] = []
    max_round = max((len(v) for v in by_article.values()), default=0)
    for k in range(max_round):
        for art in article_order:
            if k < len(by_article[art]):
                out.append(by_article[art][k])
                if len(out) >= n_target:
                    return out
    return out


# ----------------------------------------------------------------------------
# Record builders
# ----------------------------------------------------------------------------


def make_empty_fields() -> dict:
    return {
        "uuid": "",
        "input_nl-thm-proof-pair": "",
        "output_lean-thm-proof-pair": "",
        "domain": "",
        "raw_source_path": "",
        "source_name": "",
        "source_subset": "",
        "informal_statement": "",
        "informal_proof": "",
        "formal_statement": "",
        "formal_proof": "",
    }


def build_mizar_candidate(path: Path, folder_name: str, source_subset: str) -> dict:
    title, _content, proof_lines = parse_miz(path)
    num = path.stem.rsplit("_", 1)[-1] if "_" in path.stem else path.stem
    rec = make_empty_fields()
    rec.update(
        {
            "uuid": f"Mizar_{source_subset}_{num}",
            "domain": DOMAIN_BY_SUBSET[source_subset],
            "raw_source_path": f"Mizar_code/{folder_name}/{path.name}",
            "source_name": "mizar",
            "source_subset": source_subset,
        }
    )
    rec["mml_article"] = title
    rec["proof_lines"] = proof_lines
    rec["mizar_filename"] = path.name
    return rec


def finalize_mizar(rec: dict) -> dict:
    # Strip the selection-only helper fields before writing.
    for k in ("mml_article", "proof_lines", "mizar_filename"):
        rec.pop(k, None)
    return rec


_TAG_INFORMAL_THM = re.compile(
    r"<informal_theorem>(.*?)</informal_theorem>", re.DOTALL
)
_TAG_INFORMAL_PRF = re.compile(
    r"<informal_proof>(.*?)</informal_proof>", re.DOTALL
)


def build_jiatubook_record(path: Path, manifest_row: dict | None) -> dict:
    text = path.read_text(encoding="utf-8", errors="replace")
    m_thm = _TAG_INFORMAL_THM.search(text)
    m_prf = _TAG_INFORMAL_PRF.search(text)
    informal_statement = m_thm.group(1).strip() if m_thm else ""
    informal_proof = m_prf.group(1).strip() if m_prf else ""

    num = path.stem.rsplit("_", 1)[-1] if "_" in path.stem else path.stem
    if manifest_row and manifest_row.get("chapter"):
        raw_source_path = (
            "JiatuBook/Jiatu_s_Book_on_Bounded_Arithmetic/"
            + manifest_row["chapter"]
        )
    else:
        raw_source_path = f"JiatuBook/extracted_theorems/{path.name}"

    rec = make_empty_fields()
    rec.update(
        {
            "uuid": f"JiatuBook_BoundedArithmetic_{num}",
            "input_nl-thm-proof-pair": text,
            "domain": "foundations_logic",
            "raw_source_path": raw_source_path,
            "source_name": "JiatuBook",
            "source_subset": "BoundedArithmetic",
            "informal_statement": informal_statement,
            "informal_proof": informal_proof,
        }
    )
    return rec


# ----------------------------------------------------------------------------
# IO
# ----------------------------------------------------------------------------


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def append_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def count_lines(path: Path) -> int:
    if not path.is_file():
        return 0
    with path.open(encoding="utf-8", errors="replace") as f:
        return sum(1 for _ in f)


def load_uuids(path: Path) -> set[str]:
    uuids: set[str] = set()
    if not path.is_file():
        return uuids
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                uid = rec.get("uuid")
                if uid is not None:
                    uuids.add(str(uid))
            except json.JSONDecodeError:
                continue
    return uuids


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------


def main() -> None:
    default_val_dir = loco_lib_val_dir()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--val_dir",
        type=Path,
        default=default_val_dir,
        help=f"Directory for val_*_unlabelled.jsonl (default: {default_val_dir})",
    )
    parser.add_argument(
        "--mizar_root",
        type=Path,
        default=default_val_dir / "Mizar_code",
        help="Root containing the 4 Mizar folders.",
    )
    parser.add_argument(
        "--jiatubook_root",
        type=Path,
        default=default_val_dir / "JiatuBook" / "extracted_theorems",
        help="JiatuBook extracted_theorems directory.",
    )
    parser.add_argument(
        "--per_subset",
        type=int,
        default=100,
        help="Validation rows per Mizar source_subset (JiatuBook keeps all).",
    )
    parser.add_argument(
        "--train_dir",
        type=Path,
        default=default_train_dir(),
        help="If set, append Mizar leftovers (classified, not picked for val) "
        "to train_<domain>_unlabelled.jsonl in this directory (UUID-dedup). "
        "Pass '' to disable.",
    )
    args = parser.parse_args()

    mizar_root: Path = args.mizar_root.resolve()
    jiatubook_root: Path = args.jiatubook_root.resolve()
    val_dir: Path = args.val_dir.resolve()

    # --- 1. Build the pool of candidate records per source_subset ---------
    candidates: dict[str, list[dict]] = defaultdict(list)

    simple_folders = {
        "ring_theory": "RingTheory",
        "group_theory": "GroupTheory",
        "number_theory": "NumberTheory",
    }
    for folder, subset in simple_folders.items():
        d = mizar_root / folder
        if not d.is_dir():
            print(f"!! missing folder: {d}")
            continue
        files = sorted(d.glob("*.miz"))
        for p in files:
            rec = build_mizar_candidate(p, folder, subset)
            candidates[subset].append(rec)
        print(f"[scan] {folder:25s} -> {subset:18s}  candidates: {len(files)}")

    # --- 2. logic_and_computation: route per article-title keyword --------
    lc_dir = mizar_root / "logic_and_computation"
    lc_subset_counts: Counter = Counter()
    lc_skipped_articles: Counter = Counter()
    lc_subset_articles: dict[str, Counter] = defaultdict(Counter)
    if lc_dir.is_dir():
        for p in sorted(lc_dir.glob("*.miz")):
            title, _content, proof_lines = parse_miz(p)
            subset = classify_lc_title(title)
            if subset is None:
                lc_skipped_articles[title] += 1
                continue
            num = p.stem.rsplit("_", 1)[-1] if "_" in p.stem else p.stem
            rec = make_empty_fields()
            rec.update(
                {
                    "uuid": f"Mizar_{subset}_{num}",
                    "domain": DOMAIN_BY_SUBSET[subset],
                    "raw_source_path": f"Mizar_code/logic_and_computation/{p.name}",
                    "source_name": "mizar",
                    "source_subset": subset,
                }
            )
            rec["mml_article"] = title
            rec["proof_lines"] = proof_lines
            rec["mizar_filename"] = p.name
            candidates[subset].append(rec)
            lc_subset_counts[subset] += 1
            lc_subset_articles[subset][title] += 1
    print()
    print("[scan] logic_and_computation routing (candidates per subset):")
    for s in ("SetTheory", "ModelTheory", "Logic", "Computability"):
        print(f"    {s:15s}: {lc_subset_counts[s]:5d} files  /  {len(lc_subset_articles[s]):4d} articles")
    print(f"    (skipped, no match: {sum(lc_skipped_articles.values())} files  /  "
          f"{len(lc_skipped_articles)} articles)")

    # --- 3. Select per source_subset ---------------------------------------
    print()
    print("[select] per-subset diversity+difficulty pick:")
    selected: dict[str, list[dict]] = {}
    for subset in (
        "RingTheory", "GroupTheory", "NumberTheory",
        "SetTheory", "ModelTheory", "Logic", "Computability",
    ):
        pool = candidates.get(subset, [])
        picked = select_per_subset(pool, args.per_subset) if pool else []
        selected[subset] = picked
        unique_articles = len({r["mml_article"] for r in picked})
        med_pl = (
            sorted(r["proof_lines"] for r in picked)[len(picked) // 2]
            if picked else 0
        )
        print(
            f"    {subset:15s}: pool={len(pool):5d}  picked={len(picked):3d}  "
            f"unique_articles_picked={unique_articles:3d}  median_proof_lines={med_pl}"
        )

    # --- 4. JiatuBook --------------------------------------------------------
    jb_records: list[dict] = []
    if jiatubook_root.is_dir():
        manifest_path = jiatubook_root / "manifest.csv"
        manifest_by_file: dict[str, dict] = {}
        if manifest_path.is_file():
            with manifest_path.open(encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    manifest_by_file[row["file"]] = row
        files = sorted(jiatubook_root.glob("theorem_*.txt"))
        for p in files:
            rec = build_jiatubook_record(p, manifest_by_file.get(p.name))
            jb_records.append(rec)
        print()
        print(f"[scan] JiatuBook -> BoundedArithmetic  records: {len(jb_records)}")
    else:
        print(f"!! missing JiatuBook root: {jiatubook_root}")

    # --- 5. Group selected records by output domain and write -----------
    by_domain: dict[str, list[dict]] = {d: [] for d in KNOWN_DOMAINS}
    for subset, recs in selected.items():
        dom = DOMAIN_BY_SUBSET[subset]
        by_domain[dom].extend(finalize_mizar(r) for r in recs)
    by_domain["foundations_logic"].extend(jb_records)

    print()
    print("[write] per-domain validation JSONL output:")
    for dom in KNOWN_DOMAINS:
        out_path = val_dir / f"val_{dom}_unlabelled.jsonl"
        recs = by_domain[dom]
        write_jsonl(out_path, recs)
        # breakdown by source_subset for this file
        breakdown = Counter(r["source_subset"] for r in recs)
        breakdown_str = ", ".join(f"{k}: {v}" for k, v in sorted(breakdown.items()))
        print(f"    {out_path.name:40s}  rows: {len(recs):4d}  ({breakdown_str})")

    # --- 6. Append leftovers (classified, not picked) to train_<domain>_unlabelled.jsonl ---
    train_dir_arg = args.train_dir
    if train_dir_arg is not None and str(train_dir_arg) != "":
        train_dir = train_dir_arg.resolve()
        print()
        print(f"[append] Mizar leftovers -> train_*_unlabelled.jsonl in {train_dir}")
        # Compute leftover candidates (per source_subset) by uuid-set diff.
        leftovers_by_domain: dict[str, list[dict]] = {d: [] for d in KNOWN_DOMAINS}
        leftover_subset_counts: Counter = Counter()
        for subset, pool in candidates.items():
            picked_uuids = {r["uuid"] for r in selected.get(subset, [])}
            for r in pool:
                if r["uuid"] in picked_uuids:
                    continue
                leftover_subset_counts[subset] += 1
                dom = DOMAIN_BY_SUBSET[subset]
                leftovers_by_domain[dom].append(finalize_mizar(dict(r)))
        # Append per domain with UUID dedup against existing train file.
        for dom in KNOWN_DOMAINS:
            train_path = train_dir / f"train_{dom}_unlabelled.jsonl"
            before = count_lines(train_path)
            existing = load_uuids(train_path)
            to_append = [
                r for r in leftovers_by_domain[dom] if r["uuid"] not in existing
            ]
            if to_append:
                append_jsonl(train_path, to_append)
            after = count_lines(train_path)
            breakdown = Counter(r["source_subset"] for r in to_append)
            breakdown_str = (
                ", ".join(f"{k}: {v}" for k, v in sorted(breakdown.items()))
                or "(no new rows)"
            )
            print(
                f"    {train_path.name:40s}  before: {before:6d}  "
                f"appended: {len(to_append):5d}  after: {after:6d}  ({breakdown_str})"
            )
        total_leftover = sum(leftover_subset_counts.values())
        print()
        print(f"    leftover candidates by source_subset (before dedup vs train):")
        for ss in (
            "RingTheory", "GroupTheory", "NumberTheory",
            "SetTheory", "ModelTheory", "Logic", "Computability",
        ):
            print(f"      {ss:15s}: {leftover_subset_counts[ss]:5d}")
        print(f"      {'TOTAL':15s}: {total_leftover:5d}")
        unclassified = sum(lc_skipped_articles.values())
        if unclassified:
            print(
                f"    NOTE: {unclassified} unclassified logic_and_computation files "
                "were NOT added to train (no source_subset)."
            )

    # --- 7. Top skipped LC articles (for review) ---------------------------
    if lc_skipped_articles:
        print()
        print("[review] top 25 logic_and_computation article titles that were SKIPPED")
        print("         (no keyword match — adjust LC_RULES if any should be included):")
        for title, n in lc_skipped_articles.most_common(25):
            print(f"    {n:5d}  {title}")


if __name__ == "__main__":
    main()
