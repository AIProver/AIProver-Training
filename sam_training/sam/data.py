"""Corpora and splits.

    A  train_{domain}.jsonl           18,757  Mathlib  NL + GOLD LEAN  -> train / val
    C  val_{domain}_unlabelled.jsonl     771  Mizar    NL only         -> TEST

Splits are by uuid hash, not shuffle: a shuffle depends on file order, row count and the
PRNG, and any of those drifting moves problems between splits.

The NL is rendered from the raw fields with ONE wrapper for A and C. The files disagree
(A tags `<informal_statement>`, C tags `<informal_theorem>`); C's tags are what the
baselines and the RL harness prompts contain, so those are the ones the model trains on.
"""

import hashlib
import json
import random
from dataclasses import dataclass

from .config import CONFIG

REQUIRED = ("uuid", "informal_statement", "informal_proof", "formal_proof")


class DataError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class Pair:
    uuid: str
    domain: str
    nl: str
    fl: str = ""              # gold Lean; EMPTY for every test row

    @property
    def labelled(self):
        return bool(self.fl)


def render_nl(statement, proof):
    """The exact text of the test files' `input_nl-thm-proof-pair`, from the raw fields."""
    return (f"<informal_theorem>\n{statement.strip()}\n</informal_theorem>\n\n"
            f"<informal_proof>\n{proof.strip()}\n</informal_proof>")


def uuid_fraction(uuid, salt=CONFIG.split_salt):
    """Stable fraction in [0,1). blake2b, not hash(): hash() is randomised per process."""
    d = hashlib.blake2b(f"{salt}:{uuid}".encode(), digest_size=8).digest()
    return int.from_bytes(d, "big") / (1 << 64)


def split_of(uuid):
    return "val" if uuid_fraction(uuid) < CONFIG.val_frac else "train"


def rows(path):
    """Raw dicts of a jsonl, in file order. Names an unresolved git-LFS pointer."""
    if not path.is_file():
        raise DataError(f"missing corpus file: {path}")
    out = []
    with path.open(encoding="utf-8") as fh:
        for i, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as e:
                if line.startswith("version https://git-lfs"):
                    raise DataError(f"{path} is an UNRESOLVED git-LFS pointer; `git lfs pull`")
                raise DataError(f"{path}:{i}: malformed JSON: {e}") from e
    return out


def load_train(domains=CONFIG.domains, strict=True):
    """Corpus A as Pairs, stable order. Rows missing any required field are skipped."""
    pairs, seen = [], set()
    for domain in domains:
        rs = rows(CONFIG.train_file(domain))
        if strict and len(rs) != CONFIG.expected_gold[domain]:
            raise DataError(f"{domain}: read {len(rs)} rows, expected "
                            f"{CONFIG.expected_gold[domain]}; the corpus on disk is not "
                            "the one this config describes")
        for r in rs:
            if any(not str(r.get(f) or "").strip() for f in REQUIRED):
                continue
            if r["uuid"] in seen:
                raise DataError(f"duplicate uuid {r['uuid']}")
            seen.add(r["uuid"])
            pairs.append(Pair(uuid=r["uuid"], domain=domain,
                              nl=render_nl(r["informal_statement"], r["informal_proof"]),
                              fl=r["formal_proof"].strip()))
    return pairs


def load_mizar(domains=CONFIG.domains, judged_only=False, strict=True):
    """Corpus B as Pairs: Mizar NL with the teacher's COMPILING Lean (DeepSeek-V4-Flash
    distillation; README in the mizar_dir).

    The row's `informal_theorem` IS the rendered NL pair (byte-identical to the unlabelled
    pool's `input_nl-thm-proof-pair`, tags included), so it is used as-is rather than
    re-rendered. The target is `teacher_output.formal_proof`, bare Lean; the teacher's
    chain-of-thought sits in a separate field and is never read.
    ~8% of targets carry no `import` line; left as they are, since they compiled that way.

    judged_only (what the arms train on): read the `_judged` files and keep rows the FormalRx-8B
    judge marked Aligned (`judged` == True). Every such row also compiled, so this is the
    typechecked + judge-verified set: 4,750 rows across the three domains. NOT the same as the
    curated files: those additionally require a chain-of-thought, which is not trained on, so
    intersecting would drop ~1,940 judge-verified rows for no reason.
    Otherwise: the curated `train_<domain>.jsonl` files (6,799 rows: compiled + declares a real
    theorem + non-vacuous + has a CoT), no judge filter.

    A uuid in the TEST set is dropped (one is: Mizar_NumberTheory_057729). The kernel
    degeneracy gate is NOT applied here; the FormalRx judge is the only faithfulness filter.
    """
    test_uuids = {r["uuid"] for d in CONFIG.domains for r in rows(CONFIG.test_file(d))}
    expected = CONFIG.expected_mizar_judged if judged_only else CONFIG.expected_mizar
    pairs, seen, dropped = [], set(), []
    for domain in domains:
        rs = rows(CONFIG.mizar_file(domain, judged=judged_only))
        if judged_only:
            rs = [r for r in rs if r.get("judged") is True]
        if strict and expected.get(domain) is not None and len(rs) != expected[domain]:
            # Distilled data may be regenerated, so a count drift is a WARNING, not a hard stop:
            # data_sha256 in the manifest pins the exact bytes the run actually read.
            print(f"[data] WARNING mizar{'_judged' if judged_only else ''}/{domain}: read "
                  f"{len(rs)} rows, expected {expected[domain]}", flush=True)
        for r in rs:
            nl = str(r.get("informal_theorem") or "").strip()
            fl = str((r.get("teacher_output") or {}).get("formal_proof") or "").strip()
            if not nl or not fl:
                continue
            if r["uuid"] in test_uuids:
                dropped.append(r["uuid"])
                continue
            if r["uuid"] in seen:          # a compiled-attempt file could repeat a uuid; keep the first
                continue
            seen.add(r["uuid"])
            pairs.append(Pair(uuid=r["uuid"], domain=domain, nl=nl, fl=fl))
    if dropped:
        print(f"[data] mizar: dropped {len(dropped)} row(s) whose uuid is in the TEST set: "
              f"{dropped[:5]}", flush=True)
    return pairs


def load_source(source, domains=CONFIG.domains, mizar_judged_only=False, strict=True):
    """'mathlib' (corpus A), 'mizar' (corpus B), or 'both'.
    Asserts the result shares no uuid with the test set, whatever the source."""
    if source == "mathlib":
        pairs = load_train(domains, strict)
    elif source == "mizar":
        pairs = load_mizar(domains, mizar_judged_only, strict)
    elif source == "both":
        pairs = load_train(domains, strict) + load_mizar(domains, mizar_judged_only, strict)
    else:
        raise DataError(f"unknown --train-source {source!r}")
    test_uuids = {r["uuid"] for d in CONFIG.domains for r in rows(CONFIG.test_file(d))}
    leak = {p.uuid for p in pairs} & test_uuids
    if leak:
        raise DataError(f"{len(leak)} training uuid(s) are in the TEST set: {sorted(leak)[:5]}")
    return pairs


def split(pairs):
    """-> {'train': [...], 'val': [...]}. One holdout serves every val metric."""
    out = {"train": [], "val": []}
    for p in pairs:
        out[split_of(p.uuid)].append(p)
    return out


def subsample(pairs, n, seed=0):
    """Deterministic, domain-stratified subset. The corpora are domain-blocked, so a
    prefix would evaluate one domain; round-robin gives every domain equal power."""
    if not n or n >= len(pairs):
        return list(pairs)
    by = {}
    for p in pairs:
        by.setdefault(p.domain, []).append(p)
    rng = random.Random(f"{seed}:subsample")
    for v in by.values():
        rng.shuffle(v)
    doms, out, i = sorted(by), [], 0
    while len(out) < n and any(i < len(by[d]) for d in doms):
        for dom in doms:
            if i < len(by[dom]) and len(out) < n:
                out.append(by[dom][i])
        i += 1
    return out


def test_rows(domain):
    """Raw test rows for one domain: the baseline scorer needs every original column."""
    rs = rows(CONFIG.test_file(domain))
    if len(rs) != CONFIG.expected_test[domain]:
        raise DataError(f"{domain}: read {len(rs)} test rows, expected "
                        f"{CONFIG.expected_test[domain]}")
    return rs


def load_test(domains=CONFIG.domains):
    """Corpus C as Pairs (no gold Lean), file order within domain."""
    out = []
    for domain in domains:
        for r in test_rows(domain):
            out.append(Pair(uuid=r["uuid"], domain=domain,
                            nl=render_nl(r["informal_statement"], r["informal_proof"])))
    return out
