#!/usr/bin/env python3
"""Build and verify the frozen evaluation task set.

300 problems: `task_set.per_domain` (100) from each of the three labelled LoCoLib training
files. Written once, then never rebuilt.

WHY FROZEN IS A CORRECTNESS REQUIREMENT, NOT A CONVENIENCE
    The accept rule is `fitness(child) > best fitness anywhere in memory`, and the memory
    spans every round. If the task set changed, that inequality would compare two numbers
    measured on different problems -- which is not a comparison, and would let a child be
    accepted for having drawn easier problems. So `build()` refuses to overwrite an existing
    set, and the loop checks the set's digest against the memory's snapshot before every
    evaluation.

TWO GUARANTEES, ASSERTED RATHER THAN ASSUMED
    1. TAG NORMALISATION. Training rows wrap the statement in `<informal_statement>`; the
       harness prompt and the deployment corpus (devset771) use `<informal_theorem>`. Rows are
       rebuilt from `informal_statement` / `informal_proof` into the deployment layout, so the
       harness is never evolved against a format it will not be measured on. Rebuilt from the
       component fields rather than string-replacing tags in the combined field, so a
       malformed row fails HERE instead of reaching the agent as a truncated prompt.
    2. LEAKAGE BOUNDARY. Labelled rows carry ground-truth Lean. `runner.prepare()` writes
       exactly ONE field into the container (`input_nl-thm-proof-pair` -> `problem.txt`), so
       the reference rides in `reference_lean` where only the semantic grader reads it.
       `verify()` re-asserts this on the built file rather than trusting the construction.
"""
from __future__ import annotations

import random
from pathlib import Path

from .config import Config
from .io_utils import HevoError, read_jsonl, sha256_text, write_json, write_jsonl

# The field names are runner.py's contract, not ours. Named here once so a change upstream
# breaks in one place.
ID = "uuid"
COLUMN = "input_nl-thm-proof-pair"          # the ONLY field that reaches the container
GOLD_FIELDS = ("output_lean-thm-proof-pair", "formal_proof")

SET_NAME = "eval_set.jsonl"
META_NAME = "eval_set.meta.json"
GOLD_NAME = "gold.jsonl"


def task_set_dir(cfg: Config) -> Path:
    return cfg.paths.memory_root / "task_set"


def task_set_path(cfg: Config) -> Path:
    return task_set_dir(cfg) / SET_NAME


def meta_path(cfg: Config) -> Path:
    return task_set_dir(cfg) / META_NAME


def gold_path(cfg: Config) -> Path:
    """The ground truth, OUTSIDE the memory root.

    The mutator's session is given the memory root as its working directory and its only
    `--add-dir`; the gold is deliberately not in it. That does not make it unreachable -- the
    session has Bash -- but it means reading it is a deliberate act, and `mutator.py` flags a
    transcript that mentions this path.

    Why it matters more than it looks: a leak does not need reference TEXT, which the
    120-character diff scan would catch. A 300-entry table of Mathlib lemma names keyed by
    problem contains no long run of any reference and no banned literal, and would take the
    harness most of the way to fitness 1.0. Keeping the gold out of the mutator's reach is the
    only structural defence; the scan is a backstop.
    """
    return cfg.paths.gold_root / GOLD_NAME


# ===========================================================================
# NORMALISATION
# ===========================================================================
def normalise(row: dict) -> str:
    """Rebuild a training row's NL pair into the deployment tag layout."""
    stmt = (row.get("informal_statement") or "").strip()
    proof = (row.get("informal_proof") or "").strip()
    if not stmt:
        raise HevoError(f"{row.get(ID)!r}: no `informal_statement`; cannot build a prompt")
    if not proof:
        raise HevoError(f"{row.get(ID)!r}: no `informal_proof`; the task is to formalize a "
                        f"theorem AND its proof, so a row without one is unusable")
    return (f"<informal_theorem>\n{stmt}\n</informal_theorem>\n\n"
            f"<informal_proof>\n{proof}\n</informal_proof>")


def gold_of(row: dict) -> str:
    for f in GOLD_FIELDS:
        v = (row.get(f) or "").strip()
        if v:
            return v
    return ""


def _row_out(row: dict, domain: str, source_file: str) -> dict:
    """One problem, as the container and the runner see it. NO GOLD -- see `gold_path()`."""
    return {
        ID: row[ID],
        COLUMN: normalise(row),
        "domain": domain,
        "source_file": source_file,
        # `runner.combine()` reads `source_name` and `domain` by these exact names; a rename
        # would make the per-domain breakdown null for all 300 rows and the report would still
        # look plausible.
        "source_name": row.get("source_name"),
        "source_subset": row.get("source_subset"),
        "raw_source_path": row.get("raw_source_path"),
    }


def _gold_row(row: dict, domain: str) -> dict:
    """One row of the gold file: what the semantic grader needs, and nothing else.

    `grade_semantic_equivalence.load_gold()` reads exactly `uuid` and `reference_lean`.
    """
    return {ID: row[ID], "reference_lean": gold_of(row), "domain": domain}


def _uuid_pool(cfg: Config) -> set[str] | None:
    """`task_set.uuid_pool` -> the uuids the set may be drawn from, or None for "the corpus".

    WHY THIS EXISTS. Standalone, the frozen 300 are sampled from the whole labelled corpus and
    that is correct: the model is frozen, so it has seen none of them in training and every
    problem is equally fair game.

    Under `RL_hevo_interleaved` the model is NOT frozen across epochs -- it is being trained on
    this same corpus. A harness scored on problems the policy was just trained on measures
    harness x memorisation, and the memorisation term grows every epoch, so the fitness curve
    would climb with no harness change at all. Pointing this at a held-out split is what keeps
    a fitness comparison a statement about the harness.

    An empty or unreadable pool is fatal in `config.py` rather than a silent fallback to the
    whole corpus, because the fallback is precisely the failure being prevented.
    """
    if cfg.task_set.uuid_pool is None:
        return None
    ids = {ln.strip() for ln in cfg.task_set.uuid_pool.read_text().splitlines()}
    ids.discard("")
    if not ids:
        raise HevoError(f"task set: `task_set.uuid_pool` {cfg.task_set.uuid_pool} is empty")
    return ids


# ===========================================================================
# BUILD
# ===========================================================================
def build(cfg: Config, *, force: bool = False) -> dict:
    """Sample the task set and write it. Returns the metadata dict.

    Sampling is seeded PER DOMAIN (`f"{seed}:{domain}"`) rather than once globally, so adding
    or reordering a domain in the config does not reshuffle the domains that did not change.
    """
    out = task_set_path(cfg)
    if out.is_file() and not force:
        raise HevoError(f"{out} already exists and the task set is frozen by design. "
                        f"Re-running `init` is safe and will not touch it; to build a "
                        f"different set, start a new memory root.")

    rows: list[dict] = []
    golds: list[dict] = []
    per_domain_counts: dict[str, int] = {}
    allowed = _uuid_pool(cfg)

    for domain, fname in sorted(cfg.task_set.domains.items()):
        src = cfg.paths.dataset_dir / fname
        if not src.is_file():
            raise HevoError(f"task set: missing labelled file for domain {domain!r}: {src}")
        pool = read_jsonl(src)
        per = cfg.task_set.count(domain)

        # Only rows that can serve as an instance at all. Filtered BEFORE sampling, so a
        # domain short on usable rows fails loudly instead of yielding a set of 97.
        usable = [r for r in pool
                  if r.get(ID)
                  and (r.get("informal_statement") or "").strip()
                  and (r.get("informal_proof") or "").strip()
                  and gold_of(r)]
        if allowed is not None:
            usable = [r for r in usable if r[ID] in allowed]
        dropped = len(pool) - len(usable)
        if len(usable) < per:
            why = f"{dropped} dropped for missing NL or gold"
            if allowed is not None:
                why += f"; restricted to the {len(allowed)} uuid(s) in " \
                       f"{cfg.task_set.uuid_pool}"
            raise HevoError(f"task set: domain {domain!r} has {len(usable)} usable rows in "
                            f"{src.name} ({why}), need {per}")

        rng = random.Random(f"{cfg.task_set.seed}:{domain}")
        for r in rng.sample(usable, per):
            rows.append(_row_out(r, domain, fname))
            golds.append(_gold_row(r, domain))
        per_domain_counts[domain] = per
        print(f"[dataset] {domain:24s} {per:4d} sampled from {len(usable)} usable "
              f"({dropped} unusable) in {src.name}")

    # A uuid collides -> two problems share a workspace directory in runner.py and one
    # silently overwrites the other. Checked across domains, not only within one.
    ids = [r[ID] for r in rows]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise HevoError(f"task set: duplicate uuid(s) across domains: {dupes[:5]}")
    bad = [i for i in ids if "/" in i or i.startswith(".")]
    if bad:
        raise HevoError(f"task set: uuid unusable as a directory name: {bad[:5]}")

    write_jsonl(out, rows)
    write_jsonl(gold_path(cfg), golds)
    # Read-only, as a speed bump and a signal of intent. Not a security control -- same owner.
    try:
        gold_path(cfg).chmod(0o400)
    except OSError:
        pass

    meta = {
        "n": len(rows),
        "per_domain": per_domain_counts,
        "seed": cfg.task_set.seed,
        "rollouts_per_problem": cfg.task_set.rollouts_per_problem,
        "task_set_fingerprint": cfg.task_set_fingerprint,
        # The identity of the SET, independent of field ordering or formatting: if this digest
        # changes, every fitness in the memory is measuring something else.
        "uuid_digest": uuid_digest(rows),
        "source_files": {d: str(cfg.paths.dataset_dir / f)
                         for d, f in sorted(cfg.task_set.domains.items())},
        "column": COLUMN,
        "id_field": ID,
        # What the sample was drawn FROM, so a set can be traced back to its pool. The
        # fingerprint covers the pool's CONTENTS (config.TaskSet.fingerprint_payload); this is
        # for a human reading the metadata.
        "uuid_pool": (str(cfg.task_set.uuid_pool) if cfg.task_set.uuid_pool else None),
        "gold_file": str(gold_path(cfg)),
        "gold_digest": sha256_text("\n".join(f"{g[ID]}:{sha256_text(g['reference_lean'])}"
                                            for g in sorted(golds, key=lambda g: g[ID]))),
    }
    write_json(meta_path(cfg), meta)
    print(f"[dataset] wrote {out}  n={len(rows)}  uuid_digest={meta['uuid_digest']}")
    return meta


def uuid_digest(rows: list[dict]) -> str:
    """Identity of the set: the SORTED uuids, so file order cannot change it."""
    return sha256_text("\n".join(sorted(r[ID] for r in rows)))


# ===========================================================================
# VERIFY
# ===========================================================================
def verify(cfg: Config, *, verbose: bool = True) -> dict:
    """Re-assert every property the set is supposed to have. Raises on any violation.

    Run by `init`, and again before every evaluation: the mutator has Bash access and the set
    is the one artefact whose modification would invalidate the whole memory at once.
    """
    path = task_set_path(cfg)
    rows = read_jsonl(path)
    gold = {g[ID]: (g.get("reference_lean") or "")
            for g in read_jsonl(gold_path(cfg), missing_ok=True)}
    if not gold:
        raise HevoError(f"the gold file {gold_path(cfg)} is missing or empty. Semantic "
                        f"grading is impossible without it and every instance would be "
                        f"scored as not-equivalent.")
    meta = {}
    if meta_path(cfg).is_file():
        import json
        meta = json.loads(meta_path(cfg).read_text())

    problems: list[str] = []
    by_domain: dict[str, int] = {}
    for r in rows:
        uid = r.get(ID) or "<no-uuid>"
        by_domain[r.get("domain") or "unknown"] = by_domain.get(r.get("domain") or "unknown", 0) + 1
        text = r.get(COLUMN) or ""

        if not text.strip():
            problems.append(f"{uid}: empty {COLUMN!r} -- the agent would get a blank task")
        if "<informal_theorem>" not in text or "<informal_proof>" not in text:
            problems.append(f"{uid}: wrong tag layout (needs <informal_theorem> and "
                            f"<informal_proof>)")
        if "<informal_statement>" in text:
            problems.append(f"{uid}: training-only tag <informal_statement> survived "
                            f"normalisation")

        if r.get("reference_lean"):
            # The gold must not be in the file the mutator can read, and must not be in the
            # file `runner.prepare()` reads either.
            problems.append(f"{uid}: reference_lean is present in the PROBLEM file; it belongs "
                            f"only in {gold_path(cfg)}")
        ref = (gold.get(uid) or "").strip()
        if not ref:
            # A missing gold silently removes the problem from the semantic denominator, and
            # the ladder would then cap a perfectly faithful answer at `compiles`.
            # Fatal, not a warning.
            problems.append(f"{uid}: no gold reference -- semantic grading is impossible for "
                            f"this instance and its fitness would be wrong")
        else:
            # Sample three windows rather than one: a reference pasted into the middle of a
            # long prompt is exactly the leak a head-only probe misses.
            n = len(ref)
            for start in (0, max(0, n // 2 - 60), max(0, n - 120)):
                probe = ref[start:start + 120].strip()
                if len(probe) > 40 and probe in text:
                    problems.append(f"{uid}: REFERENCE LEAKED into the problem text")
                    break
        if "import Mathlib" in text and ":=" in text:
            problems.append(f"{uid}: problem text contains Lean source")

    if len(rows) != cfg.task_set.size:
        problems.append(f"set has {len(rows)} rows, config says {cfg.task_set.size} "
                        f"({ {d: cfg.task_set.count(d) for d in cfg.task_set.domains} })")
    for domain in cfg.task_set.domains:
        if by_domain.get(domain, 0) != cfg.task_set.count(domain):
            problems.append(f"domain {domain!r}: {by_domain.get(domain, 0)} rows, expected "
                            f"{cfg.task_set.count(domain)} -- domain balance is forced so a "
                            f"harness cannot win by helping only one domain")

    digest = uuid_digest(rows) if rows else ""
    if meta.get("uuid_digest") and meta["uuid_digest"] != digest:
        problems.append(f"uuid_digest drift: set is {digest}, meta says "
                        f"{meta['uuid_digest']} -- the task set has been MODIFIED since it "
                        f"was built, so every fitness in this memory is incomparable")
    if meta.get("task_set_fingerprint") and \
            meta["task_set_fingerprint"] != cfg.task_set_fingerprint:
        problems.append(f"task_set config fingerprint drift: memory was built with "
                        f"{meta['task_set_fingerprint']}, config is now "
                        f"{cfg.task_set_fingerprint}")

    if problems:
        head = "\n  ".join(problems[:20])
        more = f"\n  ... and {len(problems) - 20} more" if len(problems) > 20 else ""
        raise HevoError(f"task set {path} failed verification ({len(problems)} problem(s)):"
                        f"\n  {head}{more}")

    if verbose:
        print(f"[dataset] verified {len(rows)} problems {dict(sorted(by_domain.items()))} "
              f"digest={digest}")
    return {"n": len(rows), "by_domain": by_domain, "uuid_digest": digest}


def load(cfg: Config) -> list[dict]:
    return read_jsonl(task_set_path(cfg))


def gold_by_uuid(cfg: Config) -> dict[str, str]:
    """uuid -> gold Lean. For the semantic pass and for anti-leak scanning ONLY."""
    return {r[ID]: (r.get("reference_lean") or "")
            for r in read_jsonl(gold_path(cfg), missing_ok=True)}
