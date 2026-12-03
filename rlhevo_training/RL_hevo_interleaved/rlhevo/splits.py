#!/usr/bin/env python3
"""Cut the uuid splits ONCE, then freeze them.

18,757 labelled LoCoLib rows, partitioned into disjoint uuid lists written to
`<run_root>/splits/`. Written once by `init`; `build()` refuses to overwrite.

THE ONE THAT MATTERS: `harness_dev` DISJOINT FROM `rl_train`
    The evolution phase scores a harness under the CURRENT policy. If that policy was just
    trained on the same problems, the score measures harness x memorisation -- and the
    memorisation term grows every epoch, so the harness fitness curve would climb across
    epochs with no harness change at all, and the interleaving would report a result that is
    entirely an artefact of its own schedule.

    Disjointness is therefore not hygiene, it is what makes `fitness(phi_e) > fitness(phi_e-1)`
    a statement about phi. It is asserted after construction rather than assumed from it.

WHY STRATIFY BY DOMAIN
    The three domains are wildly unequal (10,151 / 5,911 / 2,695) and are not equally hard.
    An unstratified 500-problem `joint_dev` drawn from that pool is ~54% algebraic structures
    by chance, so the gate would mostly measure one domain, and the epoch-to-epoch variation
    in its composition would be indistinguishable from a real effect.

WHY THE EXCLUSIONS ARE FATAL RATHER THAN BEST-EFFORT
    `paths.excluded_uuids` lists problems that leaked into other training data (the MoME
    holdout). A missing exclusion file means training on held-out problems and never finding
    out, so `config.check_paths` refuses to start rather than skipping it.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

from .config import Config, ConfigError

# runner.py's contract, and harness_evolution's. Named once.
ID = "uuid"
MANIFEST = "splits.json"

# The order splits are filled. `rl_train` is LAST and takes the remainder: the two evaluation
# pools are what the loop's conclusions rest on, so they get their exact size and the training
# pool absorbs whatever rounding leaves over.
FILL_ORDER = ("locolib_test", "joint_dev", "harness_dev")
TRAIN_SPLIT = "rl_train"


@dataclass(frozen=True)
class SplitSet:
    """The cut, in memory. `by_name[split] -> [uuid]`, disjoint by construction and by test."""

    by_name: dict[str, list[str]]
    domain_of: dict[str, str]
    fingerprint: str

    def __getitem__(self, name: str) -> list[str]:
        if name not in self.by_name:
            raise KeyError(f"no split {name!r}; have {sorted(self.by_name)}")
        return self.by_name[name]

    @property
    def names(self) -> list[str]:
        return sorted(self.by_name)

    def counts(self) -> dict[str, int]:
        return {k: len(v) for k, v in sorted(self.by_name.items())}


# ===========================================================================
# READING THE CORPUS
# ===========================================================================
def _domain_files(cfg: Config) -> dict[str, Path]:
    """The labelled files, keyed by the domain name harness evolution uses.

    Taken from `evolution.task_set.domains` when present so both levers agree on what a domain
    is; otherwise the three known labelled files.
    """
    named = (cfg.evolution.task_set or {}).get("domains")
    if named:
        return {str(d): cfg.paths.dataset_dir / str(f) for d, f in named.items()}
    return {
        "algebraic_structures": cfg.paths.dataset_dir / "train_algebraic_structures.jsonl",
        "foundations_logic": cfg.paths.dataset_dir / "train_foundations_logic.jsonl",
        "number_theory": cfg.paths.dataset_dir / "train_number_theory.jsonl",
    }


def _usable(row: dict) -> bool:
    """Can this row serve as an instance at all?

    The same three conditions `hevo/dataset.py` filters on, and for the same reason: a row
    with no informal proof is not this task (the task is to formalize a theorem AND its
    proof), and a row with no gold cannot be semantically graded, which would cap a perfectly
    faithful answer at the `compiles` rung. Filtered BEFORE sampling so a split that cannot be
    filled fails loudly instead of coming back short.
    """
    return bool(row.get(ID)
                and (row.get("informal_statement") or "").strip()
                and (row.get("informal_proof") or "").strip()
                and ((row.get("output_lean-thm-proof-pair") or "").strip()
                     or (row.get("formal_proof") or "").strip()))


def _read_uuids_by_domain(cfg: Config) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for domain, path in sorted(_domain_files(cfg).items()):
        if not path.is_file():
            raise ConfigError(f"splits: missing labelled file for domain {domain!r}: {path}")
        ids = []
        with path.open() as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if _usable(row):
                    ids.append(str(row[ID]))
        out[domain] = ids
    return out


def _excluded(cfg: Config) -> set[str]:
    """uuids that must never enter any split this loop trains or evaluates on.

    THE FIRST WHITESPACE-SEPARATED FIELD, not the whole line. These files are written by hand
    and by other tools, and the ones in this repo are not uniform: the MoME holdout is
    `uuid<TAB>domain<TAB>subset` with a `#` comment header. Reading whole lines matched
    nothing and silently excluded nothing -- which is not a degraded exclusion, it is no
    exclusion at all, and the only symptom would have been a validation number that was
    quietly too good.

    `_check_exclusions_matched` is the guard that makes a repeat of that loud.
    """
    out: set[str] = set()
    for p in cfg.paths.excluded_uuids:
        for line in p.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            out.add(line.split()[0])
    return out


def _check_exclusions_matched(excluded: set[str], corpus: set[str],
                              sources: tuple[Path, ...]) -> None:
    """An exclusion list that matches NOTHING is a parsing failure, not a coincidence.

    These lists name problems that leaked into other training data, so they are drawn FROM
    this corpus by construction; a zero-overlap result means the file was read wrong (a
    different column, a different id scheme, a stale path). Failing here costs a second.
    Not failing costs a run whose held-out numbers are contaminated in a way no later check
    looks for.
    """
    if not excluded:
        return
    hit = len(excluded & corpus)
    if hit == 0:
        raise ConfigError(
            f"none of the {len(excluded)} excluded uuid(s) from {[str(s) for s in sources]} "
            f"appear in the labelled corpus. These lists name problems that leaked FROM this "
            f"corpus, so zero overlap means the file was parsed wrong -- and the exclusion "
            f"silently did nothing. Check the file's column layout.")
    if hit < len(excluded):
        print(f"[splits] {hit}/{len(excluded)} excluded uuid(s) were present in the corpus "
              f"and have been removed; the rest are not in it", flush=True)


# ===========================================================================
# THE CUT
# ===========================================================================
def cut(cfg: Config) -> SplitSet:
    """Partition the labelled corpus. Pure: no filesystem writes, so it is testable.

    Sampling is seeded PER DOMAIN (`f"{seed}:{domain}"`), the same convention harness
    evolution uses, so adding or reordering a domain does not reshuffle the ones that did not
    change.
    """
    by_domain = _read_uuids_by_domain(cfg)
    excluded = _excluded(cfg)
    _check_exclusions_matched(excluded, {u for ids in by_domain.values() for u in ids},
                              cfg.paths.excluded_uuids)
    domain_of: dict[str, str] = {}
    pools: dict[str, list[str]] = {}
    for domain, ids in by_domain.items():
        kept = [u for u in ids if u not in excluded]
        rng = random.Random(f"{cfg.splits.seed}:{domain}")
        rng.shuffle(kept)
        pools[domain] = kept
        for u in kept:
            domain_of[u] = domain

    total = sum(len(v) for v in pools.values())
    wanted = {k: v for k, v in cfg.splits.sizes.items()}
    if sum(wanted.values()) >= total:
        raise ConfigError(f"splits: asked for {sum(wanted.values())} evaluation problems out "
                          f"of {total} usable rows, leaving nothing for {TRAIN_SPLIT}")

    # Stratified draw: each split takes a share of every domain proportional to that domain's
    # share of the corpus, with the remainder handed to the largest domains so the sizes come
    # out exact rather than off by one or two.
    by_name: dict[str, list[str]] = {}
    cursor = {d: 0 for d in pools}
    for name in FILL_ORDER:
        if name not in wanted:
            continue
        take = _allocate(wanted[name], {d: len(v) for d, v in pools.items()})
        chosen: list[str] = []
        for domain, n in sorted(take.items()):
            start = cursor[domain]
            if start + n > len(pools[domain]):
                raise ConfigError(
                    f"splits: domain {domain!r} has {len(pools[domain]) - start} rows left "
                    f"but split {name!r} needs {n}. Reduce splits.sizes.")
            chosen.extend(pools[domain][start:start + n])
            cursor[domain] = start + n
        by_name[name] = sorted(chosen)

    by_name[TRAIN_SPLIT] = sorted(u for d, ids in pools.items() for u in ids[cursor[d]:])

    _assert_disjoint(by_name)
    return SplitSet(by_name=by_name, domain_of=domain_of,
                    fingerprint=fingerprint_of(by_name))


def _allocate(n: int, sizes: dict[str, int]) -> dict[str, int]:
    """Split `n` across domains proportionally to `sizes`, exactly. Largest remainder."""
    total = sum(sizes.values())
    exact = {d: n * s / total for d, s in sizes.items()}
    out = {d: int(v) for d, v in exact.items()}
    short = n - sum(out.values())
    for d, _ in sorted(exact.items(), key=lambda kv: (-(kv[1] - int(kv[1])), kv[0]))[:short]:
        out[d] += 1
    return out


def _assert_disjoint(by_name: dict[str, list[str]]) -> None:
    """The property the whole file exists for. Asserted, never assumed."""
    seen: dict[str, str] = {}
    for name, ids in sorted(by_name.items()):
        if len(set(ids)) != len(ids):
            dupes = sorted({u for u in ids if ids.count(u) > 1})[:5]
            raise ConfigError(f"split {name!r} contains duplicate uuids: {dupes}")
        for u in ids:
            if u in seen:
                raise ConfigError(
                    f"uuid {u!r} is in BOTH {seen[u]!r} and {name!r}. Overlap between "
                    f"rl_train and harness_dev makes the harness fitness curve rise with no "
                    f"harness change; see DESIGN.md §5.")
            seen[u] = name


def fingerprint_of(by_name: dict[str, list[str]]) -> str:
    import hashlib
    h = hashlib.sha256()
    for name in sorted(by_name):
        h.update(name.encode())
        h.update(b"\0")
        for u in sorted(by_name[name]):
            h.update(u.encode())
            h.update(b"\n")
    return h.hexdigest()[:16]


# ===========================================================================
# ON DISK
# ===========================================================================
def build(cfg: Config, *, force: bool = False) -> SplitSet:
    """Cut and write. Refuses to overwrite: a re-cut invalidates every number in the run."""
    d = cfg.splits_dir()
    manifest = d / MANIFEST
    if manifest.is_file() and not force:
        raise ConfigError(
            f"{manifest} already exists and the splits are frozen by design. Re-running "
            f"`init` is safe and will not touch them; to cut different splits, start a new "
            f"run root.")
    s = cut(cfg)
    d.mkdir(parents=True, exist_ok=True)
    for name, ids in sorted(s.by_name.items()):
        (d / f"{name}.uuids.txt").write_text("\n".join(ids) + "\n")
    manifest.write_text(json.dumps({
        "fingerprint": s.fingerprint,
        "seed": cfg.splits.seed,
        "stratify_by": cfg.splits.stratify_by,
        "counts": s.counts(),
        "by_domain": {name: _domain_counts(ids, s.domain_of)
                      for name, ids in sorted(s.by_name.items())},
        "excluded_from": [str(p) for p in cfg.paths.excluded_uuids],
    }, indent=2) + "\n")
    return s


def load(cfg: Config) -> SplitSet:
    """Read the splits back, and re-assert disjointness and the fingerprint.

    Re-checked on load rather than trusted: these are plain text files in a run root that a
    mutator session has bash access to, and an overlap introduced after the fact would not
    show up as an error anywhere else.
    """
    d = cfg.splits_dir()
    manifest = d / MANIFEST
    if not manifest.is_file():
        raise ConfigError(f"no splits at {d}; run `interleave.py init` first")
    meta = json.loads(manifest.read_text())
    by_name = {}
    for p in sorted(d.glob("*.uuids.txt")):
        by_name[p.name[:-len(".uuids.txt")]] = [u for u in p.read_text().split() if u]
    _assert_disjoint(by_name)
    fp = fingerprint_of(by_name)
    if meta.get("fingerprint") and meta["fingerprint"] != fp:
        raise ConfigError(
            f"splits fingerprint drift: files hash to {fp}, manifest says "
            f"{meta['fingerprint']}. The splits have been MODIFIED since they were cut, so "
            f"every number in this run is measuring something else.")
    return SplitSet(by_name=by_name, domain_of=_rebuild_domains(cfg, by_name),
                    fingerprint=fp)


def _rebuild_domains(cfg: Config, by_name: dict[str, list[str]]) -> dict[str, str]:
    """`uuid -> domain`, rebuilt from the LABELLED FILES rather than from the split files.

    The split files hold uuids and nothing else, and the manifest holds per-domain COUNTS,
    not the map -- so neither can answer "which domain is this uuid". The labelled corpus
    can, and it is the same source `cut` stratified from, so the two cannot disagree.

    This used to be a no-op loop over the manifest's counts with a comment promising the map
    was "rebuilt below on demand". Nothing rebuilt it, so `load().domain_of` was ALWAYS empty
    and every consumer silently got the un-domained answer: `_domain_counts` reported one
    `unknown` bucket, and the RL sampler fell back to an unstratified draw.

    A corpus that cannot be read is not fatal here -- `load` is used by `verify` and by the
    viz on hosts that may not have the dataset -- so it degrades to an empty map, and the
    callers that care say so.
    """
    try:
        by_domain = _read_uuids_by_domain(cfg)
    except Exception:                                           # noqa: BLE001
        return {}
    wanted = {u for ids in by_name.values() for u in ids}
    return {u: domain for domain, ids in by_domain.items() for u in ids if u in wanted}


def _domain_counts(ids: list[str], domain_of: dict[str, str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for u in ids:
        d = domain_of.get(u, "unknown")
        out[d] = out.get(d, 0) + 1
    return dict(sorted(out.items()))
