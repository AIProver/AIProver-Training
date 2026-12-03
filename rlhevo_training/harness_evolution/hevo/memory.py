#!/usr/bin/env python3
"""The memory: a directory tree whose SHAPE is the genealogy.

    <memory_root>/
      d00_r00/                            depth 0, created in round 0 -- the seed
        harness.py  STATUS.txt  node.json  fitness.json  parent.diff  mutation.json
        eval/{eval.jsonl,eval_summary.json,eval_report.md,raw_rollouts.jsonl,trajectories/}
        d01_r01/                          a CHILD lives inside its PARENT
          ...
          d02_r04/                        a grandchild

A node's parent is the directory containing it; its depth and round are in its own name. That
is the whole point of the layout: `ls -R` and `cat */STATUS.txt` are a complete, human-legible
view of the search, with no index to trust.

The name carries depth and round but NOT the mechanism slug -- see `node_dir_name()` for why
that matters, and read `STATUS.txt` or `MEMORY_TREE.txt` for the mechanism.

TWO THINGS THAT ARE NOT OBVIOUS FROM THE LAYOUT

  1. `memory_index.json` is a CACHE, not the truth. The tree is authoritative and the index
     is rebuilt from it (`scan()`) on every command. A stale or hand-edited index therefore
     cannot change a selection or an accept decision -- it exists so that "find the node named
     X" and "render the tree" do not each re-walk a 15-deep directory tree, and so that the
     mutator has one machine-readable file to read instead of globbing.

  2. A NODE IS IMMUTABLE ONCE DECIDED. The mutator runs with Bash and full filesystem access,
     and it is judged against numbers stored in this same tree. `integrity_snapshot()` /
     `verify_integrity()` hash every decided node's harness, diff, status, fitness and
     evaluation, and the loop re-checks them before every mutation and every evaluation. If a
     past node changed, the run halts: continuing would mean selecting and comparing against
     evidence that is no longer what produced it.
"""
from __future__ import annotations

import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from .config import Config
from .io_utils import (HevoError, read_json, sha256_file, slugify, write_json, write_text)

# ---- status values -------------------------------------------------------
# ACCEPT / REJECT are the two the specification asks for. The other three exist because a
# round can end without producing a comparable number, and pretending otherwise is how a
# failed round becomes a fitness of 0.0 that then blocks nothing and teaches nothing.
ACCEPT = "ACCEPT"       # evaluated, beat the best fitness in memory. SELECTABLE as a parent.
REJECT = "REJECT"       # evaluated, did not beat it. Kept as evidence; never selectable.
INVALID = "INVALID"     # ran, but the measurement failed its gates. No comparable fitness.
FAILED = "FAILED"       # never produced an evaluable harness (mutation or validation failed).
PENDING = "PENDING"     # in flight; the round state machine owns it.

DECIDED = (ACCEPT, REJECT, INVALID, FAILED)
SCORED = (ACCEPT, REJECT)               # the only statuses that carry a comparable fitness

NODE_DIR_RE = re.compile(r"^d(\d{2,3})_r(\d{2,3})$")

# File names inside a node. One place, so a rename is one edit.
HARNESS = "harness.py"
STATUS = "STATUS.txt"
NODE = "node.json"
FITNESS = "fitness.json"
DIFF = "parent.diff"
MUTATION = "mutation.json"
MUTATOR_DIR = "mutator"
EVAL_DIR = "eval"
EVAL_JSONL = "eval.jsonl"
EVAL_SUMMARY = "eval_summary.json"
EVAL_REPORT = "eval_report.md"
RAW_ROLLOUTS = "raw_rollouts.jsonl"

INDEX = "memory_index.json"
TREE_TXT = "MEMORY_TREE.txt"
LOG_JSONL = "evolution_log.jsonl"
LOG_MD = "evolution_log.md"
CONFIG_SNAPSHOT = "config.snapshot.json"
ROUNDS_DIR = "rounds"

# Slug length is bounded wherever a slug is used as a filename component. Node directories no
# longer carry one (see node_dir_name), so a depth-15 chain is ~15 * 8 = 120 characters of
# relative path -- nowhere near PATH_MAX.
SLUG_MAX = 40


# ===========================================================================
# NODE
# ===========================================================================
@dataclass
class Node:
    """One candidate harness and everything known about it."""
    name: str                       # directory name, e.g. "d01_r03"
    path: Path                      # absolute
    root: Path                      # the memory root, for relative rendering
    depth: int
    round: int
    parent_name: str | None
    status: str
    fitness: float | None
    children: list["Node"] = field(default_factory=list)
    meta: dict = field(default_factory=dict)       # node.json contents

    # ---- artefact paths ----
    @property
    def harness_path(self) -> Path: return self.path / HARNESS
    @property
    def status_path(self) -> Path: return self.path / STATUS
    @property
    def node_path(self) -> Path: return self.path / NODE
    @property
    def fitness_path(self) -> Path: return self.path / FITNESS
    @property
    def diff_path(self) -> Path: return self.path / DIFF
    @property
    def mutation_path(self) -> Path: return self.path / MUTATION
    @property
    def mutator_dir(self) -> Path: return self.path / MUTATOR_DIR
    @property
    def eval_dir(self) -> Path: return self.path / EVAL_DIR
    @property
    def eval_jsonl(self) -> Path: return self.eval_dir / EVAL_JSONL
    @property
    def eval_summary(self) -> Path: return self.eval_dir / EVAL_SUMMARY
    @property
    def eval_report(self) -> Path: return self.eval_dir / EVAL_REPORT
    @property
    def raw_rollouts(self) -> Path: return self.eval_dir / RAW_ROLLOUTS

    @property
    def rel(self) -> str:
        return str(self.path.relative_to(self.root))

    @property
    def is_seed(self) -> bool:
        return self.parent_name is None

    @property
    def selectable(self) -> bool:
        return self.status == ACCEPT and self.fitness is not None

    @property
    def harness_sha(self) -> str:
        return sha256_file(self.harness_path)

    def descendants(self) -> list["Node"]:
        out: list[Node] = []
        for c in self.children:
            out.append(c)
            out.extend(c.descendants())
        return out

    def mutation(self) -> dict:
        return read_json(self.mutation_path, {}) or {}

    def summary(self) -> dict:
        return read_json(self.eval_summary, {}) or {}

    def __repr__(self) -> str:      # noqa: D105
        f = "  n/a " if self.fitness is None else f"{self.fitness:.4f}"
        return f"<Node {self.name} d={self.depth} {self.status} f={f}>"


# ===========================================================================
# TREE
# ===========================================================================
@dataclass
class Memory:
    root: Path
    seed: Node | None
    nodes: dict[str, Node]          # name -> Node, every node in the tree

    # ---- queries ---------------------------------------------------------
    def get(self, name: str) -> Node:
        if name not in self.nodes:
            raise HevoError(f"no node named {name!r} in {self.root}. Known: "
                            f"{sorted(self.nodes)[:10]}")
        return self.nodes[name]

    def all(self) -> list[Node]:
        """Every node, ordered by (round, depth, name) -- chronological, so a listing reads
        like the history of the run rather than like a directory walk."""
        return sorted(self.nodes.values(), key=lambda n: (n.round, n.depth, n.name))

    def scored(self) -> list[Node]:
        return [n for n in self.all() if n.status in SCORED and n.fitness is not None]

    def accepted(self) -> list[Node]:
        return [n for n in self.all() if n.selectable]

    def best_fitness(self) -> float | None:
        """The bar a child must beat: the best fitness ANYWHERE in memory.

        Over SCORED nodes only. INVALID and FAILED nodes carry no comparable number -- a
        failed round must not be able to raise or lower the bar. (In practice the maximum is
        always an ACCEPT node, since a REJECT is by definition one that did not beat the bar;
        taking the max over both is simply the definition that cannot be wrong.)
        """
        vals = [n.fitness for n in self.scored() if n.fitness is not None]
        return max(vals) if vals else None

    def best_node(self) -> Node | None:
        s = self.scored()
        return max(s, key=lambda n: (n.fitness or 0.0, -n.depth, n.name)) if s else None

    def children_count(self, node: Node) -> int:
        """The MCTS visit count: children ever generated, of any status.

        Counting rejected and failed children too is what makes an exhausted branch decay on
        its own -- see DESIGN.md §6.
        """
        return len(node.children)

    def max_round(self) -> int:
        return max((n.round for n in self.nodes.values()), default=-1)

    def depth_of(self, name: str) -> int:
        return self.get(name).depth

    # ---- paths -----------------------------------------------------------
    @property
    def index_path(self) -> Path: return self.root / INDEX
    @property
    def tree_path(self) -> Path: return self.root / TREE_TXT
    @property
    def log_jsonl(self) -> Path: return self.root / LOG_JSONL
    @property
    def log_md(self) -> Path: return self.root / LOG_MD
    @property
    def rounds_dir(self) -> Path: return self.root / ROUNDS_DIR


def _parse_dir_name(name: str) -> tuple[int, int] | None:
    m = NODE_DIR_RE.match(name)
    return (int(m.group(1)), int(m.group(2))) if m else None


def _read_status(path: Path) -> tuple[str, float | None]:
    """Parse STATUS.txt. Absent file -> PENDING.

    STATUS.txt is flat `KEY: value` text on purpose: it is the file a human greps and the
    file the mutator is most likely to read, so it must be legible without a parser. This
    reader is deliberately tolerant of extra keys and strict about the two that matter.
    """
    if not path.is_file():
        return PENDING, None
    status, fitness = PENDING, None
    for line in path.read_text(errors="replace").splitlines():
        key, _, val = line.partition(":")
        key, val = key.strip().upper(), val.strip()
        if key == "STATUS":
            status = val.upper()
        elif key == "FITNESS" and val and val.lower() not in ("none", "n/a", ""):
            try:
                fitness = float(val)
            except ValueError:
                raise HevoError(f"{path}: FITNESS is not a number: {val!r}") from None
    if status not in DECIDED + (PENDING,):
        raise HevoError(f"{path}: unknown STATUS {status!r}; expected one of "
                        f"{DECIDED + (PENDING,)}")
    # A scored status without a number is a corrupt node: selection and the accept bar both
    # read this value, so a silent None would either crash later or be treated as zero.
    if status in SCORED and fitness is None:
        raise HevoError(f"{path}: STATUS is {status} but no FITNESS line was found. A scored "
                        f"node must carry its number.")
    return status, fitness


def scan(cfg: Config) -> Memory:
    """Walk the tree and build the in-memory view. The filesystem is the truth."""
    root = cfg.paths.memory_root
    nodes: dict[str, Node] = {}

    def walk(directory: Path, parent: Node | None) -> list[Node]:
        found: list[Node] = []
        for child in sorted(directory.iterdir() if directory.is_dir() else []):
            if not child.is_dir():
                continue
            parsed = _parse_dir_name(child.name)
            if not parsed:
                continue                       # eval/, mutator/, rounds/, task_set/, ...
            depth, rnd = parsed
            expected_depth = 0 if parent is None else parent.depth + 1
            if depth != expected_depth:
                raise HevoError(
                    f"{child}: directory name says depth {depth} but its position in the "
                    f"tree is depth {expected_depth}. The tree encodes ancestry; a node "
                    f"that has been moved cannot be trusted.")
            status, fit = _read_status(child / STATUS)
            node = Node(name=child.name, path=child, root=root, depth=depth, round=rnd,
                        parent_name=parent.name if parent else None, status=status,
                        fitness=fit, meta=read_json(child / NODE, {}) or {})
            if node.name in nodes:
                raise HevoError(f"duplicate node name {node.name!r} at {child} and "
                                f"{nodes[node.name].path}. Node names must be unique across "
                                f"the whole tree so they can be used as identifiers.")
            nodes[node.name] = node
            node.children = walk(child, node)
            found.append(node)
        return found

    tops = walk(root, None) if root.is_dir() else []
    if len(tops) > 1:
        raise HevoError(f"{root} has {len(tops)} root nodes ({[t.name for t in tops]}); a "
                        f"memory has exactly one seed")
    return Memory(root=root, seed=tops[0] if tops else None, nodes=nodes)


# ===========================================================================
# CREATION
# ===========================================================================
def node_dir_name(depth: int, round_no: int) -> str:
    """`d<depth>_r<round>` -- and deliberately NOT the mechanism slug.

    The loop creates the child directory BEFORE the mutator runs, because the loop owns the
    tree layout; but the slug does not exist until the mutator has finished. Putting it in the
    name would force a rename afterwards, and a rename invalidates every path already written
    into the round state, the index, the log, the prompt the mutator was handed, and -- worst
    -- the workspace tag its rollouts resume from, orphaning hours of GPU time.

    So the directory name is immutable and derivable before the fact, and the slug, mechanism
    and hypothesis live in `node.json`, `STATUS.txt`, `mutation.json` and `MEMORY_TREE.txt`,
    which is where a human or `grep -r` reads them anyway.
    """
    return f"d{depth:02d}_r{round_no:02d}"


def create_node(cfg: Config, *, parent: Node | None, round_no: int,
                harness_text: str, allow_existing: bool = True) -> Node:
    """Create a node directory under `parent` (or at the root for the seed) and write its
    harness and its diff. Does NOT write STATUS.txt -- that is the decision, made later.

    THE LOOP OWNS THE LAYOUT, NEVER THE MUTATOR. The directory, the name, the diff and the
    parent link are all computed here from the tree; the mutator is handed a path and writes
    one file into it. That is what keeps an untrusted writer from being able to misplace a
    node, forge a depth, or reparent itself onto a better ancestor.

    Idempotent: re-running a round's mutation phase after a crash reuses the directory rather
    than accumulating `_2` variants, as long as the node is not already decided.
    """
    base = parent.path if parent is not None else cfg.paths.memory_root
    depth = 0 if parent is None else parent.depth + 1
    name = node_dir_name(depth, round_no)
    path = base / name

    if path.exists():
        if not allow_existing:
            raise HevoError(f"{path} already exists")
        decided, _ = _read_status(path / STATUS)
        if decided in DECIDED:
            # Never overwrite a decided node: it is evidence, and its fitness is part of the
            # bar every later child is measured against.
            raise HevoError(f"{path} is already decided ({decided}); refusing to overwrite. "
                            f"A decided node is evidence, and its fitness is part of the bar "
                            f"every later child is measured against.")
    path.mkdir(parents=True, exist_ok=True)
    (path / EVAL_DIR).mkdir(exist_ok=True)

    write_text(path / HARNESS, harness_text if harness_text.endswith("\n")
               else harness_text + "\n")

    # The diff is written HERE, from the two files, not accepted from the mutator: it is
    # evidence about what changed and must be derived, not asserted.
    from .io_utils import unified_diff
    if parent is None:
        write_text(path / DIFF, "")            # EMPTY for the seed, as specified
    else:
        write_text(path / DIFF, unified_diff(
            parent.harness_path.read_text(errors="replace"), harness_text,
            old_name=f"a/{parent.name}/{HARNESS}", new_name=f"b/{name}/{HARNESS}"))

    node = Node(name=name, path=path, root=cfg.paths.memory_root, depth=depth,
                round=round_no, parent_name=parent.name if parent else None,
                status=PENDING, fitness=None)
    write_node_json(cfg, node, parent)
    if parent is not None:
        parent.children.append(node)
    return node


def write_node_json(cfg: Config, node: Node, parent: Node | None) -> None:
    """The machine-readable node record. Self-contained: a node can be understood without
    walking the tree, which is what makes `memory_index.json` a pure cache."""
    from .io_utils import diff_stats
    diff_text = node.diff_path.read_text(errors="replace") if node.diff_path.is_file() else ""
    mut = node.mutation()
    node.meta = {
        "name": node.name,
        "slug": mut.get("slug"),
        "mechanism": mut.get("mechanism"),
        "axis": mut.get("axis"),
        "depth": node.depth,
        "round": node.round,
        "parent": parent.name if parent else None,
        "parent_rel": parent.rel if parent else None,
        "parent_fitness": parent.fitness if parent else None,
        "harness_sha256_16": sha256_file(node.harness_path),
        "diff": diff_stats(diff_text),
        "task_set_fingerprint": cfg.task_set_fingerprint,
        "fitness_fingerprint": cfg.fitness_fingerprint,
    }
    write_json(node.node_path, node.meta)


# ===========================================================================
# DECISION
# ===========================================================================
def write_status(node: Node, *, status: str, fitness: float | None,
                 parent_fitness: float | None, best_at_decision: float | None,
                 fitness_fingerprint: str, evaluated: str, reason: str = "") -> None:
    """Write STATUS.txt -- the flat, greppable summary the specification asks for."""
    if status not in DECIDED:
        raise HevoError(f"write_status: {status!r} is not a decided status {DECIDED}")
    if status in SCORED and fitness is None:
        raise HevoError(f"write_status: {status} requires a fitness value")

    def fmt(v: float | None) -> str:
        return "n/a" if v is None else f"{v:.6f}"

    delta = ("n/a" if fitness is None or parent_fitness is None
             else f"{fitness - parent_fitness:+.6f}")
    lines = [
        f"STATUS:  {status}",
        f"FITNESS: {fmt(fitness)}",
        f"NODE:    {node.name}",
        f"DEPTH:   {node.depth}",
        f"ROUND:   {node.round}",
        f"PARENT:  {node.parent_name or '(none - seed)'}",
        f"PARENT_FITNESS: {fmt(parent_fitness)}",
        f"DELTA:   {delta}",
        f"BEST_IN_MEMORY_AT_DECISION: {fmt(best_at_decision)}",
        f"FITNESS_FINGERPRINT: {fitness_fingerprint}",
        f"EVALUATED: {evaluated}",
    ]
    if reason:
        lines.append(f"REASON:  {reason}")
    write_text(node.status_path, "\n".join(lines) + "\n")
    node.status, node.fitness = status, fitness


# ===========================================================================
# INTEGRITY
# ===========================================================================
# Files whose content must not change after a node is decided. `eval_summary.json` and
# `eval_report.md` are deliberately NOT here: they are derived views that `rescore` and
# report regeneration may legitimately rewrite. The five below are the evidence.
GUARDED = (HARNESS, STATUS, FITNESS, DIFF, f"{EVAL_DIR}/{EVAL_JSONL}")


def integrity_snapshot(mem: Memory) -> dict:
    """sha256 of every guarded file of every DECIDED node, plus the task set."""
    out: dict[str, str] = {}
    for n in mem.all():
        if n.status not in DECIDED:
            continue
        for rel in GUARDED:
            p = n.path / rel
            out[f"{n.name}/{rel}"] = sha256_file(p)
    ts = mem.root / "task_set" / "eval_set.jsonl"
    out["task_set/eval_set.jsonl"] = sha256_file(ts)
    return out


def save_integrity(mem: Memory) -> Path:
    return write_json(mem.root / ".integrity.json", integrity_snapshot(mem))


def verify_integrity(mem: Memory, *, strict: bool = True) -> list[str]:
    """Compare the tree against the last saved snapshot. Returns the list of violations.

    Newly-decided nodes are not violations -- the snapshot is a floor, not an exact match --
    so this catches MODIFICATION and DELETION of existing evidence while letting the run grow.
    """
    saved = read_json(mem.root / ".integrity.json", None)
    if saved is None:
        return []                              # nothing recorded yet; first run
    now = integrity_snapshot(mem)
    bad = []
    for key, was in saved.items():
        is_now = now.get(key, "absent")
        if is_now != was:
            bad.append(f"{key}: was {was}, now {is_now}")
    if bad and strict:
        head = "\n  ".join(bad[:15])
        raise HevoError(
            f"MEMORY INTEGRITY VIOLATION -- {len(bad)} guarded file(s) changed since they "
            f"were decided:\n  {head}\n"
            f"The tree is the experiment's evidence and decided nodes are immutable. Fitness "
            f"comparisons and parent selection both read these files, so continuing would "
            f"mean searching against evidence that is no longer what produced it. Restore "
            f"from git/backup, or delete {mem.root / '.integrity.json'} to accept the tree "
            f"as it now stands (and record why).")
    return bad


# ===========================================================================
# INDEX  (a cache; the tree is the truth)
# ===========================================================================
def write_index(cfg: Config, mem: Memory) -> Path:
    """The machine-readable whole-memory snapshot. This is what the mutator reads."""
    rows = []
    for n in mem.all():
        s = n.summary()
        rows.append({
            "name": n.name,
            "rel_path": n.rel,
            "depth": n.depth,
            "round": n.round,
            "parent": n.parent_name,
            "status": n.status,
            "fitness": n.fitness,
            "selectable_as_parent": n.selectable,
            "n_children": len(n.children),
            "harness": f"{n.rel}/{HARNESS}",
            "diff": f"{n.rel}/{DIFF}",
            "eval_jsonl": f"{n.rel}/{EVAL_DIR}/{EVAL_JSONL}",
            "eval_summary": f"{n.rel}/{EVAL_DIR}/{EVAL_SUMMARY}",
            "eval_report": f"{n.rel}/{EVAL_DIR}/{EVAL_REPORT}",
            "mechanism": (n.mutation().get("mechanism") or "")[:200] or None,
            "change_scope": n.mutation().get("change_scope"),
            "diff_lines": (n.meta.get("diff") or {}),
            "rung_counts": (s.get("rung_counts") or None),
        })
    best = mem.best_node()
    payload = {
        "memory_root": str(mem.root),
        "n_nodes": len(rows),
        "n_accept": sum(1 for r in rows if r["status"] == ACCEPT),
        "n_reject": sum(1 for r in rows if r["status"] == REJECT),
        "n_invalid": sum(1 for r in rows if r["status"] == INVALID),
        "n_failed": sum(1 for r in rows if r["status"] == FAILED),
        "best_fitness": mem.best_fitness(),
        "best_node": best.name if best else None,
        "max_depth": max((r["depth"] for r in rows), default=-1),
        "max_round": mem.max_round(),
        "fitness_fingerprint": cfg.fitness_fingerprint,
        "task_set_fingerprint": cfg.task_set_fingerprint,
        "nodes": rows,
    }
    return write_json(mem.index_path, payload)


# ===========================================================================
# HOUSEKEEPING
# ===========================================================================
def discard_node(node: Node) -> None:
    """Delete an UNDECIDED node directory. Used when a mutation attempt is abandoned.

    Refuses on a decided node, so a bug in the retry path cannot delete evidence.
    """
    status, _ = _read_status(node.status_path)
    if status in DECIDED:
        raise HevoError(f"refusing to discard decided node {node.name} ({status})")
    if node.children:
        raise HevoError(f"refusing to discard {node.name}: it has {len(node.children)} "
                        f"child node(s)")
    shutil.rmtree(node.path, ignore_errors=True)
