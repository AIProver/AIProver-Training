#!/usr/bin/env python3
"""THE PRIMITIVE. One expensive operation; both levers are projections of its output.

    rollout(harness phi, policy theta, tasks T)  ->  Rollouts
                     |
       +-------------+--------------+
       |                            |
    records                      per-rollout
    -> eval.jsonl                 (tokens, reward)
    -> mean reward = FITNESS      -> EPISODES
       (harness evolution)           (RL)

Everything upstream of this file decides WHICH tasks; everything downstream decides what to do
with the answer. This file runs the agent and nothing else.

WHAT ACTUALLY RUNS
    `harness_runner/runner.py`, unmodified and shared with every other
    evaluation in the repo. It builds one workspace per (problem, rollout), writes exactly one
    field of the problem into it, runs the harness there with the model endpoint it was given,
    and combines the results. This package adds no rollout machinery of its own: a second
    implementation would be a second definition of what an attempt IS.

TWO CALL SHAPES, AND WHY THERE ARE TWO
    An EVALUATION (the evolution phase, the gate) fans out over the whole task set in ONE
    invocation under one `--tag`. That is what `run()` below does, and it is exactly how
    harness evolution calls the same script.

    An RL ROLLOUT is one problem: verl's `AgentLoop` is invoked per (problem, rollout), so
    each gets its own single-task `run()` under its own tag, pointed at its own shim URL.
    Attribution is then a property of the invocation rather than an inference from message
    content -- and the one piece of data that must never be guessed (DESIGN.md §4) is not.

    The tag cannot be shared across those single-task invocations: `runner._write_manifest`
    binds a tag to (harness, dataset_sha, n_rows) and refuses to resume onto a mismatch, which
    is a good rule and this is not the case to weaken it for. `scoring.grade_scattered` is the
    consequence, and it changes only where workspaces are LOOKED FOR, never how they are
    judged. NOTHING in `runner.py` is modified.

RESUME, AND WHY THE TAG LOOKS LIKE THAT
    `runner.py` resumes on the existence of a workspace's `result.json`, keyed by `--tag` in a
    flat namespace under one workspace root. So the tag must be unique per (run, purpose,
    harness, task set) or two different experiments silently share rollouts. The composition
    is harness evolution's, for its reasons (its DESIGN.md §8) plus one of ours: the EPOCH,
    because the same harness on the same tasks under a different policy is a different arm.
"""
from __future__ import annotations



import contextlib
import json
import os
import subprocess
import sys
import time
import uuid as _uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from . import hevo_link
from .config import Config


def wire_local_apptainer(cfg: Config, bindir: Path, env: dict) -> str | None:
    """Put harness_evolution's `apptainer-local` shim on the CHILD's PATH, as `apptainer`.

    `runner.py` resolves the runtime with `shutil.which("apptainer")` and has no flag for a
    substitute, so the only way to run without a container is to make one findable. That is
    exactly what `harness_runner/run_step1.py:wire_shim` does, and this is the same mechanism --
    a symlink in a per-run bin directory, prepended to PATH.

    ONLY the child's PATH is modified, never this process's. `run_step1.py` mutates
    `os.environ`, which is fine for a single-purpose script and wrong here: this loop also runs
    the evolution phase and the gate, and a process-wide PATH change would silently apply the
    shim to phases that never asked for it.

    THERE IS NO ISOLATION IN THIS MODE -- see the shim's own docstring. It is how the harness
    runs on a single-user VM with no container runtime, which is how every rollout in this
    project has been produced so far. It is NOT acceptable for the RL phase on the cluster,
    where `gold/gold.jsonl` sits beside the run and the agent is the policy being trained
    against the reward that gold decides; `verl_config/run_rl_phase.sh` refuses to start if
    apptainer resolves to this shim.
    """
    shim = Path(cfg.paths.harness_evolution) / "tools" / "apptainer-local"
    if not shim.is_file():
        return None
    bindir.mkdir(parents=True, exist_ok=True)
    link = bindir / "apptainer"
    if link.exists() or link.is_symlink():
        link.unlink()

    # A WRAPPER, not a direct symlink, so the agent gets a SHORT `/work`.
    #
    # `apptainer-local` sets AGENT_WORK from the host side of the `/work` bind, which without a
    # container is the ~125-character workspace path. Leanstral cannot reproduce it: measured
    # over job 957679, 422 of 815 tool calls failed looking for the working directory -- it
    # invented `/scratchpad/`, ran `find / -name problem.txt` until the 300 s timeout, and
    # mistyped the hex tag -- and 23 of 24 rollouts wrote no answer at all. The wrapper points
    # the bind at a short node-local symlink to the same directory, so the harness states a path
    # the model can type while every file still lands in the real workspace the grader reads.
    wrapper = Path(__file__).resolve().parent / "apptainer_shortwork.py"
    if wrapper.is_file():
        link.symlink_to(wrapper)
        env.setdefault("RLHEVO_APPTAINER_DELEGATE", str(shim.resolve()))
    else:
        link.symlink_to(shim.resolve())
    env["PATH"] = f"{bindir}{os.pathsep}" + env.get("PATH", "")
    return str(shim)


def write_readonly(dst: Path, write: "Callable[[Path], None]", mode: int = 0o444) -> Path:
    """Produce `dst` read-only, and be safe to call again.

    WHY THIS EXISTS
        Three places wrote an artifact and then chmod'ed it 0444/0400: the staged harness, the
        gold file, and the frozen champion. Read-only is right -- these are the things a mutator
        session with bash access must not be able to edit. But the SECOND call could not open
        its own file for writing, so the first resume of any interrupted phase died with
        `PermissionError` before doing any work. Under `cmd_run` that was recorded as a TERMINAL
        failure; under `cmd_step` it was a raw traceback. Every phase in this design is supposed
        to be re-entrant, and none of these three were.

        The file is made writable, rewritten, and locked again. Writing to a temp path and
        renaming would also work, but rename does not preserve the "was already correct" case,
        and these files are small enough that rewriting is simpler to reason about.
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.chmod(0o600)                    # so a resume can rewrite its own artifact
    write(dst)
    dst.chmod(mode)
    return dst


# runner.py's contract. Named here once so a rename upstream breaks in one place.
ID = "uuid"
COLUMN = "input_nl-thm-proof-pair"        # the ONLY field that reaches the container
GOLD_FIELDS = ("output_lean-thm-proof-pair", "formal_proof")


class RolloutError(RuntimeError):
    pass


# ===========================================================================
# WHAT THE AGENT IS HANDED
# ===========================================================================
@dataclass(frozen=True)
class Task:
    """One problem: the English the agent gets, and the Lean it is judged against.

    `nl` and `gold` are kept in ONE object and written to TWO files, deliberately. The
    container only ever sees `nl`; `gold` goes to a separate file that only the semantic
    grader reads. Holding both here and splitting at write time makes the boundary a property
    of one function (`materialise`) that can be tested, rather than of a convention.
    """

    uuid: str
    domain: str
    nl: str
    gold: str
    source_file: str = ""
    meta: dict = field(default_factory=dict)

    @staticmethod
    def from_row(row: dict, domain: str, source_file: str = "") -> "Task":
        """A labelled LoCoLib row -> a Task, in the DEPLOYMENT tag layout.

        Training rows wrap the statement in `<informal_statement>`; the harness prompt and the
        deployment corpus use `<informal_theorem>`. Rebuilt from the component fields rather
        than string-replacing tags, so a malformed row fails HERE instead of reaching the agent
        as a truncated prompt. Same construction as `hevo/dataset.normalise`, and
        `dataset.verify` re-asserts it on the evolution side.
        """
        stmt = (row.get("informal_statement") or "").strip()
        proof = (row.get("informal_proof") or "").strip()
        if not stmt:
            raise RolloutError(f"{row.get(ID)!r}: no `informal_statement`; cannot build a prompt")
        if not proof:
            raise RolloutError(f"{row.get(ID)!r}: no `informal_proof`; the task is to formalize "
                               f"a theorem AND its proof, so a row without one is unusable")
        gold = ""
        for f in GOLD_FIELDS:
            if (row.get(f) or "").strip():
                gold = row[f].strip()
                break
        if not gold:
            raise RolloutError(f"{row.get(ID)!r}: no gold reference. A missing gold removes the "
                               f"problem from the semantic denominator, which would cap a "
                               f"perfectly faithful answer at the `compiles` rung.")
        return Task(
            uuid=str(row[ID]), domain=domain, source_file=source_file, gold=gold,
            nl=(f"<informal_theorem>\n{stmt}\n</informal_theorem>\n\n"
                f"<informal_proof>\n{proof}\n</informal_proof>"),
            meta={k: row.get(k) for k in ("source_name", "source_subset", "raw_source_path")},
        )

    def problem_row(self) -> dict:
        """The row `runner.py` reads. NO GOLD -- asserted by `materialise`."""
        return {ID: self.uuid, COLUMN: self.nl, "domain": self.domain,
                "source_file": self.source_file, **self.meta}

    def gold_row(self) -> dict:
        """The row `grade_semantic_equivalence.load_gold` reads: exactly two fields."""
        return {ID: self.uuid, "reference_lean": self.gold, "domain": self.domain}


def load_tasks(cfg: Config, uuids: Iterable[str]) -> list[Task]:
    """Read the named problems out of the labelled corpus, in the order given.

    Reads the domain files once each. `uuids` is normally a split, or a sampled batch from
    one, so it is small relative to the corpus and the corpus is large -- streaming and
    filtering beats loading 18,757 rows into a dict.
    """
    from .splits import _domain_files          # one definition of what a domain file is

    want = list(dict.fromkeys(str(u) for u in uuids))
    remaining = set(want)
    found: dict[str, Task] = {}
    for domain, path in sorted(_domain_files(cfg).items()):
        if not remaining:
            break
        if not path.is_file():
            raise RolloutError(f"missing labelled file for domain {domain!r}: {path}")
        with path.open() as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                uid = str(row.get(ID) or "")
                if uid in remaining:
                    found[uid] = Task.from_row(row, domain, path.name)
                    remaining.discard(uid)
                    if not remaining:
                        break
    if remaining:
        raise RolloutError(f"{len(remaining)} uuid(s) are not in the labelled corpus, e.g. "
                           f"{sorted(remaining)[:5]}")
    return [found[u] for u in want]


@contextlib.contextmanager
def gold_visible(hevo_cfg: Any, tasks: list[Task]):
    """Put THESE tasks' gold where the semantic grader looks, for as long as it takes.

    `grade_semantic_equivalence.py` is a subprocess: it needs a PATH, and the path it reads is
    `hevo_cfg.paths.gold_root/gold.jsonl` -- not the `task_set/gold.jsonl` that `rollout.run`
    writes beside the run. For the RL step `reward_manager` already bridges that gap. The
    GATE did not, and the failure mode is quiet rather than loud:

      * gold_root has NO gold.jsonl        -> `run_semantic` raises. Loud, and fine.
      * gold_root has SOMEONE ELSE'S       -> every gate uuid misses, its certificate never
        (the hevo phase's, say)               settles, and `classify` reads that as "compiled
                                              but not equivalent". Every gate rollout is then
                                              capped at `compiles` (0.30): `incomplete_faithful`
                                              (0.50) and `solved` (1.00) become UNREACHABLE.

    The second case is the dangerous one, because the gate's whole job is to compare two
    (harness, policy) pairs -- and a ceiling applies to both, hides most of the difference
    between them, and leaves a plausible number behind. The splits are disjoint BY DESIGN, so
    gate uuids are exactly the ones hevo's gold does not cover.

    Restoring whatever was there is not politeness: the hevo phase's own gold lives at that
    path, and an epoch that ran a gate would otherwise leave the next phase without it.
    """
    dest = Path(hevo_cfg.paths.gold_root) / "gold.jsonl"
    dest.parent.mkdir(parents=True, exist_ok=True)
    saved = dest.read_bytes() if dest.is_file() else None
    try:
        # UNLINK FIRST. hevo's `init` leaves its gold at 0400, and opening a read-only file for
        # writing fails even for its owner -- the first gate ever to run died on exactly that
        # (`Permission denied: .../hevo.gold/gold.jsonl`), after its serving job had loaded.
        # The directory is writable, so replacing the file needs no permission on the file.
        dest.unlink(missing_ok=True)
        dest.write_text("".join(json.dumps(t.gold_row()) + "\n" for t in tasks))
        try:
            dest.chmod(0o400)
        except OSError:
            pass
        yield dest
    finally:
        try:
            dest.unlink(missing_ok=True)
            if saved is not None:
                dest.write_bytes(saved)
                try:
                    dest.chmod(0o400)
                except OSError:
                    pass
        except OSError:
            pass


def materialise(tasks: list[Task], problems: Path, gold: Path) -> None:
    """Write the two files, and ASSERT the boundary between them.

    The gold must not be in the file the container reads. `runner.prepare()` writes only
    `COLUMN` into the workspace, so a stray `reference_lean` would not reach the agent through
    that path -- but the problems file itself is readable by anything with the path, and the
    assertion costs nothing. Three windows of each reference are probed, not just the head: a
    reference pasted into the middle of a long prompt is exactly what a head-only check misses.
    """
    problems.parent.mkdir(parents=True, exist_ok=True)
    gold.parent.mkdir(parents=True, exist_ok=True)
    for t in tasks:
        if "reference_lean" in t.problem_row():
            raise RolloutError(f"{t.uuid}: gold present in the problem row")
        n = len(t.gold)
        for start in (0, max(0, n // 2 - 60), max(0, n - 120)):
            probe = t.gold[start:start + 120].strip()
            if len(probe) > 40 and probe in t.nl:
                raise RolloutError(f"{t.uuid}: REFERENCE LEAKED into the problem text")
    problems.write_text("".join(json.dumps(t.problem_row()) + "\n" for t in tasks))
    # UNLINK FIRST, for the same reason `gold_visible` does: the previous attempt left this file
    # at 0400, and a RE-ENTRANT phase (a gate that failed and was resumed) cannot open a
    # read-only file for writing even as its owner. Job 1003430's gate died here, after the
    # server was up and the adapter verified.
    gold.unlink(missing_ok=True)
    gold.write_text("".join(json.dumps(t.gold_row()) + "\n" for t in tasks))
    try:
        gold.chmod(0o400)          # a speed bump and a signal of intent, not a control
    except OSError:
        pass


# ===========================================================================
# WHAT COMES BACK
# ===========================================================================
@dataclass
class Rollouts:
    """The output of one run of the agent over a task set. The thing both levers read.

    `directory` is shaped like a harness-evolution node (`eval/raw_rollouts.jsonl`), which is
    what lets `scoring.grade` call hevo's own arm graders on it -- see `scoring.py`.
    """

    directory: Path
    tag: str
    tasks: list[Task]
    rollouts_per_problem: int
    harness: Path
    api_base: str
    returncode: int
    seconds: float

    @property
    def raw(self) -> Path:
        return self.directory / "eval" / "raw_rollouts.jsonl"

    @property
    def problems(self) -> Path:
        return self.directory / "task_set" / "problems.jsonl"

    @property
    def gold(self) -> Path:
        return self.directory / "task_set" / "gold.jsonl"

    def rows(self) -> list[dict]:
        """One row per problem, each with a `rollouts` list. runner.py's combined output."""
        if not self.raw.is_file():
            return []
        return [json.loads(ln) for ln in self.raw.read_text().splitlines() if ln.strip()]

    def task_index(self) -> dict[str, dict]:
        """uuid -> the row a scorer needs for faithfulness. Not the gold: the ENGLISH."""
        return {t.uuid: {"input_nl-thm-proof-pair": t.nl, "domain": t.domain} for t in self.tasks}

    @property
    def n(self) -> int:
        """The DENOMINATOR: the size of the task set, never the number that came back."""
        return len(self.tasks)


# ===========================================================================
# THE RUN
# ===========================================================================
def workspace_tag(*, run_id: str, epoch: int, purpose: str, harness: Path,
                  problems: Path, nonce: str | None = None) -> str:      # noqa: D401
    """`rlhevo_<run>_e<NN>_<purpose>_<harness sha>_<taskset sha>_<nonce>`.

    Every component earns its place, and all but one of the reasons are harness evolution's
    (its DESIGN.md §8): the workspace namespace is flat and shared, and resume keys purely on
    a workspace's `result.json` existing, so a tag collision does not error -- it silently
    reports another experiment's rollouts as this one's.

    The one that is ours is `epoch`: the same harness on the same tasks under a DIFFERENT
    POLICY is a different arm, and it is the whole point of this loop that the policy changes.
    Without the epoch in the tag, epoch 2's step would resume onto epoch 1's rollouts and
    report them as a result for the new weights.
    """
    io = hevo_link.io_utils()
    h = io.sha256_file(harness, n=8)
    t = io.sha256_file(problems, n=8)
    nonce = nonce or _uuid.uuid4().hex[:8]
    return f"rlhevo_{run_id}_e{epoch:02d}_{purpose}_{h}_{t}_{nonce}"


def run(cfg: Config, *, tasks: list[Task], harness: Path, api_base: str, directory: Path,
        run_id: str, epoch: int, purpose: str, nonce: str | None = None,
        rollouts_per_problem: int = 1, workers: int = 8, timeout: int = 2700,
        wall_limit: int | None = None, extra_args: Iterable[str] = ()) -> Rollouts:
    """Run the agent over the task set. THE expensive call.

    Blocking, bounded, and re-entrant: `runner.py` resumes onto workspaces that already have a
    `result.json`, so a re-invocation after an interruption does the remaining work only.
    A non-zero return code is REPORTED, not raised -- runner.py exits 3 while problems remain,
    which is a normal intermediate state, and the caller decides whether to resume.

    THE TAG IS COMPUTED HERE, not passed in, because it hashes the problems file and that file
    does not exist until `materialise` has written it. A caller-supplied tag would have to be
    built from something else, and "something else" is how two runs end up sharing a tag --
    which does not error, it silently reports one experiment's rollouts as the other's.
    """
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "eval").mkdir(exist_ok=True)
    r = Rollouts(directory=directory, tag="", tasks=list(tasks),
                 rollouts_per_problem=rollouts_per_problem, harness=Path(harness),
                 api_base=api_base, returncode=-1, seconds=0.0)
    materialise(tasks, r.problems, r.gold)
    tag = workspace_tag(run_id=run_id, epoch=epoch, purpose=purpose, harness=Path(harness),
                        problems=r.problems, nonce=nonce)
    r.tag = tag

    cmd = [sys.executable, str(cfg.paths.runner), "dataset",
           "--api-base", api_base,
           "--dataset", str(r.problems),
           "--tag", tag,
           "--harness", str(harness),
           "--rollouts", str(rollouts_per_problem),
           "--workers", str(workers),
           "--timeout", str(timeout),
           "--results", str(r.raw),
           *[str(a) for a in extra_args]]
    # `--max-turns` is deliberately NOT passed: the turn budget belongs to the harness and is
    # part of the evolution search space. Same decision, same reason, as hevo/evaluate.py.

    # THE INHERITED ENVIRONMENT WINS; THE CONFIG ONLY FILLS GAPS.
    #
    # `cluster.env` describes THE VM. This function also runs on a COMPUTE NODE, where those
    # paths do not exist -- `/home/USER` is not merely absent there, it is READ-ONLY:
    #
    #     OSError: [Errno 30] Read-only file system: '/home/USER'
    #
    # `rl.render_config` already merged `cluster.env` with `cluster.rl_env_by_system.<system>`
    # and exported the result into `env.sh`, so by the time the RL phase reaches here the
    # process environment holds THE RIGHT VALUES FOR THIS MACHINE. Re-applying `cluster.env`
    # over the top put the VM's paths back and undid that merge -- which is how
    # `AGENT_WS_ROOT` became `/home/USER/rlhevo_ws` again on a ClusterA node (jobs 954946,
    # 954976), even though `env.sh` two lines earlier said `/tmp/rlhevo_ws`.
    #
    # So each key is a DEFAULT. The evolution phase, which genuinely runs on the VM with none
    # of these exported, still gets every one of them; the RL phase keeps its own.
    env = dict(os.environ)
    # The workspace root before `cluster.env`, whose AGENT_WS_ROOT may name another directory:
    # the host regrade reads `paths.workspace_root`, so the runner must write there.
    env.setdefault("AGENT_WS_ROOT", str(cfg.paths.workspace_root))
    for _k, _v in cfg.cluster_env.items():
        env.setdefault(str(_k), str(_v))
    # WHERE ROLLOUT WORKSPACES GO, AND WHY IT IS SHARED STORAGE AND NOT /tmp.
    #
    #     `cluster.rl_env` sets `/tmp/rlhevo_ws` and `cluster.rl_env_by_system.<system>`
    #     overrides it with `/scratch/PROJECT/USER/w`. The by-system value is applied last and
    #     WINS, so workspaces land on Lustre. That was left undocumented and read as a bug --
    #     this comment used to assert node-local "by design" while the shipped config did the
    #     opposite. It is deliberate, and the reason is post-mortem:
    #
    #     THE GRADER IS ONE ACTOR AND THE ROLLOUTS ARE SIXTEEN. `reward.num_workers` is 1, so
    #     a single Mathlib REPL grades a whole step, while the agent loops run in actors spread
    #     across every node. On node-local /tmp that one grader can see only the fraction of
    #     workspaces that happen to live on its own node; every other rollout comes back
    #     `host_graded: false` / "workspace does not exist" and `classify` reads that as
    #     `no_answer`. The step then reports a LOW MEAN REWARD rather than an error -- the most
    #     expensive shape of failure, because it looks like a result. ENVIRONMENT.md 6 is the
    #     long form.
    #
    #     Post-mortem is the second reason: `raw_rollouts.jsonl` and `summary.json` already go
    #     to $RLHEVO_STEP_DIR, but the per-rollout `agent.log` and the Lean build tree live in
    #     the workspace, and those are what diagnose a bad step.
    #
    #     `runner.py` was written for Lustre -- `mkdir` is atomic there, which is how its
    #     workspace claims are race-free -- so this is the filesystem it was designed against.
    # (AGENT_WS_ROOT is set above, ahead of `cluster.env`.)
    # No container runtime on this host? Run the agent directly, the way every rollout in this
    # project has been produced so far. Opt-in via `evolution.overrides.rollout.local_execution`
    # so it can never happen by accident on a machine that does have apptainer.
    if bool(cfg.evolution.overrides.get("rollout", {}).get("local_execution", False)):
        used = wire_local_apptainer(cfg, directory / ".bin", env)
        if used:
            print(f"[rollout] local execution: apptainer -> {used} (NO ISOLATION)", flush=True)

    t0 = time.time()
    r.returncode = _spawn(cmd, env=env, label=f"rollouts({tag})",
                          timeout=wall_limit or _default_wall_limit(
                              len(tasks) * rollouts_per_problem, workers, timeout))
    r.seconds = round(time.time() - t0, 1)
    return r


def _default_wall_limit(n_rollouts: int, workers: int, per_problem: int) -> int:
    """A finite bound on one runner invocation, derived rather than guessed.

    Nothing in this loop daemonises and there is no other watchdog, so an unbounded wait on a
    livelocked runner sits on the allocation until SLURM kills the job -- and then nothing has
    been recorded. The bound is the ideal wall clock with 25% headroom, floored at one
    problem's own timeout plus container startup so a legitimately slow single problem is
    never killed by the ARM's budget.
    """
    waves = max(1, -(-n_rollouts // max(workers, 1)))
    return int(max(waves * per_problem * 1.25, per_problem + 600))


def _spawn(cmd: list[str], *, env: dict, label: str, timeout: int) -> int:
    """Run a child in its OWN PROCESS GROUP with a hard wall clock.

    The group, not the child, is killed on timeout: `runner.py` holds `workers` container
    subprocesses and killing only its pid orphans every one of them, each holding a Lean LSP
    of several GB. Copied in shape from `hevo/evaluate._run`, which learned this the same way.
    """
    print(f"[rollout] {label}: {len(cmd)} argv, limit {timeout / 3600:.1f} h", flush=True)
    try:
        proc = subprocess.Popen(cmd, env=env, start_new_session=True)
    except OSError as e:
        raise RolloutError(f"{label}: could not execute {cmd[0]!r}: {e}") from e
    try:
        return proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        print(f"[rollout] {label}: EXCEEDED {timeout}s; killing the process group", flush=True)
        _kill_group(proc)
        return 124


def _kill_group(proc: subprocess.Popen) -> None:
    import signal
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        try:
            proc.wait(timeout=60)
            return
        except subprocess.TimeoutExpired:
            pass
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.kill()
        except OSError:
            pass


# ===========================================================================
# THE TWO PROJECTIONS
# ===========================================================================
def evaluate(cfg: Config, hevo_cfg: Any, r: Rollouts, *, workers: int | None = None,
             semantic: bool = True) -> "Evaluation":
    """Grade a finished run and score it. This is where the two levers' numbers come from.

    Both projections in one place because they are the same computation read two ways: the
    per-rollout `Score` is the RL reward, and the mean of it over the task set is the harness
    fitness. Splitting them into two functions would invite them to diverge.
    """
    from . import scoring

    stats = scoring.grade_arm(hevo_cfg, r.directory, tag=r.tag, workers=workers,
                              semantic=semantic)
    scorer = scoring.Scorer(hevo_cfg)
    scores = scorer.score_arm(r.rows(), r.task_index())
    return Evaluation(
        rollouts=r, scores=scores, grading=stats,
        fitness=scoring.fitness(scores, n=r.n),
        histogram=scoring.histogram(scores),
        groups=scoring.group_stats(scores),
    )


@dataclass(frozen=True)
class Evaluation:
    """A graded run: the per-rollout rewards AND the single number, side by side.

    Read the histogram, not the scalar. MEASURED on hevo_memory2's 300 problems, the corpus is TOP-heavy, not bottom-heavy: at the seed harness 62% of rollouts are `solved` and at the best measured harness 70% are, and `solved` carries ~91% of the mean in both. The bottom three rungs are 26% of rollouts at the seed and 14% at the best, together worth ~2-3% of the mean.
    So a change can eliminate the single largest failure mode and move `fitness` by a few
    thousandths -- inside the noise -- because the failures were never carrying the mean. The
    histogram is what shows the mechanism worked.
    """

    rollouts: Rollouts
    scores: list[Any]
    grading: dict
    fitness: float
    histogram: dict[str, int]
    groups: dict[str, Any]

    def by_uuid(self) -> dict[str, list[Any]]:
        out: dict[str, list[Any]] = {}
        for s in self.scores:
            out.setdefault(s.uuid, []).append(s)
        return out

    def summary(self) -> dict:
        return {"n": self.rollouts.n, "tag": self.rollouts.tag, "fitness": self.fitness,
                "histogram": self.histogram, "groups": self.groups,
                "seconds": self.rollouts.seconds, "grading": self.grading}
