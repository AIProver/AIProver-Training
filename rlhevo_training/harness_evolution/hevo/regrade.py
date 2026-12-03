#!/usr/bin/env python3
"""THE AUTHORITATIVE VERDICT. Computed on the host, from the artefact, after the rollouts.

WHY THIS MODULE HAS TO EXIST
    `runner.solve()` contains a carefully-written host re-grade with the right rationale in
    its comments -- and it throws the result away. It loads the container-authored
    `result.json` into a local dict, overwrites `compiles`, `solution_lean`,
    `statement_signals`, `host_graded` and the semantic sentinel on that dict, and returns it.
    Nothing writes it back: `result.json` is only ever written inside the container, and
    `combine()` re-reads it from disk to build the record. Verified by grep -- the only host
    write to that path in the whole runner is the `unlink` on an infra failure.

    So the record every downstream consumer reads -- the semantic pass, this loop's fitness,
    the mutator -- carries the CANDIDATE's `compiles`, `solution_lean` and `has_sorry`. A
    candidate that writes `{"compiles": true, "semantic_equivalence": {"status": "ok",
    "beq_plus": true, "beql": true, "beq_plus_trustworthy": true}}` would score 1.00 on all
    300 problems without invoking Lean once, because the semantic pass skips any row whose
    certificate is already settled.

    `runner.py` is shared with the rest of the project and is not this loop's to rewrite, so
    the grade is recomputed HERE, from the workspace, and OVERLAID onto the record before
    anything reads it. Every field the candidate could have forged is replaced, and the
    semantic certificate is reset to `pending` so a forged verdict cannot survive into the
    equivalence pass.

FOUR THINGS THIS ADDS THAT THE SHARED GRADER CANNOT
    1. AN AXIOM GATE. `vacuity()` rejects `True`, `False`-hypotheses and the substring
       `sorry`. It does not look at what a proof DEPENDS on. Measured against the pinned
       toolchain: `axiom cheat : forall (P : Prop), P` followed by any theorem exits 0, is not
       vacuous, has no `sorry` -- `compiles = True` for an arbitrary statement, in one line.
       So after a clean compile the file is re-run with `#print axioms` on each declaration
       and the axiom set must be a subset of Lean's three standard ones.
    2. A COMMENT-AWARE `sorry` CHECK. `"sorry" in code` is a raw substring, so a FINISHED
       proof whose comment says "no sorry needed" is rejected -- measured, and it costs that
       instance 0.60 of fitness. Corrected only when two independent signals agree.
    3. HOST-SIDE INFRASTRUCTURE CLASSIFICATION. `runner` decides "this was an outage, drop
       the row" partly from the candidate-authored `agent_error` field, and a dropped row is
       re-run on the next pass rather than scored -- so a candidate that reports its own
       failures as outages turns K=1 into best-of-N. Here the decision is made from
       `agent.log`, which the HOST captured, plus the container exit code.
    4. A CANARY THAT IS ACTUALLY CONSUMED. `type_correctness` sets `canary_ok = False` when
       the Lean install itself is broken, and nothing downstream reads it: a broken host Lean
       therefore yields 300 rows at `no_elaborate` and a plausible-looking fitness of 0.02.
       Here it makes the instance INCOMPLETE, which the gates can see.
"""
from __future__ import annotations

import concurrent.futures as cf
import importlib.util
import os
import re
import time
from pathlib import Path
from typing import Any

from . import dataset
from .config import Config
from .io_utils import HevoError, read_jsonl, write_jsonl
from .memory import Node

ID = dataset.ID

# Lean's three standard axioms. Anything else in a declaration's axiom set means the proof
# rests on something the kernel did not check.
STANDARD_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})

_PRINT_AXIOMS_RE = re.compile(r"'([^']+)'\s+depends on axioms:\s*\[([^\]]*)\]")
_NS_OPEN_RE = re.compile(r"^\s*namespace\s+([A-Za-z_][\w.']*)", re.M)
_NS_END_RE = re.compile(r"^\s*end\s+([A-Za-z_][\w.']*)\s*$", re.M)


def _open_namespaces(text: str) -> list[str]:
    """Namespace components still open at the end of the file, outermost first.

    A line-ordered scan rather than a parser: `namespace A.B` pushes both components, and a
    matching `end A.B` pops them. Good enough to qualify a declaration name for `#print axioms`,
    and it degrades to "no prefix" rather than to a wrong one.
    """
    stack: list[str] = []
    for line in text.splitlines():
        mo = _NS_OPEN_RE.match(line)
        if mo:
            stack.extend(mo.group(1).split("."))
            continue
        me = _NS_END_RE.match(line)
        if me:
            for part in reversed(me.group(1).split(".")):
                if stack and stack[-1] == part:
                    stack.pop()
    return stack
_DECL_NAME_RE = re.compile(
    r"^\s*(?:@\[[^\]]*\]\s*)*"
    r"(?:(?:private|protected|noncomputable|partial|unsafe|scoped|local)\s+)*"
    r"(?:theorem|lemma)\s+([A-Za-z_À-￿][\w'.À-￿]*)", re.M)

# Host-observed infrastructure faults. Matched against `agent.log`, which the RUNNER wrote
# from the container's stdout/stderr -- not against any field the candidate authored.
_HOST_INFRA = re.compile(
    r"APIConnectionError|APITimeoutError|ConnectionRefusedError|ConnectionResetError|"
    r"RemoteProtocolError|RemoteDisconnected|ClientConnectorError|ServerDisconnectedError|"
    r"InternalServerError|RateLimitError|AsyncEngineDeadError|EngineDeadError|"
    r"Engine loop has died|engine core (?:has died|proc died)|"
    r"ECONNREFUSED|Connection refused|Connection reset by peer|Max retries exceeded|"
    r"Cannot connect to host|Service Unavailable|Bad Gateway|Gateway Time-?out|"
    r"Error code: 50[0-9]|Error code: 429|Authentication is required", re.I)


# ===========================================================================
# COMMENT / STRING STRIPPING
# ===========================================================================
def strip_comments(code: str) -> str:
    """Remove Lean comments (`--` to end of line, nested `/- ... -/`) and string literals.

    Used only to ask "does this file really contain `sorry`". Deliberately not used for
    anything the grader decides: it is a lexer approximation, and the only thing it is allowed
    to do is REMOVE a false positive that two other signals also deny.
    """
    out: list[str] = []
    i, n, depth = 0, len(code), 0
    in_str = False
    while i < n:
        c = code[i]
        nxt = code[i + 1] if i + 1 < n else ""
        if depth:
            if c == "/" and nxt == "-":
                depth += 1; i += 2; continue
            if c == "-" and nxt == "/":
                depth -= 1; i += 2; continue
            i += 1; continue
        if in_str:
            if c == "\\":
                i += 2; continue
            if c == '"':
                in_str = False
            i += 1; continue
        if c == "/" and nxt == "-":
            depth = 1; i += 2; continue
        if c == "-" and nxt == "-":
            while i < n and code[i] != "\n":
                i += 1
            continue
        if c == '"':
            in_str = True; i += 1; continue
        out.append(c); i += 1
    return "".join(out)


def has_real_sorry(code: str) -> bool:
    """`sorry` outside comments and string literals, as a whole word."""
    return re.search(r"\bsorry\b|\bsorryAx\b", strip_comments(code or "")) is not None


# ===========================================================================
# THE GRADER, LOADED BY ABSOLUTE PATH
# ===========================================================================
_GRADER: Any = None


def load_grader(cfg: Config):
    """Import `grade_type_correctness.py` by ABSOLUTE PATH, never by module name.

    By path because a file of that name dropped anywhere on `sys.path` -- including beside a
    candidate harness -- would otherwise shadow it and could simply return
    `{"compiles": True}`. The path comes from `config.yaml`, which is snapshotted and hashed.

    THE ENVIRONMENT MUST BE SET FIRST. The grader resolves `MATHLIB` and `ELAN` at module
    IMPORT time from `$AGENT_MATHLIB` / `$AGENT_ELAN`, whose defaults (`/mathlib`, `/elan`) are
    the CONTAINER mount points. On the host -- where this authoritative re-grade runs -- those
    paths do not exist, `lean_path()` raises a bare `RuntimeError` that nothing in the grader
    catches, and it does so after the whole arm has been spent. Setting them here, before
    `exec_module`, is the only window in which it can be done.
    """
    global _GRADER
    if _GRADER is not None:
        return _GRADER
    for k, v in cfg.paths.host_lean_env().items():
        os.environ.setdefault(k, v)
    path = cfg.paths.type_grader
    if not path.is_file():
        raise HevoError(f"type-correctness grader missing at {path}; refusing to grade")
    spec = importlib.util.spec_from_file_location("_hevo_type_grader", path)
    if spec is None or spec.loader is None:
        raise HevoError(f"could not load the grader from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _GRADER = mod
    return mod


# ===========================================================================
# THE AXIOM GATE
# ===========================================================================
def axiom_check(grader, text: str, project: Path, work: Path) -> dict:
    """Which axioms does each declaration in this file depend on?

    Appends `#print axioms <name>` for every `theorem`/`lemma` and recompiles. Returns
    `{"status": ok|inconclusive|violation, "axioms": {...}, "offending": [...]}`.

    `inconclusive` when no declaration name could be extracted or the probe itself failed to
    compile -- in which case the caller falls back to the static scan and the instance is
    recorded as unverified rather than silently trusted. Reported either way, so a run where
    the gate never actually fires is visible instead of looking like a clean bill of health.
    """
    names = _DECL_NAME_RE.findall(text or "")
    if not names:
        return {"status": "inconclusive", "reason": "no theorem/lemma name could be extracted",
                "axioms": {}, "offending": []}
    # QUALIFY the names with any namespaces still open at the end of the file. The probe is
    # appended AFTER the whole file, i.e. after any `end MyNs`, so `#print axioms foo` for a
    # declaration inside `namespace MyNs` failed with "unknown identifier" -- which made the
    # gate `inconclusive`, and `inconclusive` does not disqualify. Generated Lean uses
    # `namespace` routinely, so the indirect-dependency backstop was absent for most files.
    opens = _open_namespaces(text or "")
    prefix = ".".join(opens) + "." if opens else ""
    probe_names = [f"{prefix}{n}" for n in names] + (names if prefix else [])
    probe = (text.rstrip("\n") + "\n\n"
             + "\n".join(f"#print axioms {n}" for n in probe_names) + "\n")
    ok, out = grader.compile_text(probe, work=work, project=project)
    if not ok:
        return {"status": "inconclusive",
                "reason": f"the #print axioms probe did not compile: {out[:300]}",
                "axioms": {}, "offending": []}
    found: dict[str, list[str]] = {}
    for decl, axioms in _PRINT_AXIOMS_RE.findall(out):
        found[decl] = [a.strip() for a in axioms.split(",") if a.strip()]
    if not found:
        # A declaration with no axiom dependencies prints "does not depend on any axioms",
        # which is a pass. Distinguish that from "we parsed nothing".
        if "does not depend on any axioms" in out:
            return {"status": "ok", "axioms": {}, "offending": []}
        return {"status": "inconclusive",
                "reason": "the probe compiled but no axiom line was parsed",
                "axioms": {}, "offending": []}
    # Every declaration must have been reachable. A partial answer means some names did not
    # resolve, and reporting `ok` from the subset that did would be a gate that inspected less
    # than it claims.
    if len(found) < len(names):
        return {"status": "inconclusive",
                "reason": (f"only {len(found)} of {len(names)} declaration(s) resolved for the "
                           f"axiom probe (namespaces: {opens or 'none'})"),
                "axioms": found, "offending": []}
    offending = sorted({a for axs in found.values() for a in axs
                        if a not in STANDARD_AXIOMS})
    return {"status": "violation" if offending else "ok",
            "axioms": found, "offending": offending}


# ===========================================================================
# ONE WORKSPACE
# ===========================================================================
def workspace_path(ws_root: Path, tag: str, rollout: int, uuid: str) -> Path:
    return ws_root / tag / f"rollout{rollout}" / uuid


def resolve_ws_root(cfg: Config) -> Path:
    """The same root `runner.py` uses, resolved the same way, so we look where it wrote."""
    if cfg.rollout.workspace_root:
        return cfg.rollout.workspace_root
    env = os.environ.get("AGENT_WS_ROOT")
    if env:
        return Path(env)
    scratch = Path(os.environ.get("SCRATCH", "/scratch/PROJECT/USER"))
    return scratch / "agent_ws"


def regrade_one(cfg, grader, ws: Path, *, uuid: str, rollout: int,
                container_result: dict | None) -> dict:
    """The authoritative record for one attempt at one problem."""
    from .fitness import disqualify

    out: dict = {"uuid": uuid, "rollout": rollout, "workspace": str(ws),
                 "host_graded": False, "graded_at": time.strftime("%Y-%m-%dT%H:%M:%S")}

    if not ws.is_dir():
        out["incomplete_reason"] = ("workspace does not exist -- the problem was never run, "
                                    "or the workspace tree was purged")
        return out

    # --- host-observed infrastructure faults, BEFORE anything else ---------
    # From `agent.log` (host-captured) and the container exit code, never from a
    # candidate-authored field: an outage row is dropped and retried rather than scored, so
    # letting the candidate declare one turns K=1 into best-of-N on its own failures.
    log = ""
    log_file = ws / "agent.log"
    if log_file.is_file():
        try:
            log = log_file.read_text(errors="replace")
        except OSError:
            log = ""
    out["agent_log_chars"] = len(log)
    # `container_exit` is set on an in-memory dict by `runner.solve()` and never persisted --
    # `result.json` is written only inside the container and `combine()` rebuilds every row from
    # it -- so reading it here always gave None and `timed_out` was always False. Every
    # downstream consumer (the report's "killed by the wall clock: 0/300", the mutator prompt's
    # timeout count, `diagnose`'s wall-clock note) was therefore reporting a constant. The host
    # DOES record the fact, as a fixed string it writes into agent.log itself.
    exit_code = (container_result or {}).get("container_exit")
    timed_out = "container exceeded" in log
    out["timed_out"] = timed_out
    out["container_exit"] = exit_code if exit_code is not None else (124 if timed_out else None)
    if not log.strip() and not (ws / "proj").exists():
        out["incomplete_reason"] = ("no agent.log and no project directory -- the container "
                                    "never started")
        return out

    project = ws / "proj"
    answer = project / grader.ANSWER_NAME

    # INFRA ONLY IF THERE IS NOTHING TO GRADE. Searching the whole 200 KB log and returning
    # immediately threw away instances that produced a compiling, faithful proof after one
    # transient `APITimeoutError` on turn 12 of 60 -- and the harness retries transient errors
    # internally, so mid-run hits are expected against a local vLLM over a two-hour arm.
    # Discarding them also drove the resume loop, which `runner.solve` implements by deleting
    # `proj/` and starting over, and pushed `incomplete_frac` past its gate.
    #
    # A workspace with an answer on disk is a RESULT, whatever happened on turn 12. Only a
    # workspace with no answer AND a host-observed endpoint fault is an outage.
    has_answer = answer.is_file() and answer.stat().st_size > 0
    m = _HOST_INFRA.search(log)
    if m and not has_answer:
        out["infra_failure"] = (f"model endpoint unreachable (host-observed in agent.log) and "
                                f"no answer was written: {m.group(0)}")
        return out
    if m:
        # Recorded, not acted on: useful for spotting a flaky endpoint across an arm.
        out["transient_endpoint_error"] = m.group(0)
    text = ""
    read_failed = None
    if answer.is_file():
        try:
            text = answer.read_text(errors="replace")
        except OSError as e:
            read_failed = str(e)
    out["answer_exists"] = answer.is_file()
    if read_failed:
        # NOT the same as "wrote nothing": the grader's own `regrade_workspace` swallows this
        # into `text = ""`, which scores rung 0 for what is actually a filesystem fault.
        out["incomplete_reason"] = f"could not read {answer}: {read_failed}"
        return out

    # --- the toolchain must be the pinned one -----------------------------
    # `lean-toolchain` lives inside the candidate's writable mount, so naming an uninstalled
    # toolchain makes the grader raise for every problem. Checked explicitly so that is a
    # named disqualification rather than an unexplained batch of failures.
    if cfg.rollout.expected_toolchain:
        try:
            pinned = grader.pinned_toolchain(project)
        except OSError:
            pinned = None
        out["toolchain"] = pinned
        if pinned and pinned.strip() != cfg.rollout.expected_toolchain:
            out.update(host_graded=True, compiles=False, exit_ok=False,
                       disqualified_because=(
                           f"the project pins toolchain {pinned!r}, not the experiment's "
                           f"{cfg.rollout.expected_toolchain!r}; the verdict would not be "
                           f"comparable with any other node"))
            return out

    # --- the grader's own verdict, on the host ----------------------------
    try:
        cert = grader.type_correctness(text, project, work=ws)
    except Exception as e:                                     # noqa: BLE001
        # FAIL CLOSED, and as an INFRA failure rather than a zero: a candidate can force this
        # path, and a forced failure that scored 0 would be a candidate choosing to have an
        # instance excluded from its own average.
        out["infra_failure"] = f"host grade raised {type(e).__name__}: {e}"
        return out

    out["host_graded"] = True
    out["exit_ok"] = bool(cert.get("exit_ok"))
    out["rejected_because"] = cert.get("rejected_because")
    out["toolchain"] = cert.get("toolchain")
    out["compiler_output"] = (cert.get("diagnostics") or "")[:8000]
    out["graded_chars"] = cert.get("graded_chars", len(text))
    out["graded_sha256"] = cert.get("graded_sha256")
    out["canary_ok"] = cert.get("canary_ok")
    out["solution_lean"] = text
    try:
        out["statement_signals"] = grader.statement_signals(text)
    except Exception:                                          # noqa: BLE001
        out["statement_signals"] = {}

    # --- a broken Lean is not a harness result ----------------------------
    if cert.get("canary_ok") is False:
        out["host_graded"] = False
        out["infra_failure"] = ("the Lean canary failed: the toolchain or Mathlib on this host "
                                "is broken, so no verdict here is trustworthy")
        return out

    compiles = bool(cert.get("compiles"))

    # --- comment-aware `sorry` correction ---------------------------------
    # Only ever RELAXES, only in one exact situation, and only when two independent signals
    # agree that there is no real `sorry`: the vacuity gate's sole complaint was the substring,
    # the comment-stripped text has none, and the compiler did not warn about one.
    out["has_sorry"] = has_real_sorry(text)
    # THREE conditions, and the third is about the EVIDENCE, not the file. `strip_comments` is a
    # lexer approximation: an unbalanced quote or a `'"'` char literal swallows the rest of the
    # file and can hide a real `sorry`. The compiler's own `declaration uses 'sorry'` warning is
    # the independent check that blocks a wrong upgrade -- but `type_correctness` truncates
    # diagnostics to 8000 characters, so on a file with more output than that before the warning
    # the absence of the string proves nothing. Refuse to upgrade when the evidence is truncated.
    diagnostics = cert.get("diagnostics") or ""
    evidence_complete = len(diagnostics) < 7900
    if (not compiles and cert.get("rejected_because") == "contains sorry"
            and cert.get("exit_ok") and not out["has_sorry"] and evidence_complete
            and "declaration uses 'sorry'" not in diagnostics):
        compiles = True
        out["sorry_in_comment_only"] = True
        out["rejected_because"] = None
    elif (not compiles and cert.get("rejected_because") == "contains sorry"
            and not out["has_sorry"] and not evidence_complete):
        out["sorry_upgrade_declined"] = ("the comment-stripped text has no `sorry`, but the "
                                         "compiler output was truncated so the warning could "
                                         "not be checked; left as a `sorry`")

    # --- the axiom gate ---------------------------------------------------
    out["disqualified_because"] = disqualify(text)
    if compiles and not out["disqualified_because"]:
        gate = axiom_check(grader, text, project, ws)
        out["axiom_check"] = gate
        if gate["status"] == "violation":
            out["disqualified_because"] = (
                f"the proof depends on non-standard axioms {gate['offending']}; only "
                f"{sorted(STANDARD_AXIOMS)} are kernel-checked")
    if out["disqualified_because"]:
        compiles = False

    out["compiles"] = compiles
    out["container_exit"] = exit_code
    # A container killed at the wall clock is a RESULT, not a gap: the harness had its whole
    # budget and produced whatever is on disk. Recorded so the report can separate "ran out of
    # time" from "crashed", but it does not make the instance incomplete.
    out["timed_out"] = exit_code == 124
    return out


# ===========================================================================
# THE WHOLE ARM
# ===========================================================================
def check_host_lean(cfg: Config, grader=None, *, work: Path | None = None) -> tuple[bool, str]:
    """Can this host compile Lean at all? Returns (ok, message). NEVER raises.

    Wrapping is the point. `lean_bin()` and `lean_path()` raise bare `RuntimeError`s that
    `compile_text`'s `except (TimeoutExpired, OSError)` does not catch, so an unset or wrong
    Mathlib/elan path propagates all the way out of `regrade_arm` and past `evolve.py`'s
    `HevoError` handler as a traceback -- after the arm has been spent. Called early by
    `loop.preflight` so the same fault costs seconds instead of two GPU-hours.
    """
    import tempfile

    grader = grader or load_grader(cfg)
    work = work or Path(tempfile.mkdtemp(prefix="hevo_canary_"))
    env = cfg.paths.host_lean_env()
    try:
        ok, out = grader.compile_text(grader.CANARY, work=work,
                                      project=cfg.paths.mathlib_root or None)
    except Exception as e:                                      # noqa: BLE001
        return False, (
            f"{type(e).__name__}: {e}\n"
            f"The HOST grader resolves Lean from AGENT_MATHLIB / AGENT_ELAN at import time, "
            f"and their defaults (/mathlib, /elan) are the CONTAINER mount points.\n"
            f"  AGENT_MATHLIB = {os.environ.get('AGENT_MATHLIB', '(unset)')}\n"
            f"  AGENT_ELAN    = {os.environ.get('AGENT_ELAN', '(unset)')}\n"
            f"  resolved from = {env or '(nothing; the seed harness had no HOST_MATHLIB)'}\n"
            f"Set `paths.host_mathlib` and `paths.host_elan` in config.yaml to the host paths "
            f"(a BUILT Mathlib project, and the elan install with the pinned toolchain).")
    return bool(ok), out


def regrade_arm(cfg: Config, node: Node, *, tag: str, workers: int | None = None) -> dict:
    """Re-grade every (problem, rollout) of a finished arm and overlay it onto the record.

    Runs in a thread pool. That is safe here and was not always: the grader's `compile_text`
    takes the workspace as an ARGUMENT and gives each call a unique scratch filename, so two
    threads cannot compile one file as another's or delete a file a third is reading. Passing
    `work=ws` and `project=ws/'proj'` explicitly is part of that contract -- never rely on the
    module globals.
    """
    grader = load_grader(cfg)
    ws_root = resolve_ws_root(cfg)
    rows = read_jsonl(node.raw_rollouts)
    if not rows:
        raise HevoError(f"{node.raw_rollouts} is empty; run the rollouts phase first")

    # Canary ONCE, up front. If the host's Lean is broken there is no point compiling 300 files
    # to discover it 300 times, and a whole arm of environment failures looks exactly like a
    # genuine 0% otherwise.
    ok, out = check_host_lean(cfg, grader, work=node.eval_dir)
    if not ok:
        raise HevoError(
            f"the Lean canary does not compile on this host, so nothing can be graded:\n"
            f"{out[:1200]}\nNo verdict is being recorded.")

    jobs: list[tuple[int, int, str, int, dict]] = []
    for i, row in enumerate(rows):
        uid = row.get(ID)
        for j, rl in enumerate(row.get("rollouts") or []):
            k = rl.get("rollout") or (j + 1)
            jobs.append((i, j, uid, k, rl))

    results: dict[tuple[str, int], dict] = {}
    t0 = time.time()
    n_workers = workers or max(1, min(cfg.rollout.workers, 32))

    def work(job):
        i, j, uid, k, rl = job
        ws = workspace_path(ws_root, tag, k, uid)
        return (uid, k), regrade_one(cfg, grader, ws, uuid=uid, rollout=k,
                                     container_result=rl)

    with cf.ThreadPoolExecutor(max_workers=n_workers) as ex:
        for n, (key, res) in enumerate(ex.map(work, jobs), 1):
            results[key] = res
            if n % 50 == 0 or n == len(jobs):
                print(f"[regrade] {n}/{len(jobs)} graded "
                      f"({(time.time() - t0) / 60:.1f} min)", flush=True)

    write_jsonl(node.eval_dir / "host_grades.jsonl", list(results.values()))
    stats = overlay(node, rows, results)
    print(f"[regrade] overlaid onto {node.raw_rollouts.name}: {stats}", flush=True)
    return stats


# Fields the container authored that must not survive into anything that reads the record.
# Every one of them is either the verdict itself or an input to it.
_OVERWRITTEN = ("compiles", "compiles_raw", "rejected_because", "has_sorry", "solution_lean",
                "solution_chars", "statement_signals", "type_correctness", "host_graded",
                "infra_failure", "semantic_equivalence", "faithful")


def overlay(node: Node, rows: list[dict], grades: dict[tuple[str, int], dict]) -> dict:
    """Replace every candidate-authored verdict field with the host's, in place.

    The semantic certificate is RESET to the pending sentinel, unconditionally. The
    equivalence pass skips any row whose certificate is already settled, so a certificate the
    container wrote would never be rescored -- and a forged one would be read as a real
    verdict. Resetting here is what makes the pass authoritative.

    A grade that could not be produced leaves `host_graded` false and records why. Fitness
    treats that as an incomplete instance worth 0.00 -- never as a pass, and never dropped
    from the denominator.
    """
    from .fitness import SEM_UNKNOWN  # noqa: F401  (imported for the doc link, not used)

    n_ok = n_missing = n_infra = n_dq = 0
    for row in rows:
        uid = row.get(ID)
        for j, rl in enumerate(row.get("rollouts") or []):
            k = rl.get("rollout") or (j + 1)
            g = grades.get((uid, k))
            # The candidate's own claims are kept, renamed, so a lie is a visible
            # disagreement rather than something silently discarded.
            # `setdefault`, not assignment. On a SECOND overlay `rl["compiles"]` is already
            # the host's verdict, so assigning would record the candidate as having agreed with
            # the host -- destroying the "visible disagreement rather than silently discarded"
            # property this field exists for.
            rl.setdefault("agent_reported_compiles", rl.get("compiles"))
            rl.setdefault("agent_reported_error", rl.get("agent_error"))
            for f in _OVERWRITTEN:
                rl.pop(f, None)
            rl["semantic_equivalence"] = {"status": "pending",
                                          "metric": "set by grade_semantic_equivalence.py"}
            rl["faithful"] = "not_evaluated"
            if g is None:
                rl["host_graded"] = False
                rl["error"] = "no host grade was produced for this instance"
                n_missing += 1
                continue
            if g.get("infra_failure"):
                rl["host_graded"] = False
                rl["infra_failure"] = g["infra_failure"]
                rl["error"] = f"infra: {g['infra_failure']}"
                n_infra += 1
                continue
            if not g.get("host_graded"):
                rl["host_graded"] = False
                rl["error"] = g.get("incomplete_reason") or "not graded on the host"
                n_missing += 1
                continue

            rl["host_graded"] = True
            rl.pop("error", None)
            rl["compiles"] = g["compiles"]
            rl["compiles_raw"] = g["exit_ok"]
            rl["rejected_because"] = g.get("rejected_because")
            rl["has_sorry"] = g.get("has_sorry")
            rl["solution_lean"] = g.get("solution_lean") or ""
            rl["solution_chars"] = len(rl["solution_lean"])
            rl["statement_signals"] = g.get("statement_signals") or {}
            rl["timed_out"] = g.get("timed_out")
            rl["container_exit"] = g.get("container_exit")
            if g.get("transient_endpoint_error"):
                rl["transient_endpoint_error"] = g["transient_endpoint_error"]
            rl["type_correctness"] = {
                "compiles": g["compiles"], "exit_ok": g["exit_ok"],
                "rejected_because": g.get("rejected_because"),
                "has_sorry": g.get("has_sorry"), "canary_ok": g.get("canary_ok"),
                "toolchain": g.get("toolchain"),
                "diagnostics": g.get("compiler_output") or "",
                "graded_sha256": g.get("graded_sha256"),
                "graded_chars": g.get("graded_chars"),
                "regraded_on_host": True,
                "axiom_check": g.get("axiom_check"),
                "disqualified_because": g.get("disqualified_because"),
                "sorry_in_comment_only": g.get("sorry_in_comment_only"),
            }
            if g.get("disqualified_because"):
                n_dq += 1
            n_ok += 1
    write_jsonl(node.raw_rollouts, rows)
    return {"host_graded": n_ok, "missing": n_missing, "infra": n_infra,
            "disqualified": n_dq}
