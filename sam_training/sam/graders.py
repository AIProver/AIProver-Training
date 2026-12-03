"""Adapters over the repo's graders. Nothing here decides correctness.

    LeanGrader   harness_runner.grade_type_correctness.type_correctness  (the RL reward's grader)
    BEqGrader    harness_runner.grade_semantic_equivalence.score_one     (BEq+ vs gold Lean)
    extract_lean evaluation.evaluate.extract_lean_from_llm_output  (the baselines' extractor)

What this module adds: staging the Lean project to node-local disk, the env contract the
graders read, a thread pool, and two facts the extractor does not decide -- whether an
unclosed fence means the generation was cut off, and whether bare Lean (which is what
SAM trains on) counts as an answer.
"""

import os
import re
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from .config import CONFIG

_STAGED = {}


def stage(project):
    """Copy the Lean project to node-local disk once; fall back to the original path."""
    src = Path(project)
    if str(src) in _STAGED:
        return _STAGED[str(src)]
    dst = Path(os.environ.get("TMPDIR") or "/tmp") / f"sam_lean_{src.name}"
    try:
        if not (dst / ".lake").is_dir():
            print(f"[lean] staging {src} -> {dst} (once)", flush=True)
            shutil.copytree(src, dst, dirs_exist_ok=True, symlinks=True)
        _STAGED[str(src)] = str(dst)
    except Exception as exc:
        print(f"[lean] WARNING: staging failed ({exc}); using {src}", flush=True)
        _STAGED[str(src)] = str(src)
    return _STAGED[str(src)]


# ---------------------------------------------------------------------------
# extraction
# ---------------------------------------------------------------------------
_LEAN_FENCE = re.compile(r"```lean\b(?!4)")
_BARE = re.compile(r"^\s*(import|theorem|lemma|def|example|open|namespace|instance)\b", re.M)
STATUSES = ("fenced", "bare", "truncated", "empty", "none")


def normalize_fences(text):
    """```lean -> ```lean4, which is the only fence the repo's extractor accepts."""
    return _LEAN_FENCE.sub("```lean4", text or "")


def extract_lean(text):
    """-> (lean_code, status). status in STATUSES.

    `truncated`: a fence was opened and never closed, i.e. the generation was cut off; the
    fragment is NOT graded, because grading it would report a length failure as a syntax
    failure. `bare`: no fence, but the text reads as a Lean file -- SAM's CE target is bare
    Lean, so this is the trained model's normal output.
    """
    from evaluation.evaluate import extract_lean_from_llm_output
    t = (text or "").strip()
    if not t:
        return "", "empty"
    if "```" in t and t.count("```") % 2 == 1:
        return "", "truncated"
    code = extract_lean_from_llm_output(normalize_fences(t))
    if not code.startswith("[PARSE ERROR"):
        return code.strip(), "fenced"
    if _BARE.search(t):
        return t, "bare"
    return "", "none"


def for_scorer(text):
    """What goes into `LLM_Output#k` for the baseline pipeline. Fenced output passes
    through (fence normalised); bare Lean gets the fence the pipeline's regex requires;
    truncated or empty text is passed verbatim so it fails there as it should. The
    verbatim text is kept beside it under `SAM_RawOutput#k`."""
    code, status = extract_lean(text)
    if status == "bare":
        return f"```lean4\n{code}\n```"
    if status == "fenced":
        return normalize_fences(text)
    return text or ""


# ---------------------------------------------------------------------------
# type correctness + vacuity
# ---------------------------------------------------------------------------
@dataclass
class Verdict:
    compiles: bool           # elaborates (the grader's exit_ok)
    ok: bool                 # elaborates AND is not vacuous (the grader's `compiles`)
    vacuous: str | None      # the grader's rejected_because
    error: str
    canary_ok: bool | None = None

    def as_dict(self):
        return {"compiles": self.compiles, "ok": self.ok, "vacuous": self.vacuous,
                "error": self.error[:400]}


class LeanGrader:
    """The RL reward's grader, run in threads against a node-local project.

    Name mapping, because the grader folds vacuity into its own `compiles`:
        ours `compiles` = grader `exit_ok`      (lean exited 0)
        ours `ok`       = grader `compiles`     (exit 0 AND rejected_because is None)
    """

    def __init__(self, project=None, workers=8, stage_local=True, timeout=600, elan=None):
        p = project or CONFIG.lean_project
        if not p:
            raise ValueError("no Lean project: pass --lean-project or set SAM_LEAN_PROJECT")
        self.project = Path(stage(p) if stage_local else p)
        self.work = Path(tempfile.mkdtemp(prefix="sam_grade_"))
        self.workers = workers
        elan = Path(elan or os.environ.get("AGENT_ELAN") or Path.home() / ".elan")
        # The grader reads its paths from the environment at import; set both the env (for
        # any subprocess) and the module attributes (in case it was imported earlier).
        os.environ["AGENT_ELAN"] = str(elan)
        os.environ["AGENT_MATHLIB"] = str(self.project)
        os.environ["AGENT_COMPILE_TIMEOUT"] = str(timeout)
        from harness_runner import grade_type_correctness as gtc
        gtc.ELAN, gtc.MATHLIB, gtc.COMPILE_TIMEOUT = elan, self.project, timeout
        self._gtc = gtc
        self.toolchain = gtc.pinned_toolchain(self.project)
        self.lean_bin = gtc.lean_bin(self.project)          # raises if the pin is absent
        ok, out = gtc.compile_text(gtc.CANARY, work=self.work, project=self.project)
        if not ok:
            raise RuntimeError("Lean environment cannot compile the canary, so every "
                               f"verdict would be a false negative:\n{out[:600]}")

    def grade(self, code):
        """One file -> Verdict. Never raises; a dead environment is a verdict with
        canary_ok=False, which `score` refuses to count."""
        d = self._gtc.type_correctness(code or "", project=self.project, work=self.work)
        return Verdict(compiles=bool(d["exit_ok"]), ok=bool(d["compiles"]),
                       vacuous=d["rejected_because"],
                       error="" if d["exit_ok"] else str(d["diagnostics"])[:400],
                       canary_ok=d["canary_ok"])

    def grade_many(self, codes):
        with ThreadPoolExecutor(self.workers) as ex:
            return list(ex.map(self.grade, codes))


# ---------------------------------------------------------------------------
# BEq+ statement equivalence vs gold Lean
# ---------------------------------------------------------------------------
class BEqGrader:
    """The repo's BEq+ over a persistent lean-interact server. Contexts are cached."""

    def __init__(self, project=None, timeout=60, env_timeout=1200, memory_fraction=1.5):
        from lean_interact import AutoLeanServer, Command, LeanREPLConfig
        from lean_interact.project import LocalProject
        from harness_runner.grade_semantic_equivalence import BASE_IMPORT, score_one
        p = project or CONFIG.lean_project
        if not p:
            raise ValueError("no Lean project: pass --lean-project or set SAM_LEAN_PROJECT")
        self._Command, self._score_one = Command, score_one
        self.timeout, self.env_timeout = timeout, env_timeout
        cfg = LeanREPLConfig(project=LocalProject(directory=stage(p), auto_build=False),
                             verbose=False)
        self.server = AutoLeanServer(config=cfg, max_total_memory=memory_fraction,
                                     max_process_memory=None)
        out = self.server.run(Command(cmd=BASE_IMPORT), timeout=env_timeout,
                              add_to_session_cache=True)
        self.base = getattr(out, "env", None)
        if self.base is None:
            raise RuntimeError(f"could not import Mathlib for BEq+: {str(out)[:300]}")
        self._env = {"": self.base}

    def _get_env(self, context):
        if context in self._env:
            return self._env[context]
        out = self.server.run(self._Command(cmd=context, env=self.base),
                              timeout=self.env_timeout, add_to_session_cache=True)
        env = getattr(out, "env", None)
        if env is not None and any(getattr(m, "severity", None) == "error"
                                   for m in (getattr(out, "messages", None) or [])):
            env = None
        self._env[context] = env
        return env

    def equivalent(self, generated, gold):
        """-> (True | False | None, certificate). None is UNKNOWN, which is not False."""
        try:
            cert = self._score_one(generated, gold, self.server, self._get_env, self.timeout)
        except Exception as exc:
            cert = {"status": "error", "reason": f"{type(exc).__name__}: {exc}"[:300]}
        if not isinstance(cert, dict) or cert.get("status") not in ("ok", "done", "settled", None):
            return None, cert
        v = cert.get("beq_plus")
        return (bool(v) if v is not None else None), cert
