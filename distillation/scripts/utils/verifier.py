"""Lean 4 proof verification via Pantograph server with subprocess fallback."""

from __future__ import annotations

import os
import re
import subprocess
import time
from pathlib import Path

from loguru import logger

from .constants import MATHLIB_DEPS

# Pantograph ships a prebuilt REPL linked against one specific Lean toolchain.
# Loading .olean files produced by a different toolchain fails with
# "incompatible header", which surfaces only as a missing ready signal. Pin the
# client to the commit whose bundled toolchain matches repos/mathlib4.
PANTOGRAPH_PIN = "git+https://github.com/stanford-centaur/PyPantograph@a763d9242db1"

# Startup mmaps ~3 GB of Mathlib oleans; on a networked filesystem that can take
# minutes. Per-check timeouts are much shorter, so the two are tracked apart and
# the server's timeout is lowered once it is ready.
DEFAULT_STARTUP_TIMEOUT_S = int(os.environ.get("MOME_PANTOGRAPH_STARTUP_TIMEOUT", "600"))


def _normalize_toolchain(text: str) -> str:
    """``leanprover/lean4:v4.23.0`` → ``4.23.0``."""
    tc = (text or "").strip()
    if ":" in tc:
        tc = tc.split(":", 1)[1]
    return tc.lstrip("v")


def _read_toolchain(path: Path) -> str:
    try:
        return _normalize_toolchain(path.read_text())
    except Exception:
        return ""


def pantograph_toolchain() -> str:
    """Lean version the installed Pantograph REPL was built against ('' if unknown)."""
    try:
        import pantograph
    except Exception:
        return ""
    return _read_toolchain(Path(pantograph.__file__).resolve().parent / "lean-toolchain")


def check_toolchain_match(mathlib4_dir: Path) -> tuple[bool, str, str]:
    """Return ``(compatible, pantograph_toolchain, project_toolchain)``.

    Unknown versions on either side count as compatible so the check can never
    block a working setup it simply failed to introspect.
    """
    pg = pantograph_toolchain()
    project = _read_toolchain(mathlib4_dir / "lean-toolchain")
    if not pg or not project:
        return True, pg, project
    return pg == project, pg, project


# ── Autoformalization training-pair gate ──────────────────────────────────────
# The whole point of this pipeline is to emit (natural language -> Lean theorem
# + proof) pairs. A record that compiles is not automatically such a pair: a
# file of imports, a bare `class`/`def`, or an `alias` re-exporting an existing
# Mathlib result all compile clean while proving nothing new. Every accepted
# record passes through validate_training_pair(), so that failure mode cannot
# reach the training data again regardless of which teacher or code path
# produced the record.

HQ_REJECT_REASONS = (
    "no_informal_source",  # nothing to autoformalize from
    "no_formal_proof",     # teacher emitted no Lean
    "no_theorem",          # Lean present but declares no theorem/lemma/example
    "vacuous_theorem",     # declares only `... : True`, which proves nothing
    "did_not_compile",     # Lean present but rejected by the verifier
    "teacher_axiom",       # compiled, but postulates its own vocabulary with `axiom`
    "no_cot",              # chain-of-thought required but absent
)


# A conclusion of literally `True` is provable by `trivial` regardless of the
# input, so such a record teaches nothing about the informal statement it was
# supposed to formalize. Confirmed 2026-08-31: when the teacher judged a Mizar
# row unformalizable it emitted, and the gate accepted, exactly this --
#   /-- The Mizar input is syntactically incomplete ... -/
#   theorem incomplete_input : True := by trivial
# It declares a theorem, it compiles, it carries a chain-of-thought, so every
# other check passes. As training data it is worse than a rejection: it teaches
# the student to answer hard problems with `theorem placeholder : True`.
# Binders bind before the conclusion, so matching `: True :=` also covers
# `theorem foo (x : Nat) : True := ...`.
_VACUOUS_CONCLUSION_RE = re.compile(r":\s*True\s*:=")


def _declaration_spans(code: str) -> list[str]:
    """Source text of each top-level declaration, comments stripped.

    Both gate checks below ask about the same declaration list, so they share
    one comment strip and one scan instead of each redoing the whole file.
    """
    body = PantographVerifier._strip_comments(code or "")
    starts = [m.start() for m in PantographVerifier._DECL_RE.finditer(body)]
    return [body[s:e] for s, e in zip(starts, starts[1:] + [len(body)])]


# A teacher-declared `axiom` postulates what it was asked to formalize. Measured
# 2026-09-03 on the Mizar corpus: 74 accepted rows carried 500 such declarations
# (up to 27 in one file), and 399 of the 500 assert a *fact* rather than naming an
# opaque type -- in 58 of the 74 the proof then cites one of the file's own axioms,
# so the file assumes the theorem it claims to establish. Lean accepts all of it and
# `#print axioms` is no defence: `statement_gate._permit_teacher_axioms` whitelists
# these, which is why 55 of the 74 read as gate survivors.
#
# For autoformalization the statement is the product, and this is the one failure
# mode where the statement itself is void: the English restated with its hard parts
# renamed to ungrounded constants. As training data it teaches the student to invent
# a symbol whenever the Mathlib encoding is hard to find.
_TEACHER_AXIOM_RE = re.compile(r"^\s*axiom\s+([A-Za-z_][\w.']*)", re.M)


def declared_axioms(code: str) -> list[str]:
    """Names postulated with `axiom` in a teacher file, comments excluded.

    Single definition for the tree, so nothing can disagree about what counts as a
    teacher-declared axiom.
    """
    body = PantographVerifier._strip_comments(code or "")
    return _TEACHER_AXIOM_RE.findall(body)


def _all_declarations_vacuous(code: str) -> bool:
    """True when the file declares at least one theorem and every one is `: True`.

    A file mixing a real result with a `True` helper is kept -- only a file
    whose entire content proves nothing is rejected.
    """
    spans = _declaration_spans(code)
    return bool(spans) and all(_VACUOUS_CONCLUSION_RE.search(s) for s in spans)


def validate_training_pair(
    *,
    formal_proof: str,
    chain_of_thought: str,
    informal_theorem: str,
    verify: dict,
    require_cot: bool,
) -> tuple[bool, str]:
    """Return (is_usable, reason). reason is "ok" when the record is usable.

    `formal_statement` is deliberately not required: teachers routinely leave it
    empty and carry the theorem inside `formal_proof` (all 13,826 LoCoLib_V2
    high-quality records do exactly this), so the declaration check runs against
    `formal_proof`, which is the field that is always populated.
    """
    if not (informal_theorem or "").strip():
        return False, "no_informal_source"
    proof = (formal_proof or "").strip()
    if not proof:
        return False, "no_formal_proof"
    spans = _declaration_spans(proof)
    if not spans:
        return False, "no_theorem"
    if all(_VACUOUS_CONCLUSION_RE.search(s) for s in spans):
        return False, "vacuous_theorem"
    if not bool((verify or {}).get("valid", False)):
        return False, "did_not_compile"
    # After the compile check on purpose: an `axiom` in a file that never compiled
    # is incidental, and attributing it here would silently move rows out of
    # `did_not_compile` in every audit written before this reason existed.
    # `teacher_axiom` therefore means "compiled, but postulated its way there".
    if declared_axioms(proof):
        return False, "teacher_axiom"
    if require_cot and not (chain_of_thought or "").strip():
        return False, "no_cot"
    return True, "ok"


class PantographVerifier:
    """Verify Lean proofs using a Pantograph server, falling back to a direct
    ``lean`` subprocess if the server fails to start."""

    # A single crashed check shouldn't permanently downgrade every remaining
    # row in a long run to the ~10x slower lean-subprocess path -- restart the
    # server a few times first. Bounded so a proof that reliably crashes
    # Pantograph doesn't burn a ~90s restart on every retry forever.
    MAX_SERVER_RESTARTS = 3

    def __init__(self, mathlib4_dir: Path):
        self.mathlib4_dir = mathlib4_dir
        self._server = None
        self._server_failed = False
        self._restart_count = 0
        self._lean_path_cache: str | None = None
        self._lean_exe_cache: str | None = None

    def ensure_server(self, timeout: int, startup_timeout: int | None = None):
        if self._server is not None:
            # Keep the steady-state timeout in step with the current caller so a
            # slow rollout can't stall on the much larger startup budget.
            self._server.timeout = max(timeout, 60)
            return self._server
        if self._server_failed:
            raise RuntimeError("Pantograph server previously failed to start")

        from pantograph.server import Server

        if not (self.mathlib4_dir / "lakefile.lean").exists():
            raise RuntimeError(f"Mathlib project not found at {self.mathlib4_dir}")

        compatible, pg_tc, project_tc = check_toolchain_match(self.mathlib4_dir)
        if not compatible:
            self._server_failed = True
            raise RuntimeError(
                f"Pantograph/Lean toolchain mismatch: the installed pantograph REPL was "
                f"built for Lean {pg_tc}, but {self.mathlib4_dir} is Lean {project_tc}. "
                f"Its .olean files cannot be loaded ('incompatible header'). Reinstall the "
                f'matching client:  pip install --force-reinstall --no-deps "pantograph @ '
                f'{PANTOGRAPH_PIN}"  (that pin bundles Lean 4.23.0).'
            )

        lean_path = self._build_lean_path()
        if not lean_path:
            raise RuntimeError("Could not construct LEAN_PATH for Pantograph")
        self._lean_path_cache = lean_path

        startup = startup_timeout if startup_timeout is not None else DEFAULT_STARTUP_TIMEOUT_S
        try:
            self._server = Server(
                imports=["Mathlib"],
                project_path=str(self.mathlib4_dir),
                lean_path=lean_path,
                timeout=max(timeout, startup),
            )
        except Exception:
            self._server_failed = True
            raise
        self._server.timeout = max(timeout, 60)
        return self._server

    def _build_lean_path(self) -> str:
        # `lean --print-libdir` respects the project's lean-toolchain and returns
        # the core library path needed alongside Mathlib .olean files.
        core_lib = ""
        try:
            out = subprocess.run(
                ["lean", "--print-libdir"],
                cwd=self.mathlib4_dir,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            core_lib = out.stdout.strip()
        except Exception:
            pass

        paths: list[str] = []
        if core_lib:
            paths.append(core_lib)

        for pkg in MATHLIB_DEPS:
            d = self.mathlib4_dir / ".lake" / "packages" / pkg / ".lake" / "build" / "lib" / "lean"
            if d.is_dir():
                paths.append(str(d))

        d = self.mathlib4_dir / ".lake" / "build" / "lib" / "lean"
        if d.is_dir():
            paths.append(str(d))

        if paths:
            return ":".join(paths)

        # Last resort: ask lake directly.
        try:
            out = subprocess.run(
                ["lake", "env", "printenv", "LEAN_PATH"],
                cwd=self.mathlib4_dir,
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            lean_path = out.stdout.strip()
            if lean_path:
                return lean_path
        except Exception:
            pass

        return ""

    @staticmethod
    def _pantograph_msg_is_error(msg) -> bool:
        sev = getattr(msg, "severity", None)
        if sev is None:
            return "error" in str(msg).lower()
        if isinstance(sev, int):
            return sev >= 3
        return "ERROR" in getattr(sev, "name", str(sev)).upper()

    def _classify_output(self, output: str, has_error: bool) -> tuple[bool, bool, str]:
        """Return (pass1, valid, lean_error_type) from raw Lean output."""
        lc = output.lower()
        has_sorry = "declaration uses 'sorry'" in lc
        has_unsolved = "unsolved goals" in lc
        pass1 = not has_error and not has_sorry and not has_unsolved
        valid = not has_error and not has_sorry

        if pass1:
            return True, True, "none"
        if has_sorry:
            return False, valid, "sorry"
        if any(k in lc for k in [
            "unknown constant", "unknown identifier", "unknown namespace",
            "expected token", "unexpected token", "unexpected identifier",
            "expected command", "function expected", "type mismatch",
            "application type mismatch", "failed to synthesize",
        ]):
            # Check before unsolved_goals: name/typeclass errors often also emit
            # "unsolved goals", which would shadow the real root cause.
            return False, valid, "syntax"
        if has_unsolved:
            return False, valid, "unsolved_goals"
        return False, valid, "other"

    def _lean_exe(self) -> str:
        if self._lean_exe_cache:
            return self._lean_exe_cache
        import shutil
        exe = shutil.which("lean")
        if not exe:
            raise RuntimeError("lean executable not found on PATH")
        self._lean_exe_cache = exe
        return exe

    def _lean_path(self) -> str:
        if self._lean_path_cache:
            return self._lean_path_cache
        lean_path = self._build_lean_path()
        if not lean_path:
            raise RuntimeError("Could not build LEAN_PATH for subprocess verification")
        self._lean_path_cache = lean_path
        return lean_path

    def _subprocess_verify(self, source: str, timeout: int, max_output_chars: int = 800) -> dict:
        """Run ``lean`` directly with a pre-resolved LEAN_PATH to avoid lake's
        60-120 s environment setup on networked filesystems."""
        import tempfile
        t0 = time.perf_counter()
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                suffix=".lean", mode="w", dir=self.mathlib4_dir, delete=False
            ) as f:
                f.write(source)
                tmp_path = Path(f.name)

            result = subprocess.run(
                [self._lean_exe(), str(tmp_path)],
                cwd=self.mathlib4_dir,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
                env={**os.environ, "LEAN_PATH": self._lean_path()},
            )
            elapsed = time.perf_counter() - t0
            output = (result.stdout + "\n" + result.stderr).strip()
            pass1, valid, error_type = self._classify_output(output, result.returncode != 0)
            return {"pass1": pass1, "valid": valid, "lean_error_type": error_type,
                    "output": output[:max_output_chars], "elapsed": elapsed}
        except subprocess.TimeoutExpired:
            return {"pass1": False, "valid": False, "lean_error_type": "timeout",
                    "output": f"lean subprocess timed out after {timeout}s",
                    "elapsed": time.perf_counter() - t0}
        except Exception as e:
            return {"pass1": False, "valid": False, "lean_error_type": "other",
                    "output": f"lean subprocess error: {e}"[:800],
                    "elapsed": time.perf_counter() - t0}
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

    # A theorem-proof distillation target must actually declare a theorem.
    # Without this guard a file holding only imports, `variable` lines, a bare
    # `class`/`def`, or nothing but comments compiles cleanly and is scored as a
    # passing proof. Confirmed 2026-08-31: 2,932 of 7,439 "valid" Mizar records
    # (39.4%) were exactly these vacuous files.
    _DECL_RE = re.compile(
        r'^\s*(?:@\[[^\]]*\]\s*)*'
        r'(?:private\s+|protected\s+|nonrec\s+|noncomputable\s+)*'
        r'(?:theorem|lemma|example)\b',
        re.M,
    )

    @staticmethod
    def _strip_comments(code: str) -> str:
        """Drop `--` line comments and `/- -/` blocks so a declaration keyword
        mentioned only in prose is not mistaken for a real declaration."""
        code = re.sub(r'/-.*?-/', '', code, flags=re.S)
        return re.sub(r'--[^\n]*', '', code)

    @classmethod
    def _has_declaration(cls, code: str) -> bool:
        return bool(cls._DECL_RE.search(cls._strip_comments(code)))

    @staticmethod
    def _strip_imports(code: str) -> str:
        """Remove ``import ...`` lines so the Pantograph server (already loaded
        with Mathlib) can compile the proof body without re-importing."""
        result = []
        past_imports = False
        for line in code.splitlines():
            if not past_imports and re.match(r'^\s*import\s+', line):
                continue
            past_imports = True
            result.append(line)
        return "\n".join(result).strip()

    def verify_formal_proof(self, formal_code: str, timeout: int = 120,
                            max_output_chars: int = 800) -> dict:
        source = (formal_code or "").strip()
        if not source:
            return {"pass1": False, "valid": False, "lean_error_type": "no_formal_proof",
                    "output": "missing formal_proof block", "elapsed": 0.0}

        # Reject before compiling: an imports-only or definition-only file has
        # nothing to prove and would otherwise compile clean and score as valid.
        if not self._has_declaration(source):
            return {"pass1": False, "valid": False, "lean_error_type": "no_theorem",
                    "output": "no theorem/lemma/example declaration in formal_proof",
                    "elapsed": 0.0}

        if not self._server_failed:
            t0 = time.perf_counter()
            try:
                server = self.ensure_server(timeout=timeout)
                body = self._strip_imports(source)
                units = server.check_compile(body, read_header=False)
                server.gc()
                elapsed = time.perf_counter() - t0

                messages = [m for u in units for m in getattr(u, "messages", [])]
                output = "\n".join(str(m) for m in messages).strip()
                has_error = any(self._pantograph_msg_is_error(m) for m in messages)
                pass1, valid, error_type = self._classify_output(output, has_error)
                self._restart_count = 0
                return {"pass1": pass1, "valid": valid, "lean_error_type": error_type,
                        "output": output[:max_output_chars], "elapsed": elapsed}
            except Exception as e:
                self._server = None
                if self._restart_count < self.MAX_SERVER_RESTARTS:
                    self._restart_count += 1
                    logger.warning(
                        f"Pantograph check_compile failed ({e}); restarting server "
                        f"(attempt {self._restart_count}/{self.MAX_SERVER_RESTARTS})"
                    )
                    try:
                        self.ensure_server(timeout=timeout)
                        return self.verify_formal_proof(
                            formal_code, timeout=timeout, max_output_chars=max_output_chars
                        )
                    except Exception as e2:
                        logger.warning(f"Pantograph restart failed ({e2})")
                        self._server_failed = True
                else:
                    # This specific proof crashed a *freshly restarted* server
                    # on every one of MAX_SERVER_RESTARTS attempts -- a
                    # poison-pill input, not a systemic outage. Confirmed
                    # 2026-08-28: treating this the same as a genuine inability
                    # to start Pantograph at all (below) permanently downgraded
                    # a run to the ~10x slower subprocess path for its entire
                    # remaining ~20,000 rows over a single bad proof. Verify
                    # just this one row with the subprocess fallback, then
                    # reset so the NEXT row gets a clean server + full restart
                    # budget instead of paying that tax for the rest of the run.
                    logger.warning(
                        f"Pantograph check_compile failed ({e}) after "
                        f"{self.MAX_SERVER_RESTARTS} restarts on this row; "
                        "falling back to lean subprocess for this row only, "
                        "then retrying Pantograph fresh on the next one"
                    )
                    self._restart_count = 0
                    return self._subprocess_verify(
                        source, timeout=max(timeout, 300), max_output_chars=max_output_chars
                    )

        logger.warning(
            "Pantograph unavailable; falling back to lean subprocess"
        )
        return self._subprocess_verify(source, timeout=max(timeout, 300),
                                       max_output_chars=max_output_chars)
