"""Numina-Lean-Agent helpers for step1 inference (numina_code backend).

Third agentic arm. The other two arms ask a model for a fenced ```lean4 block in
one shot; Numina is a file-editing agent -- it writes into a `.lean` file that
lives inside a built Lake project, compiles it with `lean_check.py`, and loops
until the file is clean. So the adapter has three jobs:

  1. Stage a per-sample scratch directory INSIDE the Lean project (the skills
     walk up from the target file to find `lakefile.toml` + `lean-toolchain`;
     a file outside a project fails to compile).
  2. Run the agent via `pnp_bridge.py` under the Numina repo's OWN virtualenv --
     that repo needs fire/yaml/google-genai, which are not in ~/lean_env311.
  3. Harvest the final file contents and re-wrap them in the
     `<formal_proof>` + ```lean4 envelope the rest of the pipeline parses, so
     step2a/2b/2c and step3 work unchanged.

Usage/cost: the bridge returns per-round `claude_usage` from Claude Code's
result messages, which we sum into one ledger row per round plus a per-sample
roll-up. Skill-level model calls (informal_prover, discussion_partner, code_golf)
log themselves from inside the Numina repo, writing to the same $USAGE_LOG.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RESULT_SENTINEL = "__PNP_BRIDGE_RESULT__"

DEFAULT_PARALLEL_SAMPLES = 4
DEFAULT_MAX_ROUNDS = 6
# Per-sample ceiling. The agent loop can run many Lean compiles per round, so
# this is generous compared with the one-shot arms' 1800s.
DEFAULT_SAMPLE_TIMEOUT = 5400


def _repo_root() -> Path:
    return Path(os.getenv("NUMINA_REPO", str(Path.home() / "numina-lean-agent")))


def _venv_python() -> Path:
    explicit = os.getenv("NUMINA_PYTHON")
    if explicit:
        return Path(explicit)
    return _repo_root() / ".venv" / "bin" / "python"


def _lean_project() -> Path:
    return Path(
        os.getenv("NUMINA_LEAN_PROJECT", str(_repo_root() / "projects" / "locolib"))
    )


TASK_PROMPT_TEMPLATE = """Your task is to take an informal theorem and proof written in \
natural language and autoformalize it in Lean 4 (version 4.23.0), writing the result \
into the target file shown above.

Here is the informal theorem and proof in natural language:
{nl_pair}

Requirements:
- Write the COMPLETE Lean 4 formalization into the target file: the imports/header, the
  theorem statement, and a full proof. The file must compile on its own.
- The formal statement must faithfully capture the informal theorem. Do NOT weaken it,
  do NOT specialise it to easier hypotheses, and do NOT restate it as something you find
  easier to prove. Faithfulness of the statement matters as much as the proof closing.
- `import Mathlib` is available and already built; use standard Mathlib conventions.
- NO `sorry`, NO `admit`, NO new `axiom`, and NO `native_decide`. Do not raise
  `maxHeartbeats` to brute-force a `decide`; write a real proof instead.
- Verify with `python skills/cli/lean_check.py <target file>` after every edit. Do not
  use `lake build`.
- Leave the target file containing exactly the final formalization (header, statement,
  proof). Do not leave scratch experiments, alternative attempts, or commented-out
  variants behind.

At the very end of your response, include exactly one line:

END_REASON:{{reason}}

where {{reason}} is:
- COMPLETE - the target file compiles with no errors and contains no `sorry`
- LIMIT - you stopped early, or errors/sorries remain
"""

SEED_FILE_CONTENTS = """import Mathlib

-- Replace this comment with the formalized theorem and its proof.
"""


def _stage_sample(tag: str) -> Path:
    """Create a scratch directory inside the Lean project and seed the target file."""
    root = _lean_project() / "PnPRuns" / f"{tag}_{uuid.uuid4().hex[:8]}"
    root.mkdir(parents=True, exist_ok=True)
    target = root / "Attempt.lean"
    target.write_text(SEED_FILE_CONTENTS, encoding="utf-8")
    return target


def _parse_bridge_result(stdout: str) -> dict | None:
    """Pull the sentinel JSON line out of the bridge's (noisy) stdout."""
    for line in reversed(stdout.splitlines()):
        if line.startswith(RESULT_SENTINEL):
            try:
                return json.loads(line[len(RESULT_SENTINEL):])
            except json.JSONDecodeError:
                return None
    return None


def _strip_fences(text: str) -> str:
    """Drop a stray ```lean4 fence if the agent wrote one into the .lean file."""
    lines = [ln for ln in text.splitlines() if not ln.strip().startswith("```")]
    return "\n".join(lines).strip()


def _wrap_as_formal_proof(lean_text: str) -> str:
    """Re-wrap harvested Lean in the envelope step2a's extractor expects.

    step2a scores any output without a ```lean4 fence as a syntax failure, so
    this wrapping is load-bearing, not cosmetic.
    """
    return (
        "<formal_proof>\n```lean4\n" + _strip_fences(lean_text) + "\n```\n</formal_proof>"
    )


def _sum_usage(usage_rounds: list[dict]) -> dict:
    """Sum per-round usage.

    Rounds 2+ may be issued as `claude -c -p` (a resumed session). Claude Code
    reports usage per invocation, not cumulatively across the resumed history --
    a resumed round shows its re-read context under cache_read_input_tokens
    rather than re-billing it as fresh input -- so summing is correct. Each
    round is also logged individually so this can be re-derived either way.
    """
    fields = (
        "input_tokens",
        "output_tokens",
        "cache_read_input_tokens",
        "cache_creation_input_tokens",
        "num_turns",
        "duration_api_ms",
    )
    out = {f: 0 for f in fields}
    cost = 0.0
    have_cost = False
    for r in usage_rounds:
        for f in fields:
            v = r.get(f) or 0
            try:
                out[f] += v
            except TypeError:
                pass
        c = r.get("total_cost_usd")
        if isinstance(c, (int, float)):
            cost += c
            have_cost = True
    if have_cost:
        out["total_cost_usd"] = round(cost, 6)
    return out


def query_numina(
    nl_pair: str,
    model: str,
    n_samples: int = 1,
    max_rounds: int | None = None,
    max_parallel: int = DEFAULT_PARALLEL_SAMPLES,
    keep_workspaces: bool = False,
    timeout: int | None = None,
    row_tag: str = "row",
) -> list[str]:
    """Run n_samples independent Numina agent sessions concurrently.

    Returns one output string per sample, each either a `<formal_proof>` envelope
    or an `ERROR [...]` marker the downstream parser treats as a parse failure.
    """
    import usage_accounting as UA

    repo = _repo_root()
    python = _venv_python()
    bridge = repo / "pnp_bridge.py"
    if not bridge.is_file():
        raise SystemExit(f"ERROR: Numina bridge not found at {bridge}")
    if not python.is_file():
        raise SystemExit(
            f"ERROR: Numina venv python not found at {python}. "
            "Run `uv sync` in the Numina repo or set NUMINA_PYTHON."
        )

    rounds = int(max_rounds if max_rounds is not None else
                 os.getenv("NUMINA_MAX_ROUNDS", DEFAULT_MAX_ROUNDS))
    sample_timeout = int(timeout if timeout is not None else
                         os.getenv("NUMINA_SAMPLE_TIMEOUT", DEFAULT_SAMPLE_TIMEOUT))
    results_root = Path(
        os.getenv("NUMINA_RESULT_DIR", str(repo / "results" / "pnp_step1"))
    )

    def _one(i: int) -> str:
        tag = f"{row_tag}_s{i}"
        target = _stage_sample(tag)
        workdir = target.parent
        task_id = workdir.name
        prompt_file = workdir / "prompt.txt"
        prompt_file.write_text(
            TASK_PROMPT_TEMPLATE.format(nl_pair=nl_pair), encoding="utf-8"
        )
        job_file = workdir / "job.json"
        job_file.write_text(
            json.dumps(
                {
                    "lean_file": str(target),
                    "prompt_file": str(prompt_file),
                    "result_dir": str(results_root),
                    "task_id": task_id,
                    "cwd": str(repo),  # Claude Code resolves .claude/skills from here
                    "max_rounds": rounds,
                }
            ),
            encoding="utf-8",
        )

        env = os.environ.copy()
        # Per-sample ledger context for the skills' own model calls. Those log
        # under a DIFFERENT backend name so they are priced in their own bucket
        # and never counted as step1 samples.
        env.setdefault("NUMINA_LEDGER_BACKEND", "numina_code_skill")
        env["NUMINA_LEDGER_ROW"] = str(row_tag)
        env["NUMINA_LEDGER_WORKER"] = os.getenv("USAGE_WORKER", "")

        started = time.time()
        timed_out = False
        try:
            proc = subprocess.run(
                [str(python), str(bridge), str(job_file)],
                cwd=str(repo),
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=sample_timeout,
            )
            stdout = proc.stdout or ""
            stderr = proc.stderr or ""
        except subprocess.TimeoutExpired as e:
            timed_out = True
            stdout = (e.stdout or "") if isinstance(e.stdout, str) else ""
            stderr = (e.stderr or "") if isinstance(e.stderr, str) else ""

        wall = round(time.time() - started, 3)
        parsed = _parse_bridge_result(stdout) or {}
        usage_rounds = parsed.get("usage_rounds") or []
        totals = _sum_usage(usage_rounds)

        if UA.enabled():
            # Exactly ONE ledger row per sample, like the other two arms:
            # token_cost_report.summarize() folds every row in a (backend, model)
            # bucket, so emitting per-round rows AND a roll-up here would double
            # count the tokens. Per-round detail is already persisted by Numina
            # itself at <result_dir>/<task_id>/round_<n>.json.
            UA.record(
                backend="numina_code",
                model=model,
                sample_index=i,
                wall_secs=wall,
                rounds_used=parsed.get("rounds_used"),
                rounds_with_usage=len(usage_rounds),
                end_reason=parsed.get("end_reason"),
                numina_task_id=task_id,
                missing_usage=not bool(usage_rounds),
                error=("timeout" if timed_out else parsed.get("error")),
                **totals,
            )

        try:
            if timed_out:
                # Salvage whatever the agent had written before the clock ran out.
                partial = target.read_text(encoding="utf-8", errors="replace") if target.exists() else ""
                if _strip_fences(partial) and "Replace this comment" not in partial:
                    return _wrap_as_formal_proof(partial)
                return f"ERROR [Numina sample timed out after {sample_timeout}s]"

            if not parsed:
                tail = (stderr or stdout)[-300:].replace("\n", " ")
                return f"ERROR [Numina bridge produced no result line: {tail}]"
            if not parsed.get("ok"):
                return f"ERROR [Numina bridge failed: {str(parsed.get('error'))[:300]}]"

            lean_text = parsed.get("lean_text") or ""
            if not _strip_fences(lean_text) or "Replace this comment" in lean_text:
                return (
                    "ERROR [Numina produced no Lean code; "
                    f"end_reason={parsed.get('end_reason')} rounds={parsed.get('rounds_used')}]"
                )
            return _wrap_as_formal_proof(lean_text)
        finally:
            if not keep_workspaces:
                shutil.rmtree(workdir, ignore_errors=True)

    workers = max(1, min(max_parallel, n_samples))
    if workers == 1 or n_samples == 1:
        return [_one(i) for i in range(n_samples)]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_one, range(n_samples)))


def ensure_numina_backend_ready() -> None:
    """Fail fast on the things that silently produce 3084 empty samples."""
    repo = _repo_root()
    problems = []
    if not (repo / "pnp_bridge.py").is_file():
        problems.append(f"bridge missing: {repo / 'pnp_bridge.py'}")
    if not _venv_python().is_file():
        problems.append(f"numina venv python missing: {_venv_python()}")
    proj = _lean_project()
    if not (proj / "lean-toolchain").is_file():
        problems.append(f"no lean-toolchain in {proj}")
    if not any((proj / f).is_file() for f in ("lakefile.toml", "lakefile.lean")):
        problems.append(f"no lakefile in {proj}")
    if not (repo / ".claude" / "skills").is_dir():
        problems.append(f"skills not linked: {repo / '.claude' / 'skills'}")
    if shutil.which("claude") is None:
        problems.append("claude CLI not on PATH")
    if problems:
        raise SystemExit("ERROR: numina_code backend not ready:\n  - " + "\n  - ".join(problems))
