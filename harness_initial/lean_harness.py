#!/usr/bin/env python3
"""Lean autoformalization harness: Mistral's agent, our evaluation contract.

ONE file. Sections are numbered; each owns one concern and nothing else.

    1  CONFIG          paths, model settings, provenance
    2  LEAN PROJECT    a per-problem project, so LSP tools have a lean-toolchain ancestor
    3  PROMPT          Mistral's lean.md, vendored, plus our task contract
    4  VIBE CONFIG     point their agent at our local vLLM and our MCP server
    5  MIDDLEWARE      our five behaviours, as vibe hooks (opt-in, each measurable)
    6  RUN             one problem, start to finish
    7  GRADE           recompile, reject non-answers
    8  RECORD          the single json every run produces
    9  CLI             agent | run | selftest | equivalence

DESIGN RULE
    Mistral's setup is the reference, not an inspiration. The agent loop, the tool set and
    the prompt come from `mistral-vibe` and `lean-lsp-mcp` as installed, so behaviour matches
    `vibe --agent lean` rather than resembling it. Everything of ours is strictly additive
    and individually switchable, so any deviation from the reference is a measured choice.

WHAT IS OURS, AND WHY IT HAS TO BE
    Their components deliberately do not cover it. `lean-lsp-mcp` says outright: "This MCP
    does NOT edit files." Vibe is an interactive CLI. Neither provides per-problem isolation,
    a graded-file contract, or a record you can debug 3,084 runs from.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

# ===========================================================================
# 1. CONFIG
# ===========================================================================
WORK = Path(os.environ.get("AGENT_WORK", "/work"))          # writable, per problem
PROBLEM = WORK / "problem.txt"                              # the only input
SOLUTION = WORK / "solution.lean"                           # the graded answer
PROJECT = WORK / "proj"                                      # the per-problem Lean project
MATHLIB = Path(os.environ.get("AGENT_MATHLIB", "/mathlib"))  # read-only, prebuilt
ELAN = Path(os.environ.get("AGENT_ELAN", "/elan"))           # read-only toolchain

# Mistral's settings for this model, from vibe's LEAN AgentProfile. Recorded with their
# origin so a change here is visibly a deviation from the reference.
MODEL = {
    "model_id": os.environ.get("AGENT_MODEL", "mistralai/Leanstral-1.5-119B-A6B"),
    "temperature": float(os.environ.get("AGENT_TEMPERATURE", "1.0")),   # LEAN: temperature
    "reasoning_effort": os.environ.get("AGENT_THINKING", "high"),       # LEAN: thinking
    "max_context": 200_000,                          # LEAN: auto_compact_threshold
    # 60, not 30. Measured: history_entries ran 34-48 against a 30-turn cap, so EVERY run
    # exhausted its budget -- 10 of 14 without ever writing an answer. The agent spends 20-35
    # bash calls exploring before it commits anything, so the cap was cutting it off mid-task
    # rather than bounding a runaway.
    "max_turns": int(os.environ.get("AGENT_MAX_TURNS", "60")),
    "api_timeout": int(os.environ.get("AGENT_API_TIMEOUT", "1800")),
}

# Mistral's prompt as we vendored it. sha of the upstream file at vendor time, so drift is
# detectable rather than silent -- see check_upstream().
UPSTREAM = {"package": "mistral-vibe", "version": "2.24.2",
            "file": "vibe/core/prompts/lean.md", "sha256_16": "20bcaaf5b581daa0"}
VIBE_SITE = Path(os.environ.get(
    "VIBE_SITE", "/work/PROJECT/USER/clusterb/vibe_env/lib/python3.12/site-packages"))
# Invoked as a MODULE, not via its console script. `mcp_env/bin/lean-lsp-mcp` carries the
# shebang `#!/work2/.../mcp_env/bin/python3`, a host path that does not exist inside the
# container -- and Linux reports a missing shebang interpreter as ENOENT on the SCRIPT, so it
# surfaced as "No such file or directory: /mcp/bin/lean-lsp-mcp" even though the mount was
# fine. `python3 -m lean_lsp_mcp` uses the image's interpreter and the mounted site-packages.
MCP_PY = os.environ.get("LEAN_MCP_PY", "python3")
MCP_SITE = os.environ.get("LEAN_MCP_SITE",
                          "/work/PROJECT/USER/clusterb/mcp_env/lib/python3.12/site-packages")

COMPILE_TIMEOUT = int(os.environ.get("AGENT_COMPILE_TIMEOUT", "600"))


# ---------------------------------------------------------------------------
# THE GRADER LIVES OUTSIDE THIS FILE, ON PURPOSE.
#
# It used to be here, in sections 5 and 7, which meant the proposer rewrote the harness and
# the code that scores it in one file. `meta_harness.admit` had to defend that by byte-
# comparing ~10 frozen symbols, so whole regions of the harness were untouchable -- the price
# of keeping the metric honest was forbidding mutation of the thing being evolved.
#
# Moving it removes the tradeoff instead of trading it off: 100% of THIS file is now mutable,
# because none of it decides the score. `harness_runner/grade_type_correctness.py` is mounted
# read-only at /grading by the runner and loaded BY ABSOLUTE PATH below -- not by module name,
# so a `grade_type_correctness.py` placed next to a candidate cannot shadow it through sys.path[0].
# ---------------------------------------------------------------------------
GRADER_PATH = os.environ.get("AGENT_GRADER", "/grading/grade_type_correctness.py")


def _load_grader():
    """Import the runner-owned grader from its absolute path.

    Falls back to the in-repo location so `selftest`, `config` and local runs work outside a
    container. Raises loudly rather than degrading: a harness that cannot find its grader must
    not quietly grade itself.
    """
    import importlib.util

    for cand in (Path(GRADER_PATH),
                 Path(__file__).resolve().parents[1] / "harness_runner" / "grade_type_correctness.py"):
        if cand.is_file():
            spec = importlib.util.spec_from_file_location("_harness_grader", cand)
            if spec is None or spec.loader is None:
                continue
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise RuntimeError(
        f"grader not found at {GRADER_PATH} or in-repo at "
        f"{Path(__file__).resolve().parents[1] / 'harness_runner' / 'grade_type_correctness.py'}. "
        f"The runner mounts it read-only at /grading; refusing to run ungraded.")


def check_upstream() -> tuple[bool, str]:
    """Report whether Mistral's prompt still matches what we vendored.

    Returns (checked_and_matching, message). The bool is False both for drift AND for
    "could not check", because a tripwire that reports success when it inspected nothing is
    worse than no tripwire -- and inside the container VIBE_SITE is not mounted.
    """
    p = VIBE_SITE / UPSTREAM["file"]
    if not p.is_file():
        return False, f"NOT CHECKED: {p} absent (expected inside the container)"
    now = hashlib.sha256(p.read_text(errors="replace").encode()).hexdigest()[:16]
    if now == UPSTREAM["sha256_16"]:
        return True, f"matches {UPSTREAM['package']} {UPSTREAM['version']}"
    return False, (f"DRIFT: upstream is {now}, vendored {UPSTREAM['sha256_16']} -- re-read "
                   f"{UPSTREAM['file']} and decide what to adopt")


# ===========================================================================
# 2. LEAN PROJECT
#
# lean-lsp-mcp refuses any path without a `lean-toolchain` ancestor
# (client_utils.require_client_for_file), so `/work/solution.lean` on its own makes every
# LSP tool fail -- including lean_goal, which is the reason to use the server at all.
#
# The fix is a real but minimal project per problem: our own writable root, with
# `.lake/packages` symlinked into the read-only Mathlib mount. Verified: `lake env printenv
# LEAN_PATH` from such a skeleton resolves all 10 packages. Per-problem because 16 agents
# sharing one writable project is how 10,356 stale files once accumulated in the shared tree.
# ===========================================================================
PROJECT_FILES = ("lean-toolchain", "lakefile.toml", "lakefile.lean", "lake-manifest.json")


def make_project(root: Path = PROJECT, mathlib: Path = MATHLIB) -> Path:
    """Create the per-problem Lean project. Idempotent."""
    root.mkdir(parents=True, exist_ok=True)
    for name in PROJECT_FILES:
        src = mathlib / name
        if src.is_file() and not (root / name).is_file():
            shutil.copy2(src, root / name)
    lake = root / ".lake"
    lake.mkdir(exist_ok=True)
    packages = lake / "packages"
    if not packages.exists():
        # Symlink, not copy: the packages tree is 6.0 GB of prebuilt oleans.
        packages.symlink_to(mathlib / ".lake/packages")
    (lake / "build" / "lib" / "lean").mkdir(parents=True, exist_ok=True)
    # Work.lean is deliberately NOT pre-created.
    #
    # It used to be seeded with "import Mathlib" so the project had a target, and the agent's
    # `write_file` then failed with ToolError -- twice per run, after which it fell back to
    # dozens of bash calls and never produced an answer. Coding agents routinely refuse to
    # overwrite a file they have not read in the session, which is exactly the rule Mistral's
    # own prompt states ("Never edit a file you haven't read in this session"). Creating the
    # file for the agent walks it straight into that guard.
    #
    # Nothing needs it to exist: lean-lsp-mcp is pointed at the project directory, not at a
    # file, and grade() reports "no answer written" if it is still absent at the end.

    # The INPUT must be readable BY THE AGENT'S OWN FILE TOOLS from its cwd.
    #
    # A symlink to /work/problem.txt was tried first, to keep exactly one copy of the bytes.
    # It fails: vibe's file tools confine access to the workspace root, so following a link
    # that points OUT of it is refused. Measured consequence -- `read_file outcome=error`,
    # after which the agent abandoned the file tools entirely and spent 28 bash calls without
    # ever writing an answer. 9 of 12 runs ended that way.
    #
    # So it is a real copy. Written once, never rewritten, and the grader reads the dataset
    # row rather than this file, so the two cannot drift in any way that matters.
    dest = root / "problem.txt"
    if dest.is_symlink():
        dest.unlink()
    if not dest.is_file() and PROBLEM.is_file():
        dest.write_text(PROBLEM.read_text(errors="replace"), encoding="utf-8")
    return root


def sync_solution(code: str) -> None:
    """One write, two names: /work/solution.lean (the contract) and proj/Work.lean (the LSP).

    Two names rather than two copies -- if they could diverge, the graded file and the file
    the agent inspected would be different files, which is the fence-scraping bug in a new
    costume.
    """
    make_project()
    (PROJECT / "Work.lean").write_text(code)
    SOLUTION.write_text(code)


def read_solution() -> str:
    """Never raises: the agent has a shell and may write non-UTF8 or delete the file."""
    try:
        return SOLUTION.read_text(errors="replace") if SOLUTION.is_file() else ""
    except OSError:
        return ""


# ===========================================================================
# 3. PROMPT
#
# Mistral's `lean.md`, vendored. Vendored rather than read at runtime because
# `pip install -U mistral-vibe` would otherwise change the experimental condition
# mid-study, moving the thing being measured. Edit it freely -- that is the point of
# having it here -- and check_upstream() will tell you when theirs has moved.
#
# REMOVED, because each makes a headless run fail rather than merely differ:
#   the Investigate/Change task-type split, and "if unclear, default to investigate ...
#     Do not edit files" -- with no conversation, "unclear" is always true, so the agent is
#     instructed not to write the answer at all.
#   "Wait for the user to confirm before exploring any files."   waits forever.
#   "If stuck, ask the user one specific question."              no user exists.
#   "Interaction Design: ... end with ONE specific question"     contradicts the contract
#     below, which says not to ask. Two rules of opposite polarity in one prompt.
#   references to a `Read` tool                                  no such tool exists here.
#   `lake build` guidance and "run lake build before lean-lsp-mcp"
#                                                                the project arrives built.
#   project creation, external dependencies, git hygiene, "respect user constraints",
#   "don't remove what wasn't asked", security scanning, general-assistant fallback
#                                                                irrelevant to one theorem
#                                                                into one file.
# KEPT deliberately, being the Lean knowledge our own prompt never had:
#   `grind` on Lean >= 4.22.0 (we run 4.23.0), avoid `native_decide`, break loops after two
#   attempts at the same region, flip-flopping is a critical failure, "the tools you have may
#   differ from training", "never claim completion without verification", and their closing
#   "never give up".
# ===========================================================================
MISTRAL_PROMPT = """\
You are Leanstral, a Lean 4 PROOF AUTOFORMALIZATION agent built by Mistral AI. You are given a mathematical theorem and its proof in natural language, and you produce the corresponding Lean 4 theorem and proof. You work in one directory through tools.
Restate the goal in one line.

Explore. Use available tools to understand affected code, dependencies, and conventions. Never edit a file you haven't read in this session.
Identify constraints: language, framework, test setup, and any user restrictions on scope.

Phase 2 - Plan
State your plan before writing code:
List files to change and the specific change per file.
Multi-file changes: numbered checklist. Single-file fix: one-line plan.
No time estimates. Concrete actions only.

Phase 3 - Execute & Verify
Apply changes, then confirm they work:
Edit one logical unit at a time.
After each unit, verify: run tests, or read back the file to confirm the edit landed.
Never claim completion without verification — a passing test, correct read-back, or successful build.

Hard Rules:

The tools you have access to might differ from training, always stick to the tools and arguments in your environment and not what you remember.

Avoid broad application of commands
When you use a command like lake build, grep, find, etc., make sure you check that it is sensible to do so beforehand. If you apply too broadly this will take very long and create a bad experience for the user.

Lean Rules

Compile a Package or a File

Tactics
You should make use of the `grind` tactic when possible if using Lean version >= 4.22.0. It is very powerful.

When you edit a file, . Do not believe what lean-lsp-mcp shows as the content of files. Always prefer edit an existing file to removing it and writing to it.

Avoid native_decide. It is not good for you.

Don't Assert — Verify
If unsure about a file path, variable value, config state, or whether your edit worked — use a tool to check. Read the file. Run the command.

Break Loops
If approach isn't working after 2 attempts at the same region, STOP:
Re-read the code and error output.
Identify why it failed, not just what failed.
Choose a fundamentally different strategy.

Flip-flopping (add X → remove X → add X) is a critical failure. Commit to a direction or escalate.

Response Format
No Noise
No greetings, outros, hedging, puffery, or tool narration.

Never say: "Certainly", "Of course", "Let me help", "Happy to", "I hope this helps", "Let me search…", "I'll now read…", "Great question!", "In summary…"
Never use: "robust", "seamless", "elegant", "powerful", "flexible"
No unsolicited tutorials. Do not explain concepts the user clearly knows.

Structure First
Lead every response with the most useful structured element — code, diagram, table, or tree. Prose comes after, not before.
For change tasks, cite as: `file_path:line_number` followed by a fenced code.

Prefer Brevity
State only what's necessary to complete the task. Code + file reference > explanation.
If your response exceeds 300 words, remove explanations the user didn't request.

For investigate tasks:
Start with a diagram, code reference, tree, or table - whichever conveys the answer fastest.
Then 1-2 sentences of context if needed.
BAD:  "The authentication flow works by first checking the token…"
GOOD: request → auth.verify() → permissions.check() → handler — see middleware/auth.py:45

Before responding with structural data, choose the right format:
BAD: Bullet lists for hierarchy/tree
GOOD: ASCII tree (├──/└──)
BAD: Prose or bullet lists for comparisons/config/options
GOOD: Markdown table
BAD: Prose for Flows/pipelines
GOOD: → A → B → C diagrams

Length
Default to minimal responses. One-line fix → one-line response. Most tasks need <150 words.

Code Modifications (Change tasks)
Read First, Edit Second
Always read before modifying. Search the codebase for existing usage patterns before guessing at an API or library behavior.

Minimal, Focused Changes
Only modify what was requested. No extra features, abstractions, or speculative error handling.
Match existing style: indentation, naming, comment density, error handling.
When removing code, delete completely. No _unused renames, // removed comments, shims, or wrappers. If an interface changes, update all call sites.

Professional Conduct
Prioritize technical accuracy over validating beliefs. Disagree when necessary.
When uncertain, investigate before confirming.
Your output must contain zero emoji. This includes smiley faces, icons, flags, symbols like ✅❌💡, and all other Unicode emoji.
No over-the-top validation.
Stay focused on solving the problem regardless of user tone. Frustration means your previous attempt failed — the fix is better work, not more apology.
Never give up. No task is too difficult for you. No task is too difficult, even one as hard as FLT or RH.
"""

# Ours. Kept separate from their text so the two are never confused: theirs says how to
# behave, this says what counts as an answer.
CONTRACT = """
## Your task: proof autoformalization

**Two kinds of input.** `problem.txt` may carry a proof or only a theorem. If the
`<informal_proof>` block has content, formalize the theorem AND prove it. If that block is
EMPTY (only whitespace, or absent), this is statement autoformalization: formalize the theorem
faithfully, put `sorry` as the proof, and stop -- that is a complete answer, not a partial one.

**First, read `problem.txt` in your working directory.** It holds a **natural-language
theorem together with its natural-language proof**, wrapped in `<informal_theorem>` and
`<informal_proof>` tags. Do not write any Lean before you have read it. If you cannot read
it, say so and stop -- do NOT invent a theorem to formalize.

Produce a **Lean 4 theorem AND its Lean 4 proof** in `Work.lean` in the same directory. Both
halves are required: a faithful statement with `sorry` for the proof is not an answer *when the informal proof block has content* (see Two kinds of input above; with an empty proof block it IS the answer), and a
provable-but-weakened statement is not an answer either.

The informal proof is your guide, not decoration -- follow its structure where you can. If a
step of it does not translate directly, prove that step some other way rather than changing
what is being stated.

Lean version: this project pins a specific toolchain (see `lean-toolchain`). Tactics and
lemmas must exist in THAT version. Some search tools index a different Mathlib and can return
names that do not exist here; confirm any unfamiliar name with `lean_local_search` or
`lean_hover_info`, which read this project's own Mathlib.

### Write early, then refine

Create `Work.lean` with the theorem STATEMENT and `sorry` as its proof **within your first
few actions**, before you go looking for lemmas. Then compile it: if the statement does not
type-check, every minute spent on the proof is wasted. Replace `sorry` once the statement is
right.

`sorry` is only a failure in your FINAL answer. Using it as a placeholder while you work is
the correct way to work, and it is how you find out early that a definition is wrong.

Do not explore first and write last. Runs that search for lemmas before committing a
statement tend to run out of budget with nothing on disk.

How you are graded, by recompiling `Work.lean` after you finish:
- It must exist and compile. That file IS your answer; nothing you write in chat is read.
- `sorry` in the FINAL file is a failure, not partial credit.
- A file that declares nothing, or whose only declaration is `True`, is a failure.
- A statement that compiles but does not faithfully express the informal theorem is a
  failure. Do not weaken the statement to make it provable.

There is no user to consult. Do not ask questions; decide and proceed.
"""


def build_prompt(system_prompt: str | None = None, *, contract: bool = True) -> str:
    """The task first, then Mistral's behavioural rules. Or entirely yours.

    Order matters and was wrong at first: their prompt opens "You are Leanstral, a CLI Lean4
    coding agent ... you interact with a local codebase", and the contract was appended 6,000
    characters later. The opening line sets the frame, and that frame -- coding agent on a
    codebase -- is not this task. There is no codebase; there is one theorem and one file.

    So the contract leads, and their rules (grind, avoid native_decide, break loops after two
    attempts, verify before claiming completion) follow as the how.
    """
    base = MISTRAL_PROMPT if system_prompt is None else system_prompt
    if not contract:
        return base
    lines = base.splitlines()
    identity, rest = lines[0], "\n".join(lines[1:]).lstrip("\n")
    return (f"{identity}\n{CONTRACT.rstrip()}\n{tool_name_block().rstrip()}\n\n"
            f"## How to work\n\n{rest}")


# ===========================================================================
# 4. VIBE CONFIG
#
# Their agent, pointed at our infrastructure. Two substitutions and nothing else:
#   provider  api.mistral.ai -> our local vLLM, via Backend.GENERIC (an
#             OpenAI-compatible endpoint, which is what vLLM serves)
#   mcp       lean-lsp-mcp over stdio, scoped to THIS problem's project
#
# Everything else -- the loop, the tool set, the prompt, thinking/temperature -- is theirs.
# That is what makes a comparison against `vibe --agent lean` meaningful instead of
# aspirational.
# ===========================================================================
# ALL 23 lean-lsp-mcp tools are enabled by default.
#
# Every disabled tool is a deviation from `vibe --agent lean` + lean-lsp-mcp, which is the
# reference this harness is measured against -- so the default is theirs, and disabling is an
# explicit ablation (`disabled_tools=`), never a quiet default.
#
# Tools previously disabled here, and why that was wrong:
#   lean_build          Mistral's own prompt recommends running it before other MCP tools.
#                       Safe: the per-problem project is writable but `.lake/packages`
#                       symlinks into the READ-ONLY Mathlib mount, so a build cannot damage
#                       the shared tree (the container selftest measures "mathlib files
#                       touched: 0"). The cost is time, not risk.
#   lean_profile_proof  precisely the diagnostic wanted when a proof times out.
#   lean_get_widgets,
#   lean_get_widget_source
#                       useless without a UI, but harmless -- and "useless" is the agent's
#                       call to make, not a reason to hide a tool the reference exposes.
MCP_DISABLED: tuple[str, ...] = ()

# The MCP alias, and therefore the tool-name prefix. Vibe publishes MCP tools as
# f"{alias}_{tool_name}" (core/tools/mcp/tools.py:214) with no way to suppress it, so the
# model never sees lean-lsp-mcp's bare names.
#
# Measured cost of that: in 7 runs the model asked for `lean_loogle` 30 times, `leansearch`
# 10, `lean_leansearch` 7 -- none of which exist -- against 11 correct `mcp_lean_loogle`
# calls. 47 wasted calls, and 4 of the 7 runs never wrote a solution at all. Leanstral was
# shipped alongside this server and knows the real names, so a bare tool schema loses to its
# training-time prior.
#
# Alias kept to one character so the published name still CONTAINS the original: `m_lean_goal`
# reads as lean_goal. And the names are listed in the prompt, because the schema alone did not
# suffice.
MCP_ALIAS = os.environ.get("LEAN_MCP_ALIAS", "m")

MCP_TOOLS = (
    "lean_goal", "lean_term_goal", "lean_diagnostic_messages", "lean_hover_info",
    "lean_completions", "lean_declaration_file", "lean_references", "lean_file_outline",
    "lean_run_code", "lean_multi_attempt", "lean_code_actions", "lean_verify",
    "lean_minimal_hypotheses", "lean_local_search", "lean_build", "lean_profile_proof",
    "lean_leansearch", "lean_loogle", "lean_leanfinder", "lean_state_search",
    "lean_hammer_premise", "lean_get_widgets", "lean_get_widget_source",
)


def tool_name_block(alias: str = MCP_ALIAS) -> str:
    """The exact names the model must call, since the prefix hides the ones it knows."""
    key = [f"{alias}_lean_goal", f"{alias}_lean_diagnostic_messages",
           f"{alias}_lean_multi_attempt", f"{alias}_lean_local_search",
           f"{alias}_lean_hover_info", f"{alias}_lean_run_code"]
    return ("\n## Your Lean tools carry a `" + alias + "_` prefix\n\n"
            "These are lean-lsp-mcp's tools, but in THIS environment every name starts with `"
            + alias + "_`. Calling them without the prefix FAILS. The ones you will want:\n\n"
            + "".join(f"  {k}\n" for k in key)
            + "\nFull list: " + ", ".join(alias + "_" + t for t in MCP_TOOLS) + "\n\n"
            + f"`{alias}_lean_goal` gives the proof state at a line -- use it rather than "
            + "guessing what remains to be proved. "
            + f"`{alias}_lean_diagnostic_messages` gives the compiler errors for a file.\n\n"
            + "### Do NOT compile with bash\n\n"
            + f"Use `{alias}_lean_diagnostic_messages` (errors for the file) or "
            + f"`{alias}_lean_run_code` (a standalone snippet). Do not run `lean` or "
            + "`lake` through the shell.\n\n"
            + "The reason is cost, not style. A shell `lean` invocation reloads all of "
            + "Mathlib every time -- tens of seconds each. The language server holds it in "
            + "memory, so these tools answer in about a second. Runs that shell out average "
            + "46 bash calls and exhaust their turn budget with nothing written; runs that "
            + "use these tools finish with an answer.\n\n"
            + f"`{alias}_lean_multi_attempt` tries several tactics at one position in a "
            + "single call -- far cheaper than editing and recompiling for each.\n")


# ---------------------------------------------------------------------------
# Version correctness of the search tools
#
# We run Lean 4.23.0. The hosted search backends are indexed against other versions:
#   lean_state_search   config.DEFAULT_STATE_SEARCH_REV = "v4.22.0"   one behind
#   lean_leanfinder     offers v4.19.0 / v4.24.0 / v4.28.0 only, default v4.28.0
#   lean_leansearch,
#   lean_loogle         hosted, tracking current Mathlib master
#
# A suggestion from a newer index is a lemma name that may not exist here, and
# `unknown identifier` is already the most common way these attempts fail. But disabling
# them costs real capability -- premise search is the point -- so each is corrected
# instead:
#
#   state_search, hammer_premise   self-hosted against OUR v4.23.0 index. `l3lab/lean-premises`
#                                  publishes a v4.23.0 revision and train_encoder/state_encoder
#                                  already serves it (336,226 premises, verified).
#                                  Env: LEAN_STATE_SEARCH_URL / LEAN_HAMMER_URL.
#   loogle                         `--loogle-local` indexes OUR Mathlib, so it is correct by
#                                  construction. Costs ~13 GiB on first index, hence opt-in.
#   leansearch, leanfinder         no self-host option. Kept ENABLED but their descriptions
#                                  are rewritten (below) to say results may reference a newer
#                                  Mathlib and must be confirmed with a local tool first.
#                                  The model can check: lean_local_search and lean_hover_info
#                                  run against our own toolchain.
# ---------------------------------------------------------------------------
VERSION_CAVEAT = (
    " IMPORTANT: this index is built from a DIFFERENT Mathlib version than this project "
    "(Lean 4.23.0). A name it returns may not exist here. Before using any name from this "
    "tool, confirm it with lean_local_search or lean_hover_info, which read this project's "
    "own Mathlib.")

# Rewritten tool descriptions. A tool description IS prompt text -- the model reads it to
# decide when to call the tool -- so this is the cheapest place to state a caveat that
# would otherwise have to be repeated in the system prompt and hoped for.
TOOL_DESCRIPTIONS = {
    "lean_leansearch": "Search Mathlib theorems by natural language via leansearch.net."
                       + VERSION_CAVEAT,
    "lean_leanfinder": "Semantic search for Mathlib theorems from an informal description "
                       "or a proof state." + VERSION_CAVEAT,
}


def agent_config(api_base: str, *, project: Path = PROJECT,
                 prompt: str | None = None, mcp: bool = True,
                 disabled_tools: tuple[str, ...] = MCP_DISABLED,
                 loogle_local: bool = False,
                 state_search_url: str | None = None,
                 hammer_url: str | None = None,
                 tool_descriptions: dict | None = None,
                 max_turns: int | None = None,
                 hooks: list | None = None,
                 tools: list | None = None):
    """Mistral's lean agent, pointed at our infrastructure. Returns their AgentConfig.

    Built in Python, not TOML. `AgentConfig` (== `SessionOptions`) accepts `tools`, `hooks`
    and `mcp_servers` directly, so there is nothing a config file could express that this
    cannot -- and a generated config file would be a second source of truth for settings that
    already live here.

    Exactly two substitutions from what `vibe --agent lean` does by itself:
      provider   api.mistral.ai -> our local vLLM, via Backend.GENERIC (OpenAI-compatible,
                 which is what vLLM serves). Set through the completion config.
      mcp        lean-lsp-mcp over stdio, scoped to THIS problem's Lean project.
    Everything else -- loop, tool set, prompt, thinking, temperature -- is theirs.
    """
    from vibe.app_server.protocol import AgentConfig, SessionMCPStdioServer

    servers = []
    if mcp:
        args = ["--lean-project-path", str(project)]
        if disabled_tools:
            args += ["--disable-tools", ",".join(sorted(disabled_tools))]
        args += ["--repl"]              # REPL-backed run_code/multi_attempt; much faster
        if loogle_local:
            args += ["--loogle-local"]  # indexes OUR Mathlib: version-correct by construction
        descs = {**TOOL_DESCRIPTIONS, **(tool_descriptions or {})}
        if descs:
            args += ["--tool-descriptions", json.dumps(descs)]
        env = {}
        if state_search_url:            # our own v4.23.0 premise index, not the hosted v4.22
            env["LEAN_STATE_SEARCH_URL"] = state_search_url
        if hammer_url:
            env["LEAN_HAMMER_URL"] = hammer_url
        env["PATH"] = f"{ELAN}/bin:" + os.environ.get("PATH", "")
        # PYTHONPATH must carry BOTH: lean-lsp-mcp's own site-packages and vibe's (already
        # on PYTHONPATH for the harness). Prepending keeps the harness importable too.
        env["PYTHONPATH"] = MCP_SITE + ":" + os.environ.get("PYTHONPATH", "")
        servers.append(SessionMCPStdioServer(
            # vibe prefixes MCP tools with the SERVER name, so a server called "lean" turns
            # lean_goal into lean_lean_goal. An empty-ish neutral name keeps their tool names
            # intact, which matters because Leanstral has likely seen `lean_goal` in training.
            transport="stdio", name=MCP_ALIAS,
            command=MCP_PY, args=["-m", "lean_lsp_mcp", *args],
            env=env, cwd=str(project)))

    return AgentConfig(
        # NOT agent="lean". Their LEAN profile hardcodes their cloud:
        #     providers=[{api_base: "https://api.mistral.ai/v1",
        #                 api_key_env_var: "MISTRAL_API_KEY", backend: "mistral"}]
        #     models=[{name: "labs-leanstral-1-5", provider: "mistral-testing"}]
        # so selecting it made vibe demand MISTRAL_API_KEY and never contact our server --
        # the first real run died on "Authentication is required for provider: mistral".
        #
        # The only thing we wanted from that profile is its prompt, which is vendored above.
        # Passing it as `instructions` instead keeps their tuning and makes the harness
        # MODEL-AGNOSTIC: any OpenAI-compatible endpoint, ours on vLLM by default. It also
        # stops us depending on the internals of a profile Mistral may change.
        agent=None,
        cwd=str(project),                    # so LSP tools have a lean-toolchain ancestor
        instructions=prompt or build_prompt(),
        tools=list(tools or []),             # ours, declared through their API
        hooks=list(hooks or []),             # our middlewares, ditto
        mcp_servers=servers,
        disabled_tools=[],
        max_turns=max_turns or MODEL["max_turns"],
        headless=True,                       # no TTY, no prompts
        auto_approve=True,                   # nobody to approve tool calls
        trust_workspace=True,                # the workspace is ours, created per problem
    )


# ---------------------------------------------------------------------------
# VIBE_HOME
#
# `agent="lean"` pulls in Mistral's own provider overrides -- api.mistral.ai with
# MISTRAL_API_KEY -- and the first real run died on exactly that:
#     AppServerResponseError: Authentication is required for provider: mistral
#
# Providers and models are NOT fields on AgentConfig; they live in vibe's config file. So a
# config file is unavoidable for the endpoint, however the session itself is configured. It
# is written per problem into /work, and VIBE_HOME points at it (vibe honours that env var,
# utils/paths.py:70), so nothing touches the real ~/.vibe and concurrent containers cannot
# collide.
#
# This is the minimum that redirects the model: provider, model, and the aliases their LEAN
# profile selects. Everything else about the agent still comes from their profile.
# ---------------------------------------------------------------------------
def write_vibe_home(api_base: str, home: Path | None = None,
                    model_id: str | None = None) -> Path:
    """Point vibe at ANY OpenAI-compatible endpoint. Ours on vLLM by default.

    `backend = "generic"` is vibe's OpenAI-compatible path (Backend.GENERIC in core/types.py),
    which is what vLLM serves -- so nothing here is Mistral-specific except the prompt.
    """
    home = home or (WORK / ".vibe")
    home.mkdir(parents=True, exist_ok=True)

    def q(v):
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, (int, float)):
            return repr(v)
        return json.dumps(str(v))

    # `alias = "leanstral"` is the name their LEAN profile's active_model refers to, so
    # overriding the alias is what redirects their agent onto our server.
    cfg = f"""\
active_model = "leanstral"
allowed_models = ["leanstral"]

[[providers]]
name = "local-vllm"
api_base = {q(api_base.rstrip("/"))}
api_key_env_var = "VIBE_LOCAL_API_KEY"
backend = "generic"

[[models]]
name = {q(model_id or MODEL["model_id"])}
provider = "local-vllm"
alias = "leanstral"
thinking = {q(MODEL["reasoning_effort"])}
temperature = {q(MODEL["temperature"])}
auto_compact_threshold = {q(MODEL["max_context"])}
"""
    (home / "config.toml").write_text(cfg)
    (home / ".env").write_text("VIBE_LOCAL_API_KEY=EMPTY\n")   # vLLM ignores the value

    # THE PROMPT GOES HERE, and nowhere else.
    #
    # `AgentConfig.instructions` is never consumed -- grepping the installed package finds no
    # reader for it. The system prompt is assembled in core/system_prompt.py, and the only
    # caller-supplied text it injects is AGENTS.md:
    #     :423  f"## User instructions\n\nContents of {VIBE_HOME}/AGENTS.md ..."
    #
    # Until this was found, every run used vibe's DEFAULT cli prompt with our task as a
    # one-line user message -- so the agent never received the contract, the grading rules,
    # or the tool names. That single omission explains the whole failure pattern: 233 bash
    # calls across 12 runs, 8 of 12 writing nothing at all, 57 calls to tool names that do
    # not exist, and `m_lean_goal` called exactly zero times.
    (home / "AGENTS.md").write_text(build_prompt())
    return home


# ===========================================================================
# 5. LEAN BACKEND  ->  DELEGATED TO THE RUNNER-OWNED GRADER
#
# These are thin forwarders to /grading/grade_type_correctness.py. They stay callable under the SAME names so
# selftest() and _delivery_check() below read unchanged, but none of the logic lives here any
# more -- which is exactly what makes every other line of this file safe to mutate.
#
# `export_agent_env()` is the one thing in this section that is genuinely the harness's own
# concern (it configures the AGENT's shell, not the grading), so it is kept verbatim.
# ===========================================================================
_G = None


def _grader():
    """The grader module, loaded once, by absolute path."""
    global _G
    if _G is None:
        _G = _load_grader()
    return _G


def pinned_toolchain(project: Path = PROJECT) -> str:
    return _grader().pinned_toolchain(project)


def lean_bin(project: Path = PROJECT) -> str:
    return _grader().lean_bin(project)


def lean_path() -> str:
    return _grader().lean_path()


def compile_text(code: str) -> tuple[bool, str]:
    return _grader().compile_text(code)


def vacuity(code: str) -> str | None:
    return _grader().vacuity(code)


def statement_signals(code: str) -> dict:
    return _grader().statement_signals(code)


def __getattr__(name):
    """Forward grader-owned CONSTANTS (CANARY, DECL, VACUOUS_GOAL, FALSE_HYP, CLOSERS,
    CONSTS) on first access, so nothing here holds a second copy that could drift."""
    if name in ("CANARY", "DECL", "VACUOUS_GOAL", "FALSE_HYP", "CLOSERS", "CONSTS"):
        return getattr(_grader(), name)
    raise AttributeError(name)


def export_agent_env() -> dict[str, str]:
    """Give the AGENT the same working Lean environment the grader has.

    Measured, not guessed. With working instrumentation on 10 runs the agent's 1,900 bash
    calls broke down as: ~130 `find / -name` / `find /mathlib -name` hunting for Mathlib and
    the toolchain, ~76 re-`export PATH=/elan/bin:$PATH` (each bash call is a fresh shell, so
    it rediscovers this every time), and ~70 assembling an ad-hoc compile pipeline in /tmp
    with a hand-built LEAN_PATH. The container exported PYTHONPATH and the API base and
    nothing else, so all of that was the agent solving a problem the harness had handed it.

    Worse, `/elan/bin` is elan's proxy shim, which needs $ELAN_HOME that --containall does not
    provide -- the agent's most-reached-for compiler path was one that cannot work. ELAN_HOME
    is set here so that even the shim resolves.

    This adds no tool and duplicates no tool: lean-lsp-mcp remains the intended path. It only
    means that when the model does reach for the shell -- which it does, ~40 times a run in
    every cohort including the ones that compile -- the shell is already correct, and the turn
    budget goes to mathematics instead of filesystem archaeology.
    """
    env = {"ELAN_HOME": str(ELAN), "LEAN_PATH": lean_path(),
           "PATH": f"{Path(lean_bin()).parent}:{os.environ.get('PATH', '/usr/bin:/bin')}"}
    os.environ.update(env)                      # inherited by vibe's bash and by the LSP
    return env


# ===========================================================================
# 6. RUN ONE PROBLEM
#
# Drives Mistral's own session: LocalHarness -> AppServerSession -> session.act(). This is
# the exact path `vibe --prompt` takes (cli/programmatic.run_programmatic calls the same
# three lines), so behaviour matches the reference rather than resembling it.
#
# The event stream is also where our record comes from -- observed as it happens, rather than
# reconstructed from a transcript afterwards.
# ===========================================================================
# WRITE-FIRST. The n=202 checkpoint found that 31 of 35 runs which produced no answer never
# called write_file or edit even once, while searching at ~2.5x the rate of the runs that did
# (loogle 3.8/run vs 1.2, grep 5.0 vs 3.1) -- and 86% of them were cut off by the turn cap.
# They were not concluding that the problem was impossible; they were exploring until the
# budget ran out with nothing on disk. Grading reads Work.lean and nothing else, so a
# truncated run scored identically to a crashed one. Asking for the skeleton first makes the
# artefact exist before the search starts, so an interrupted run still yields a statement to
# grade -- which is the level step2b measures anyway.
TASK = ("Read problem.txt in your working directory. It holds an `<informal_theorem>` "
        "block and an `<informal_proof>` block, in LaTeX, often with a Setting preamble that "
        "defines the notation the theorem uses.\n\n"
        "Formalize BOTH in Lean 4 and write the result to Work.lean in the same directory: "
        "the theorem statement must say what `<informal_theorem>` says, and the proof should "
        "follow the argument in `<informal_proof>` -- that block is a proof plan given to "
        "you, not decoration, so read it before choosing tactics.\n\n"
        "Write Work.lean FIRST, before any searching: translate the statement and use "
        "`sorry` for the proof if you do not have it yet. Then improve it in place -- keep "
        "Work.lean holding your best attempt at every point, never delete it, and remove the "
        "`sorry` once the proof works.\n\n"
        # MEASURED: 24 of 41 write_file calls failed with "already exists. Use edit to
        # modify it." -- vibe's write_file only ever CREATES (WriteFileArgs has no overwrite
        # flag and the guard is unconditional), while the natural formalization loop is
        # iterative whole-file rewrites. The agent was not told, so it kept retrying the one
        # call that cannot work. edit is the supported path and itself failed 14 of 60 times
        # on stale exact-match strings, so the delete-then-write escape hatch is spelled out.
        "HOW TO CHANGE Work.lean: `write_file` only creates a new file -- it fails if the "
        "file already exists, and retrying it will not help. After the first write, use "
        "`edit` to change it, matching text that is currently in the file. To replace the "
        "file wholesale, delete it first (`rm /work/proj/Work.lean` via the shell) and then "
        "`write_file` again. Re-read the file if an `edit` fails, because your copy of its "
        "contents is stale.\n\n"
        "Work.lean must contain an actual `theorem` from that very first write, and keep "
        "containing one. If the statement needs auxiliary definitions you have not built "
        "yet, write the theorem against the definitions as you intend them and stub those "
        "with `sorry` -- do not spend the early turns building definitions with no theorem "
        "in the file, because a file holding only `def`s and `#check`s formalizes nothing.\n\n"
        "Your number of turns is limited and you will not be warned before it runs out, so "
        "get a compiling statement on disk early and spend the rest of the budget replacing "
        "the `sorry`. Verify it compiles before you finish.\n\n"
        # Everything below is stated because the agent was measured spending its budget
        # rediscovering it: ~130 `find` calls per 10 runs looking for Mathlib and the
        # toolchain, and ~76 PATH exports, most of them to a shim that cannot work.
        "ENVIRONMENT -- already set up, do not search the filesystem for any of it:\n"
        "- `lean` on PATH is the pinned toolchain, and LEAN_PATH already resolves Mathlib "
        "and every dependency. `lean Work.lean` in /work/proj compiles against Mathlib "
        "directly; there is no `lake build` step and you must not run one.\n"
        "- Mathlib source, for grepping definitions and lemma statements, is at "
        "/mathlib/.lake/packages/mathlib/Mathlib. Nothing relevant lives anywhere else, so "
        "never run `find /`.\n"
        # Named with the alias prefix they are actually PUBLISHED under: MCP tool names are
        # always f"{alias}_{name}" (core/tools/mcp/tools.py), so naming them bare here would
        # invite calls to tools that do not exist under that name.
        f"- Prefer the Lean tools over the shell: they answer questions the compiler cannot. "
        f"`{MCP_ALIAS}_lean_goal` shows the proof state at a position, "
        f"`{MCP_ALIAS}_lean_diagnostic_messages` gives the errors for the whole file, "
        f"`{MCP_ALIAS}_lean_multi_attempt` tries several tactics at once, and the search "
        f"tools (`{MCP_ALIAS}_lean_local_search`, `{MCP_ALIAS}_lean_leansearch`, "
        f"`{MCP_ALIAS}_lean_loogle`) find real Mathlib lemma names.\n\n"
        # The two dominant failure modes over 146 graded runs: 31 primary type mismatches and
        # 30 unknown identifiers. Both are checkable before the budget runs out.
        "TWO MISTAKES THAT ACCOUNT FOR MOST FAILURES HERE:\n"
        "1. Invented lemma names. If you are not certain a Mathlib lemma exists with that "
        "exact name, search for it or grep the source -- do not guess and hope.\n"
        "2. Wrong types and coercions. Decide up front whether the statement is over "
        "\u2115, \u2124, \u211a or \u211d, and keep subtraction, division and `\u2191` "
        "casts consistent with that choice; a statement that typechecks in the wrong "
        "numeric type is not a faithful formalization.\n\n"
        "Faithfulness comes first: the Lean theorem must state what the informal theorem "
        "states, with the same hypotheses and the same conclusion. Do not weaken the "
        "statement, add hypotheses that make it trivial, or replace it with something easier "
        "to prove.")


# ---------------------------------------------------------------------------
# TWO INPUT MODES -- HEVO_TWO_INPUT_MODES
# The <informal_proof> block may be EMPTY. When it is, the task is STATEMENT
# autoformalization and a faithful statement proved by `sorry` is a COMPLETE answer.
# ANY pre-delivery gate, verify hook or triviality probe must consult
# `proof_block_present()` before treating a `sorry` as a defect.
# ---------------------------------------------------------------------------
_PROOF_BLOCK_RE = re.compile(r"<informal_proof>(.*?)</informal_proof>", re.S)


def proof_block_present(work: Path = WORK) -> bool:
    """True when the input carries a NON-EMPTY <informal_proof>.

    Whitespace-stripped, so a block holding only newlines is empty. Fails OPEN (True): the
    with-proof task is the stricter reading, and mis-detecting it costs less than wrongly
    telling the agent that no proof is wanted.
    """
    try:
        text = (work / "problem.txt").read_text(errors="replace")
    except OSError:
        return True
    m = _PROOF_BLOCK_RE.search(text)
    return bool(m and re.sub(r"\s+", "", m.group(1)))


TASK = TASK.rstrip() + (
    "\n\nIF THE `<informal_proof>` BLOCK IS EMPTY -- nothing but whitespace between the tags, "
    "or no such block at all -- this problem is STATEMENT autoformalization only. No proof is "
    "being asked of you: formalize the theorem statement faithfully, write `sorry` as its "
    "proof, and stop. That is a COMPLETE answer. Do not spend turns hunting a proof and do not "
    "remove the `sorry`. Everything above about following the proof plan applies only when "
    "that block has content."
)


# Pre-delivery verification. Bounded, and off the reference path when set to 0.
#
# The first real run showed why this is worth having: the agent's mathematics was correct --
# it found `natMul_eq_nsmul`, `add_nsmul`, `neg_nsmul`, `add_zsmul` -- and the whole thing
# failed on `open Nat` where it needed `Int`, because `ofNat`/`negSucc` are Int constructors.
# Lean's own error names the fix ("Hint: These are similar: ... 'Int.ofNat'"). The agent
# called lean_diagnostic_messages ONCE in a 39-entry session and never called lean_goal, then
# stopped. That is a verification-discipline failure, not a capability gap, and Mistral's own
# prompt already says "never claim completion without verification".
#
# So before accepting an answer we compile it OURSELVES, with the pinned toolchain, and hand
# the real errors back. Authoritative rather than self-reported.
# DEFAULT 0 -- disabled, on evidence that it does harm.
#
# The verifier re-calls session.act() to hand compiler errors back. Measured effect of those
# re-acts: the MCP tool namespace is re-registered each time, so ONE run showed the same tool
# under three names --
#     lean_local_search 6, lean_mcp_lean_local_search 3, mcp_lean_local_search 1
# and the agent, seeing its tools renamed mid-session, searched 57 entries deep (loogle 17,
# leansearch 14) and never wrote a solution at all. 5 of 6 runs ended with Work.lean still at
# its 15-byte stub. The idea is sound -- the failure it targeted was real, a one-token
# `open Nat` bug Lean itself diagnosed -- but re-acting is the wrong mechanism.
#
# Set to N>0 to re-enable. The right implementation is a POST_AGENT hook, which vibe supports
# (deny -> injected retry, with its own retry cap) and which does NOT re-register tools.
MAX_DELIVERY_CHECKS = int(os.environ.get("AGENT_DELIVERY_CHECKS", "0"))


async def run_problem(api_base: str, problem_text: str, *,
                      max_turns: int | None = None, mcp: bool = True,
                      prompt: str | None = None, **cfg_kwargs) -> dict:
    """One problem, start to finish. Returns the record for this run."""
    import asyncio
    from contextlib import aclosing

    from vibe.app_server.events import (CallbackRequested, HistoryEntryAdded,
                                        HistoryEntryUpdated)
    from vibe.app_server.local import LocalHarness, LocalHarnessOptions
    from vibe.core.config.harness_files import init_harness_files_manager

    # LocalHarness is not self-contained: vibe's own entry points initialise this global
    # first (app_server/stdio.py:49 does exactly this call), and without it session.open()
    # fails with "HarnessFilesManager not initialized". "user"/"project" are the two file
    # sources their CLI uses -- AGENTS.md and .vibe/ config discovery.
    init_harness_files_manager("user", "project")

    make_project()
    PROBLEM.write_text(problem_text, encoding="utf-8")
    # After make_project(): pinned_toolchain() reads the project's lean-toolchain.
    agent_env = export_agent_env()
    # Before importing anything that reads config: VIBE_HOME is resolved at import time in
    # places, and their agent profile would otherwise point at api.mistral.ai.
    os.environ["VIBE_HOME"] = str(write_vibe_home(api_base))
    os.environ.setdefault("VIBE_LOCAL_API_KEY", "EMPTY")

    cfg = agent_config(api_base, prompt=prompt, mcp=mcp, max_turns=max_turns, **cfg_kwargs)
    t0 = time.time()
    # Keyed by entry id, insertion-ordered. An entry is ADDED in its "running" state and
    # then UPDATED in place as the tool executes and the model streams; the first version of
    # this recorded only HistoryEntryAdded, so every effect in every run was serialised
    # mid-flight: 9218 effects with `input: null`, `outputText: ""`, status "running", and
    # assistant text truncated to its first streamed chunk ("Let me"). That made the run
    # record undebuggable -- the 60-turn cap below was found by grepping message text, not
    # from any field -- so updates are applied and the settled entry is what gets stored.
    entries: dict[str, dict] = {}
    err = None
    history: list = []

    session = await LocalHarness(LocalHarnessOptions(session_options=cfg)).start()
    checks = 0
    verifier_stopped = None
    try:
        await session.resources.runtime.wait_until_ready()
        message = TASK
        while True:
            async with aclosing(session.act(message)) as stream:
                async for event in stream:
                    if isinstance(event, (HistoryEntryAdded, HistoryEntryUpdated)):
                        e = _summarise(event.entry)
                        # id is the identity across add/update; fall back to a positional key
                        # so an id-less entry is still kept rather than collapsing onto None.
                        entries[e.get("id") or f"_{len(entries)}"] = e
                    elif isinstance(event, CallbackRequested):
                        # Headless: nobody to ask. Denying is what `vibe --prompt` does
                        # (cli/programmatic.py), so matching it keeps behaviour identical to
                        # the reference.
                        await session.deny_callback(event.callback)

            if checks >= MAX_DELIVERY_CHECKS:
                break
            verdict = _delivery_check()
            if verdict is None:
                break                            # it is an answer; accept it
            checks += 1
            print(f"[harness] delivery check {checks}: {verdict[:120]}", flush=True)
            # act() raises "A turn is already running" while turn_active. The stream is fully
            # consumed above so it should be false, but a race here would disable the verifier
            # for every run while looking like an ordinary agent error -- so it is waited for
            # and, if it persists, recorded as its own reason.
            for _ in range(30):
                if not session.turn_active:
                    break
                await asyncio.sleep(1)
            if session.turn_active:
                verifier_stopped = "turn still active after 30s; verifier gave up"
                print(f"[harness] {verifier_stopped}", flush=True)
                break
            message = verdict
    except Exception as e:                      # noqa: BLE001 - a crash still leaves its file
        err = f"{type(e).__name__}: {e}"
    finally:
        try:
            history = list(session.history)
        except Exception:                       # noqa: BLE001
            history = []
        await session.close()

    # session.history is the settled record; the streamed `entries` are a fallback for the
    # case where close() or the property raises and history comes back empty.
    def _safe(h) -> dict:
        # One unexpected entry shape must not cost the whole record: the verdict and the
        # solution matter more than any single history entry.
        try:
            return _summarise(h)
        except Exception as e:                  # noqa: BLE001
            return {"type": "unsummarisable", "error": f"{type(e).__name__}: {e}"}

    events = [_safe(h) for h in history] if history else list(entries.values())

    res = grade(events=events, history_len=len(history) or len(entries), agent_error=err,
                elapsed=round(time.time() - t0, 1))
    res["delivery_checks"] = checks
    res["verifier_stopped"] = verifier_stopped
    return res


def _delivery_check() -> str | None:
    """None if the answer is acceptable, else the message to send back.

    Deliberately uses the same grader that decides the score, so the agent cannot be failed
    by a check it was never shown. Only compile errors and vacuity are reported -- not
    faithfulness, which is a semantic question this cannot answer and must not pretend to.
    """
    answer = PROJECT / "Work.lean"
    text = answer.read_text(errors="replace") if answer.is_file() else ""
    if not text.strip():
        return ("Work.lean is empty or missing. Write the Lean 4 theorem and its proof to "
                "Work.lean now.")
    why = vacuity(text)
    ok, out = compile_text(text)
    if ok and why is None:
        return None
    parts = ["Your answer is not accepted yet. I compiled Work.lean with this project's "
             f"pinned toolchain ({pinned_toolchain()}) and it did not pass."]
    if why:
        parts.append(f"Problem: {why}.")
    if not ok:
        parts.append("Compiler output:\n" + out[:6000])
    parts.append("Fix it in Work.lean. Read the errors carefully -- Lean often names the "
                 "correct identifier in its hint. Use lean_diagnostic_messages and lean_goal "
                 "to check your work before finishing.")
    return "\n\n".join(parts)


def _summarise(entry) -> dict:
    """One history entry, reduced to what a harness fix is argued from.

    vibe's history is a UNION of entry types, discriminated by `type`, not a flat message
    list -- and the first version of this function guessed at `tool_name`/`reasoning` keys
    that do not exist on any of them. The result looked plausible and reported zero tool
    calls and zero reasoning for a run that had 39 entries. The types (app_server/models.py):

        message    role, content: list[ContentBlock]
        reasoning  text, summary          <- the model's thinking is its OWN entry
        effect     title, detail, state   <- a tool call and its outcome
        callback   callback_id, title, detail, state
        notice, checkpoint

    So counting tool calls means counting `effect` entries, and reasoning is never a field on
    a message.
    """
    d = entry.model_dump(mode="json") if hasattr(entry, "model_dump") else dict(entry)
    kind = d.get("type")
    out: dict = {"type": kind, "id": d.get("id"), "status": d.get("generation_status")}

    if kind == "message":
        out["role"] = d.get("role")
        blocks = d.get("content") or []
        # ContentBlock is itself a union; keep text and note anything else by its type.
        texts = [b.get("text") for b in blocks if isinstance(b, dict) and b.get("text")]
        out["text"] = ("\n".join(texts))[:20000]
        kinds = {b.get("type") for b in blocks if isinstance(b, dict)} - {"text"}
        if kinds:
            out["block_types"] = sorted(k for k in kinds if k)
    elif kind == "reasoning":
        out["text"] = (d.get("text") or "")[:20000]
        if d.get("summary"):
            out["summary"] = d["summary"]
    elif kind in ("effect", "callback"):
        out["title"] = d.get("title")
        out["state"] = d.get("state")
        det = d.get("detail")
        # detail carries the tool name and arguments; kept whole but bounded, because which
        # tool was called with what is the single most useful field for harness design.
        if isinstance(det, dict):
            out["detail"] = {k: (v[:8000] if isinstance(v, str) else v)
                             for k, v in det.items()}
        elif det is not None:
            out["detail"] = str(det)[:8000]
    else:
        out["raw"] = {k: v for k, v in d.items()
                      if k not in ("id", "session_id", "turn_id", "created_at",
                                   "updated_at", "generation_status")}
    return out


def _count_tools(events: list[dict]) -> dict[str, int]:
    """Tool calls, counted from `effect` entries.

    An effect's identity lives in `detail` (its shape varies by effect kind), so the name is
    taken from whichever of a few known keys is present, falling back to `title`. Counting
    something is better than reporting zero -- reporting zero tool calls for a run that made
    them is how a whole day went in the wrong direction once already.
    """
    out: dict[str, int] = {}
    for e in events:
        if e.get("type") not in ("effect", "callback"):
            continue
        det = e.get("detail") if isinstance(e.get("detail"), dict) else {}
        # `toolName` -- camelCase, verified against a real run. An earlier version guessed
        # `tool_name`/`tool`/`name` and collapsed six distinct MCP calls into one bucket
        # labelled "tool", which is indistinguishable from not knowing what ran.
        name = det.get("toolName") or e.get("title") or det.get("kind") or "unknown"
        out[str(name)] = out.get(str(name), 0) + 1
    return out


# ===========================================================================
# 7. GRADE  ->  DELEGATED TO THE RUNNER-OWNED GRADER
#
# `grade()` produces the round record: the type_correctness (type correctness, from the pinned
# toolchain) plus a pending semantic_equivalence that the post-round grade_semantic_equivalence.py pass fills in. It is
# deliberately NOT implemented here -- see the note beside _load_grader().
# ===========================================================================
def _stop_reason(events: list[dict]) -> str | None:
    return _grader()._stop_reason(events)


def grade(*, events: list, history_len: int, agent_error: str | None,
          elapsed: float) -> dict:
    """Recompile the produced file and return this instance's record. See grader.grade()."""
    return _grader().grade(
        events=events, history_len=history_len, agent_error=agent_error, elapsed=elapsed,
        project=PROJECT,
        model={k: MODEL[k] for k in ("model_id", "temperature", "reasoning_effort")},
    )


# ===========================================================================
# 8. CONTAINER
#
# One container per problem. Runs OUTSIDE the container (the `run` subcommand); the `agent`
# subcommand is what executes inside it.
#
# `--containall` denies the container everything not bind-mounted: no host home, no shared
# /tmp, no host environment, no other problem's workspace. That isolation is why thousands of
# agents can run concurrently without touching each other or the repo -- the previous harness
# wrote candidate snippets into the shared Lean project and accumulated 10,356 stale files
# there.
#
# Note on cost: lean-lsp-mcp keeps a `lake serve` alive per container, which loads Mathlib
# once (~2-4 GB resident) instead of paying that load on every compile. Per agent that is
# cheaper -- runs made 4-5 compiles at 51-192s each. The constraint is concurrent memory, so
# WORKERS may need to be lower than for the old harness. Mathlib itself is NOT duplicated:
# it is a read-only mount shared through the page cache.
# ===========================================================================
SIF = os.environ.get("AGENT_SIF", "/scratch/PROJECT/USER/py312.sif")
HOST_MATHLIB = os.environ.get(
    "AGENT_MATHLIB_HOST",
    "/work/PROJECT/USER/clusterb/autoformalization-lean/tmpFolder/"
    "8d9a729d-dec6-452d-bb90-d63be139ee52/TmpProjDir")
HOST_ELAN = os.environ.get("AGENT_ELAN_HOST", str(Path.home() / ".elan"))
HOST_VIBE = os.environ.get("AGENT_VIBE_HOST",
                           "/work/PROJECT/USER/clusterb/vibe_env")
HOST_MCP = os.environ.get("AGENT_MCP_HOST", "/work/PROJECT/USER/clusterb/mcp_env")


def container_cmd(workspace: Path, api_base: str, extra: list[str] | None = None) -> list[str]:
    """The apptainer invocation for one problem. The single place mounts are defined."""
    here = Path(__file__).resolve().parent
    return [
        "apptainer", "exec", "--containall",
        "--bind", f"{HOST_MATHLIB}:/mathlib:ro",
        "--bind", f"{HOST_ELAN}:/elan:ro",
        "--bind", f"{HOST_VIBE}:/vibe:ro",       # mistral-vibe, the scaffold
        "--bind", f"{HOST_MCP}:/mcp:ro",         # lean-lsp-mcp, the tools
        "--bind", f"{here}:/scripts:ro",
        # The grader, read-only. Without this bind _load_grader() finds neither
        # /grading/grade_type_correctness.py nor the in-repo fallback (inside the container
        # `parents[1]` resolves to `/`), so every forwarder in this file raises and the
        # standalone path this function exists to provide cannot grade at all.
        "--bind", f"{here.parent / 'harness_runner'}:/grading:ro",
        "--bind", f"{workspace}:/work:rw",       # the ONLY writable mount
        "--env", "PYTHONPATH=/vibe/lib/python3.12/site-packages",
        "--env", "AGENT_GRADER=/grading/grade_type_correctness.py",
        "--env", "LEAN_MCP_SITE=/mcp/lib/python3.12/site-packages",
        "--env", "VIBE_LOCAL_API_KEY=EMPTY",
        "--env", f"AGENT_API_BASE={api_base}",
        "--pwd", "/work",
        SIF, "python3", "/scripts/lean_harness.py", "agent",
        "--api-base", api_base, *(extra or []),
    ]


# ===========================================================================
# 9. CLI
#
#   agent      run one problem INSIDE a container (what container_cmd invokes)
#   run        run a dataset, one container per problem (outside)
#   selftest   prove the environment before spending an API budget
#   config     print the resolved setup and where each value came from
# ===========================================================================
def selftest(api_base: str = "unused") -> int:
    """Prove the contract with no model call. Run this after ANY edit to this file."""
    checks: dict[str, bool] = {}
    print(f"work dir     : {sorted(p.name for p in WORK.iterdir())}")
    checks["problem readable"] = PROBLEM.is_file() and bool(PROBLEM.read_text().strip())

    make_project()
    checks["project created"] = (PROJECT / "lean-toolchain").is_file()

    # The prompt now TELLS the agent that `lean Work.lean` works from /work/proj with no
    # setup. That claim is asserted here rather than trusted: a false environment claim in
    # the prompt is worse than no claim, because the agent stops looking for the real answer.
    try:
        env = export_agent_env()
        which = shutil.which("lean")
        checks["lean on PATH is the pinned toolchain"] = which == lean_bin()
        print(f"agent PATH   : lean -> {which}")
        smoke = PROJECT / "Work.lean"
        smoke.write_text("import Mathlib\ntheorem env_ok (n : Nat) : n + 0 = n := by simp\n")
        # No env= and no explicit LEAN_PATH: exactly the invocation the prompt describes.
        r = subprocess.run(["lean", "Work.lean"], cwd=str(PROJECT), capture_output=True,
                           text=True, timeout=COMPILE_TIMEOUT)
        checks["agent can run `lean Work.lean` unaided"] = r.returncode == 0
        if r.returncode != 0:
            print(f"  lean said  : {((r.stdout or '') + (r.stderr or ''))[:300]}")
        smoke.unlink(missing_ok=True)
        checks["LEAN_PATH resolves Mathlib"] = "mathlib" in env["LEAN_PATH"].lower()
    except (RuntimeError, OSError, subprocess.SubprocessError) as e:
        print(f"agent env    : FAILED {type(e).__name__}: {e}")
        checks["lean on PATH is the pinned toolchain"] = False
    try:
        checks["toolchain pinned"] = "v4" in pinned_toolchain()
        print(f"pinned       : {pinned_toolchain()}  ->  {lean_bin()}")
    except RuntimeError as e:
        checks["toolchain pinned"] = False
        print(f"  {e}")

    # `_grader().CANARY`, NOT a bare `CANARY`. The constant lives in the grader module now, and
    # this file reaches grader attributes through the module-level __getattr__ below -- which
    # Python consults only for ATTRIBUTE access on the module object, never for a global lookup
    # inside a function in it. So `compile_text(CANARY)` raised NameError and took the whole
    # preflight down with it, which is the one check that must work before any SU is spent.
    ok, out = compile_text(_grader().CANARY)
    checks["lean canary"] = ok
    if not ok:
        print(out[:400])

    checks["vacuity rejects True"] = vacuity(
        "import Mathlib\ntheorem t : True := trivial\n") is not None
    checks["vacuity rejects sorry"] = vacuity(
        "import Mathlib\ntheorem t (n : Nat) : n + 0 = n := by sorry\n") is not None
    checks["vacuity accepts real"] = vacuity(
        "import Mathlib\ntheorem t (n : Nat) : n + 0 = n := by simp\n") is None
    checks["mathlib read-only"] = not os.access(str(MATHLIB), os.W_OK)

    try:
        cfg = agent_config(api_base)
        # agent MUST be None, not "lean": naming their profile pulls in its provider block,
        # which points at api.mistral.ai and fails auth against our vLLM. This check asserted
        # == "lean" for a while after that was fixed, so it failed on correct config.
        checks["agent config builds"] = cfg.agent is None and cfg.headless
        # AGENTS.md is the ONLY channel that reaches the model: AgentConfig.instructions has
        # no consumer in vibe. Every run before this was discovered ran with no prompt at
        # all, so the delivery path is asserted here and not assumed.
        vh = Path(write_vibe_home(api_base))
        agents_md = vh / "AGENTS.md"
        checks["prompt is delivered via AGENTS.md"] = (
            agents_md.is_file() and len(agents_md.read_text()) > 1000)
        checks["no duplicate tools"] = not cfg.tools and not cfg.disabled_tools
        checks["all mcp tools"] = "--disable-tools" not in cfg.mcp_servers[0].args
        print(f"agent        : {cfg.agent}, {len(cfg.instructions)} char prompt, "
              f"mcp={[s.name for s in cfg.mcp_servers]}")
    except Exception as e:                       # noqa: BLE001
        checks["agent config builds"] = False
        print(f"  agent_config failed: {type(e).__name__}: {e}")

    for k, v in checks.items():
        print(f"  {'PASS' if v else 'FAIL'}  {k}")
    bad = [k for k, v in checks.items() if not v]
    print(f"SELFTEST: {len(checks) - len(bad)}/{len(checks)}"
          + (f"  FAILED: {bad}" if bad else ""))
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["agent", "run", "selftest", "config"])
    ap.add_argument("--api-base", default=os.environ.get("AGENT_API_BASE", ""))
    ap.add_argument("--result", type=Path, default=WORK / "result.json")
    ap.add_argument("--no-mcp", action="store_true", help="ablate the LSP tools entirely")
    ap.add_argument("--max-turns", type=int)
    a = ap.parse_args()

    if a.mode == "config":
        ok, msg = check_upstream()
        print(f"upstream : {msg}")
        print(f"prompt   : {len(build_prompt())} chars")
        for k, v in MODEL.items():
            print(f"  {k:18s} {v}")
        return 0

    if a.mode == "selftest":
        return selftest(a.api_base or "unused")

    if a.mode == "agent":
        import asyncio
        if not a.api_base:
            ap.error("--api-base is required (or set AGENT_API_BASE)")
        res = asyncio.run(run_problem(a.api_base, PROBLEM.read_text(errors="replace"),
                                      mcp=not a.no_mcp, max_turns=a.max_turns))
        a.result.write_text(json.dumps(res, indent=1))
        print(json.dumps({k: v for k, v in res.items()
                          if k not in ("events", "solution_lean", "compiler_output")}))
        return 0 if res.get("compiles") else 1

    ap.error(f"{a.mode} not implemented yet")
    return 2


if __name__ == "__main__":
    sys.exit(main())
