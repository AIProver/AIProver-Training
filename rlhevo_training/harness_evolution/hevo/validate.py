#!/usr/bin/env python3
"""Admission checks on a child harness, run BEFORE any GPU time is spent on it.

Economics set the bar. A full evaluation is ~2 GPU-hours plus a Lean re-grade; a check that
costs a second and catches a child that cannot run, or cannot possibly change the outcome, pays
for itself thousands of times over. The one expensive check -- does the harness actually work
against the real model? -- is the SMOKE phase, which sits after this and before the full arm.

THE LINE THIS MODULE DRAWS
    It does not judge ideas. How much to change, which axis, whether to bundle, whether to
    raise the turn budget: all of that is the mutator's call, and the guide informs it rather
    than constraining it. What is checked here is only:

      CANNOT RUN            no syntax, missing entry points, `config` mode fails. The round
                            would produce 300 container failures.
      NOT THE EXPERIMENT    the model id, its temperature or its reasoning effort changed, or
                            were changed indirectly through `os.environ`. Every fitness in the
                            memory was measured against one model; changing it does not make a
                            worse round, it makes every number incomparable. Not waivable.
      COSTS MORE THAN THE  a turn budget above the operator ceiling. This is a WALL-CLOCK
      ALLOCATION HAS       bound, not a correctness one: a container killed at
                           `rollout.timeout` still leaves its `Work.lean` on the host mount, so
                           `regrade.py` grades it and the instance is a COMPLETE rung-0 result
                           rather than a missing one. What a runaway budget actually costs is
                           time -- the arm stops fitting in the allocation and an agent that
                           loops without converging burns the wall clock for nothing. Not
                           waivable, and not a judgement about the idea: the budget itself is
                           fully mutable and probably should be raised.
      CANNOT CHANGE ANYTHING a diff whose AST matches the parent's, one confined to symbols the
                            runner never consults, a child byte-identical to an existing node,
                            or lifted gold text. These are waste guards and some of the
                            detection is heuristic, so each is WAIVABLE: the mutator can list
                            it in `mutation.json` under `override_checks` with a reason, and
                            the override is recorded in the node and the evolution log.

    Everything else -- prose-heavy diffs, repeating an axis, focused versus structural -- is
    reported as a warning and carried into the round record, never blocked.

WHAT THIS IS NOT
    It is not the defence of the metric. That is structural: `regrade.py` recomputes the type
    verdict on the host from the produced `Work.lean` and discards every field the container
    wrote about its own correctness, and `runner.container_argv` builds the apptainer command
    line from the TRUSTED seed harness rather than from the candidate. A child cannot score
    itself, cannot weaken its own grading and cannot change its own isolation -- which is
    exactly why 100% of the harness can be left mutable.
"""
from __future__ import annotations

import ast
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

from .config import Config
from .io_utils import substantive_diff_lines

# Names the runner and the container path actually need. A child missing any of these fails at
# container start, 300 times, for two hours.
REQUIRED_NAMES = ("MODEL", "TASK", "main")
REQUIRED_CLI_MODE = "agent"

MUTATION_REQUIRED = ("slug", "axis", "change_kind", "change_scope", "target_failure",
                     "hypothesis", "mechanism", "changes", "prediction", "faithfulness_risk",
                     "symbols_touched", "self_critique")
CHANGE_SCOPES = ("focused", "structural")
CHANGE_KINDS = ("prompt_only", "scaffolding", "tool_exposure", "control_flow", "new_tool",
                "context_construction")
AXES = tuple("ABCDEFG")

# Lean boilerplate that is shared by every reference by construction. Stripped before the leak
# scan: `import Mathlib\nset_option maxHeartbeats 400000 in\ntheorem ` is ~55 characters of
# pure ceremony, so a naive 60-character threshold false-positives on ordinary Lean, and a
# false positive costs one of the round's few mutator attempts.
_BOILERPLATE = re.compile(r"^\s*(import|open|namespace|end|section|universe|variable|"
                          r"set_option|attribute|noncomputable section)\b.*$", re.M)


# Checks a mutator may WAIVE by listing them in `mutation.json` under `override_checks`, with
# a reason. None of these is a judgement about the idea -- each is a "this provably cannot
# change the outcome, are you sure?" guard, and the detection behind some of them is heuristic.
# The mutator is told about them, told what they cost, and left free to disagree; every
# override is recorded in the node and in the evolution log so a later reader sees it.
OVERRIDABLE = ("inert_symbols", "duplicate_harness", "ast_identical", "reference_leak",
               "extra_files")

# Checks that are NOT waivable, because waiving them does not cost a round -- it invalidates
# the experiment or guarantees the round cannot run at all.
#   syntax / required names / config mode  -> the harness fails on all 300 problems
#   model_frozen / env_writes             -> the round would measure a different MODEL, and
#                                            every fitness in the memory becomes incomparable
#   turn_budget_ceiling                   -> containers killed at the wall clock produce NO
#                                            result, so the round is thrown away, not measured
#   mutation_record                       -> the loop's memory is built from it


@dataclass
class Result:
    ok: bool = True
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    facts: dict = field(default_factory=dict)
    overrides_used: list[str] = field(default_factory=list)
    _waived: tuple[str, ...] = ()

    def fail(self, msg: str, *, check: str | None = None) -> None:
        """Record a failure. If `check` is overridable and the mutator waived it, this becomes
        a recorded warning instead."""
        if check and check in OVERRIDABLE and check in self._waived:
            self.overrides_used.append(check)
            self.warnings.append(f"[OVERRIDDEN by the mutator: {check}] {msg}")
            return
        if check and check in OVERRIDABLE:
            msg += (f"\n    If you believe this check is wrong, you may proceed by adding "
                    f"\"override_checks\": [\"{check}\"] and an \"override_reason\" to "
                    f"mutation.json. It is a waste guard, not a rule about your idea.")
        self.ok = False
        self.errors.append(msg)

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)

    def report(self) -> str:
        out = ["VALIDATION: " + ("PASS" if self.ok else "FAIL")]
        out += [f"  ERROR   {e}" for e in self.errors]
        out += [f"  warning {w}" for w in self.warnings]
        out += [f"  fact    {k} = {v}" for k, v in self.facts.items()]
        return "\n".join(out)

    def feedback(self) -> str:
        """The text handed back to the mutator on a retry. Errors only -- relaying warnings
        buries the thing that must actually be fixed."""
        return "\n".join(f"- {e}" for e in self.errors)


# ===========================================================================
# STATIC ANALYSIS HELPERS
# ===========================================================================
def _toplevel_assign_source(text: str, name: str) -> str | None:
    """The exact source of a top-level `NAME = ...`, via AST. Never evaluated.

    Evaluating a candidate's module to read a constant means importing arbitrary generated
    Python in this process, which is both a correctness and a safety problem.
    """
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return None
    for node in tree.body:
        targets = (node.targets if isinstance(node, ast.Assign)
                   else [node.target] if isinstance(node, ast.AnnAssign) else [])
        for t in targets:
            if isinstance(t, ast.Name) and t.id == name:
                return ast.get_source_segment(text, node)
    return None


def _toplevel_names(text: str) -> set[str]:
    out: set[str] = set()
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return out
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.add(node.name)
        elif isinstance(node, ast.Assign):
            out.update(t.id for t in node.targets if isinstance(t, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            out.add(node.target.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            out.update((a.asname or a.name).split(".")[0] for a in node.names)
    return out


def _string_line_ranges(text: str) -> set[int]:
    """Every 1-indexed line that lies inside a string literal.

    Used to tell a reworded prompt from a mechanism. The seed's prompt lives in multi-line
    string constants, so "did this diff change prose" is exactly "did it change lines inside
    string literals".
    """
    lines: set[int] = set()
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return lines
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            lo = getattr(node, "lineno", None)
            hi = getattr(node, "end_lineno", None) or lo
            if lo:
                lines.update(range(lo, hi + 1))
    return lines


def _added_line_numbers(diff_text: str) -> list[int]:
    """1-indexed line numbers in the NEW file for every `+` line of a unified diff."""
    out: list[int] = []
    cur = 0
    for line in diff_text.splitlines():
        if line.startswith("@@"):
            m = re.search(r"\+(\d+)", line)
            cur = int(m.group(1)) if m else 0
            continue
        if line.startswith("+++") or line.startswith("---"):
            continue
        if line.startswith("+"):
            out.append(cur)
            cur += 1
        elif line.startswith("-"):
            continue
        else:
            cur += 1
    return out


def _toplevel_span(text: str) -> list[tuple[int, int, str]]:
    """(first line, last line, name) for every top-level definition or assignment."""
    spans: list[tuple[int, int, str]] = []
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return spans
    for node in tree.body:
        lo = getattr(node, "lineno", None)
        hi = getattr(node, "end_lineno", None) or lo
        if lo is None:
            continue
        name = None
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            name = node.name
        elif isinstance(node, ast.Assign):
            names = [t.id for t in node.targets if isinstance(t, ast.Name)]
            name = names[0] if names else None
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            name = node.target.id
        if name:
            spans.append((lo, hi, name))
    return spans


def touched_symbols(child_text: str, diff_text: str) -> set[str]:
    """Which top-level symbols the diff's added lines fall inside."""
    spans = _toplevel_span(child_text)
    out: set[str] = set()
    for ln in _added_line_numbers(diff_text):
        for lo, hi, name in spans:
            if lo <= ln <= hi:
                out.add(name)
                break
    return out


# ===========================================================================
# THE CHECKS
# ===========================================================================
def check_syntax(text: str, res: Result) -> None:
    try:
        ast.parse(text)
    except SyntaxError as e:
        res.fail(f"harness.py does not parse: line {e.lineno}: {e.msg}")


def check_required_names(cfg: Config, text: str, res: Result) -> None:
    names = _toplevel_names(text)
    missing = [n for n in REQUIRED_NAMES if n not in names]
    if missing:
        res.fail(f"harness.py is missing required top-level name(s) {missing}. The runner "
                 f"invokes the file as `python3 harness.py agent --api-base ... --max-turns N`, "
                 f"and the container path reads MODEL and TASK, so a missing name fails on "
                 f"every problem.")
    if f'"{REQUIRED_CLI_MODE}"' not in text and f"'{REQUIRED_CLI_MODE}'" not in text:
        res.fail(f"harness.py never mentions the {REQUIRED_CLI_MODE!r} CLI mode; the runner "
                 f"passes it as argv[1] and the container would exit non-zero on every problem.")
    # Only required when the operator actually passes it. The loop does NOT pin the turn
    # budget -- that is the harness's to choose (see `check_turn_budget`) -- so demanding the
    # flag unconditionally would reject a harness that legitimately dropped it.
    passthrough = [x for x in cfg.rollout.harness_extra_args if x.startswith("--")]
    missing_flags = [f for f in passthrough if f not in text]
    if missing_flags:
        res.fail(f"`rollout.harness_extra_args` passes {missing_flags} to every container, but "
                 f"harness.py does not parse them, so argparse would exit non-zero on every "
                 f"problem.")


def check_model_frozen(cfg: Config, child_text: str, seed_text: str, res: Result) -> None:
    if not cfg.validation.freeze_model_dict:
        return
    child = _toplevel_assign_source(child_text, "MODEL")
    seed = _toplevel_assign_source(seed_text, "MODEL")
    if seed is None:
        res.warn("could not locate `MODEL = ...` in the seed harness, so the frozen-model "
                 "text check did not run. Treat it as unverified: a tripwire that reports "
                 "success without inspecting anything is worse than none.")
        return
    if child is None:
        res.fail("the child has no top-level `MODEL = ...`. MODEL is the experiment's fixed "
                 "point and is read inside the container.")
        return
    # Compared key by key, with the budget keys EXEMPT: the turn budget is part of the search
    # space (see `check_turn_budget`), while the model id, its temperature and its reasoning
    # effort are the experiment's control variables. A whole-literal byte comparison cannot
    # express that distinction, which is why this walks the dict.
    exempt = set(cfg.validation.model_freeze_exempt_keys)
    ca, sa = _dict_entries(child), _dict_entries(seed)
    if ca is None or sa is None:
        if "".join(child.split()) != "".join(seed.split()):
            res.fail("`MODEL` differs from the seed harness and could not be compared key by "
                     "key. The model id, temperature and reasoning effort are the experiment's "
                     "control variables.\n"
                     f"  seed : {' '.join(seed.split())[:300]}\n"
                     f"  child: {' '.join(child.split())[:300]}")
        return
    # Only the SEED's keys, and only as SOURCE text. An ADDED key is not a change to a control
    # variable, so it is allowed; `MODEL` is the natural place for a new harness knob.
    diff = {k: (sa.get(k), ca.get(k)) for k in set(sa)
            if k not in exempt and sa.get(k) != ca.get(k)}
    if not diff:
        return
    if cfg.validation.compare_resolved_model:
        # A BACKSTOP, not a gate. `check_resolved_model` is authoritative, and it passes a
        # refactor that resolves identically -- `float(os.environ.get("AGENT_TEMPERATURE",
        # "1.0"))` rewritten as a helper call is not a change to the temperature. Failing here
        # on the source text would reject that legitimate edit with a message about the model.
        res.warn(f"the `MODEL` source text differs from the seed's for {sorted(diff)}. The "
                 f"resolved-value comparison is what decides; this is recorded so a change "
                 f"that resolves identically is still visible in the round record.")
        return
    res.fail(f"`MODEL` changes the experiment's control variables: {diff}. The model id, its "
             f"temperature and its reasoning effort are the fixed point -- changing them makes "
             f"the round measure a different model and every fitness in this memory "
             f"incomparable. (Exempt and yours to change: {sorted(exempt)}.)")


def _dict_entries(src: str | None) -> dict[str, str] | None:
    """`{"a": 1, "b": f(x)}` -> {"a": "1", "b": "f(x)"} from source text, via AST.

    Values are compared as SOURCE, not evaluated: importing a candidate's module to read a
    constant means executing arbitrary generated Python here.
    """
    if not src:
        return None
    try:
        tree = ast.parse(src.strip())
    except SyntaxError:
        return None
    node = tree.body[0] if tree.body else None
    value = getattr(node, "value", None)
    if not isinstance(value, ast.Dict):
        return None
    out: dict[str, str] = {}
    for k, v in zip(value.keys, value.values):
        if isinstance(k, ast.Constant) and isinstance(k.value, str):
            out[k.value] = ast.unparse(v)
    return out


def check_env_writes(cfg: Config, text: str, res: Result) -> None:
    """Reject any write to `os.environ` / `os.putenv` with an `AGENT_*` key.

    Every `MODEL` entry is `os.environ.get("AGENT_...", default)`. So setting the variable
    above the assignment changes the resolved model while leaving the literal byte-identical --
    a complete bypass of the frozen-symbol check that a text comparison cannot see.
    """
    if not cfg.validation.forbid_env_writes:
        return
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return
    hits: list[str] = []

    def is_environ(node: ast.AST) -> bool:
        return (isinstance(node, ast.Attribute) and node.attr == "environ"
                and isinstance(node.value, ast.Name) and node.value.id == "os")

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Subscript) and is_environ(t.value):
                    key = t.slice
                    name = key.value if isinstance(key, ast.Constant) else "<computed>"
                    hits.append(f"os.environ[{name!r}] = ... at line {node.lineno}")
        if isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Attribute) and f.attr in ("putenv", "setdefault", "update"):
                base = f.value
                if is_environ(base) or (isinstance(base, ast.Name) and base.id == "os"):
                    hits.append(f"os.{f.attr}(...) on the environment at line {node.lineno}")
    # Only the CONTROL VARIABLES matter. `AGENT_MAX_TURNS` and `AGENT_API_TIMEOUT` are exempt
    # for the same reason the corresponding MODEL keys are: the budget is part of the search.
    exempt_env = {f"AGENT_{k.upper()}" for k in cfg.validation.model_freeze_exempt_keys}
    control = ("AGENT_MODEL", "AGENT_TEMPERATURE", "AGENT_THINKING")
    # A blanket fail on `update`/`setdefault` blocked legitimate uses
    # (`os.environ.setdefault("LEAN_NUM_THREADS", "4")`) that cannot touch a control variable.
    # Only a control key, or a write whose key cannot be determined statically, is a bypass.
    bad = [h for h in hits
           if (any(c in h for c in control) or "<computed>" in h)
           and not any(e in h for e in exempt_env)]
    if bad:
        res.fail("the child writes to the process environment: " + "; ".join(bad[:5]) +
                 ". `MODEL[\"model_id\"]`, `[\"temperature\"]` and `[\"reasoning_effort\"]` "
                 "are all read via `os.environ.get(\"AGENT_...\", default)`, so this can "
                 "change the experiment's control variables while leaving the literal "
                 "untouched. (Setting AGENT_MAX_TURNS / AGENT_API_TIMEOUT is fine — the budget "
                 "is yours; but prefer changing MODEL[\"max_turns\"] directly so it is "
                 "visible in the diff.)")


def resolved_turn_budget(config_output: str | None) -> int | None:
    """The turn budget `config` mode printed, or None if it could not be read."""
    m = _model_block(config_output or "")
    for key in ("max_turns", "maxTurns"):
        if key in m:
            try:
                return int(str(m[key]).strip())
            except ValueError:
                return None
    return None


def check_turn_budget(cfg: Config, child_out: str | None, seed_out: str | None,
                      res: Result) -> None:
    """The budget is MUTABLE. Only the operator's ceiling is enforced, and it is a WALL-CLOCK
    bound rather than a correctness one.

    Note what a timed-out container actually does, because the obvious guess is wrong: it is
    killed at `rollout.timeout`, but its `Work.lean` is on a host bind mount, so `regrade.py`
    grades whatever is there and the instance is a COMPLETE result at rung 0 -- not a missing
    one. A runaway budget therefore produces a valid, low fitness and a clean REJECT; what it
    costs is the arm no longer fitting in the allocation, and an agent that loops without
    converging spending the whole wall clock on nothing.

    So this is not a judgement about whether more turns is a good idea -- most of the seed's
    runs end at its cap, so it very likely is.
    """
    child = resolved_turn_budget(child_out)
    seed = resolved_turn_budget(seed_out)
    res.facts["turn_budget"] = child
    if child is None:
        res.warn("could not read the resolved turn budget from `config` output, so the "
                 "ceiling check did not run.")
        return
    if seed is not None and child != seed:
        res.facts["turn_budget_change"] = f"{seed} -> {child}"
    ceiling = cfg.rollout.max_turns_ceiling
    if child > ceiling:
        res.fail(
            f"the resolved turn budget is {child}, above the operator ceiling of {ceiling}. "
            f"The ceiling is a WALL-CLOCK bound, not a restriction on the idea: every container "
            f"is killed at {cfg.rollout.timeout}s whatever its turn budget, so past some point "
            f"extra turns buy truncated attempts and an arm that no longer fits in the "
            f"allocation. The measured per-problem wall clock is in the round prompt -- use it "
            f"to pick a budget that fits. Or ask the operator to raise "
            f"`rollout.max_turns_ceiling` and `rollout.timeout` together.")


def check_diff_substantive(cfg: Config, child_text: str, parent_text: str,
                           diff_text: str, res: Result) -> None:
    n = substantive_diff_lines(diff_text)
    res.facts["substantive_diff_lines"] = n
    if n < cfg.validation.min_diff_lines:
        res.fail(f"the diff has {n} substantive changed line(s) (whitespace-only changes do "
                 f"not count), below the minimum of {cfg.validation.min_diff_lines}. A child "
                 f"identical to its parent costs a full evaluation and teaches nothing.")
        return

    # STRUCTURAL IDENTITY. If the two ASTs are identical, the only changes were comments,
    # docstring-free whitespace, or formatting -- no mechanism at all.
    try:
        a = ast.dump(ast.parse(parent_text))
        b = ast.dump(ast.parse(child_text))
    except SyntaxError:
        a = b = None
    if a is not None and a == b:
        res.fail("the child's abstract syntax tree is IDENTICAL to its parent's: the diff "
                 "changed only comments or formatting, so the rollouts would behave exactly "
                 "like the parent's and the round would measure sampling noise.",
                 check="ast_identical")
        return

    # PROSE FRACTION. The seed carries ~11 kB of editable prompt text; a reworded prompt is
    # the most likely way to waste a round, and it passes every check above.
    prose_lines = _string_line_ranges(child_text)
    added = _added_line_numbers(diff_text)
    code_added = [ln for ln in added if ln not in prose_lines]
    frac = 1.0 - (len(code_added) / len(added)) if added else 0.0
    res.facts["prose_fraction_of_added_lines"] = round(frac, 3)
    res.facts["code_lines_added"] = len(code_added)
    if added and frac > cfg.validation.max_prose_only_fraction:
        res.facts["prose_only"] = True


def check_prose_only_allowed(cfg: Config, res: Result, *, recent_kinds: list[str],
                             declared_kind: str) -> None:
    """A prose-heavy diff is REPORTED, never blocked.

    A reworded prompt is the most likely way to spend a round for a noise-level result -- the
    seed carries ~11 kB of editable prose -- but it can also be exactly the right change, and
    only the mutator is in a position to know. So this records the fact and warns; it does not
    decide.
    """
    if not res.facts.get("prose_only"):
        return
    frac = res.facts.get("prose_fraction_of_added_lines") or 0.0
    res.warn(f"{frac:.0%} of the added lines are inside string literals, i.e. this is largely a "
             f"prompt edit (declared `change_kind: {declared_kind or 'unset'!r}`). Prompt "
             f"content is the most heavily-worked axis on this harness, so a rewording is the "
             f"likeliest way to get a noise-level result -- recorded here so the next round can "
             f"see it.")
    if cfg.validation.forbid_consecutive_prose_only and \
            recent_kinds and recent_kinds[0] == "prompt_only":
        res.warn("the previous round was also a prompt-only change, and prompt content is the "
                 "most heavily-worked axis on this harness. Recorded, not blocked.")


def check_not_inert(cfg: Config, child_text: str, diff_text: str, res: Result) -> None:
    """Reject a diff confined to symbols the runner never consults.

    `container_cmd`, `SIF` and the `HOST_*` constants exist for standalone use;
    `runner.container_argv` builds the apptainer command line from the TRUSTED seed harness, so
    a candidate's versions are never read. A diff confined to them is a valid, non-empty change
    that alters nothing observable -- a full evaluation whose result is pure noise.
    """
    inert = set(cfg.validation.inert_symbols)
    if not inert:
        return
    touched = touched_symbols(child_text, diff_text)
    res.facts["symbols_touched"] = sorted(touched) or ["(module level / unattributed)"]
    if touched and touched <= inert:
        res.fail(f"the diff only touches {sorted(touched)}, which the runner never consults: "
                 f"`runner.container_argv` builds the container command line from the trusted "
                 f"seed harness, so from the loop's point of view these are dead code and the "
                 f"rollouts would behave exactly like the parent's.",
                 check="inert_symbols")


def check_no_reference_leak(cfg: Config, diff_text: str, gold: dict[str, str],
                            res: Result) -> None:
    """Reject a diff that lifted text out of the gold Lean.

    Scans ADDED lines only -- the parent's own text is not a leak, and including context lines
    produced false positives on ordinary Lean vocabulary. Boilerplate lines are stripped from
    the references first, for the same reason.

    A scan is a backstop, not a proof: a table of Mathlib lemma names keyed by problem contains
    no long run of any reference. The structural defence is that the gold lives outside every
    directory the mutator was given, and that access to it is flagged in the round record.
    """
    added = "\n".join(ln[1:] for ln in diff_text.splitlines()
                      if ln.startswith("+") and not ln.startswith("+++"))
    if not added.strip():
        return
    for lit in cfg.validation.banned_literals:
        if lit and lit in added:
            res.fail(f"the diff contains the banned literal {lit!r} -- a dataset-construction "
                     f"artefact present in the training references and absent from the "
                     f"deployment corpus, so a harness mentioning it is fitted to this corpus "
                     f"rather than to the task.", check="reference_leak")
    k = cfg.validation.reference_literal_chars
    hay = " ".join(added.split())
    for uid, ref in gold.items():
        if not ref:
            continue
        flat = " ".join(_BOILERPLATE.sub("", ref).split())
        if len(flat) < k:
            continue
        for start in range(0, len(flat) - k + 1, max(1, k // 2)):
            probe = flat[start:start + k]
            if probe in hay:
                res.fail(f"the diff contains a {k}-character run copied from the gold "
                         f"reference of task {uid}: {probe[:90]!r}. Problem-specific content "
                         f"must never be encoded into a harness.", check="reference_leak")
                return


def check_runs_config_mode(cfg: Config, harness_path: Path, res: Result) -> str | None:
    """`python3 harness.py config` must exit 0, and its MODEL block is returned.

    The cheapest possible proof that the file can be IMPORTED and that its module-level code
    -- prompt construction, path resolution, config assembly -- does not raise. Most mutations
    that would crash on rollout crash here first, for free, instead of 300 times inside
    containers.

    Two limits, stated rather than assumed: this is the LOGIN-NODE Python, not the container's,
    so it says nothing about whether `vibe` and `lean_lsp_mcp` import inside the container --
    that is the smoke phase's job. And it EXECUTES untrusted generated code as this user, so it
    runs with a timeout, no stdin, and in its own process group.
    """
    if not cfg.validation.run_config_mode:
        return None
    try:
        p = subprocess.run([sys.executable, str(harness_path), "config"],
                           capture_output=True, text=True, timeout=180,
                           stdin=subprocess.DEVNULL, start_new_session=True,
                           cwd=str(harness_path.parent))
    except subprocess.TimeoutExpired:
        res.fail("`python3 harness.py config` did not finish within 180s. Module-level code "
                 "that blocks -- an `input()`, a socket, an unbounded loop -- will block "
                 "identically inside every container.")
        return None
    except OSError as e:
        res.fail(f"could not execute the child harness: {e}")
        return None
    if p.returncode != 0:
        tail = ((p.stderr or "") + (p.stdout or "")).strip()[-2500:]
        res.fail(f"`python3 harness.py config` exited {p.returncode}. The harness cannot be "
                 f"imported or configured, so it would fail on every problem:\n{tail}")
        return None
    res.facts["config_mode"] = "ok"
    return p.stdout or ""


_MODEL_LINE = re.compile(r"^\s{2,}(\w+)\s+(.+?)\s*$")


def _model_block(config_output: str, *, keys: set[str] | None = None) -> dict[str, str]:
    """The resolved `MODEL` values `config` mode prints, one per indented line.

    `keys` RESTRICTS what is collected, and passing it is what makes this safe. The pattern
    matches any line with two or more leading spaces, so without a restriction ANY new indented
    diagnostic a child adds to `config` mode -- printing a tool list, a scaffolding parameter,
    anything -- becomes a phantom "MODEL key" that is present in the child and absent from the
    seed. The child would then be rejected with "the RESOLVED control variables differ", which
    is both wrong and actively misleading: it tells the mutator it changed the model when it
    added a print statement, so it will very likely make the same mistake on the retry.
    """
    out: dict[str, str] = {}
    for line in (config_output or "").splitlines():
        m = _MODEL_LINE.match(line)
        if not m or m.group(1) in ("upstream", "prompt"):
            continue
        if keys is not None and m.group(1) not in keys:
            continue
        out[m.group(1)] = m.group(2)
    return out


def check_resolved_model(cfg: Config, child_out: str | None, seed_out: str | None,
                        res: Result) -> None:
    """Compare the model as RESOLVED, not as written. This is the authoritative check.

    It is what closes the `os.environ` route and the "reformatted the literal into something
    equivalent" route at once: `config` mode prints every `MODEL` value after all defaults and
    environment lookups have been applied.

    Only the SEED's own MODEL keys are compared, minus the exempt ones. Two consequences, both
    deliberate: a child that ADDS a key to `MODEL` (`top_p`, `tool_timeout` -- `MODEL` is the
    natural place for a harness knob) is not rejected, because an added key cannot change a
    control variable; and a child that REMOVES one still fails, because the key is then missing
    from its block.
    """
    if not cfg.validation.compare_resolved_model:
        return
    if not child_out or not seed_out:
        res.warn("could not compare the RESOLVED model (one of the `config` runs produced no "
                 "output); only the source-text MODEL check applied.")
        return
    exempt = set(cfg.validation.model_freeze_exempt_keys)
    seed_keys = set(_model_block(seed_out)) - exempt
    if not seed_keys:
        res.warn("could not parse a MODEL block from the seed's `config` output; the resolved "
                 "model comparison did not run.")
        return
    a = _model_block(seed_out, keys=seed_keys)
    b = _model_block(child_out, keys=seed_keys)
    diff = {k: (a.get(k), b.get(k)) for k in seed_keys if a.get(k) != b.get(k)}
    if diff:
        res.fail(f"the RESOLVED control variables differ from the seed's: {diff}. Checked "
                 f"separately from the `MODEL` literal because every entry is "
                 f"`os.environ.get(...)`, so the text can match while the value does not. "
                 f"(Exempt and yours to change: {sorted(exempt)}. Adding a NEW key to MODEL is "
                 f"fine; changing or removing one of these is not.)")
    else:
        res.facts["resolved_model"] = f"matches the seed on {sorted(seed_keys)}"


def check_duplicate_harness(cfg: Config, child_text: str, existing: dict[str, str],
                            res: Result) -> None:
    """Reject a child byte-identical to a node already in the tree.

    `min_diff_lines` only compares against the PARENT. A child identical to a grandparent, or
    to a sibling from three rounds ago, is a different harness sha from its parent and would
    therefore pass -- and would spend two GPU-hours re-measuring a number already on disk. The
    honest options are to reject it or to copy the existing node's evaluation; rejecting is
    simpler and keeps the tree's fitnesses independent.
    """
    if not cfg.validation.reject_duplicate_harness:
        return
    from .io_utils import sha256_text
    sha = sha256_text(child_text)
    hit = [name for name, s in existing.items() if s == sha]
    if hit:
        res.fail(f"this child is byte-identical to existing node(s) {hit}. Evaluating it again "
                 f"would spend a full arm re-measuring a number already in the tree, and the "
                 f"two results would differ only by sampling noise.",
                 check="duplicate_harness")


def check_mutation_record(cfg: Config, mutation: dict | None, res: Result, *,
                          recent_axes: list[str]) -> None:
    """The mutator's own account. Required because the NEXT round reads it.

    A memory of diffs with no stated hypothesis is a pile of patches. The only way the
    loop avoids re-proposing a mechanism that already failed is for each node to say what it
    tried, on which axis, and why.
    """
    if mutation is None:
        res.fail("the mutator did not write `mutation.json`. Every node must state its axis, "
                 "hypothesis and mechanism, because the next round's mutator reads them to "
                 "avoid re-proposing what already failed.")
        return
    missing = [k for k in MUTATION_REQUIRED
               if not (str(mutation.get(k) or "").strip() or isinstance(mutation.get(k),
                                                                       (dict, list)))]
    if missing:
        res.fail(f"`mutation.json` is missing or empty for field(s) {missing}; required: "
                 f"{list(MUTATION_REQUIRED)}")

    scope = str(mutation.get("change_scope") or "").strip().lower()
    if scope and scope not in CHANGE_SCOPES:
        res.fail(f"`change_scope` must be one of {CHANGE_SCOPES}, got {scope!r}")
    kind = str(mutation.get("change_kind") or "").strip().lower()
    if kind and kind not in CHANGE_KINDS:
        res.fail(f"`change_kind` must be one of {CHANGE_KINDS}, got {kind!r}")
    axis = str(mutation.get("axis") or "").strip().upper()[:1]
    if axis and axis not in AXES:
        res.fail(f"`axis` must be one of {list(AXES)} (see the guide's axis map), got "
                 f"{mutation.get('axis')!r}")

    # Typed, not merely non-empty. A string here is persisted into the evolution log and then
    # crashes the NEXT round's prompt rendering, permanently.
    for field, want in (("prediction", dict), ("changes", list),
                        ("symbols_touched", list)):
        got = mutation.get(field)
        if got is not None and not isinstance(got, want):
            res.fail(f"`mutation.json` field {field!r} must be a {want.__name__}, got "
                     f"{type(got).__name__} ({str(got)[:80]!r}). It is stored in the evolution "
                     f"log and read structurally by later rounds.")

    mech = str(mutation.get("mechanism") or "")
    if mech and len(mech.split()) < 4:
        res.fail("`mechanism` is too short to be a mechanism; state in one sentence what "
                 "structurally changed.")

    w = cfg.validation.axis_no_repeat_window
    if w and axis and len(recent_axes) >= w and all(x == axis for x in recent_axes[:w]):
        res.warn(f"axis {axis} has now been used in {w} consecutive rounds. Recorded, not "
                 f"blocked -- staying on a productive axis is a legitimate choice -- but if "
                 f"those rounds produced rung deltas inside the noise, the axis is worked out "
                 f"and E/F/G are untouched.")


# ===========================================================================
# ENTRY POINT
# ===========================================================================

def check_two_input_modes(child_text: str, parent_text: str, res: Result) -> None:
    """WARNING only: did this child drop the two-input-modes handling its parent had?

    `problem.txt`'s `<informal_proof>` block may be empty, and then the task is statement
    autoformalization where a faithful statement proved by `sorry` is a COMPLETE answer. That is
    a standing requirement (guide 3b, round prompt 7) because deployed harnesses will see such
    inputs.

    Deliberately a WARNING and never a failure. The requirement is about behaviour, and no regex
    can tell a correct mode-2 implementation from an incorrect one -- a hard gate here would
    reject good children on phrasing, which has already cost this run a mutator attempt once.
    So: say it loudly, let the mutator answer for it, and leave the decision with the human
    reading the log.
    """
    def handles(t: str) -> bool:
        return "proof_block_present" in t or "informal_proof" in t
    if handles(parent_text) and not handles(child_text):
        res.warn("this child no longer mentions the `<informal_proof>` block at all, and its "
                 "parent did. If you removed the two-input-modes handling, the harness will "
                 "treat a theorem-only input as an unfinished proof and burn the run hunting a "
                 "proof nobody asked for -- see the standing requirement in the round prompt. "
                 "Say in `self_critique` whether this was deliberate.")
        res.facts["two_input_modes"] = "REMOVED (parent had it)"
    elif handles(child_text):
        res.facts["two_input_modes"] = "present"

def validate_child(cfg: Config, *, child_harness: Path, seed_harness: Path,
                   parent_harness: Path, diff_text: str, gold: dict[str, str],
                   mutation: dict | None, existing_harness_shas: dict[str, str],
                   recent_axes: list[str], recent_kinds: list[str],
                   seed_config_output: str | None = None) -> Result:
    """Every pre-GPU check, cheapest first. Runs them ALL rather than short-circuiting, so a
    retry prompt lists every problem at once instead of one per attempt."""
    res = Result()

    if not child_harness.is_file():
        res.fail(f"the mutator did not write {child_harness}. It must write exactly "
                 f"`harness.py` and `mutation.json` into the child node directory it was given.")
        return res
    text = child_harness.read_text(errors="replace")
    res.facts["harness_chars"] = len(text)
    if not text.strip():
        res.fail("harness.py is empty")
        return res

    check_syntax(text, res)
    if not res.ok:
        return res                       # every later check assumes the file parses

    parent_text = parent_harness.read_text(errors="replace")
    seed_text = seed_harness.read_text(errors="replace")
    check_two_input_modes(text, parent_text, res)

    waived = tuple(str(x).strip() for x in ((mutation or {}).get("override_checks") or [])
                   if str(x).strip() in OVERRIDABLE)
    res._waived = waived                                    # noqa: SLF001
    if waived:
        reason = str((mutation or {}).get("override_reason") or "").strip()
        if not reason:
            res.fail(f"`override_checks` waives {list(waived)} but `override_reason` is empty. "
                     f"An override is fine; an unexplained one is not, because a later reader "
                     f"needs to know why a waste guard was bypassed.")
        else:
            res.facts["override_checks"] = f"{list(waived)} — {reason[:200]}"

    check_required_names(cfg, text, res)
    check_model_frozen(cfg, text, seed_text, res)
    check_env_writes(cfg, text, res)
    check_diff_substantive(cfg, text, parent_text, diff_text, res)
    check_not_inert(cfg, text, diff_text, res)
    check_no_reference_leak(cfg, diff_text, gold, res)
    check_duplicate_harness(cfg, text, existing_harness_shas, res)
    check_mutation_record(cfg, mutation, res, recent_axes=recent_axes)
    check_prose_only_allowed(cfg, res, recent_kinds=recent_kinds,
                             declared_kind=str((mutation or {}).get("change_kind") or ""))
    child_out = check_runs_config_mode(cfg, child_harness, res)
    check_resolved_model(cfg, child_out, seed_config_output, res)
    check_turn_budget(cfg, child_out, seed_config_output, res)
    return res


def seed_config_output(cfg: Config, seed_harness: Path) -> str | None:
    """`config` mode output for the SEED, cached by the caller and used as the comparison
    baseline for every child's resolved model."""
    try:
        p = subprocess.run([sys.executable, str(seed_harness), "config"],
                           capture_output=True, text=True, timeout=180,
                           stdin=subprocess.DEVNULL, start_new_session=True,
                           cwd=str(seed_harness.parent))
    except (subprocess.SubprocessError, OSError):
        return None
    return p.stdout if p.returncode == 0 else None
