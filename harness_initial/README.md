# The harness

One file: [`lean_harness.py`](lean_harness.py). It turns a natural-language theorem **and its
proof** into a Lean 4 theorem **and its proof**, and grades the result.

The agent is **Mistral's own**, not a lookalike. `../harness_runner/` attaches it to the vLLM server.

---

## Design principle

> Mistral's setup is the reference, not an inspiration.

Leanstral 1.5 was shipped with a recommended scaffold — `mistral-vibe`'s `--agent lean`
profile — and a recommended tool server, `lean-lsp-mcp`. Both are used **as installed**:
their agent loop, their tool set, their prompt. Everything of ours is strictly additive and
individually switchable, so any deviation from the reference is a measured choice rather than
an accident.

Consequence worth stating plainly: **we define zero tools.** An earlier version of this
harness had its own `compile_solution` and `lean_search_mathlib`, which duplicated
`lean_run_code` and `lean_local_search`. Duplicate tools for one job are a confound, not a
feature.

## Input and output

Both are files. Nothing is passed on a command line or scraped from chat.

```
/work/problem.txt          IN   <informal_theorem>…</informal_theorem>
                                <informal_proof>…</informal_proof>       verbatim dataset column
/work/proj/Work.lean       OUT  the agent's Lean theorem + proof
/work/solution.lean        OUT  the same bytes, under the contract name
/work/result.json          OUT  the verdict + the whole trajectory
```

`proj/` is a **real Lean project** — `lean-toolchain`, `lakefile.toml`, `lake-manifest.json`,
and `.lake/packages` symlinked into the read-only Mathlib mount. It has to be: lean-lsp-mcp
refuses any path without a `lean-toolchain` ancestor, so a bare `/work/solution.lean` makes
every LSP tool fail — including `lean_goal`, which is the reason to use the server at all.
Per problem, because 16 agents sharing one writable project is how 10,356 stale files once
accumulated in the shared tree.

## Version pinning

The grader reads `lean-toolchain` and resolves **that exact** toolchain
(`leanprover/lean4:v4.23.0` → `/elan/toolchains/leanprover--lean4---v4.23.0/bin/lean`). If it
is missing, it **refuses to grade** rather than fall back.

Two earlier bugs this fixes:
- `/elan/bin/lean` is elan's proxy shim; it resolves through `$ELAN_HOME`, and `--containall`
  gives the container no home — "no default toolchain configured".
- globbing `toolchains/*/bin/lean` takes whatever sorts first, so with two toolchains
  installed the grader could silently compile against a different Lean than the project pins,
  and disagree with the agent about the agent's own file.

The prompt states the pin too, because some search tools index a different Mathlib (see
below).

## Tools

All **23** lean-lsp-mcp tools, under their own names — `lean_goal`, `lean_diagnostic_messages`,
`lean_multi_attempt`, `lean_verify`, `lean_local_search`, `lean_hover_info`,
`lean_completions`, … — plus vibe's built-ins (`read_file`, `write_file`, `edit`, `bash`,
`grep`) operating on the project. Nothing is disabled by default: every disabled tool is a
deviation from the reference.

Names are kept unchanged deliberately. Leanstral was shipped alongside this server, so it has
likely seen `lean_goal` and `lean_multi_attempt` in training; renaming would discard that.

The capability that matters most is **proof state**. The previous harness could only write a
whole file, compile it, and read errors — it never saw *what remained to be proved*. That
matched its failure distribution exactly: 83 `sorry` against 41 compile errors, i.e. the
statement was right and the proof was not.

### Two tools are version-mismatched, and are handled rather than hidden

We run Lean **4.23.0**. `lean_leansearch` and `lean_leanfinder` are hosted indexes built from
other Mathlib versions (leanfinder offers v4.19 / v4.24 / v4.28 — 4.23 is not on the list), so
they can return names that do not exist here, and `unknown identifier` is already the most
common way these attempts fail.

They stay **enabled**, with a caveat appended to their descriptions via
`--tool-descriptions` — a tool description *is* prompt text, so that is the cheapest place to
say it — telling the model to confirm any unfamiliar name with `lean_local_search` or
`lean_hover_info`, which read this project's own Mathlib.

`lean_state_search` and `lean_hammer_premise` honour `LEAN_STATE_SEARCH_URL` /
`LEAN_HAMMER_URL`, and `l3lab/lean-premises` publishes a **v4.23.0** revision — so a
correctly-versioned premise search is a matter of self-hosting, not of switching tools off.
`lean_loogle` has `--loogle-local`, which indexes *our* Mathlib and is therefore correct by
construction (≈13 GiB on first index, hence opt-in).

## Middlewares

Vibe supports every behaviour the previous deepagents harness implemented — and **two of the
five turned out to be unnecessary**, because they only ever worked around langchain bugs:

| behaviour | in vibe |
|---|---|
| drop empty assistant messages | **not needed** — `_loop.py:2831` handles empty responses |
| preserve the model's `reasoning` | **not needed** — `llm/format.py:69` reads `reasoning_content` natively |
| tool allowlist | `enabled_tools` / `disabled_tools` — config, no code |
| repetition guard, exploration budget | `PRE_TOOL` hook → `HookToolDenial` |
| tool-result truncation | `POST_TOOL` hook → `HookTextReplacement` |
| withdraw tools near the cap | `switch_agent()` / per-request `available_tools` |

Under langchain we needed a monkey-patch of `_convert_dict_to_message` to see the model's
reasoning at all — and its absence caused **5.2% of runs to die outright**: the model returned
reasoning with empty `content`, langchain built an empty assistant message, and the server
rejected the whole conversation with `Invalid assistant message`. Vibe has neither problem.

### The one behaviour that IS implemented: pre-delivery verification

Only this one is built, because only this one is justified by a measured failure. Before an
answer is accepted, **the harness compiles it itself with the pinned toolchain** and hands the
real errors back, up to `AGENT_DELIVERY_CHECKS` times (**default 0 -- disabled**, on measured evidence
that it does harm: re-calling `session.act()` re-registers the MCP namespace, so the model
saw one tool under three names mid-session. `0` is also the pure
reference condition).

In-process rather than a `POST_AGENT` hook, because we already own the `act()` loop, and it
uses the same grader that decides the score — so the agent cannot be failed by a check it was
never shown.

Why it exists: the first real run had **correct mathematics** — it found `natMul_eq_nsmul`,
`add_nsmul`, `neg_nsmul`, `add_zsmul` — and failed entirely on `open Nat` where it needed
`Int`, because `ofNat`/`negSucc` are `Int` constructors. Lean's own error names the fix
("Hint: These are similar: ... 'Int.ofNat'"). The agent called `lean_diagnostic_messages`
**once** in a 39-entry session, never called `lean_goal`, and stopped. That is a
verification-discipline failure, not a capability gap — and Mistral's prompt already says
*"never claim completion without verification"*.

It records `delivery_checks` (how many fired) and `verifier_stopped` (why it gave up, if it
did). The second field exists because `act()` refuses a new turn while `turn_active`; without
an explicit reason a race there would disable the verifier for every run while looking like an
ordinary agent error.

## Grading

Independent of the agent, and deliberately so: **the agent's claim of success is never
trusted.** `Work.lean` is recompiled with the pinned toolchain, then:

```python
compiles = lean_exit_zero and vacuity(text) is None
```

`vacuity()` rejects, syntactically:
- an empty file
- no `theorem` / `lemma` / `example` / `instance` (attributes and modifiers allowed — matching
  the bare keyword once rejected a real `noncomputable instance`)
- **every** declaration stating `True` (one scratch `example : True` beside a real theorem is
  fine)
- any `sorry`

This exists because a compiling file is not a formalization: `lean` exits 0 on
`import Mathlib` + `#check 1 + 1`, and on `theorem foo : True := by trivial`. In an earlier run
**10 of 20 reported passes were one of those two shapes**, inflating the rate 2–4×.

It is deliberately syntactic. Whether a statement is *faithful* to the informal theorem is a
different question, answered by the semantic judge downstream — the audit found survivors of
this gate that define the objects as Mathlib's `smul` so the claims collapse to `add_nsmul`.

On any failure the **Lean canary** is recompiled. A broken Lean install emits ordinary-looking
compile errors, so without that check "the agent failed" and "the environment failed" are
indistinguishable and a whole run of real-looking failures reads as a genuine 0%.

## What we vendored from Mistral, and why

`lean.md` is copied into this file rather than read from the installed package: reading it at
runtime would mean `pip install -U mistral-vibe` silently changes the experimental condition
mid-study, moving the thing being measured. `check_upstream()` compares the upstream sha
(`20bcaaf5b581daa0` at 2.24.2) and reports drift — and returns **False when it could not
check**, because a tripwire that reports success having inspected nothing is worse than none.

**Order matters, and was wrong at first.** Their prompt opens *"You are Leanstral, a CLI
Lean4 coding agent ... you interact with a local codebase"*, and our contract was appended
6,000 characters later. The opening line sets the frame, and that frame — a coding agent on a
codebase — is not this task: there is no codebase, there is one theorem and one file. So the
identity line now says **proof autoformalization agent**, the contract leads, and their rules
follow under "How to work" as the *how*.

Removed from their prompt, each because it makes a headless run *fail* rather than merely
differ: the Investigate/Change split and "if unclear, default to investigate … Do not edit
files" (with no conversation, "unclear" is always true — the agent is told not to write);
"wait for the user to confirm"; "if stuck, ask the user one specific question"; "end with ONE
specific question"; references to a `Read` tool that does not exist here; and the
repository-oriented sections (project creation, `lake exe cache get`, git hygiene).

Kept deliberately, as the Lean knowledge our own prompt never had: **`grind`** on Lean ≥ 4.22
(we run 4.23), avoid `native_decide`, break loops after two attempts at the same region,
flip-flopping is a critical failure, "the tools you have may differ from training", "never
claim completion without verification", and their closing "never give up".

## What the first 230 runs changed

Every item here is a fix for something that was measured, not predicted. The numbers come
from 220 graded runs at a 60-turn cap plus 10 at a 250-turn cap.

**90% of runs were being truncated, and it was invisible.** vibe reports a forced stop only
by appending `<vibe_stop_event>Turn limit of N reached</vibe_stop_event>` to the history --
no status field, no notice entry, no error. Worse, a vibe "turn" is one completed LLM call,
and a turn that emits only tool calls creates no message entry, so 60 turns looked like 2-5
assistant messages and the cap read as non-binding. It was binding for 94% of the runs that
wrote a failing file and 86% of the runs that wrote nothing; only 60% of the *compiling* runs
hit it, because succeeding ends a run early. `stop_reason` is now a top-level field in every
record and `ablations/common/status.py` prints its distribution next to the pass rate, because
a pass rate without it is not interpretable.

**The run records were blind.** The harness recorded `HistoryEntryAdded` and dropped every
`HistoryEntryUpdated`, so all 9,218 captured effects were serialised in their "running" state:
`detail.input = null`, `outputText = ""`, and assistant text truncated to its first streamed
chunk. The records looked rich and contained no tool arguments, no tool outputs and no errors.
The settled `session.history` is now the source, and the fix is validated -- 1,912 of 1,917
effects carry their input.

**Nothing was written in 21% of runs**, and 31 of those 35 never called `write_file` or `edit`
at all while searching ~2.5x more than the runs that did. They were not judging the problem
impossible; they were exploring until the budget ran out with nothing on disk, and grading
reads `Work.lean` and nothing else. The prompt now asks for the statement with `sorry` before
any searching, and for a `theorem` to be present from the first write -- 10 rejected files
held only `def`s, `structure`s and `#check`s, which is real work that formalizes nothing.

**The agent was doing filesystem archaeology, not mathematics.** With tool inputs finally
visible, its ~1,900 bash calls were ~130 `find` invocations hunting for Mathlib and the
toolchain, ~76 re-exports of `PATH` (each bash call is a fresh shell), and ~70 building an
ad-hoc compile pipeline in `/tmp`. The container exported `PYTHONPATH` and the API base and
nothing else. Its favourite compiler path, `/elan/bin/lean`, is elan's proxy shim, which
needs the `$ELAN_HOME` that `--containall` does not provide -- it could never have worked.
`export_agent_env()` now gives the agent the same `PATH`, `LEAN_PATH` and `ELAN_HOME` the
grader uses, and the selftest asserts that `lean Work.lean` works unaided from `/work/proj`,
so the prompt's environment claims are checked rather than trusted.

**The prompt never mentioned the input format.** All 771 problems are
`<informal_theorem>` + `<informal_proof>` in LaTeX, and the informal proof is a plan the
agent was not told to read. It is named explicitly now. The two dominant compile failures
over 146 graded runs -- 31 primary type mismatches and 30 unknown identifiers -- are named
too, since both are checkable before the budget runs out.

Deliberately **not** changed: `bash` was left alone, because the runs that compile use it
40.3 times each, identical to the runs that fail, so it is not the problem; and no cap was
put on the search tools, because heavier searching is confounded with harder problems and
write-first already prevents a search spiral from costing the whole run.

## Checking it

```bash
sbatch ../harness_runner/selftest.sbatch   # 15 contract checks, no API, inside the real container
python3 lean_harness.py config        # resolved settings + upstream drift
```

The selftest is also the first place `import vibe` happens inside the container, which is the
thing most likely to break — vibe is bind-mounted read-only and the interpreter is the image's.
