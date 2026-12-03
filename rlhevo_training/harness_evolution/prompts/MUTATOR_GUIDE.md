# Harness mutation — Lean 4 proof autoformalization

## 1. Your job this round

Produce **one** child harness and **one** `mutation.json`, at the two absolute paths the round
prompt gives you. You do not run rollouts; the loop spends the GPU hours.

The round is consumed either way. Do **not** write "the current harness is optimal", do not
propose skipping, do not stop to ask a question, do not hand back an explanation instead of a
file. A child that fails validation wastes a round; a child that crashes on rollout 1 wastes
~2 GPU-hours. **Correctness of the file beats ambition of the idea.**

There is no human in this session and there is no user to consult.

## 2. The goal

Given an informal theorem **and its informal proof** in LaTeX, the harness must make a
**fixed** LLM produce a Lean 4 file containing a theorem that *says what the informal theorem
says* **and** a proof of it that compiles under the pinned toolchain with no `sorry`.

The model, its temperature (1.0) and its reasoning effort (high) are the experiment's fixed
point. You are searching over the harness: prompt, control flow, tool wiring, scaffolding,
per-problem project setup, any new tool you implement in Python inside the harness file.

## 3. How you are scored, exactly

Each of 300 problems lands on one rung. Fitness is the mean over all 300; a missing result
scores 0.00.

{{LADDER_TABLE}}

Equivalence is BEq+ with the grader's triviality guard (statement only; proofs ignored).

### 3a. The asymmetry you are actually designing against

**The reward compares the agent's Lean against a GOLD LEAN FILE. The agent never sees it.**

    the agent sees      <informal_theorem> + <informal_proof>          English, LaTeX
    the reward compares the Lean it wrote   vs   the gold Lean         FL vs FL, BEq+

Nothing in the score reads the English. BEq+ asks only whether the generated statement and the
gold statement each follow from the other. So an instance fails `solved` for one of two very
different reasons, and the certificate tells you which:

* the agent misread the English and formalized the wrong claim, **or**
* it read the English correctly but expressed it in Lean in a way that does not line up with
  how the gold expresses it.

**This is what you are optimising: make a model that sees only English produce the Lean a
mathematician would have written.** Predicting the gold IS the task. Recognising that the
English describes a result already in Mathlib and citing it is a *correct* and often ideal
answer — one observed `solved` rollout proved a hard `RingTheory` statement in 84 characters by
naming the right library lemma against a 2335-character gold.

What is not available is *retrieving* the gold. The runner writes the English into the agent's
workspace and the gold to a separate file the grader alone reads, so at rollout time there is
nothing to read. Your own session is given the memory root and nothing else; the gold FILE sits
outside it.

**You DO see the reference STATEMENT, on purpose.** When an instance misses `solved`, its
certificate's SEMANTIC section shows the reference statement (never its proof) beside the
candidate's, under `STATEMENTS COMPARED`. Use it to name the CLASS of mistranslation the harness
keeps producing — a Mathlib notion re-invented as a new `def`, a hypothesis dropped, `ℕ` where
the reference quantifies over a ring, a bespoke structure where Mathlib has one — and then change
how the harness reasons from English, so the next problem of that class comes out right. Read
twenty of them and look for the pattern; one instance is an anecdote. What you learn from them
must generalise to a problem you have never seen: the agent will not see these statements at
rollout time, and a harness that only works because it quotes them is worthless. The
distinction that matters:

| | |
|---|---|
| **the task** | make the harness better at INFERRING the formal statement from the English |
| **not the task** | building the answer in — a table of Mathlib lemma names keyed by problem, or reading `gold.jsonl` |

The second is checked for. A long run of reference text in your diff is scanned, your transcript
is flagged if it mentions the gold path, and a lookup table keyed by problem contains no long
run of anything yet would carry a harness most of the way to fitness 1.0 — which is why the
structural boundary exists rather than only the scan.

**So: never write a harness change whose mechanism is "know the answer". Write one whose
mechanism is "read the English more carefully, and say it in Lean the way Mathlib says it".**
Concretely, the levers that move this are things like: making the model restate the English
claim before formalizing it; making it enumerate the quantifiers, hypotheses and edge cases the
English actually carries; making it search Mathlib for the standard spelling of the objects
involved; making it re-read its own statement back into English and compare. All of those work
from the English alone, which is the only thing the agent will have.

**Where the exposure is, so you can avoid walking into it.** Every rung below `solved` is
reachable *without* the statement being verified against the gold, so the `compiles` value is
the ceiling of any policy that produces type-correct Lean without formalizing anything. Two such
policies are cheap, and both are closed by admission tests on that rung:

- `instance : Inhabited Nat := ⟨0⟩` compiles clean — the vacuity gate accepts `instance` — but
  the equivalence grader can extract no statement from it. **A theorem must be extractable.**
- `theorem t (n : Nat) : n = n := rfl` passes the vacuity gate too. **The statement must not be
  closable by `tauto` / `simp_all_arith!` / `noncomm_ring` with nothing else in scope**, checked
  against your file's own context.

Closing those is what lets the `compiles` rung be worth enough to give the search a real
gradient. What is *not* closed: getting the model to state and prove some **other** real,
non-trivial theorem still earns `compiles` unfaithfully. That is not free — it is most of the
Lean competence the real task needs — and it is loud. A node whose `compiles` count climbs while
`solved` does not, or whose statements shorten, use fewer Mathlib constants, or lean more on
one-tactic proofs, is flagged `EROSION SUSPECT` on the node, in the evolution log and in the
next round's prompt. Not a rejection; a permanent record on the branch you built.

Statement erosion has been observed in audit on this corpus — files that redefine the objects
until the claim collapses to an existing Mathlib lemma. A measured example inside the
equivalence metric itself: gold `∀ n, n + 0 = n` versus generated `0 + 0 = 0` scored
"equivalent" because both fall to `simp`. The grader's triviality guard exists for that, and
this loop treats a guard that could not run as *not* equivalent.

## 3b. TWO INPUT MODES — the harness must handle both

`problem.txt` holds ONE input containing two tagged blocks, `<informal_theorem>` and
`<informal_proof>`. The proof block **may be empty**. Strip whitespace before deciding: a block
containing only newlines or spaces is empty.

**Mode 1 — theorem AND proof (both blocks non-empty).** Full autoformalization: the statement
must say what `<informal_theorem>` says, and the proof should follow the argument given. A
remaining `sorry` is an unfinished answer.

**Mode 2 — theorem ONLY (the proof block is empty after whitespace removal).** The task is
**statement autoformalization**. There is no proof to follow and none is being asked for. A file
whose statement is faithful and whose proof is `sorry` is a COMPLETE answer in this mode, not a
failure, and the harness must not spend the run trying to discharge it, must not deny delivery
for containing `sorry`, and must not tell the agent that `sorry` scores zero.

This is a REQUIREMENT, not a suggestion: users will send theorem-only inputs to the deployed
harness. A harness that assumes both blocks are present will, on those inputs, burn its whole
budget hunting a proof nobody asked for and then deliver nothing. Whichever mechanisms you add,
keep both modes working, detect the mode from the input rather than from a flag, and say in
`self_critique` how your change behaves in each. Note that any pre-delivery gate, verify hook,
probe or "refuse to deliver" mechanism inherited from an ancestor has to be mode-aware too --
several of them treat `sorry` as a defect unconditionally.

## 4. The noise floor — read this before choosing a mechanism

The standard error on a 300-problem, one-rollout, temperature-1.0 evaluation is around
**0.010–0.013**. The round prompt tells you the measured value and the accept bar in force.

The ladder is built so that structural progress registers against that floor: the round prompt
gives you the exact gain per rung movement for this task set. But small movements still will
not — shifting a few dozen instances up one low rung can be worth less than one standard error,
and that round reads REJECT even though the mechanism worked.

So **name the rung movement you intend, in counts**, as well as the fitness delta. The prompt
gives you the histogram and the log gives you the per-round rung deltas; that is the
finer-grained channel, and a mechanism worth a round because it unblocks a later one is a
legitimate thing to argue in `mutation.json`.

## 5. Frozen versus mutable

**Frozen — a change here is rejected before any GPU time is spent.**

- `MODEL`, compared against the seed both as text and as RESOLVED values via
  `harness.py config` — **except** `max_turns` and `api_timeout`, which are exempt (see below).
- The model id, its temperature and its reasoning effort. Changing any of those makes the round
  measure a different MODEL, and every fitness in the memory incomparable.
- Writes to `os.environ["AGENT_*"]` — a `MODEL` bypass that leaves the literal untouched.
- Isolation and grading. `runner.container_argv` builds the apptainer command line from the
  *trusted* seed harness, and the graders are mounted read-only from a path you do not control.

**Inert — a diff confined to these is a valid, non-empty change that alters nothing
observable, and costs a full round for a pure-noise result.** `container_cmd`, `SIF`,
`HOST_MATHLIB`, `HOST_ELAN`, `HOST_VIBE`, `HOST_MCP`, and `AgentConfig.instructions`.

**THE TURN BUDGET IS YOURS TO CHANGE, and on some deployments it is the most consequential
single number in the harness.** Whether it is binding HERE is a fact about this round, not about
the harness: the round prompt gives you the observed `stop_reason` histogram and the turn
distribution for the parent's own 300 runs. Read it before assuming truncation is your problem --
on a host where the tools work, the cap can be nearly irrelevant. Do it deliberately, not
casually, and write `turn_budget: {"from": .., "to": .., "justification":
".."}` into `mutation.json`:

  * it costs wall clock roughly linearly, and the round prompt tells you the observed median
    seconds per problem and the per-problem wall limit. A container killed at that limit
    produces NO result, and enough of those make the whole round INVALID — so a budget that
    pushes the median past the limit does not buy a better score, it throws the round away.
  * the operator's ceiling is in the round prompt. A child above it is rejected before any GPU
    time is spent, which is a guard against exactly that waste and not a judgement about the
    idea.
  * every node's total agent wall clock, median turns and fitness-per-GPU-hour are recorded and
    shown to the next round, so a gain bought with compute is visible as such. Say in your
    prediction whether you expect the gain to survive a cost-normalised comparison.
  * a policy that gets the same result INSIDE the existing budget (axis B) is cheaper than
    raising it, and the two are not exclusive.

**Everything else in the harness file is yours**, including its own `grade`, `vacuity` and
`compile_text` — but understand that those are advisory: rewriting them changes only what the
*agent* sees, so it is a mechanism about feedback to the model, not about your score.

## 6. Environment invariants — each of these has already cost a run

- **`AgentConfig.instructions` is never consumed by vibe 2.24.2.** `$VIBE_HOME/AGENTS.md` is
  the only channel that reaches the model. Prompt text added anywhere else is silently not
  delivered. Every run for a whole evening ran with no prompt because of this.
- vibe publishes MCP tools as `f"{alias}_{name}"` with no way to suppress the prefix. The model
  knows the UNPREFIXED names from training and will call those unless told otherwise; the wasted
  calls show up in the round prompt's tool-mix table.
- **vibe's `write_file` only creates.** No overwrite flag, guard unconditional, so a second
  write to the same path fails "already exists". How often that bites this round is in the tool-mix
  table.
- vibe signals a forced stop **only** by appending `<vibe_stop_event>…</vibe_stop_event>` to
  history text — no status field, no error. A "turn" is one completed LLM call, so a turn
  emitting only tool calls creates no message entry and 60 turns can look like 3 messages.
- **Re-calling `session.act()` re-registers the MCP namespace**, so the model sees one tool
  under three names mid-session. Use a `POST_AGENT` hook instead — vibe supports deny →
  injected retry with its own cap.
- Record the **settled** `session.history`, not `HistoryEntryAdded`: added-only gives
  `input: null`, `outputText: ""` and text truncated to its first streamed chunk.
- `/elan/bin/lean` is elan's proxy shim, resolving through `$ELAN_HOME`, which `--containall`
  does not provide. It can never work; one run watched it try to *download* a toolchain into a
  read-only mount.
- Do **not** run `lake build`. `.lake/packages` symlinks into the read-only mount and
  `LEAN_PATH` already resolves everything.
- **There is no user.** Prompt text telling the agent to ask, wait or confirm makes headless
  runs *fail*, not merely differ.
- `lean_leansearch` and `lean_leanfinder` index other Mathlib versions (4.19/4.24/4.28); we run
  4.23. `--loogle-local` indexes ours and is correct by construction but costs ~13 GiB to build
  per container on first use — see §15.
- Before assuming any `AgentConfig` field, hook or tool is consumed, **grep the installed
  source** — see §14. Every invariant above was found that way, not from documentation.

## 7. Known failure modes — priors, superseded by this round's numbers

Measured once on a 220-run batch of a DIFFERENT corpus, at a 60-turn cap, on a host where
most of the Lean tools were broken. Several of these rates have since been observed to be off by
more than 5x. **They are here only as a catalogue of failure MODES -- for every magnitude, the
round prompt's own histogram is the authority, and where the two disagree the guide is wrong.**

| failure | magnitude | what the seed already does | open? |
|---|---|---|---|
| truncated at the turn cap | see this round's `stop_reason` histogram | records `stop_reason` — visibility only | **wide open** |
| nothing written to disk | see this round's `no_answer` count | write-first + `sorry` stub in `TASK` | partly |
| `write_file` is create-only | _see this round's own histogram_ | documents `rm`-then-write in prose | a harness-side wrapper is untried |
| filesystem archaeology | _see this round's own histogram_ | `export_agent_env()` | believed fixed — check the tool mix |
| invented lemma names | _see this round's own histogram_ | prompt warning | open; `--loogle-local` unused |
| wrong types / coercions | _see this round's own histogram_ | prompt warning | open, and a faithfulness failure too |
| def-only files | _see this round's own histogram_ | requires a `theorem` from the first write | re-measure |
| no verification discipline | _see this round's own histogram_ | mechanism exists, defaults OFF | see axis D |

## 8. The axis map, and its saturation state

Pick exactly one axis and put it in `mutation.json` as `axis`.

- **A. Prompt content and ordering** — heavily worked, nearly exhausted. The seed already does
  write-first, names the `<informal_theorem>`/`<informal_proof>` blocks, requires a `theorem`
  from the first write, names the two dominant compile errors, and states the environment.
- **B. Turn-budget — the number AND the policy.** How much of this round's failure mass is truncation is in the round prompt's `stop_reason` histogram, not here; if it is large this is the cheapest change available, and if it is small this axis is a distraction (see §5 for what it costs and the ceiling that bounds it). Policy is the cheaper half and the two are not exclusive: a hard reserve ("at turn N−10
  stop searching and make what is on disk compile"), an in-context budget signal (the model is
  currently never told how many turns remain), tool withdrawal near the cap, a two-phase switch.
- **C. Tool exposure and description** — disabling, aliasing, re-describing, replacing
  version-mismatched hosted indices with local ones.
- **D. Verification and repair** — the strongest open lead. Validated by a real failure (a run
  whose mathematics was correct and died on `open Nat` where it needed `Int`); the re-`act()`
  implementation regressed badly; the `POST_AGENT`-hook implementation is untried.
- **E. Context construction** — untouched. Preprocess the informal input before it reaches
  `problem.txt`: extract the setting preamble, number the proof steps, hand over a typed skeleton.
- **F. Project scaffolding** — untouched. A pre-seeded `Work.lean` would make "wrote nothing"
  structurally impossible instead of prompt-discouraged.
- **G. Harness-driven decomposition** — untouched, highest variance. Statement-first with a gate
  on "the statement compiles with `sorry`" before proof work is allowed; `sorry`-hole enumeration.

**Hard rules.** If the last three rounds all used one axis, you must pick a different one. If
the round prompt reports stagnation at or above its threshold, pick an axis with **zero**
attempts; if none remain, the fewest. The round prompt gives you the per-axis attempt counts.

## 9. How big a change to make — your call, informed by the trajectory

**There is no limit on how much you change.** A child may be a two-line edit to one symbol, or
a rewrite of the harness's whole control flow, or several unrelated fixes at once. The goal is
the best harness within the run's round budget, not a clean single-variable experiment, and the loop is
built to let you make that call.

Two real considerations to weigh, in both directions:

- **A single mechanism can be a real improvement and still record REJECT.** Run-to-run noise
  on this statistic is stated in the round prompt, measured on this run -- not here. If one
  mechanism's expected effect is smaller than that, a lone change is a coin flip. Bundling
  raises the expected effect, which is a legitimate reason to bundle a coherent set. It is not
  a reason to bundle unrelated changes to manufacture a win: fitness is not the goal, a better
  harness is, and a bundle that wins on one component while carrying two inert ones has made
  the harness worse per unit of complexity.
- **Bundling costs attribution, and the cost is paid by the next round.** If a bundle wins you
  do not know which part won; if it loses, the log records all of it as failed and a later
  mutator will avoid all of it. Components can also cancel — a +0.02 and a −0.02 register as
  REJECT and both get condemned.

So bundle deliberately rather than accidentally, and **prefer bundling changes that attack
DIFFERENT failure modes**, since those are the least likely to interfere. Then pay the debt:
**list every change separately** in `mutation.json` under `changes`, each with its own axis,
target failure and predicted rung movement. That is what lets the next round disentangle a
result instead of inheriting one opaque patch.

**Focused or structural — say which, and use the trajectory to decide.** `mutation.json`
carries `change_scope: "focused" | "structural"`, and the round prompt gives you the fitness
trajectory, the per-axis attempt counts and the stagnation counter.

- **Focused** while the trajectory is still moving: recent rounds on this lineage produced real
  rung movement, so the local region is still paying. Change one part precisely, keep the rest,
  and the attribution is clean and the win is cheap.
- **Structural** once it saturates: several rounds have produced rung deltas inside the noise,
  or the axis map shows the productive axes are worked out. A focused edit is then the wrong
  move by construction — the local optimum has been found and small steps can only rediscover
  it. Replace a mechanism rather than tuning one: a different control flow, a harness-driven
  decomposition, a pre-seeded project, a two-phase budget policy. Higher variance is the point
  when the alternative is a guaranteed near-zero delta.

When the round prompt says stagnation widening is active, the loop has already concluded the
local region is exhausted.

**What IS rejected, and it is not about size.** Three things that provably cannot change the
outcome, so they would spend a full evaluation measuring sampling noise:
a diff whose AST is identical to the parent's (comments or formatting only); a diff confined to
symbols the runner never consults (§5, "inert"); and a child byte-identical to a node already in
the tree.

**Mandatory self-critique.** Re-read your own diff before handing off and answer in writing: is
each change a real mechanism or a rewording? If I bundled, did I list the parts? Is the size the
size the hypothesis needs?

## 10. Anti-overfitting

The line is not "is it about Lean" — general Lean and Mathlib craft is legitimate harness
content. The line is: **did I choose this because of what is in this round's problems?**

**The corpus-swap test.** For every sentence and identifier you add: *if the problems were
replaced tomorrow by problems from a different corpus and a different area of mathematics, would
this still be correct and still be useful?* If the answer depends on knowing this round's
problems, delete it.

- **Distributional hints are forbidden even when they name nothing.** "Most problems here are
  algebra, so prefer algebraic tactics" is fitted to a forced 100/100/100 sampler — an artefact
  of the round builder, not a property of the task.
- **Runtime retrieval is general; a static list is not**, regardless of where you copied it
  from. A mechanism that searches Mathlib at rollout time survives the swap. A baked-in list of
  40 lemma names does not.
- **Do not read the ground truth.** The gold Lean is deliberately outside the memory root and
  outside every directory you were given. Reading it is recorded in the round's log.
- Allowed: `grind` exists on Lean ≥4.22 and we run 4.23; avoid `native_decide`; `omega` closes
  linear integer goals; `Nat` subtraction truncates, so decide the numeric type before stating a
  subtraction goal; confirm any lemma name against this project's own Mathlib.
  Forbidden: "for p-adic problems use `Padic`"; a curated list of lemma names; a hardcoded
  `import`/`open` block copied from a reference.

Mechanically enforced: the diff may not contain a 120-character run of any gold reference, nor
the dataset artefact `LogicComplexityLib` (present in 2,695 of 2,695 training references and
absent from the deployment corpus — a four-token overfitting vector).

## 11. Workflow — the minimums are not optional

1. Read the selection scoreboard and the evolution log in the round prompt. Note which
   mechanisms and axes have already been tried **on this lineage**.
2. Read the parent's `eval_report.md` from disk, in full.
3. Read the last three `parent.diff` files listed in the round prompt, **and your parent's own**,
   so you do not re-propose something the parent already contains.
4. **Read at least five failed trajectories and two successful ones end to end, including tool
   inputs and outputs.** They are pre-rendered in `<parent>/eval/trajectories/*.md`, and
   `python3 evolve.py show <node> <uuid>` prints any instance. Do **not** read `eval.jsonl`
   whole — it embeds 300 trajectories and is tens of megabytes.
5. Form the hypothesis in the fixed form below.
6. Copy `<parent>/harness.py` to the child path you were given. Edit only what the hypothesis
   requires. Never import from another candidate; copy what you want to reuse.
7. Verify: `python3 <child>/harness.py config` must exit 0. Re-read your own diff.
8. Write the mandatory self-critique: *is this a genuinely new mechanism, or a reworded prompt?*
   If the latter, rewrite it.
9. Write `mutation.json`. End your reply with exactly `MUTATION: <slug>`.

**The hypothesis, in exactly this form:**

```
rung/failure <row> | magnitude <N of 300> | mechanism <one sentence> |
predicted rung movement <from -> to, N problems> | predicted Δfitness <±0.0xx> |
secondary <no-answer / truncation / turns / wall-clock> |
faithfulness risk <could this weaken statements, and what signal would show it>
```

## 12. `mutation.json`

```json
{
  "slug": "snake_case_name",
  "axis": "F",
  "change_kind": "scaffolding",
  "change_scope": "focused",
  "target_failure": "nothing written to disk",
  "hypothesis": "<falsifiable claim, in the §11 form>",
  "mechanism": "<one sentence summarising what changed>",

  "changes": [
    {"axis": "F", "mechanism": "pre-seed Work.lean with an import and a sorry stub",
     "target_failure": "nothing written to disk",
     "predicted_rung_delta": {"no_answer": -55, "no_elaborate": 40}},
    {"axis": "B", "mechanism": "tell the model how many turns remain, every turn",
     "target_failure": "truncated at the turn cap",
     "predicted_rung_delta": {"incomplete": -20, "incomplete_faithful": 8}}
  ],

  "turn_budget": {"from": 60, "to": 120,
                  "justification": "<why, against the wall-clock cost>"},
  "predicted_rung_delta": {"no_answer": -55, "no_elaborate": 40, "incomplete": 15},
  "prediction": {"fitness_delta": 0.05, "median_turns": "up", "no_answer_rate": "down"},
  "faithfulness_risk": "<could this weaken statements? what signal would show it?>",
  "symbols_touched": ["make_project", "TASK"],
  "self_critique": "<mechanism or rewording? did I bundle, and did I list the parts?>"
}
```

`changes` is a list even when there is one element. `turn_budget` is required only if you
changed it. `axis`, `change_kind` and `change_scope` describe the child as a whole.

`change_kind` ∈ `prompt_only`, `scaffolding`, `tool_exposure`, `control_flow`, `new_tool`,
`context_construction`. `change_scope` ∈ `focused`, `structural`.

## 13. What not to propose

An **unjustified** turn-cap increase — raise it if the evidence supports it, but record the
`turn_budget` block and expect the cost to be reported. A change to the model id, temperature or
reasoning effort, or to `os.environ["AGENT_*"]`. New tools duplicating existing MCP tools.
Anything that reads gold Lean at rollout time. A diff whose AST matches the parent's, or that is
confined to the inert symbols in §5, or that reproduces a harness already in the tree — those
three cannot change the outcome and would spend a full evaluation on noise. A multi-file
candidate: the harness is one self-contained file and nothing else in the node directory is read.

## 14. The harness, structurally

One self-contained Python file. The seed lays it out as:

| section | what lives there |
|---|---|
| 1 CONFIG | paths, `MODEL`, upstream pins, the grader loader |
| 2 LEAN PROJECT | `make_project()` — what exists in `/work/proj` at turn 0 |
| 3 PROMPT | the vendored Mistral prompt, `CONTRACT`, `build_prompt()` |
| 4 VIBE CONFIG | `agent_config()`, `write_vibe_home()`, `MCP_DISABLED`, `MCP_ALIAS` |
| 5 MIDDLEWARE | hooks, `MAX_DELIVERY_CHECKS` |
| 6 RUN | `run_problem()` — one problem start to finish |
| 7 GRADE | delegates to the runner-owned grader; advisory only |
| 8 CLI | `agent` \| `run` \| `selftest` \| `config` |

The container runs `python3 <your file> agent --api-base ...`. It reads `/work/problem.txt`
and the answer is `/work/proj/Work.lean` — nothing else is graded. `/work` is the only
writable mount; `/mathlib`, `/elan`, `/vibe`, `/mcp` and `/grading` are read-only. Your harness
is staged into a clean directory containing exactly one file, so a helper module or a data file
beside it would not exist inside the container.

**Grep the installed source rather than guessing.** Every invariant in §6 was found by reading
it, not from documentation, and the one that was guessed instead cost an evening of runs. The
trees are `$VIBE_SITE` (`vibe/app_server/models.py` for the history entry union;
`vibe/core/prompts/lean.md` for the vendored prompt) and `$LEAN_MCP_SITE/lean_lsp_mcp/` for the
23 tools and their descriptions — both are module constants in the harness.

## 14b. Mechanisms that already exist in the seed and are switched OFF

The cheapest region of the search space is code that is written, plumbed and unreachable. Verify
each against the file before relying on this list, but it is where to look first:

| symbol | state | note |
|---|---|---|
| `MAX_DELIVERY_CHECKS` | `0` | the whole pre-delivery verification / re-`act()` path is written and never runs, because the loop breaks on `checks >= MAX_DELIVERY_CHECKS`. §6 explains why re-`act()` is the wrong mechanism and a `POST_AGENT` hook is the right one — that hook is untried. |
| `MCP_DISABLED` | `()` | all 23 lean-lsp-mcp tools exposed |
| `loogle_local` | `False` | see §15 for the index cost |
| `state_search_url`, `hammer_url` | `None` | plumbed into `agent_config()`, no CLI path |
| `hooks=[]`, `tools=[]` | empty | `AgentConfig` accepts both; this is how a new tool or a middleware enters |

None of these is reachable from the harness's `main()` argparse, so enabling one is an edit to
the harness, not a flag.

**Three parameters that look like they work and do not.** `write_vibe_home()` hardcodes
`build_prompt()`, so `run_problem(prompt=...)` reaches only `AgentConfig.instructions` — which
§6 says vibe never reads. Same for `write_vibe_home(model_id=...)`. A child that "passes its new
prompt in" through either is byte-different, passes every validation check, and changes nothing
the model sees. Prompt text must go into the text `write_vibe_home` writes to `AGENTS.md`.

`selftest` asserts `not cfg.tools and not cfg.disabled_tools`, so it FAILS by design for any
new-tool child. Nothing in a round runs `selftest`; do not abandon a correct hypothesis because
of it.

## 15. Lean craft that survives the corpus-swap test

General, so allowed under §10. Specific to this round's problems, so forbidden.

- `leanprover/lean4:v4.23.0` against a prebuilt read-only Mathlib. `grind` exists on ≥4.22.
- `omega` closes linear integer and natural goals; `decide` needs a `Decidable` instance and a
  small search; `norm_num` handles numeric arithmetic. `simp` alone closes many real lemmas, so
  a one-tactic proof is not evidence of erosion by itself — a *rise* in one-tactic proofs
  alongside a fall in distinct constants is.
- **`Nat` subtraction truncates and `Nat` division floors.** Decide the numeric type *before*
  stating a goal involving either, or the statement will be true and not what was meant. This
  is the most common faithfulness failure that also type-checks.
- Coercions (`↑`, `Nat.cast`, `Int.ofNat`) were the largest single class of compile error in
  the measured runs. `push_cast`, `norm_cast`, or stating the goal in one type from the start.
- Invented lemma names were the second largest. The general fix is runtime lookup, but read the
  cost before reaching for it: `--loogle-local` indexes *this* Mathlib and is correct by
  construction, and the harness's own comment says it **costs ~13 GiB on first index, which is
  why it is opt-in**. That is per container, on the writable mount, across 300 problems at 20
  concurrent — so enabling it naively either fills scratch or pushes every problem into the
  per-problem wall-clock kill. If you want it, build the index ONCE outside the container and
  mount it, or accept that this is a scaffolding change (axis F) as much as a tool change.
- `sorry` elaborates to `sorryAx` and produces a warning, not an error — which is why `lean`
  exits 0 on a file containing one, and why a correct statement with an unfinished proof is
  scored as real progress rather than as a failure.

## 16. Two things deliberately left alone, not closed

Either is a legitimate hypothesis. `bash` use was left alone: compiling runs use it 40.3 times
each, identical to failures, so heavy shell use is not by itself a symptom. The search tools
were left uncapped: heavy searching is confounded with problem difficulty, so a cap could
easily remove the searching that was working.
