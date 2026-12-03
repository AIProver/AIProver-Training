# harness_evolution

A tree search over Lean-4 proof-autoformalization harnesses. The **model is frozen**; the
**harness** — prompt, control flow, tool wiring, per-problem scaffolding — is the search space.
**Memory is the filesystem**: the directory tree *is* the genealogy, and every node carries
everything needed to judge it and to learn from it.

`DESIGN.md` is the specification and the argument for every non-obvious choice. This file is
how to run it.

```
build the frozen 300-problem task set                      once
evaluate the seed harness -> fitness -> ACCEPT              round 0

for each round:
    parent  <- select from the ACCEPT nodes         (exploit fitness, explore visit counts)
    child   <- mutate(parent, whole-memory snapshot)         (Claude Code, Opus 5)
    validate, then smoke on one real problem                 (before any full arm)
    eval    <- roll out over the SAME 300 problems, re-grade on the host, then grade semantics
    f       <- fitness(eval)                                 (one scalar in [0,1])
    status  <- ACCEPT if f > the best fitness anywhere in memory, else REJECT
    write the child into a sub-directory of its parent
```

---

## Quick start

```bash
cd rlhevo_training/harness_evolution

python3 tests/run_all.py                 # no cluster needed; do this first
tools/fix-lean-tools.sh                  # MANDATORY on a new host -- see below
tools/smoke-lean-tools.py <BUILT_LEAN_PROJECT> <MCP_VENV>/bin/python3   # expect 22 PASS/0 FAIL
python3 evolve.py init                   # memory root, frozen task set, seed node
python3 evolve.py controls               # ZERO GPU. Do this before spending any.
python3 evolve.py verify                  # config, fingerprints, task set, integrity

python3 evolve.py run --round 0 --api-base http://c561-002:8041/v1   # the seed baseline
python3 evolve.py noise-probe --api-base ...   # optional, ~1 arm: measures sigma
python3 evolve.py run --api-base ...           # every remaining round

python3 evolve.py status                 # tree, trajectory, phase, next command
python3 evolve.py show d02_r04 <uuid>    # one evaluation record, rendered
python3 evolve.py regrade --round 7      # an INVALID round: re-grade and re-decide, no GPU
```

`--api-base` can be omitted if `rollout.api_base` is set, or if `rollout.server_handoff`
points at the file the vLLM job writes.

Nothing daemonises. All state is on disk, every phase is re-entrant, and `status` prints the
exact command to advance. Use `evolve.py step` to advance **one phase and stop** — the mutation
needs the internet, the rollouts need GPUs and apptainer, and the semantic pass needs a
Mathlib-loaded Lean REPL, which on this cluster are not always the same machine.

---

## Pending change for the next fresh run

`tools/pending/seed-two-input-modes.md` — the seed harness assumes `problem.txt` carries both a
theorem and a proof. Deployed harnesses will also see **theorem-only** inputs, where a faithful
statement with `sorry` is a complete answer rather than a failure. The requirement is already
live for evolved harnesses (guide §3b, round prompt §7); the seed edit is deferred because
`seed_harness` is fingerprinted and editing it mid-run trips the grading-drift halt.

## Make the Lean tools work FIRST — this dominates every harness change

The solving agent reaches Lean through **lean-lsp-mcp** (23 tools). If those are advertised but
broken, the harness is strictly worse than its own prompt claims, and the loop will burn rounds
inventing workarounds for an environment defect. That is not hypothetical — it happened here.
Measured over one 300-problem arm before the fix:

| tool | ok | err |
|---|---|---|
| `lean_local_search` | 0 | 501 |
| `lean_diagnostic_messages` | 1 | 326 |
| `lean_hover_info` / `lean_goal` / `lean_verify` / … | 0 | 34 |
| `lean_run_code` | 205 | 8 |

The seed prompt named four of the dead tools as the ones to reach for first, and forbade the
shell compile — the only check that worked. Round 1 of that run scored **+0.105** purely by
telling the agent the truth about its tools; none of that gain was about formalization.

Two independent causes, both fixed by `tools/fix-lean-tools.sh` (idempotent):

1. **`leanclient >= 0.12.0` refuses to start against Lean < 4.24.** This project pins
   **v4.23.0**, because the agent must compile with the same toolchain the grader re-grades
   with. The gate is advisory, not a protocol requirement — leanclient documents
   `check_version=False` as the escape hatch, and all 23 tools smoke-test green on 4.23. The
   script relaxes `MIN_LEAN_VERSION`, keeping a `.orig` backup.
   **This edits `site-packages`. Re-run the script after any `pip install`/upgrade in the MCP
   venv, or you will silently lose ~15 tools again.**
2. **`lean_local_search` is a ripgrep wrapper** and needs `rg` on PATH. The script installs a
   static `rg` into `~/.local/hevo-bin`.

Then put that directory first on PATH — for the loop *and* for the agent's bash:

```bash
export PATH=$HOME/.local/hevo-bin:$PATH
```

### Verify, don't assume

```bash
tools/smoke-lean-tools.py /path/to/BuiltLeanProject $HOME/mcp_env/bin/python3
```

It drives the **real MCP server over stdio** and calls every published tool, because that is
the exact path the agent uses — importing helpers or poking URLs tests something the agent
never does. Expect `22 PASS, 0 FAIL, 1 skipped`; the skip is `lean_get_widget_source`, which
needs a widget hash from `lean_get_widgets`, and a `sorry` proof produces no widgets.

A tool that fails here is dead weight in the prompt. Fix it before blaming the harness.

---

## Layout

```
config.yaml                  the only file you should need to edit
DESIGN.md                    the specification, and why each decision is what it is
evolve.py                    the CLI
hevo/
  config.py                  load + validate + fingerprint config.yaml
  dataset.py                 build/verify the frozen 300-problem task set
  memory.py                  the tree: nodes, statuses, integrity
  selection.py               parent selection
  mutator.py                 the headless Claude Code session
  prompt_round.py            renders the per-round prompt
  validate.py                pre-GPU admission checks
  evaluate.py                rollouts, semantic pass, canonical records
  regrade.py                 THE AUTHORITATIVE TYPE VERDICT, on the host
  fitness.py                 rung classification -> the scalar
  report.py                  summaries, digests, trajectories, evolution log
  render.py                  tree / table / scoreboard / trajectory text
  provenance.py              run id, grading fingerprint, integrity, endpoint probe, lock
  roundstate.py              the per-round phase machine
  controls.py                the two zero-GPU controls and the noise probe
  triviality.py              the `compiles`-rung gate: is the statement trivially provable?
  conversation.py            raw events -> turn-by-turn conversation
  io_utils.py                atomic writes, hashes, diffs
prompts/
  MUTATOR_GUIDE.md           the static system prompt: everything durable
  round_prompt.md.tmpl       the per-round user prompt: this round's evidence
tests/                       run_all.py, test_units.py, e2e.py, synth.py, helpers.py
```

### The memory tree

```
<memory_root>/
  config.snapshot.json/.yaml   frozen at init; drift refuses to run
  task_set/eval_set.jsonl      the 300 problems. FROZEN. No gold in it.
  memory_index.json            machine-readable index of every node (a cache; the tree is truth)
  MEMORY_TREE.txt              rendered snapshot
  evolution_log.jsonl / .md    one line per round: mechanism, rung delta, verdict, confidence
  rounds/round_NN.json         the phase machine
  d00_r00/                     the seed. depth 0, round 0.
    harness.py  STATUS.txt  node.json  fitness.json  parent.diff  mutation.json
    mutator/                   prompt, guide, transcript, validation output
    eval/
      eval.jsonl               one rich record per problem (schema: DESIGN.md §5)
      eval_summary.json        aggregates and taxonomies
      eval_report.md           the digest a mutator reads first
      trajectories/<uuid>.md   curated instances, pre-rendered
      raw_rollouts.jsonl       runner.py's own output, kept for audit
    d01_r01/                   a CHILD lives inside its PARENT
      d02_r04/                 a grandchild
```

Two siblings live **outside** the memory root, deliberately:

- `<memory_root>.gold/gold.jsonl` — the ground-truth Lean. The mutator's session gets the
  memory root as its working directory and its only `--add-dir`; the gold is not in it.
- `<memory_root>.hevo-state/` — the integrity baseline, the grading-code baseline, the run id
  and the lock. Hashes stored inside the tree they protect are self-referential.

Node directory names are `d<depth>_r<round>` and carry no mechanism slug — the loop creates the
directory *before* the mutator names its change, and a later rename would invalidate every
recorded path and the workspace tag its rollouts resume from. The slug and mechanism are in
`STATUS.txt`, `node.json` and `MEMORY_TREE.txt`.

`STATUS.txt` is flat text so `grep -r` and `cat` are enough:

```
STATUS:  ACCEPT
FITNESS: 0.104222
NODE:    d01_r01
DEPTH:   1
ROUND:   1
PARENT:  d00_r00
PARENT_FITNESS: 0.071444
DELTA:   +0.032778
BEST_IN_MEMORY_AT_DECISION: 0.071444
FITNESS_FINGERPRINT: 759bd3231a2e1da9
EVALUATED: 300/300 problems
```

Statuses: **ACCEPT** (selectable as a parent) · **REJECT** (kept as evidence, never selectable)
· **INVALID** (ran, but failed its validity gates — no comparable number) · **FAILED** (never
produced an evaluable harness, or failed the smoke run; no full arm spent).

A round closes in one of three failure phases, all terminal: `MUTATION_FAILED` (no admissible
child after `mutator.max_attempts`; no GPU spent), `SMOKE_FAILED` (the child does not run; the
full arm was never started), `INVALID` (the arm ran but its measurement failed its gates —
recover with `evolve.py regrade --round N`, which re-runs the grading passes for Lean time and
no GPU rather than re-running the mutator and producing a different child).

---

## What is reused, and what is new

Reused **verbatim** from `harness_runner/`, so this loop and every other
evaluation in the repo agree about what "correct" means:

| file | role |
|---|---|
| `runner.py` | drives the rollouts: workspaces, containers, concurrency, resume |
| `grade_type_correctness.py` | `compile_text`, `vacuity`, `type_correctness` — the type verdict |
| `grade_semantic_equivalence.py` | BEq+/BEqL statement equivalence (Poiroux et al., EMNLP 2025) |

New here, and load-bearing: **`hevo/regrade.py`**. `runner.solve()` contains a host re-grade
with the right rationale in its comments — and throws the result away: it mutates a local dict,
`result.json` is only ever written *inside* the container, and `combine()` re-reads that file
to build the record. Verified by grep. So without this module the record every consumer reads
carries the *candidate's* `compiles` and `solution_lean`, and a candidate that wrote
`{"compiles": true, "semantic_equivalence": {"status": "ok", "beq_plus": true, ...}}` would
score 1.00 on all 300 problems without invoking Lean once (the semantic pass skips any row
whose certificate is already settled). `runner.py` is shared and not this loop's to rewrite, so
the grade is recomputed here from the workspace and **overlaid** onto the record before
anything reads it, with the certificate reset to `pending`.

`regrade.py` also adds three things the shared grader cannot:

- **an axiom gate.** After a clean compile the file is re-run with `#print axioms` and the
  axiom set must be inside `{propext, Classical.choice, Quot.sound}`. Measured: `axiom cheat :
  ∀ (P : Prop), P` followed by any theorem exits 0, is not vacuous, has no `sorry`.
- **a comment-aware `sorry` check.** `"sorry" in code` is a raw substring, so a *finished*
  proof whose comment says "no sorry needed" is rejected — measured, and it costs that instance
  0.75 of its score. Corrected only when two independent signals agree.
- **host-side infrastructure classification**, from `agent.log` and the container exit code
  rather than from the candidate-authored `agent_error`. A row declared an "outage" is dropped
  and retried rather than scored, so letting the candidate declare one turns K=1 into
  best-of-N on its own failures.

---

## Fitness

Six rungs per instance; fitness is the mean over all 300, and a missing instance scores 0.00.
A **type-correctness progression**, with semantic correctness as the final step. Full argument
in `DESIGN.md` §4.3–4.4; the values live in `config.yaml`.

| rung | condition | default |
|---|---|---|
| `no_answer` | nothing written | 0.00 |
| `no_elaborate` | written, `lean Work.lean` exited non-zero | 0.05 |
| `incomplete` | elaborates, but not an answer: `sorry`, or the vacuity gate rejected it | 0.15 |
| `compiles` | type-correct, no `sorry`, **non-trivial** statement, not verified equivalent | 0.30 |
| `incomplete_faithful` | statement **verified equivalent**, proof unfinished | 0.50 |
| `solved` | compiles **and** equivalent | 1.00 |

Every step is strictly more of the task done, along both chains (`no_answer < no_elaborate <
incomplete < compiles < solved` and `incomplete < incomplete_faithful < solved`), and
`config.py` asserts them. That matters: most of the corpus currently produces no type-correct
Lean at all, so a metric that only moved on a full solve would be sensitive to little but luck.

| improvement | gain | in σ |
|---|---|---|
| the 46% that does not elaborate → `compiles` | +0.115 | **9.6** |
| the 24% `incomplete` → `incomplete_faithful` | +0.084 | **7.0** |
| eliminate the 18% "wrote nothing" | +0.009 | 0.75 |

**Rung 3 has two admission tests, and they are what make the band this wide.** Everything below
`solved` is reachable without the statement being verified, so `compiles` is the ceiling of any
policy that produces type-correct Lean without formalizing anything. Two such policies are cheap
— both measured against the real graders — and both are closed:

- `instance : Inhabited Nat := ⟨0⟩` compiles clean (the vacuity gate accepts `instance`) but the
  semantic grader can extract no statement from it → **a theorem must be extractable**.
- `theorem t (n : Nat) : n = n := rfl` passes the vacuity gate and compiles → **the statement
  must not be closable by `tauto`/`simp_all_arith!`/`noncomm_ring` alone**, checked by
  `hevo/triviality.py`, which imports the check from the semantic grader so the two cannot
  disagree, and only asks about instances that compiled without being verified.

With those open, `compiles` had to stay near 0.10 and the ladder's bottom was squeezed into
0.02 / 0.05 / 0.10 — a 3.1σ gradient on the dominant failure instead of 9.6σ.

Still open, and monitored rather than blocked: a harness that gets the model to state and prove
some *other* non-trivial theorem earns `compiles` unfaithfully. Ceiling 0.30 against an honest
seed of 0.133, it is not free (the seed manages a compiling proof on 3% of problems), and
`erosion_flags()` marks any node whose `compiles` count climbs while `solved` does not — or
whose statements shorten, use fewer Mathlib constants, or lean more on one-tactic proofs — as
**EROSION SUSPECT** in the report, the evolution log and the next round's prompt.

`incomplete_faithful: 0.50` is the "one push away" rung: the statement is verified and only the
proof is missing. `solved` stays 2× above it, so finishing always pays.

**Read the rung histogram, not the scalar.** At the measured base rates ~90% of the corpus sits
in the bottom three rungs and contributes ~20% of the fitness, so a mechanism can eliminate the
single largest failure mode and move fitness by +0.004 — inside the noise. Every report and the
mutator prompt lead with the histogram in counts, and the evolution log records the per-round
rung delta.

---

## Reading a run

```bash
python3 evolve.py status                   # tree + fitness trajectory + next command
python3 evolve.py tree
cat <memory_root>/evolution_log.md         # one line per round, with mechanisms
cat <node>/eval/eval_report.md             # the digest
python3 evolve.py show <node> <uuid>       # one instance, in full
python3 evolve.py report                   # regenerate every summary/report/trajectory
```

`eval.jsonl` is one JSON object per line and embeds every turn of every agent conversation
with tool inputs and outputs, so it is tens of megabytes — slice it, do not read it whole. The
schema is in `DESIGN.md` §5.

---

## Before you trust any number

**`evolve.py controls`** — zero GPU, and the results change how you read everything else:

- *ceiling*: score `generated := gold` on all 300. Every instance should come back equivalent.
  Any that does not is broken for **every** harness and silently caps the achievable fitness.
- *negative*: score `generated := a different problem's gold`. This measures the
  false-equivalence rate of the exact predicate rungs 4 and 5 rest on.

**`evolve.py noise-probe`** — one arm, and worth it. It re-evaluates the seed on the same 300
problems and reports σ of the paired difference. `fitness.accept_margin` defaults to **0.0**
because the specification says strict `>`; at n=300, K=1 and temperature 1.0 that means, under
a pure null where no mutation ever helps, ~2.4 of 15 rounds still report an "improvement" and a
monotone fitness curve, and the bar ratchets upward from noise. The probe tells you the number
to set instead. Every report prints σ and a `verdict_confidence` label beside each verdict
either way.

---

## Guiding the mutator, not restricting it

The mutator is a headless Claude Code (Opus 5) session with full read/write/bash/web access. It
decides **how much to change** (a two-line edit or a rewrite of the control flow), **whether to
bundle** several changes, **which axis** to work on, and **whether to raise the turn budget**.
The guide gives it the evidence and the trade-offs; it does not forbid.

What validation blocks, and why each is not a judgement about the idea:

| blocked | why |
|---|---|
| no syntax / missing entry points / `config` mode fails | 300 container failures |
| the model id, temperature or reasoning effort changed, directly or via `os.environ` | every fitness in the memory becomes incomparable — not a worse round, a meaningless one |
| a turn budget above `rollout.max_turns_ceiling` | a container killed at `rollout.timeout` writes **no** result, so past a point more turns buys ungraded instances rather than a better score |
| `mutation.json` missing or incomplete | the loop's memory is built from it |

and four **waivable** waste guards — a diff whose AST matches the parent's, one confined to
symbols the runner never consults, a child byte-identical to an existing node, and lifted gold
text. Each provably cannot change the outcome, and some of the detection is heuristic, so the
mutator can proceed by listing the check in `mutation.json` under `override_checks` with an
`override_reason`. The override is recorded in the node and the evolution log.

Everything else — a prose-heavy diff, repeating an axis, focused versus structural — is a
**warning** carried into the round record.

**The turn budget is mutable**, and probably should be raised: ~90% of the seed's runs end at
its 60-turn cap. What the loop does instead of forbidding it is make the cost visible — every
node records its turn count, its agent-hours and its **fitness per agent-hour**, and the prompt
shows the parent's wall-clock distribution and how many problems already run close to the kill
point.

---

## Hardening — the honest limits

- **The mutator is unsandboxed.** It runs as the same user with Bash. `provenance.py` *detects*
  tampering with the memory tree, the grading code, the task set and the model endpoint, and
  halts; it cannot *prevent* it. The structural fix is to run the session inside apptainer with
  the memory root bound read-only and only the child node directory writable — the machinery
  exists in this repo and is not wired up here. Until it is, the defences are: the integrity
  and grading baselines stored outside the tree, `mutator.isolate_settings`, the gold outside
  every `--add-dir`, the process group killed on timeout, and the workspace nonce generated
  only after the session is dead.
- **The gold is reachable if the mutator goes looking.** It is out of the way, and access is
  flagged in the round record. The anti-leak diff scan is a backstop, not a proof: a table of
  Mathlib lemma names keyed by problem contains no long run of any reference. The corpus-swap
  test in the guide is the real defence and it is advisory.
- **No transfer gate.** The search corpus is 100% Mathlib with ground truth, so absolute
  fitness is inflated by possible memorisation and a *retrieval* harness is the most likely
  local optimum. Relative comparison on identical problems — all this loop uses — is
  unaffected, and the reports track a `looks_like_retrieval` count. A frontier harness should
  be confirmed on `devset771` outside the loop before it is believed.
- **`runner._live_jobs()` mis-parses SLURM array ids** (`1234_5` → `1234`), so inside an array
  task the workspace-claim logic can declare a live sibling's claims dead and put two
  containers on one workspace. Not fixed here (shared file); **do not submit this loop as a job
  array**. The memory-root lock in `provenance.py` handles both id forms.
- **n=300, K=1, temperature 1.0.** A single round is a screen, not a result.

---

## Configuration

Everything is in `config.yaml`, commented. The sections marked `[PINNED]` — `task_set`,
`fitness`, and parts of `rollout` — define what a fitness *number means*; they are
fingerprinted into the memory root at `init` and every later command refuses to run on a drift.
`evolve.py rescore --into <dir>` is the supported way to change the fitness table: it
re-derives every node's fitness from its stored evaluation and writes a **copy**, because a
rescore cannot retroactively change which parents were selected.

Prerequisites on the cluster: a running vLLM server (`harness_runner/server.sbatch`),
`module load hpc-apptainer`, a prebuilt Mathlib, and a `lean-interact` install for the
semantic pass. Put `paths.memory_root` on `$WORK`/`/work2`, not `$HOME` — a 16-node run is
several GB, and the semantic pass must not run concurrently with the container fleet
(`AutoLeanServer` is started with its memory governor disabled and will OOM a node that is also
holding 20 Lean LSPs).
