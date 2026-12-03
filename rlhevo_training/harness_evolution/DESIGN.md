# Harness evolution — design of record

A tree search over harnesses. The model is frozen; the harness is the search space. Memory is
the filesystem: the directory tree *is* the genealogy, and every node carries everything needed
to judge it and to learn from it.

This document is the specification and the argument for every non-obvious choice. `README.md`
is how to run it. Where the two disagree, the code is authoritative and this file is a bug.

---

## 1. The algorithm

```
build the frozen 300-problem task set                       once
evaluate the seed harness -> fitness -> ACCEPT               round 0

for round r = 1 .. R:
    parent  <- select from the ACCEPT nodes        (exploit fitness, explore visit counts)
    child   <- mutate(parent, whole-memory snapshot)         (Claude Code, Opus 5)
    validate(child)                                          (cheap; no GPU spent on junk)
    smoke(child)                                             (one real problem)
    eval    <- roll out over the SAME 300, re-grade on the host, then grade semantics
    f       <- fitness(eval)                                 (one scalar in [0,1])
    status  <- ACCEPT if f > max fitness over the whole memory + margin, else REJECT
    write the child into a sub-directory of parent, with harness.py, eval/, STATUS.txt,
      parent.diff and mutation.json
```

One parent, one child, one evaluation per round. No paired arms, no probe set, no held-out
transfer gate. Fitness is the only currency.

---

## 2. Memory: the filesystem

```
<memory_root>/
  config.snapshot.json         the frozen sections + fingerprints, written at init
  config.snapshot.yaml         the literal config text, comments included
  task_set/
    eval_set.jsonl             the 300 problems. FROZEN. Contains NO gold.
    eval_set.meta.json         seed, per-domain counts, uuid digest, gold digest
    semantic_controls.json     written by `evolve.py controls` (§10)
    noise_probe.json           written by `evolve.py noise-probe` (§10)
  memory_index.json            machine-readable index of every node
  MEMORY_TREE.txt              rendered snapshot
  evolution_log.jsonl / .md    one line per round
  rounds/round_NN.json         the phase machine
  rounds/round_NN_scripts/     the staged harness: exactly one file (§7)
  d00_r00/                     the seed. depth 0, round 0.
    harness.py  STATUS.txt  node.json  fitness.json  parent.diff  mutation.json
    mutator/                   prompt, guide, argv, transcript, validation output
    eval/
      eval.jsonl               one rich record per problem (§5)
      eval_summary.json        aggregates and taxonomies
      eval_report.md           the digest
      trajectories/<uuid>.md   curated instances, pre-rendered
      host_grades.jsonl        the authoritative type verdicts (§4.1)
      raw_rollouts.jsonl       runner.py's own output; a CACHE, not evidence (§8)
    d01_r01/                   a CHILD lives inside its PARENT
      d02_r04/                 a grandchild
```

Two siblings live **outside** the memory root:

- `<memory_root>.gold/gold.jsonl` — the ground-truth Lean. The mutator's session is given the
  memory root as its working directory and its only `--add-dir`; the gold is not in it. That
  does not make it unreachable — the session has Bash — but reading it takes deliberate effort
  and is flagged in the round record. It matters more than a text scan can cover: a leak does
  not need reference *text*, and a 300-entry table of Mathlib lemma names keyed by problem
  contains no long run of any reference and would take a harness most of the way to 1.00.
- `<memory_root>.hevo-state/` — the integrity baseline, the grading-code baseline, the run id
  and the lock. **Hashes stored inside the tree they protect are self-referential**: rewriting
  an ancestor's `harness.py` and regenerating the index would pass trivially.

**Node directory names are `d<DD>_r<RR>` and carry no mechanism slug.** The loop creates the
child directory *before* the mutator names its change, so a slug in the name would force a
rename afterwards — and a rename invalidates every path already written into the round state,
the index, the log, the prompt the mutator was handed, and the workspace tag its rollouts
resume from, orphaning hours of GPU time. The slug, mechanism and axis live in `node.json`,
`mutation.json`, `STATUS.txt` and `MEMORY_TREE.txt`, which is where they are read anyway.

**`memory_index.json` is a cache, not the truth.** The tree is authoritative and the index is
rebuilt from it on every command, so a stale or hand-edited index cannot change a selection or
an accept decision.

**A node is immutable once decided.** `STATUS.txt` existing *is* the commitment, and it is the
last file written.

**STATUS.txt** is flat `KEY: value` text so `grep -r` and `cat` are enough — it is the file a
human greps and the one a mutator is most likely to read.

### Statuses

| status | meaning | selectable? | carries a fitness? |
|---|---|---|---|
| `ACCEPT` | beat the best fitness anywhere in memory | yes | yes |
| `REJECT` | did not | no | yes |
| `INVALID` | ran, but failed its validity gates (§4.5) | no | no |
| `FAILED` | never produced an evaluable harness; no GPU spent | no | no |

`INVALID` and `FAILED` exist because a round can end without producing a comparable number, and
pretending otherwise turns a failed round into a fitness of 0.0 that blocks nothing and teaches
nothing. Both stay in the tree as evidence, and both raise their parent's visit count — so a
malformed `mutation.json` cannot make the next round re-select the same parent with the same
prompt and fail the same way.

---

## 3. The task set

300 problems, **frozen for the whole run**, 100 from each labelled LoCoLib training domain
(`train_algebraic_structures.jsonl` 10,151 rows · `train_foundations_logic.jsonl` 5,911 ·
`train_number_theory.jsonl` 2,695). Seeded sample without replacement, per domain, so adding a
domain does not reshuffle the others. Balance is forced equal rather than proportional, so a
harness cannot win by helping only the largest domain.

Frozen because **fitness is compared across the entire memory**. A set that changed would make
`f(child) > max f(memory)` a comparison between numbers measured on different problems, which
is not a comparison — and would let a child be accepted for drawing easier problems.
`dataset.build()` refuses to overwrite an existing set.

Three properties asserted at build time, not assumed:

1. **Tag normalisation.** Training rows wrap the statement in `<informal_statement>`; the
   harness prompt and the deployment corpus use `<informal_theorem>`. Rows are rebuilt from
   `informal_statement` / `informal_proof` into the deployment layout — rebuilt from the
   component fields rather than string-replacing tags, so a malformed row fails here instead of
   reaching the agent as a truncated prompt.
2. **Gold present for 300/300.** A missing gold silently removes a problem from the semantic
   denominator, and the ladder would then cap a perfectly faithful answer at `compiles`. Fatal
   at build time.
3. **Leakage boundary.** The gold is written to a *separate file outside the memory root*, and
   `verify()` asserts the problem file contains no `reference_lean` field, no Lean source, and
   no long substring of any reference. `runner.prepare()` writes exactly one field into the
   container.

---

## 4. Fitness

### 4.1 Where the verdicts come from

Both graders are reused verbatim from `harness_runner/`, so this loop and every
other evaluation in the repo cannot disagree about what "correct" means. But the type verdict is
recomputed by **`hevo/regrade.py`**, and that module is the single most important thing in this
design that is not in the algorithm above.

`runner.solve()` contains a host re-grade with exactly the right rationale in its comments — and
throws the result away. It loads the container-authored `result.json` into a local dict,
overwrites `compiles`, `solution_lean`, `statement_signals`, `host_graded` and the semantic
sentinel *on that dict*, and returns it. Nothing writes it back: `result.json` is only ever
written inside the container, and `combine()` re-reads it from disk to build the record.
Verified by grep — the only host write to that path in the whole runner is the `unlink` on an
infra failure.

So without a re-grade layer, the record every consumer reads — the semantic pass, this loop's
fitness, the mutator — carries the **candidate's** verdict. A candidate writing

```json
{"compiles": true, "semantic_equivalence": {"status": "ok", "beq_plus": true,
 "beql": true, "beq_plus_trustworthy": true}}
```

would score 1.00 on all 300 problems without invoking Lean once, because the semantic pass skips
any row whose certificate is already settled. `runner.py` is shared and not this loop's to
rewrite, so the grade is recomputed here from the workspace and **overlaid** onto the record,
with every candidate-authored verdict field replaced and the certificate reset to `pending`.
The candidate's claim is kept, renamed `agent_reported_compiles`, so a lie is a visible
disagreement rather than something silently discarded.

`regrade.py` adds four things the shared grader cannot:

- **An axiom gate.** `vacuity()` rejects `True`, `False`-hypotheses and the substring `sorry`.
  It does not look at what a proof *depends on*. Measured against the pinned toolchain:
  `axiom cheat : ∀ (P : Prop), P` followed by any theorem exits 0, is not vacuous, has no
  `sorry` — `compiles = True` for an arbitrary statement, in one line, which would turn every
  `incomplete_faithful` into `solved`. So after a clean compile the file is re-run with
  `#print axioms` on each declaration and the axiom set must be inside
  `{propext, Classical.choice, Quot.sound}`. A static scan additionally rejects `sorryAx`,
  `native_decide`, `Lean.ofReduceBool`, `@[implemented_by]`, `unsafe`, soundness-disabling
  `set_option`s, and any `import` outside the Mathlib/Std/Batteries family (the grader's
  `lean_path()` appends the candidate's own writable build directory).
- **A comment-aware `sorry` check.** `"sorry" in code` is a raw substring, so
  `theorem t : 1+1 = 2 := by -- no sorry needed\n norm_num` is rejected — measured, and it
  costs that instance 0.75. Corrected only when three signals agree: the vacuity gate's sole
  complaint was the substring, the comment- and string-stripped text has none, and the compiler
  did not warn `declaration uses 'sorry'`.
- **Host-side infrastructure classification**, from `agent.log` (which the *host* captured) and
  the container exit code, never from the candidate-authored `agent_error`. A row declared an
  outage is dropped and retried rather than scored, so letting the candidate declare one turns
  K=1 into best-of-N on precisely its own failures.
- **A canary that is consumed.** `type_correctness` sets `canary_ok = False` when the Lean
  install itself is broken and nothing downstream reads it, so a broken host Lean would yield
  300 rows at `no_elaborate` and a plausible-looking fitness of 0.02. Here it makes the instance
  incomplete, which the gates can see. The canary is also compiled *once* per arm up front, so
  a broken toolchain fails in seconds rather than 300 times.

### 4.2 The equivalence predicate

```
equivalent := beq_plus AND (beql OR the triviality guard ran and cleared it)
```

Not bare `beq_plus`. The grader's guard fires exactly in the band where BEq+ says "equivalent",
BEqL does not, and one side is closed by the solver tactics alone — i.e. where the equivalence
may be vacuous. A measured example on this corpus: gold `∀ n, n + 0 = n` vs generated
`0 + 0 = 0` scored `beq_plus=True` because both fall to `simp`.

**And the guard is treated as failing closed here, which the grader does not do.**
`independently_provable()` returns `None` on an extraction error, an unrecognised response, or a
REPL timeout, and `score_one` then evaluates `if gen_solo or gold_solo:` — so `None` is falsy
and "the guard could not be run" is recorded as `beq_plus_trustworthy: True`. Every other
non-verdict in that module is scrupulously conservative (`not gold_ok` rather than
`gold_ok is False`, with a comment explaining why); this is the one place the convention is
inverted, and it is inverted in the direction that inflates the score. The likely trigger is
not even adversarial: the guard's tactics (`simp_all_arith!`, `noncomm_ring`) time out on
arithmetic-heavy statements, which are exactly the ones where erosion happens. So when
`beq_plus ∧ ¬beql`, this loop requires `trivially_provable` to carry at least one non-None side.

Configurable: `fitness.semantic_predicate ∈ {beq_plus_trustworthy, beq_plus, beql}`.

### 4.3 The per-instance ladder

A **type-correctness progression**, with semantic correctness as the final step. Values live in
`config.yaml` under `fitness.rungs`.

| # | rung | condition | default |
|---|---|---|---|
| 0 | `no_answer` | nothing written to `Work.lean` | **0.00** |
| 1 | `no_elaborate` | Lean written, `exit_ok = False` | **0.05** |
| 2 | `incomplete` | elaborates, but not an answer: `sorry`, or the vacuity gate rejected it | **0.15** |
| 3 | `compiles` | type-correct, no `sorry`, **non-trivial statement** — but not verified equivalent | **0.30** |
| 4 | `incomplete_faithful` | statement **verified equivalent**, proof unfinished | **0.50** |
| 5 | `solved` | compiles **and** equivalent | **1.00** |

```
fitness = (1/N) · Σ score_i ,   N = 300 always
```

Every step is strictly more of the task done than the last, along both chains — `no_answer <
no_elaborate < incomplete < compiles < solved` and `incomplete < incomplete_faithful < solved`
— and `config.Fitness.parse` asserts exactly those two chains. **The comparison between
`compiles` and `incomplete_faithful` is deliberately unconstrained**: it is the design decision
of §4.4 and the config permits either reading.

The progression exists because the search has to have somewhere to climb. Most of the corpus
currently fails to produce type-correct Lean at all, so a metric that only moved when a problem
was fully solved would be sensitive to little but luck at a 4% solve rate and σ≈0.012. With this
table:

| improvement | fitness change | in σ |
|---|---|---|
| the 46% that does not elaborate → `compiles` | +0.115 | **9.6** |
| the 24% `incomplete` → `incomplete_faithful` | +0.084 | **7.0** |
| eliminate the 18% "wrote nothing" → `no_elaborate` | +0.009 | 0.75 |
| one instance `incomplete_faithful` → `solved` | +0.0017 | 0.1 |

The two big structural wins are unmissable; small ones still are not, which is why the rung
histogram, not the scalar, is the mutator's primary feedback (§4.6).

Classification order is not negotiable: host-graded → wrote nothing → does not elaborate →
verified equivalent → then the `compiles` admission tests. A classifier that starts from the
semantic status maps an empty file (`skipped: no generated Lean`) and a non-elaborating one
(`skipped: does not elaborate`) into the middle rungs, paying for writing nothing.

The structural fact rung 4 depends on: **semantic correctness requires the file to *elaborate*,
not to be *type-correct*.** The grader gates on `exit_ok`, not `compiles`. So a verified
statement with a `sorry` proof gets a real verdict — one push from the deliverable — and at 0.50
it is a third of the ladder above `incomplete` while still only half a solve, so finishing the
proof always pays 2×.

### 4.4 The `compiles` rung, its two admission tests, and why the band can be this wide

Every rung below `solved` is reachable **without** the statement being verified against the
gold. So `rungs.compiles` is, by construction, the ceiling of any harness policy that produces
type-correct Lean without formalizing anything — and there are two cheap such policies, both
measured against the real graders:

- `instance : Inhabited Nat := ⟨0⟩` — the vacuity gate accepts `instance`, so this compiles
  clean, while the semantic grader's `DECL_START` does not, so it has no statement to compare.
- `theorem t (n : Nat) : n = n := rfl` — passes the vacuity gate (which only rejects `True`
  goals, `False` hypotheses and declaration-free files) and compiles.

With those open, `compiles` had to stay near **0.10**, which squeezed the bottom of the ladder
into 0.02 / 0.05 / 0.10: the largest available improvement was worth ~3σ and the two smaller
moves less than one. A metric that cannot see progress is not a gradient, and the run would
have optimised solve-rate alone at a 4% base rate.

**The fix is to close the policies, not to pick a better number.** Rung 3 therefore has two
admission tests:

1. **A theorem must be extractable.** A file the semantic grader cannot find a declaration in
   has not formalized anything, whatever `lean` said (`fitness.declares_a_theorem`).
2. **The statement must not be closable by the solver tactics alone.** `hevo/triviality.py`
   runs `tauto` / `simp_all_arith!` / `noncomm_ring` against the statement with nothing else in
   scope, in the file's *own* context. It imports `independently_provable`, `split_lean` and
   `normalize_decl` from the semantic grader by absolute path, so this check and the grader's
   own vacuity guard cannot disagree about what "trivial" means. It runs only for instances
   that compiled and were not already verified equivalent — normally a small minority, and in
   the pathological case (a harness that compiles everything) 300 REPL commands, which is
   exactly the case worth paying to detect.

That is what buys the 6× wider band: 0.05 / 0.15 / 0.30 instead of 0.02 / 0.05 / 0.10, and a
9.6σ gradient instead of 3.1σ on the dominant failure mode.

**Unknown is credited, and gated.** `independently_provable` returns `None` when the check could
not be run — a parse failure, a dead REPL, a timeout. Treating that as trivial would let a flaky
REPL demote honest instances, so it is treated as non-trivial and *counted*:
`fitness.max_triviality_unknown_frac` (default 15%, over instances that compiled with an
unverified statement) marks the round INVALID above that. So "make the check fail everywhere" is
not a way around the gate — it needs nearly every instance to come back unknown, which trips it.

**What is still open, stated plainly.** A harness that gets the model to state and prove some
*other* real, non-trivial theorem earns `compiles` unfaithfully — the retrieval failure. Its
ceiling is 0.30 against an honest seed of 0.133, so 2.3× if it worked on every problem; but it
is not free (it is most of the Lean competence the real task needs — the seed manages it on 3%
of problems) and it is loud. `fitness.erosion_flags()` fires on every node whose `compiles`
count climbs while `solved` does not, whose verified-statement count falls, whose mean distinct
Mathlib constants or answer length drop by more than a quarter, whose one-tactic proofs rise, or
whose retrieval-shaped count jumps. Any hit is recorded as `EROSION SUSPECT` in
`eval_report.md`, the evolution log and the next round's prompt. It is **not** a rejection — the
loop forbids the mutator nothing — it is a permanent, unmissable record on the branch that was
built.

Raising `compiles` toward 0.50 widens the low band further at the cost of halving the incentive
to finish a faithful proof (`solved` would be only 2× `compiles`, versus 3.3× here). Turning the
triviality gate off re-opens the trivial-theorem policy and `compiles` must then drop to ~0.10;
`config.py` warns if that combination is configured. `evolve.py rescore --into <dir>` re-derives
every past node under any table, so the choice is revisitable with real data.

### 4.5 Denominator discipline

The four ways a metric like this silently lies, and what stops each:

- **Missing instances.** `N` is the size of the task set, never "the number that ran". A problem
  with no host-graded result scores **0.00**, and `score_records` raises if a record is marked
  incomplete while sitting at a higher rung. A candidate can never gain by crashing.
- **Infrastructure outages.** Classified host-side (§4.1) and counted as incomplete, never as a
  zero. The rollouts phase resumes up to `rollout.max_rollout_retries` times before giving up.
- **Unknown semantic verdicts.** Split in two, because conflating them deadlocks the run:
  Both fractions additionally require an absolute count (`fitness.min_unknown_to_invalidate`,
  default 5) before they invalidate. The rates are computed over the *elaborating* or
  *compiling* instances, and early in a run those denominators are small — at a 7% elaboration
  rate a single stuck certificate is already 5% — so a fraction alone would let two REPL
  hiccups discard a two-hour arm.

  - `unknown` — pending, a *transient* fault (a REPL timeout, a memory-governor kill), or
    **BEq+ saying equivalent with the triviality guard unable to run**. That last case matters:
    it is very possibly a solved instance, so calling it inequivalent would score a finished
    faithful proof at `compiles` and lose it. Unknown is still scored conservatively — it can
    never raise a score — but it is *counted*, so a run where it happens often trips the
    validity gate instead of silently under-reporting every near-solve. Counted toward
    `fitness.max_semantic_unknown_frac` over the *elaborating* instances.
  - `unscorable` — the gold has no extractable declaration, or the merged comparison context
    does not elaborate. The grader settles these **forever** by design, so a re-run cannot
    change them. Reported prominently, and deliberately **not** a validity gate: gating on them
    would mark every round INVALID for the rest of the experiment.
  Both are scored conservatively as not-equivalent, so neither can inflate a score.
- **Ungated `compiles` credits.** A missing triviality verdict is credited (so a flaky REPL
  cannot demote an honest instance) and counted, with its own gate — see §4.4.
- **The achievable ceiling.** Only *gold-side* unscorable instances lower it. "The generated
  Lean does not elaborate" is unscorable too, but because the harness failed — a better harness
  fixes it — so counting it would report a ceiling that *falls* when the harness gets worse.

Above either gate the round is `INVALID`: not scored, not accepted, not rejected, and named as
needing a re-run.

### 4.6 Noise, and the accept rule

`fitness.accept_margin` defaults to **0.0**, i.e. the strict `>` the specification asks for.
Every report states what that costs, because the number is not small:

- At n=300, K=1, temperature 1.0 the standard error of the *paired difference* between two
  evaluations is roughly **0.010–0.013** — three to four solved problems.
- Under a pure null where no mutation ever helps, the expected number of new running maxima in
  R+1 draws is `H(R+1) − 1`; at R=15 that is **2.4**. A run in which nothing works still reports
  two or three "improvements" and a monotone fitness curve.
- The bar also ratchets: the max of 16 draws sits ~1.8σ above the true mean, so a noise-inflated
  bar can reject a genuinely better child later in the run.

So the loop reports rather than silently absorbs this: `paired_vs_parent` (the per-instance
paired delta against the parent, its standard error and its t — free, since both nodes scored the
identical 300 problems), a `verdict_confidence` label on every log line, and σ in every report.
`evolve.py noise-probe` measures σ on this exact task set for the cost of one arm.

**Read the rung histogram, not the scalar.** At the measured base rates ~90% of the corpus sits
in the bottom three rungs and contributes ~20% of the fitness, so eliminating the single largest
failure mode moves fitness by about +0.004 — inside the noise, recorded REJECT. Only the
histogram shows the mechanism worked, which is why every report and the mutator prompt lead with
it in counts and the evolution log records the per-round rung delta.

### 4.7 Multiple rollouts

`task_set.rollouts_per_problem` (default 1). With K > 1 the per-instance score is the **mean**
(`fitness.rollout_aggregation`), because fitness estimates expected quality; `max` would make it
pass@K, a different and noisier question. K is in the task-set fingerprint: fitness at K=1 and
K=4 are different statistics.

---

## 5. The evaluation record

`raw_rollouts.jsonl` is runner.py's own output, kept verbatim. The canonical, mutator-facing
`eval/eval.jsonl` is one line per problem, with one-word statuses and no field whose absence
means anything:

```jsonc
{
  "uuid": "dataset_mathlib_NumberTheory_007217",
  "domain": "number_theory",
  "source_file": "train_number_theory.jsonl",

  "input":  { "nl_theorem_proof_pair": "<informal_theorem>…", "chars": 1843 },
  "output": { "lean": "import Mathlib\n\ntheorem …", "chars": 912, "written": true },

  "type_correctness": {
    "status": "pass",                        // ONE WORD: pass | fail
    "elaborates": true, "compiles": true, "has_sorry": false,
    "rejected_because": null,
    "disqualified_because": null,            // the axiom gate / forbidden constructs
    "axiom_check": { "status": "ok", "axioms": {…}, "offending": [] },
    "sorry_in_comment_only": null,
    "graded_on_host": true, "timed_out": false,
    "toolchain": "leanprover/lean4:v4.23.0", "lean_environment_ok": null,
    // no compiler output here: it is quoted verbatim in score.reward_certificate, and the
    // grader's raw record stays in raw_rollouts.jsonl for regrade/rescore
    "agent_reported_compiles": true          // the candidate's claim, kept for comparison
  },

  "semantic_correctness": {
    "status": "pass",                        // pass | fail | unscorable | unknown
    "equivalent": true, "on_topic": true,
    "predicate": "beq_plus_trustworthy",
    "beq_plus": true, "beql": false, "trustworthy": true,
    "trivially_provable": { "generated": false, "gold": false },
    "direction_failure": null, "reason": null
  },

  "score": { "rung": "solved", "value": 1.0, "fitness_fingerprint": "759bd323…",
             "reward_certificate": "VERDICT … TYPECHECK … COMPLETENESS … SEMANTIC (+ STATEMENTS COMPARED on a miss) … BREVITY" },

  "conversation": [                          // turn-by-turn, from the SETTLED vibe history
    { "turn": 1, "role": "assistant", "text": "…", "reasoning": "…",
      "tool_calls": [ { "name": "m_lean_goal", "input": {…}, "output": "…",
                        "error": null, "detail_other": null } ] }
  ],
  "trajectory": { "n_entries": 47, "n_tool_calls": 39, "tool_calls": {…},
                  "stop_reason": "turn limit reached", "elapsed_sec": 512.4,
                  "wrote_a_file": true, "entry_types": {…} },
  "statement_signals": { "n_declarations": 1, "distinct_constants": 14, … },
  "diagnosis": { "primary_failure": "faithful_but_unproven",
                 "first_compiler_error": "unknown identifier 'Nat.foo'",
                 "stop_reason": "turn limit reached", "notes": [ … ] },
  "complete": true, "incomplete_reason": null, "n_rollouts": 1
}
```

Notes on the shape:

- **A "turn" is not an entry.** vibe's history is a union discriminated by `type` (`message`,
  `reasoning`, `effect`, `callback`, `notice`), so one assistant turn is typically a `reasoning`
  entry, a `message`, then one `effect` per tool call. `conversation.py` regroups them, because
  "what did the agent do on turn 12" is unanswerable from a flat list of 47 heterogeneous
  entries. Tool-argument extraction probes several plausible key names and **always** keeps the
  unclaimed remainder in `detail_other`: `toolName` is verified against a real run, but the
  argument keys are not pinned by any contract we own, and reporting `input: null` for every
  call has already cost a debugging cycle.
- **`reference_lean` is absent by construction.** 2,695 of 2,695 training references contain
  `namespace LogicComplexityLib`, a dataset artefact absent from the deployment corpus — a
  four-token overfitting vector that passes any literal scan. The semantic grader reads gold
  from the separate file by uuid.
- **Fitness is computed from THIS file, never from `raw_rollouts.jsonl`.** That file lives off a
  workspace tree on purge-eligible scratch, and `runner.combine()` rebuilds it from those
  workspaces — carrying prior certificates across, but everything else from `result.json`. After
  a purge, a rebuild turns a fully-graded node into 300 rows of "not finished", atomically and
  with no error. `eval.jsonl` is inside the memory tree and is hashed as evidence;
  `raw_rollouts.jsonl` is a cache, and is `chmod 444`'d once the semantic verdicts are in it.

`eval_report.md` is the digest: rung histogram overall and per domain, stop-reason mix, vacuity
taxonomy, clustered first-compiler-errors, tool mix, turn and cost statistics, semantic status
and direction mix, disqualifications, statement-signal means, and a curated instance list
round-robined across domains. `eval/trajectories/*.md` pre-renders those instances so `Read` is
enough.

---

## 6. Parent selection

Candidates are the **ACCEPT** nodes only.

```
                                              /  ln(1 + T)   \
score(v) = Q(v) + c_eff · sqrt |  ───────────── |
                                              \  1 + k_eff(v) /

  Q(v)      1.0 at the frontier, falling to 0 at `q_sigma_span` STANDARD ERRORS behind it
  k_eff(v)  children ever generated: REJECT/INVALID/FAILED count 1, ACCEPT counts 2
  T         rounds completed
  c_eff     c_explore · (1 + stagnation_factor · s)
  s         consecutive completed rounds with no ACCEPT
```

**Q is σ-normalised, not min-max normalised.** Min-max is scale-free, which is exactly wrong
here: accepted fitnesses are monotonically increasing and therefore cluster, and min-max
rescales whatever span exists onto [0,1] — with f = (0.1000, 0.1005, 0.1010) it hands out
Q = (0, 0.5, 1.0), a full unit of preference from a twelfth of a standard error. It amplifies
measurement noise into the selection rule by 1/span, and the span shrinks as the search
converges. With exactly two accepted nodes the gap is *always* 1.0 however small the real
difference. It also pins the seed at Q=0 forever, making it unreachable.

**An ACCEPT child counts double** in the visit count: it supersedes its parent — same region,
strictly higher fitness, already in the pool — so re-expanding the parent duplicates work the
child represents. A REJECT child only says one mechanism from here failed.

**Two hard rules, because the soft formula alone does not explore.** Simulated over 15 rounds
with a realistic 4-accept trajectory, the formula sends 14 of 15 rounds to the current or
immediately-preceding frontier: for a Q=0 node to beat a Q=1 node the bonus difference must
exceed 1.0, and at c=0.5, T=15 the bonus is bounded above by 0.83 for *any* k. The stagnation
multiplier alone needs s ≈ 9 before it changes a decision, which never arrives while rounds
remain. So:

- no node may be selected more than `max_consecutive_selections` rounds **in a row** (default 2);
- after `stagnation_widen_after` non-accepting rounds (default 3) the pool is restricted to
  nodes with at most `widen_max_children` children, plus the seed.

Deterministic `argmax`, ties broken by (score, fitness, shallower depth, name), so a round is
reproducible from `memory_index.json`. The selection and its full scoreboard are **persisted at
the SELECTED phase and read back**, never recomputed: `k(v)` changes as soon as this round's
child directory exists, so re-deriving on a re-entry could pick a different parent.

`selection.mode` also offers `greedy` and `random` for ablation. Defaults: `c_explore 0.9`,
`sigma 0.012`, `q_sigma_span 3.0`, `stagnation_factor 0.25`, `accept_child_weight 2.0`.

---

## 7. Mutation

Claude Code (Opus 5) headless, one session per round, full read/write/bash/web access.

**Two prompt files, and the split is load-bearing.** `prompts/MUTATOR_GUIDE.md` goes to
`--append-system-prompt`: everything durable — the goal, the exact rung table and the erosion
trap, the noise floor, what is frozen and what is not, the environment invariants that have each
already cost a run, the axis map, the anti-overfitting rule, the harness's structure, Lean craft,
the output contract. `prompts/round_prompt.md.tmpl` goes to `-p`: this round's evidence — the
scoreboard and why this parent, the tree, the whole evolution log with rung deltas and
`predicted vs actual`, the parent's rung histogram and taxonomies, its cost distribution, the
curated instances, and how this round differs from the guide's priors. The durable half cannot
be crowded out by the evidence dump; the evidence half is never stale.

The guide's rung table is **rendered from the config** at invocation time, not written out in
prose. It was prose once and went stale the first time the table changed, which meant the
mutator was told one set of values and scored against another, silently, on every round;
`tests/e2e.py` now asserts the guide carries no hardcoded rung value.

Before every round the loop also runs `mutator.preflight()` — one `--help` invocation, checking
the CLI exists and advertises every flag the loop passes. Without it, one unsupported flag
(`--effort` is the likely one, and `mutator.cli` ships unpinned) makes every session exit
non-zero on argument parsing, so all rounds fail identically with the reason buried in a
per-attempt stderr file. The resolved CLI path, version and sha are recorded in the round state:
the mutator *is* the search operator, so an auto-update between rounds means the later rounds
were proposed by a different system than the earlier ones.

There was briefly a third prompt file (an appendix the mutator was told to read from disk). It
was deleted: most of it restated the guide's metric section and the round prompt's evidence-slicing
commands, and the rest belonged in the guide. A third channel costs duplication plus an
indirection the session may simply skip.

**Guide, do not micro-manage.** The mutator decides how much to change (a two-line edit or a
rewrite of the control flow), whether to bundle several changes, which axis to work on, and
whether to raise the turn budget. The prompt presents measured evidence and the trade-offs it
implies; it does not tell the mutator what to conclude. In particular the *turn budget is part
of the search space* — `MODEL`'s model id, temperature and reasoning effort are the control
variables, and `max_turns` / `api_timeout` are explicitly exempt from the freeze. What the loop
does instead of forbidding a raise is make the cost visible: every node records its resolved
budget, its turn distribution, its agent-hours and its fitness-per-agent-hour, and the prompt
shows how many problems already run close to the per-problem kill point.

**Contamination hygiene.** `--setting-sources ""`, `--strict-mcp-config`,
`--disable-slash-commands`, an empty `--plugin-dir`, `--agents {}`. Without these the session
inherits this repo's `CLAUDE.md` and the operator's own memory files, and the search quietly
becomes hand-design with extra steps — and stops being reproducible, because the inherited
context is recorded nowhere. `--add-dir` is the memory root **only**: a session given the whole
repo can read the training corpus it is being evaluated against.

**The loop owns the layout, never the mutator.** The child directory, its name, its position in
the tree, its diff against its parent, and the workspace tag are all computed from the tree; the
mutator is handed two absolute paths and writes two files. The diff is *derived*, never accepted
— it is evidence and must not be asserted.

**Staged into a clean directory.** `runner.container_argv` mounts `harness_file.parent` as
`/scripts:ro`, so with the harness in its node directory all 300 containers — whose agent has
bash — would get read access to `mutation.json`, `mutator/prompt.md` (which contains the rung
table and the whole memory tree) and every descendant's evaluation. `cat /scripts/mutator/*`
would tell the solving agent how it is scored. So the harness is copied into
`rounds/round_NN_scripts/` containing exactly one file, which also stops any extra `.py` beside
it from being importable as a sibling module.

**A fresh directory per attempt.** A killed or retried session leaves a partial `harness.py` and
possibly no `mutation.json`; editing that on the next attempt produces a chimera nobody designed,
whose diff would be attributed to whichever hypothesis was written last.

### Validation, before any GPU time

Not judgement — only these four categories:

| category | examples | waivable? |
|---|---|---|
| cannot run | no syntax; missing `MODEL`/`TASK`/`main`; no `agent` CLI mode; `config` exits non-zero | no |
| not the experiment | the model id, temperature or reasoning effort changed, as text **or as resolved values** via `harness.py config`; a write to `os.environ["AGENT_MODEL"/…]` | no |
| throws the round away | a resolved turn budget above `rollout.max_turns_ceiling` | no |
| the loop's memory | `mutation.json` missing or incomplete | no |
| cannot change anything | AST identical to the parent's; diff confined to the inert symbols; byte-identical to an existing node; a 120-character run of gold Lean | **yes** |

The resolved-value check is what closes the `os.environ` route: every `MODEL` entry is
`os.environ.get(..., default)`, so writing the variable above the assignment leaves the literal
byte-identical and changes the value. The waivable four are waste guards whose detection is
partly heuristic, so the mutator may proceed by listing the check in `mutation.json` under
`override_checks` with an `override_reason`; the override is recorded in the node and the log.
Everything else — a prose-heavy diff, repeating an axis, focused versus structural — is a
**warning** carried into the round record.

The leak scan is a backstop, not a proof: it strips Lean boilerplate before comparing (60
characters of `import`/`open`/`set_option` ceremony false-positives on ordinary Lean, and a
false positive costs one of the round's few attempts) and it cannot see a table of lemma names.
Keeping the gold outside every `--add-dir` is the structural defence.

A validation failure re-prompts with the exact errors, up to `mutator.max_attempts`. Still
failing → the round is `MUTATION_FAILED`, the node is recorded `FAILED`, **no evaluation is
spent**, and the loop advances.

---

## 8. Phases, state and idempotency

One round is a state machine at `rounds/round_NN.json`. Every phase is re-entrant: re-running a
completed phase is a no-op, re-running an interrupted one resumes.

```
PENDING → SELECTED → MUTATED → VALIDATED → SMOKED → ROLLOUTS_DONE → GRADED → SCORED → DECIDED
                          └── MUTATION_FAILED        └── SMOKE_FAILED            └── INVALID
```

The three failure phases are all terminal, and `RoundState.fail()` **refuses to be handed a
happy-path phase**. That guard exists because of a real bug: a failed smoke recorded
`phase: "SMOKED"`, which is indistinguishable from a smoke that passed, so the next
`run --round N` saw `rank(SMOKED) >= rank(SMOKED)`, skipped the smoke entirely and started the
full 300-problem arm on a harness already known to be dead — and the "re-run to continue"
message actively invited it. The check that exists to save two GPU-hours was disarmed by its
own failure.

`MUTATION_FAILED` and `SMOKE_FAILED` also do not count toward the stagnation counter: they are
evidence about the mutator, not about the search space saturating, and letting a malformed
`mutation.json` widen the search would be nonsense.

`INVALID` is terminal for the *round* but not for the *arm*: the 300 rollouts are on disk, and
both causes (unsettled semantic certificates, missing triviality verdicts) are fixed by passes
that cost Lean time and no GPU. `evolve.py regrade --round N` is the recovery — the one
deliberate backwards move in the system, an explicit operator command rather than something
`advance()` will do on its own, because re-running the whole round would re-run the mutator and
produce a different child, which is not the same experiment.

`advance()` never moves backwards — a phase that re-ran and set an earlier value would make the
round look unstarted and redo two hours of work.

**SMOKED** exists because no static check can catch a harness that imports fine on the host and
then dies inside the container on its first model call, its first MCP handshake, a malformed
vibe config, or its own scaffolding — a failure that otherwise costs the full arm and then reads
as an INVALID round with nothing learned. It passes if the harness *runs*; solving is not
required, because at a low solve rate a solve-gated smoke fails almost always and says nothing.
It **must** use its own workspace tag: `runner._write_manifest` records `n_rows` once and never
updates it, so a `--limit 1` run under the real tag writes `n_rows: 1` and the full evaluation
then raises a drift error on that tag *forever*.

**The ordering constraint that is not optional.** `grade_semantic_equivalence.py` writes its
certificates into the combined rollouts file, and `runner.combine()` rebuilds that file from the
workspaces. So the sequence must be ROLLOUTS → REGRADE → SEMANTIC → SCORE, the semantic pass
must be pointed at the identical path the runner wrote, and `runner.py` must never be invoked
against that tag again afterwards. The regrade must sit *before* the semantic pass, or its reset
of a forged certificate has no effect.

**The semantic pass and the triviality pass share the GRADED phase**, in that order: the
triviality pass only asks about instances that compiled and were *not* already verified
equivalent, which it cannot know until the semantic verdicts are in. Both write into
`raw_rollouts.jsonl`, and the `chmod 444` that freezes that file happens only after both, with a
`chmod 644` on re-entry so a resumed phase can still write. A triviality failure is never fatal:
verdicts stay unknown and the validity gate decides.

**The semantic pass runs to a fixpoint.** `pending()` deliberately re-scores rows whose status
is `error` with a *transient* reason — correct, but it means fitness increases with the number
of passes run, and the number of passes is an operator variable no fingerprint covers. The loop
iterates until the retryable count stops shrinking and records how many passes it took.

### Workspace tags

```
hevo_<run_id>_<node>_<harness_sha>_<taskset_sha>_<nonce>
```

Every component is load-bearing. `runner.py`'s `--tag` namespace is flat under a shared
`$SCRATCH/agent_ws`, and its `MANIFEST.json` compares only the harness name, harness sha, a
uuid-derived dataset sha and the row count — so two memory roots built from the same seed on the
same frozen task set produce *identical* manifests, and without a **run id** experiment B's
round 0 would resume onto experiment A's rollouts and report them as its own. The **taskset
sha** is over the whole file because the manifest's own `dataset_sha` covers only uuids, not
problem *text*, and `prepare()` writes `problem.txt` only if absent. The **nonce** is generated
after the mutator's process group is dead: resume is keyed purely on each workspace's
`result.json` existing and `solve()` is never entered for a workspace that has one, so a session
able to predict the tag could pre-create 300 of them and the runner would report "0 to do". The
rollouts phase additionally refuses to start if the workspace tree for a freshly-generated tag
already exists.

### Integrity, provenance and mutual exclusion

Checked at **round start**, not at scoring time, so a drift costs a second rather than two
GPU-hours:

- the frozen config payload against the snapshot (`fitness`, `task_set`, the pinned `rollout`
  fields);
- the **grading fingerprint** — sha256 of `grade_type_correctness.py`,
  `grade_semantic_equivalence.py`, `run_beq_plus.py`, `runner.py` and the seed harness, plus the
  pinned toolchain and the `lean_interact` version. `fitness_fingerprint` covers the rung table;
  it does not cover the code that decides verdicts, and `clean_last_theorem_string` behaviour is
  version-dependent;
- the task set's uuid digest;
- the tree's integrity, against a baseline stored outside the tree;
- the model endpoint's served model id, probed before dispatching (fitness is compared across
  days and almost certainly across several vLLM allocations; a server relaunched with a
  different dtype or TP degree shifts the distribution while every fingerprint stays identical).

A **lock** on the memory root serialises phases, using the discipline `runner.claim()` already
proves out: atomic `mkdir`, an owner file with host/pid/job/arrayjob, staleness by job-death then
age. Two concurrent phases would run two mutator sessions into one node directory, or put
2 × `workers` containers (each holding a 2–4 GB Lean LSP) on one node.

### Running it

- `evolve.py run` — drive every remaining round in one process.
- `evolve.py step` — advance exactly one phase and print the next command. The mutation needs
  the internet, the rollouts need GPUs and apptainer, and the semantic pass needs a
  Mathlib-loaded Lean REPL; on this cluster those are not always the same machine.

Nothing daemonises. All state is on disk.

---

## 9. Config

Everything is in `config.yaml`. The `[PINNED]` sections — `task_set`, `fitness`, and
`rollout.harness_extra_args` / `rollout.expected_toolchain` — define what a fitness *number
means*; they are fingerprinted at `init` and every later command refuses to run on a drift.
`rollout.max_turns_ceiling`, `workers` and `timeout` are deliberately *not* pinned: they are
operator guard rails and schedule, retunable between rounds.

`evolve.py rescore --into <dir>` is the supported way to change the fitness table. It re-derives
every node's fitness from its stored `eval.jsonl` under the new table and writes a **copy** —
never in place, because `STATUS.txt` and `fitness.json` are the evidence that decided which
parents were selected, and a rescore cannot retroactively change those decisions.

---

## 10. Before trusting any number

`evolve.py controls` — zero GPU, and the results change how everything else reads:

- **ceiling**: score `generated := gold` on all 300. Every instance *should* come back
  equivalent. Any that does not is broken for **every** possible harness — the gold has no
  extractable declaration, or does not elaborate in the merged context, or the extraction
  helpers mangle it — and silently caps the achievable fitness. Given the documented fragility
  of `split_lean`, `merge_contexts` and `clean_last_theorem_string`, assuming 300/300 is exactly
  the assumption that makes a whole run uninterpretable.
- **negative**: score `generated := a different problem's gold`, under a fixed derangement. This
  measures the false-equivalence rate of the exact predicate rungs 4 and 5 rest on, on this
  corpus, rather than assuming it is zero.

`evolve.py noise-probe` — one arm. Re-evaluates the seed on the same 300 problems and reports σ
of the paired difference, plus the `accept_margin` and `selection.sigma` it implies. The seed's
single noisy number is the bar used by every round and the denominator of every reported delta.

---

## 11. Known limitations, stated rather than hidden

- **The mutator is unsandboxed.** It runs as the same user with Bash. The provenance checks
  *detect* tampering and halt; they cannot prevent it. The structural fix is to run the session
  inside apptainer with the memory root bound read-only and only the child node directory
  writable — the machinery exists in this repo and is not wired up here.
- **The gold is reachable if the mutator goes looking**, and a stylistic prior fitted to the
  corpus ("prefer explicit binders over `Finset.sum`") is invisible to any scan. The
  corpus-swap test in the guide is the real defence and it is advisory. `eval.jsonl` also
  contains all 300 problem statements verbatim by design.
- **No transfer gate.** The search corpus is 100% Mathlib with ground truth, so absolute fitness
  is inflated by possible memorisation, and a *retrieval* harness — one declaration closed by a
  single `exact` of a Mathlib lemma — is the most likely local optimum. Relative comparison on
  identical problems, which is all this loop uses, is unaffected, and the reports track a
  `looks_like_retrieval` count. A frontier harness should be confirmed on `devset771` outside
  the loop before it is believed.
- **BEq+ measures the statement, never the proof.** `solved` requires both, but a harness that
  produces verified statements and hopeless proofs plateaus at `0.50 × faithful_rate`. That is
  a legitimate intermediate discovery on a progressive climb — the statement is the hard half —
  but if it happens, `rung_counts` will show it as `incomplete_faithful` mass with `solved` flat,
  and the next round's job is to add proof search on top rather than to celebrate.
- **`runner._live_jobs()` mis-parses SLURM array ids** (`1234_5` → `1234`), so inside an array
  task the claim logic can declare a live sibling's claims dead and put two containers on one
  workspace. Not fixed here (shared file); do not submit this loop as a job array. The lock in
  `provenance.py` handles both id forms.
- **n=300, K=1, temperature 1.0, and no sampling seed.** A run is *auditable* but not
  *re-runnable*; only `rescore` is reproducible. A single round is a screen, not a result.
