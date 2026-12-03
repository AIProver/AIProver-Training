# Training plan: Leanstral + harness co-evolution

Build order for `leanstral_harness_coevolution_guidev1.md`. That file is the design; this is
what to actually run.

**Model:** `mistralai/Leanstral-1.5-119B-A6B` (119B total, ~6.5B active, MoE)
**Cluster:** ClusterB `h100` — 4× H100-80GB/node (320 GB), account `ALLOCATION_B`

---

## 1. What you have

| Data | Rows | NL | Gold Lean | Teacher outputs |
|---|---|---|---|---|
| `data/locobench/train/train_*.jsonl` | **18,757** | yes | yes | yes |
| `data/locobench/train/train_*_unlabelled.jsonl` | 39,385 | **6,945 only** | no | no |
| `data/locobench/val/val_*_unlabelled.jsonl` | 771 | yes | no | no |
| `step3_distillation_MoME/data/` | 18,503 problems | — | — | 33,769 attempts |

Teacher data detail: 7,102 attempts compile, **0 are semantically verified**, 26,667 fail
(18,808 of those are plain syntax errors). All of it is single-turn — no tool calls, no Lean
state, no repair loops. It can teach formalization; it cannot teach agent behaviour.

**Four corrections to the design doc.** 50k gold pairs → actually 18,757. "39k teacher
trajectories" → don't exist; the teacher data is on the *labelled* set. 39k NL statements →
only 6,945 informalized. Teacher trajectories include tool use → they don't.

---

## 2. Splits — cut once, never re-cut

From the 18,757 labelled problems. Write uuid lists to `rlhevo_training/splits/`.

| Split | Size | Purpose |
|---|---|---|
| `model_train` | 16,707 | all θ training |
| `model_dev` | 750 | pick the θ checkpoint |
| `harness_dev_target` | 350 | does a φ patch fix its target failure mode (`δ_in > 0`) |
| `harness_dev_guard` | 350 | does it break anything else (`δ_out ≥ 0`) |
| `joint_dev` | 500 | gate for accepting a (θ, φ) pair |
| `test` | 100 + 771 | `locolib_test_100` + all `val_*_unlabelled`. Touch once. |
| `challenge` | miniF2F | generalization |

Stratify each by domain. Three rules: never pick a θ checkpoint on `harness_dev`; never accept
a φ patch on `model_dev`; always exclude the 100 leaked uuids
(`step3_distillation_MoME/holdout/mome_locolib_test_100.uuids.txt`) from training.

The two-way `harness_dev` split is Co-Harness's acceptance test. Don't merge them — a single
set lets you accept patches that trade one failure mode for another.

---

## 3. The core structure, and why

Your three ideas operate at different levels and are **not** one chain:

| Idea | Trains on | Needs harness? | Cost per unit of gain |
|---|---|---|---|
| LLM-JEPA alignment | static NL/Lean pairs | no | cheap (no rollouts) |
| Teacher distillation | single-turn completions | no | cheap (data exists) |
| Harness evolution | trajectories + **error text** | yes | **best gain/rollout** |
| RL (GRPO) | trajectories + scalar reward | yes | worst gain/rollout |

Two facts drive the ordering.

**LLM-JEPA is a loss term, not a stage.** `L = CE + λ·L_align`. You don't do alignment *then*
distillation — you choose what the CE term sees. Run one clean gold-only ablation as a gate,
then fold everything into a single objective.

**Language gradients beat policy gradients here.** [GEPA](https://arxiv.org/abs/2507.19457)
outperforms GRPO by 10–20% with up to **35× fewer rollouts**, because RL collapses a trajectory
into one scalar while GEPA reads the trace. Lean is close to the ideal case for this: a
deterministic verifier emitting rich diagnostic text, and a failure distribution dominated by
syntax errors. With a 119B MoE on a cluster where 22/24 nodes are busy, **rollouts are your
scarce resource** — spend them on the lever with the best return first.

So harness evolution and RL both live in one co-evolution phase, staged by cost:
language gradients → RL → interleaved.

```
S1  fix the data                      (start today)
S2  build φ₀ and debug it              (parallel with S1)
S3  alignment gate                     ← GO / NO-GO on the whole thesis
S4  one big SFT run: CE(gold+verified) + λ·align
S5  co-evolution
      5a  harness-only (language gradients)   ← cheap, do until saturated
      5b  + RL (GRPO)                          ← only after 5a plateaus
      5c  interleaved                          ← the SIA/HarnessX regime
S6  ablations
```

---

# S1 — Fix the data

Three independent jobs. Start all three now.

### S1a. Informalize 32,440 Mizar rows

Longest lead in the project. Machinery exists:
`evaluation/serve_qwen3_informalize.sbatch` (Qwen3-235B-A22B-FP8, TP=4, 2-day walltime).
Shard by domain, resume by uuid.

- **Done when:** all 39,385 unlabelled rows have non-empty `input_nl-thm-proof-pair`
- **Gate:** informalize→re-formalize 200 rows, judge with `evaluate.py --eval_mode semantic`.
  Mizar→English is lossy. If agreement is poor, stop — don't spend 32k teacher calls learning it.

### S1b. Verify the 7,102 compiling teacher proofs ← do this first

Cheapest high-value job. It tells you how much real training data S4 has.

1. **Lean kernel check.** MoME ships `scripts/verify_alignment.py`: namespace the teacher's
   proof, then prove the *gold* theorem from the teacher's lemma, allowing only `propext`,
   `Quot.sound`, `Classical.choice`, no `sorry`. If it compiles, the teacher genuinely proved
   the right thing. This is a proof, not an opinion.
2. **Dual LLM judge** (`evaluate.py --eval_mode semantic`) for what the kernel check flags.

Write verdicts into the `semantic` field, re-grade to tier A/C (see
`step3_distillation_MoME/README.md`).

- **Expect well under 7,102.** Budget ~1 h100 node-day for the kernel pass (loads all Mathlib
  — run under slurm, never on a login node).
- **This number sizes S4.** If tier A < 2,000, S4 leans on gold pairs and repair data instead.

### S1c. Save reasoning in your own pipeline

`gpu_inference.py` tells models "DO NOT include explanations, intermediate reasoning" and no
backend reads their thinking output. Add `LLM_Reasoning#k`, populate per backend, relax the
prompt. Then `results/` becomes teacher data — and it already carries dual-judge
semantics, so it grades to tier A directly, unlike anything from MoME.

For Leanstral specifically this is nearly free: serving it with `--reasoning-parser mistral`
(see S2) puts reasoning in `message.reasoning`. The vLLM path in `query_model` reads only
`choice.message.content` and drops it. One field.

Optional: 2–3 more teachers at k=4 over `model_train`. Today no teacher comparison is possible
— MoME ran Goedel first and only called codex on its failures, so nearly every solved problem
has exactly one proof.

---

# S2 — Build φ₀ and debug it

**Goal is correctness, not pass rate.** You're removing crashes, bad tool schemas, and
truncated observations. Co-Harness's own point: fix structural bugs before model training means
anything.

## Everything is evolvable. φ₀ is a git tag, not a protected zone.

**The entire harness is in the search space** — including Leanstral's own system prompt, tool
names, tool schemas, and sampling parameters. There is no category of files the critic may not
touch. Precedent: DGM evolves an entire agent Python repo (SWE-bench 20→50%); AHE evolves 7
file-level components including config (Terminal-Bench 69.7→77.0), both with frozen weights.

What you *do* need is a fixed reference for measurement. That is `git tag harness-v0` — a
commit, not a set of protected paths. `B − A` in the S6 matrix is measured against that tag.
Everything can move from there.

### Initialization: Leanstral's defaults

Start from the model card, because it is a strong prior, not because it is correct.

- **One tool: `lean_run_code`** (params: `code` or `file_path`) — the only tool Leanstral was
  trained to call. Served by **lean-lsp-mcp**, which the card recommends and which exposes it.
- Leanstral's own system prompt (`system_prompt_id = "lean"`).
- **temperature 1.0**, `reasoning_effort: "high"`. Your `CONFIG.conf` uses 0.6 — that's tuned
  for the other models you've evaluated, not this one.
- vLLM:
  ```
  vllm serve mistralai/Leanstral-1.5-119B-A6B \
    --max-model-len 200000 --tensor-parallel-size 4 \
    --attention-backend FLASH_ATTN_MLA \
    --tool-call-parser mistral --enable-auto-tool-choice \
    --reasoning-parser mistral
  ```

Two consequences:

- **`--reasoning-parser mistral` exposes reasoning separately** in `message.reasoning`. Your
  `gpu_inference.py` never reads that field (see S1c). Free CoT for every rollout — capture it.
- **200k context** means context management matters less than the design doc's §13 implies.
  Don't hand-tune `context_policy.yaml` in v0; let evolution decide whether it matters.

### Unlock dimensions in cost order

Everything is evolvable, but not everything at once — this is about **search economics**, not
safety. Renaming `lean_run_code` puts Leanstral out-of-distribution and pass rate craters; the
δ_in/δ_out gate rejects that automatically, so it's self-correcting. But the rejected rollouts
still cost you 119B-MoE inference on a cluster where 22/24 nodes are busy. Spend cheap
variance first.

| Wave | Dimensions | Variance | Gate |
|---|---|---|---|
| 1 | role prompts, error formatting, retry limits, budgets, context policy | low | standard δ_in/δ_out |
| 2 | tool *descriptions*, workflow/state transitions, memory & retrieval policy, sampling params (temp, `reasoning_effort`, top_p), per-role tool subsets | medium | standard |
| 3 | **Leanstral's system prompt**, `ADD_TOOL` from the lean-lsp-mcp pool, tool *schemas*, **subagent topology** (add/remove/merge roles, delegation policy) | high | 2× validation set, keep tag for fast rollback |
| 4 | middleware code (`context_manager.py`, `lean_error_parser.py`, `repetition_detector.py`, `semantic_monitor.py`) | high | standard + unit tests must pass |

Wave 3's system prompt is the one I'd most expect to pay off, and the reason to make it
evolvable at all: Leanstral's `"lean"` prompt was almost certainly written for **proving a
given statement**, not for **autoformalizing from natural language**. Your task is the latter.
That's a prompt/task mismatch sitting in the substrate, and freezing it would hide it.

### The one real constraint: internal consistency

Not a protected zone — a correctness requirement. Some things must change *together* or the
transport layer breaks mechanically (not behaviourally, so the δ gate can't diagnose it):

- tool serialization ↔ `--tool-call-parser`
- reasoning format ↔ `--reasoning-parser`
- `--max-model-len` and TP=4 are memory/hardware bounds, not policy

Have the critic emit a whole-config diff that a schema check validates before any rollout, so
an inconsistent candidate fails fast and cheap instead of producing 500 garbage trajectories.

**Reference run:** `vibe --agent lean`, Mistral's own harness, once. If `harness-v0` loses to
it, v0 has a bug — cheap sanity check before building an evolution loop on top.

### The files

Everything the agent's behaviour depends on lives in this directory, one file per concern, so
a critic can attribute a failure to an editable target and emit a diff against it. **If it
isn't a file here, evolution can't reach it — so put everything here.**

```
harness_initial/v0/
├── system.md              Leanstral's "lean" system prompt, verbatim at v0
├── subagents/             the role topology  (wave 3)
│   ├── topology.yaml         which roles exist, who delegates to whom, handoff format
│   ├── formalizer.md         NL -> Lean statement
│   ├── prover.md             statement -> proof
│   ├── repairer.md           broken proof + Lean error -> fixed proof
│   └── searcher.md           find the relevant Mathlib lemma
├── tools/
│   ├── enabled.yaml          which tools each role sees  (v0: lean_run_code only)
│   ├── schemas/              tool names, descriptions, JSON schemas
│   └── candidates.yaml       the lean-lsp-mcp pool evolution may pull from
├── sampling.yaml          temperature, reasoning_effort, top_p — per role
├── tool_policy.yaml       when to call what; stop after 2 identical failures
├── context_policy.yaml    what enters the context window, per role
├── workflow.yaml          the state machine
├── memory_schema.json
├── budgets.yaml           max turns / tokens / wall-clock, per role
└── middleware/
    ├── lean_error_parser.py    raw Lean -> {error_type, line, expected, actual, goal}
    ├── context_manager.py
    ├── repetition_detector.py
    └── semantic_monitor.py     check the statement before proving it
```

`system.md` holds Leanstral's own prompt **verbatim at v0** and is fully editable after that.
Don't split it into a "protected base + your overlay" — that reintroduces the frozen zone
through the back door, and the base prompt is the thing most likely to be wrong for your task.

**Why subagents matter here specifically.** Formalizing and proving are different skills:
formalization needs NL comprehension and Mathlib naming; proving needs tactic search. Sharing
one context means formalization reasoning pollutes the proof context and vice versa. Splitting
them gives each role its own prompt, tool subset, context policy, and sampling temperature —
and makes each independently evolvable. At v0 run them as a single agent (simplest thing that
works) and let wave 3 decide whether splitting pays; Co-Harness's autonomous case study
reports discovering ensemble strategies on its own, so this is exactly the kind of structure
evolution finds rather than something to hand-design up front.

Per-role `sampling.yaml` is worth calling out: the formalizer may want low temperature for
naming precision while the prover wants high temperature for search diversity. That's a free
axis you can't exploit with one monolithic agent.

**Workflow:**

```
formalize → check statement → prove → verify
                 │                       │
    wrong statement? re-formalize   failed? repair
```

**This needs no extra tools.** Every state is `lean_run_code` plus harness-side logic; the
semantic monitor calls a judge model *from the harness*, not as a tool the agent invokes. So
the control flow and Leanstral's native protocol compose without conflict.

The `wrong statement → re-formalize` edge is the important one. Without it the agent spends its
whole budget proving the wrong theorem. That's what `semantic_monitor.py` is for, and it's the
one place θ's internal alignment and φ's routing logic meet.

`lean_interaction/checkLEAN.py::check_repl` stays as the **offline verifier** for scoring and
for S1b — same Lean 4.23.0 pin, so agent-side and eval-side verdicts agree. It is not the
agent's tool.

**Log every state transition** — with harness git commit, θ checkpoint, seed, Lean version.
The critic in S5 anchors evidence to trajectory events; without event-level logs there's nothing
to attribute, and you can't backfill it without re-running every rollout.

**Baseline:** base Leanstral + φ₀ on `model_dev`, `harness_dev`, `joint_dev`. Report a vector:
statement compiles / statement semantically right / proof compiles / end-to-end / tool calls /
tokens / wall-clock / repetition rate. Keep your existing single-turn
`Leanstral-1-5-119B-A6B-zeroShot-*` results in `results/` as a separate row — that
comparison is what shows the harness's own contribution.

---

# S3 — The alignment gate

**Gold pairs only** (16,707 `model_train`), no teacher data. You want the cleanest possible
measurement of the alignment effect.

| Arm | Loss |
|---|---|
| A | CE |
| B | CE + λ·L2 alignment |
| C | CE + λ·InfoNCE alignment |

Statement-level only (NL theorem ↔ Lean theorem). LoRA. LLM-JEPA-style predictor over
Leanstral's own hidden states. Sweep λ over 3 values — λ decides whether this helps or just
destabilizes CE.

Then the comparison that answers the research question:

| Setup | What it is |
|---|---|
| external retrieval | `joint_embedding/`, your ProofBridge baseline |
| internal alignment | the new idea |
| both | not mutually exclusive |

"Both is best" is a fine result. Don't frame it as either/or.

**GO / NO-GO.** If B and C don't beat A on `model_dev` statement semantic correctness, stop and
diagnose before funding S4–S5. The whole thesis is that internal alignment beats external
retrieval; a null result is the most valuable thing you could learn here, and it's far cheaper
now than after RL.

Rough cost: 3 arms × 3 λ = 9 LoRA runs on 16,707 examples. Small. Do it early.

---

# S4 — One SFT run

Not two stages. One objective:

```
L = CE( gold pairs + tier-A teacher outputs )  +  λ · L_align
```

with λ from S3. Tier-A outputs contribute to **both** terms — they're NL↔Lean pairs too. Tier B
must **not** feed the alignment loss: aligning against Lean that proves the wrong theorem
poisons the representation. That's why S1b gates this.

Separately, train repair from the failures:

```
(nl_pair, broken lean_pair, Lean error) → fixed lean_pair
```

26,087 rows available via
`make_view.py --tiers D --exclude-uuids holdout/mome_locolib_test_100.uuids.txt`. It's 72%
syntax errors, so this mainly teaches Lean 4 surface syntax — which is exactly what φ's repair
state needs, and directly attacks your largest failure bucket.

Also usable: preference pairs where one problem has both a tier-A and a tier-D attempt.

Serialize into Leanstral's real chat/tool format. A mismatched template quietly costs more than
any hyperparameter here.

**Exit condition:** rollouts under φ₀ produce a usable mix of successes *and* informative
failures. Co-Harness needs both — successes become SFT data, failures feed the critic, and it
warns about a "minimum volume of failure trajectories for cold-start."

---

# S5 — Co-evolution

Merge harness evolution and RL into one phase, **staged by rollout cost**.

## 5a. Harness-only, language gradients — do this until it saturates

Frozen θ. GEPA-style: an LLM reads full failure traces and proposes targeted patches.
Use `gepa-ai/gepa`, or Co-Harness's HarnessCritic formulation — they're the same shape.

```
roll out (θ, φ) → collect failures with full Lean error text
  → critic reads traces, attributes each failure to a harness component (run K≈5×)
  → rank candidate diffs by recurrence × severity × consistency, merge into one patch
  → validate: δ_in > 0 on harness_dev_target AND δ_out ≥ 0 on harness_dev_guard
  → commit or roll back (one git commit per candidate)
```

Use an LLM API as the critic — already wired up in `evaluate.py`. Don't build a new one.

**The whole harness is the search space** — see the wave table in S2. Unlock waves in order:
1 (role prompts, formatting, budgets) → 2 (tool descriptions, workflow, per-role sampling) →
3 (system prompt, new tools, subagent topology) → 4 (middleware code). That ordering is about
spending cheap variance before expensive variance, not about protecting anything.

Mutation operators, by target:

| Target | Operators |
|---|---|
| prompts | rewrite role prompt · rewrite **system prompt** · add/remove instruction |
| tools | `ADD_TOOL` from `candidates.yaml` · `REMOVE_TOOL` · rename · rewrite description · change JSON schema · change which roles see it |
| subagents | add role · remove role · merge two roles · change delegation edge · change handoff format |
| sampling | per-role temperature / `reasoning_effort` / top_p |
| workflow | add/remove state · change transition condition · change retry limit |
| context | change what enters context, per role · summarize vs full history |
| middleware | edit `lean_error_parser.py`, `context_manager.py`, `repetition_detector.py`, `semantic_monitor.py` |
| budgets | max turns / tokens / wall-clock, per role |

**Tools are a search dimension, not a design choice.** v0 ships Leanstral's single trained
tool; `tools/candidates.yaml` holds the rest of lean-lsp-mcp (goal state, hover, diagnostics,
LeanSearch, Loogle, Lean Hammer, `lean_multi_attempt`). Let δ_in/δ_out decide which earn their
context cost. Expect some to lose — every tool costs tokens and pushes the model further from
its training distribution. `REMOVE_TOOL` matters as much as `ADD_TOOL`.

**Whole-config diffs, schema-checked before rollout.** Since tool serialization must stay
consistent with `--tool-call-parser` (see S2), a patch that touches the transport layer must
change both halves. Validate the candidate config against a schema first — an inconsistent
candidate should fail in milliseconds, not after 500 garbage trajectories.

**Why first:** best gain per rollout by a wide margin, and Lean's error text is exactly the
signal this method consumes and RL discards.

**Stop when** two consecutive rounds fail the acceptance test. Then go to 5b.

## 5b. Add RL

Frozen φ. GRPO, N trajectories per problem.

```
reward = statement type-correct
       + statement semantically correct
       + proof compiles
       + small efficiency terms
```

**Use process rewards, not just outcome.** Lean gives tactic-level feedback, so shape rewards on
intermediate goal states rather than only on final compilation — this is how the Lean RL work
(Leanabell-Prover-V2, process-verified RL) handles long-horizon credit assignment. Sparse
outcome-only reward on long proofs will not train.

Keep efficiency terms **small**. Weight "fewer tokens" too heavily and the model learns to give
up early instead of to prove. Standard failure mode.

Keep the alignment *loss* (trains θ) separate from the semantic equivalence *check* (reward
oracle). Don't reward against what you're also training.

Reward hacking guards: reject `sorry`, reject stubs declaring no theorem, reject proofs that
don't entail the gold. All three already appear in the MoME data as things that compile without
proving anything.

Needs 2+ nodes: one serving, one training.

## 5c. Interleave

The SIA / HarnessX regime — and the answer to "why can't 3 and 4 be together": they can, this
is where.

- **SIA**: alternate scaffold edits and RL weight updates step by step. Beats either lever alone
  on all its domains.
- **HarnessX**: keep a shared replay buffer across harness variants, tag each trajectory with
  the variant that produced it, and mask incompatible gradients ("variant isolation"). Reports
  +4.7% on top of harness-only.

Practical schedule: evolve φ every N RL steps, with N large enough that the policy semi-converges
on a harness before it changes. Too frequent and the variants thrash.

**Don't start here.** Interleaving costs ~15–25% extra compute and only pays once both levers
individually work. Run 5a → 5b → 5c.

### Warnings that apply to you

| Warning | Source | What to do |
|---|---|---|
| Over-patching early overwhelms a weak model | Co-Harness | Accept few diffs in round 1; prefer removing complexity |
| Attribution cascade — a fix creates harder failures | Co-Harness | Track failure-mode counts per round, not just pass rate |
| Attribution degrades on control-flow bugs | Co-Harness | Don't trust the critic on workflow bugs; inspect yourself |
| SFT plateaus when architecture limits reasoning | Co-Harness | If a model half gains nothing, stop alternating |
| Harness oscillation if evolution is too frequent | HarnessX | Raise N |

### The clean experiment

Take failures under (θ, φ), re-run with **only** φ changed. If the same frozen θ now succeeds,
the harness change was causal. Much stronger than an average delta, and cheap.

---

# S6 — Ablations

|  | fixed φ₀ | evolved φ |
|---|---|---|
| base Leanstral | A | B |
| + alignment (S3) | C | D |
| + SFT (S4) | E | F |
| + harness evo (5a) | — | G |
| + RL (5b) | — | H |
| + interleaved (5c) | — | I |

B−A harness · C−A alignment · E−C distillation · G−F harness evolution · H−G RL · I−H
interleaving.

Also: external retrieval vs internal alignment vs both · harness components removed one at a
time · raw vs cleaned Lean errors · **harness transfer** (evolve φ against Leanstral, run it on
another model — nearly free, you have 19 models in `results/`; if it transfers, φ
learned about Lean, not about one checkpoint).

Worth knowing: Co-Harness reports **no controlled ablations**, only round 0/1/2 vs a human
harness. This matrix is more rigorous than the paper you're building on.

---

## Hardware notes

| Job | Nodes | How |
|---|---|---|
| Inference / rollouts | 1 | vLLM TP=4, bf16 (~238 GB weights). Copy `serve_qwen3_informalize.sbatch`. |
| LoRA SFT | 1 (tight) / 2 | quantized frozen base + LoRA; 2 nodes for bf16 base |
| Full fine-tune | — | **impossible**, don't plan it |
| GRPO | 2+ | one serving, one training |
| Lean kernel verification | 1 | loads all Mathlib; slurm only, never a login node |

"6.5B active" does not mean it trains like a 6.5B model — you hold all 119B weights. Everything
here is parameter-efficient. 22/24 nodes are currently busy, so **every job must checkpoint and
resume**.

---

## Start today

Nothing blocks these four: **S1a, S1b, S1c, S2**.

| Priority | Why |
|---|---|
| S1b verify teacher semantics | cheapest; tells you how much real data exists |
| S1a informalize | longest lead by far |
| S2 build φ₀ | needed before any rollout; takes a while to debug |
| S3 alignment gate | run as soon as splits exist — it gates S4–S5 |

## Open questions

1. **How much tier-A data is there really?** Unknown until S1b. Under ~2,000 → lean on gold
   pairs and repair data, treat teacher data as a supplement.
2. **Is Mizar→English good enough** to justify 32,440 teacher calls? Decide from the S1a
   round-trip check.
3. **LoRA rank and target modules for an MoE?** Small sweep first — routing layers don't behave
   like dense attention.
4. **Teacher budget: broaden labelled, or cover the unlabelled 39k?** The unlabelled set has no
   gold Lean, so the Lean kernel check can't be used on it — only LLM judges. Argues for
   labelled first.
5. **Does 5c actually beat 5a+5b sequentially, on your task?** HarnessX reports +4.7% on
   general agent benchmarks. Nobody has shown it for theorem proving. That's a publishable
   question, and your setup answers it.

---

## References

- Leanstral model card (tool schema, vLLM args, temp 1.0) — https://huggingface.co/mistralai/Leanstral-1.5-119B-A6B
- lean-lsp-mcp — https://github.com/oOo0oOo/lean-lsp-mcp
- Co-Harness — https://arxiv.org/abs/2607.22688
- GEPA (ICLR 2026 Oral) — https://arxiv.org/abs/2507.19457 · repo `gepa-ai/gepa`
- HarnessX — https://arxiv.org/pdf/2606.14249
- EvoTrainer — https://arxiv.org/abs/2606.03108
- AHE — https://arxiv.org/abs/2604.25850
- LeanMarathon (long-horizon Lean autoformalization) — https://arxiv.org/pdf/2606.05400
- Leanabell-Prover-V2 (verifier-integrated RL) — https://arxiv.org/pdf/2507.08649
- Self-evolving agentic harnesses, survey — https://jxzhangjhu.github.io/blog/2026/self-evolving-agentic-harnesses/
