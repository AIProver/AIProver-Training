# Interleaved RL and harness evolution — design of record

Two levers, one objective. The **policy** θ (any Hugging Face model; Leanstral-1.5 in the paper) and
the **harness** φ (prompt, control flow, tool wiring — `harness_evolution`'s search space) are
improved in alternation, against the same task and the same score.

`README.md` is how to run it. This file is the specification and the argument for every
non-obvious choice. Where the two disagree, the code is authoritative and this file is a bug.

---

## 1. One primitive, two consumers

Everything here rests on a single expensive operation and two cheap projections of its output.

```
                 rollout(φ, θ, T)  ->  [Rollout]        the ONLY expensive thing
                          |
          +---------------+---------------+
          |                               |
   mean(r.reward for r)            [(r.tokens, r.reward)]
          |                               |
      FITNESS of φ                    EPISODES for θ
   (harness evolution)                    (RL)
```

A `Rollout` is one (harness, policy, task) attempt after grading:

```python
Rollout = (task, workspace, record, outcome, reward, tokens)
```

- `record` — the graded evaluation record: type verdict, semantic verdict, trajectory. This is
  what `eval.jsonl` is made of, and it is what harness evolution reads.
- `outcome` / `reward` — from `rlhevo_training/reward.py`, the shared definition. The mean of
  `reward` over a frozen task set *is* a harness's fitness; the same number on a single rollout
  *is* the RL reward. One table, two consumers, and neither owns it.
- `tokens` — the exact token stream of the trajectory. Present only when the RL shim recorded
  it; `None` for a plain evaluation. §4.

**Nothing else in this package computes a score.** If a number here disagrees with harness
evolution's number for the same rollout, that is a bug in this package, not a second opinion.

---

## 2. The loop

```
θ_0 <- config.policy.model              (any HF model; Leanstral-1.5 in the paper)
φ_0 <- config.harness.seed              (C_harness_evolution_step0/best_harness.py)

for epoch e = 1 .. E:

    A. RL PHASE          φ frozen, θ moves
       rollouts <- rollout(φ_{e-1}, θ, batch from rl_train)     x rl.steps_per_epoch
       θ_e      <- GRPO(θ, episodes(rollouts))                  (verl)

    B. EVOLUTION PHASE   θ frozen, φ moves
       φ_e      <- harness_evolution(seed=φ_{e-1}, model=θ_e, tasks=harness_dev 300)

    C. GATE              is the PAIR better?
       accept (θ_e, φ_e) if fitness on joint_dev improved, else roll the epoch back
```

Alternation, not simultaneity: each lever moves against a **frozen** counterpart. That is not a
scheduling convenience, it is what makes either measurement mean anything (§3).

`rl.steps_per_epoch` is deliberately large. HarnessX's finding is that evolving φ too often
makes the variants thrash; the policy must semi-converge on a harness before that harness is
allowed to change.

---

## 3. The invariant that interleaving breaks, and what it costs

Harness evolution's entire accept rule is

```
ACCEPT child if fitness(child) > best fitness anywhere in memory
```

and `DESIGN.md` §3 of that package is explicit that this only means something because the task
set is frozen **and the model is frozen**. Interleaving moves the model. So:

> **A fitness measured under θ_e is not comparable to a fitness measured under θ_{e-1}.**

Three things follow, and none is optional.

**(a) Each epoch gets a fresh memory root.** `epoch_NN/hevo/` is a complete, self-contained
harness-evolution memory whose *seed harness is the previous epoch's champion*. Round 0 of that
memory evaluates the seed — which is exactly the re-baseline of the incumbent harness under the
new policy. The re-baseline is not overhead bolted on; it is round 0, which the loop was going
to run anyway.

The alternative — one memory root spanning every epoch, with an `epoch` field on each node —
was rejected. It makes every cross-epoch comparison in that tree (parent selection, the accept
bar, `paired_vs_parent`, the erosion flags) silently wrong unless every one of them is taught
about epochs, and `harness_evolution` has ~30 such comparisons. A fresh root makes the
invariant hold by construction and needs no change to any of them.

**(b) The cost is one arm per epoch**, stated rather than hidden: 300 problems re-evaluated to
re-baseline the incumbent. At `rl.steps_per_epoch` in the tens this is a small fraction of the
epoch, and it buys the only thing that makes the harness numbers readable.

**(c) The policy identity is recorded in the memory root.** `harness_evolution`'s provenance
check probes the endpoint's served model id and halts if it changed mid-run — correct, and
under interleaving it would fire every epoch. It is not disabled; it is given the truth. Each
epoch's config carries `rollout.policy_id`, which names the checkpoint, and the check now
compares against that. A θ that changed *within* an epoch is still a halt, which is what we
want.

### The mirror-image invariant, and why it is free

RL's reward is only comparable while φ is fixed — a trajectory's reward depends on the harness
that produced it. This is automatic: φ is frozen for the whole RL phase. Cross-phase, the
replay buffer is keyed by `(epoch, harness_sha)` and **only the current epoch's episodes are
trained on**. HarnessX's "variant isolation" is the general version of this; dropping stale
variants is the degenerate case, and it is the right default when a phase already produces more
episodes than a step consumes.

---

## 4. Tokens: the part that decides whether tool calling survives

The policy is a **tool-calling** model. The server that serves it runs with
the model's `--tool-call-parser` and `--reasoning-parser` (`policy.tool_parser`,
`policy.reasoning_parser`) and `--enable-auto-tool-choice`, so by the
time the agent sees a response, the raw generation has been split into `content`,
`reasoning_content` and structured `tool_calls`. **Those tokens are gone.**

verl states the consequence plainly (`docs/advance/agent_loop.rst`):

> the token_ids from apply the final messages may not equal to the token_ids by concat
> prompt_ids and response_ids in each turn ... This inconsistency is not a big problem for
> serving/agent system, but is **critical to RL training** ... We have observed that
> apply_chat_template to the final chat history messages make PPO training **not even
> converge** in single-turn.

So reconstructing tokens from the agent's message history is not an approximation, it is the
known way to break this. And the damage lands precisely on the tool-call surface — the
`[TOOL_CALLS]` framing is exactly what the parser consumes and what a re-render guesses at.

### The shim

The harness is not modified and is not asked to change: it speaks OpenAI chat completions to
whatever `--api-base` it is handed, as it does today. During an RL phase that endpoint is a
**per-rollout shim** we own:

```
  vibe (in the harness)                 shim (ours)                    verl
  ---------------------                 -----------                    ----
  POST /v1/chat/completions   ------>   encode ONLY the delta
    messages + tools                    (new tool/user messages)
                                        append to running token stream,
                                        mask 0
                                                        ------>  server_manager.generate(
                                                                     prompt_ids=...)
                                                        <------  token_ids  (+ logprobs)
                                        append, mask 1
                                        decode -> parse tool calls
  <------  OpenAI-shaped response       (the ONLY place text is produced)
```

Invariants the shim exists to hold:

1. **The tokens trained on are the tokens sampled.** Nothing is ever re-tokenized from a parsed
   message. Text is produced once, for the agent's benefit, and never read back.
2. **The mask is exact.** `1` on every model-generated token, `0` on everything the environment
   supplied — tool results, user turns, template framing. Training on an observation token
   teaches the policy to predict Lean compiler output, which is both useless and the fastest
   way to erode tool-call formatting.
3. **The delta is append-only.** Turn *n+1*'s prompt is turn *n*'s prompt plus the assistant
   tokens plus the new observation. A conversation that is not append-only (vibe compacts at
   `auto_compact_threshold`) is *detected*, not silently mis-encoded — the trajectory is cut at
   the compaction boundary and the tail is dropped, with a counter. §7.

This is `recipe/langgraph_agent/chat_model.py`'s design, transposed from an in-process
LangChain adapter to an HTTP endpoint, because our agent is a separate process and always will
be — it runs a Lean LSP, an MCP server and a container.

### Correlating a call with a rollout

One shim serves every concurrent rollout on a worker, and each reaches it at a URL that names
the rollout it belongs to:

```
http://127.0.0.1:<port>/t/<uuid>/<k>/v1
```

That URL is handed to `runner.py` as a plain `--api-base`, because an RL rollout is **one
problem per invocation** — verl's `AgentLoop` is called once per (problem, rollout), so there
is no fan-out to disambiguate. Attribution is a property of the invocation.

The consequence is that RL rollouts do not share a workspace tag: `runner._write_manifest`
binds a tag to `(harness, dataset_sha, n_rows)` and refuses to resume onto a mismatch, and N
single-row invocations cannot honour that under one tag. So RL rollouts are graded by
`scoring.grade_scattered`, which differs from an arm only in how it locates a workspace —
`regrade_one`, `overlay` and the semantic pass are hevo's, called unchanged. **`runner.py` is
not modified.**

### Tokenization parity is asserted, not assumed

The shim builds prompts incrementally, so a template subtlety would corrupt every trajectory
silently. `verify --parity` renders a fixed multi-turn conversation *with tools* two ways —
incrementally through the shim's builder, and in one shot through
`tokenizer.apply_chat_template(full_history, tools=...)` — and requires the token ids to match,
or names the first index where they diverge. It runs where the tokenizer is (the cluster), it
costs no GPU, and it is a precondition of the RL phase.

---

## 5. Splits — cut once, never re-cut

18,757 labelled LoCoLib rows. Written to `splits/*.uuids.txt`, and the fingerprint of that
directory is checked before every phase.

| split | size | who reads it |
|---|---|---|
| `rl_train` | ~16,700 | the RL phase. All of it: at K rollouts/problem and tens of steps/epoch, the loop sees a small fraction of it per epoch anyway, and a smaller pool only adds repetition. |
| `harness_dev` | 1,000 | the pool harness evolution samples its frozen 300 from |
| `joint_dev` | 500 | the (θ, φ) gate |
| `test` | 100 + 771 | untouched |

**`harness_dev` is disjoint from `rl_train`, and that is the whole point of having splits
here.** A harness evaluated on problems the policy was just trained on measures
harness × memorisation, and the memorisation term grows every epoch — so the harness fitness
curve would rise across epochs with no harness change at all. Evolving φ on held-out problems
is what keeps `fitness(φ_e) > fitness(φ_{e-1})` a statement about φ.

Stratified by domain. The 100 leaked uuids in
`step3_distillation_MoME/holdout/mome_locolib_test_100.uuids.txt` are excluded from every
training split.

---

## 6. Why verl, and which parts of it

verl owns the RL phase end to end: rollout servers, weight sync, advantage, the update. What
this package contributes is one class — an `AgentLoop` — plus the shim it needs.

The fit is exact, and it is worth being precise about why:

- **`AgentLoopOutput` is already our shape.** `prompt_ids`, `response_ids`, `response_mask`
  (1 = generated, 0 = observation), `reward_score`, `num_turns`. That is a graded agentic
  trajectory and nothing else. We do not adapt to it; we already produce it.
- **`LLMServerClient.generate(prompt_ids=...)` is token-in/token-out**, which is the only
  correct transport for a tool-calling policy (§4) and is exactly what verl built it for.
- **`rollout.mode=async`** runs the rollout servers as real vLLM OpenAI servers
  (`vllm.entrypoints.openai.api_server.build_app`), so nothing about our serving setup has to
  change shape.
- **LoRA is first-class** (`model.lora_rank`, `lora_alpha`, `target_modules=all-linear`,
  `layered_summon=True` for 70B+). Full fine-tuning of a model this size does not fit the
  allocation, so this is the only path, and verl already walks it.
- **`fully_async_policy`** exists for exactly our pathology: rollouts that take tens of minutes
  with a heavy tail, which would otherwise idle the trainer. It is not the default here (§10),
  but it is a config change rather than a rewrite when the long tail starts to hurt.

What we deliberately do **not** take from verl: its tool definitions and its tool agent loop.
Our tools are a Lean LSP behind MCP, they are part of the harness, and the harness is the thing
being evolved. verl's own stated non-goal is "how tool is defined and how tool is called", so
this is agreement, not divergence.

`verl` has no Mistral tool parser. We supply one (`rlhevo/tool_parsing.py`), registered into
verl's `ToolParser` registry, and it is round-trip tested against real generations rather than
against the format documentation.

---

## 7. Denominator discipline, inherited

Every trap `harness_evolution` documents applies here, and the RL side adds one.

- **A crashed rollout scores 0.00 and stays in the denominator.** `reward.py` says so and this
  package does not get a vote. A policy can never gain by failing to produce a result.
- **An infrastructure outage is not a zero.** Classified host-side, dropped and retried, never
  scored — otherwise "declare an outage" turns K=1 into best-of-N on the policy's own failures.
- **A non-append-only conversation is dropped, not mis-encoded.** vibe compacts context at
  `auto_compact_threshold`; when it does, turn *n+1*'s prompt is not turn *n*'s prompt plus a
  delta. The shim detects this by prefix check, keeps the trajectory up to the boundary, drops
  the tail, and counts it. A run where this is common is a config error (raise the threshold or
  lower `max_turns`), and `compaction_rate` is reported every step so it cannot hide.
- **The RL addition: a group with zero reward variance contributes no gradient.** GRPO
  normalises within the K rollouts of one problem, so a problem where all K score identically
  has advantage 0 for every token. At the seed's measured rung distribution that is most
  problems. `rl.filter_zero_variance_groups` drops them from the batch and reports the fraction
  kept — otherwise the effective batch size is a fraction of the nominal one and every
  learning-rate decision is made against the wrong number.

---

## 8. Changes made outside this package

**`harness_runner/runner.py` is not touched.** It was going to be — an `--api-base` accepting
`{uuid}`/`{rollout}` placeholders, so one fan-out invocation could serve N per-rollout shim
URLs. It turned out to be unnecessary: verl calls the agent loop per (problem, rollout)
anyway, so each rollout is already its own invocation and can be handed a concrete URL. The
shared runner keeps exactly the semantics every other evaluation in the repo depends on.

Two changes in `harness_evolution`, both optional keys, both no-ops when absent:

| file | change | why it cannot live here |
|---|---|---|
| `hevo/dataset.py`, `hevo/config.py` | optional `task_set.uuid_pool`: sample the frozen 300 from a uuid list instead of from the whole domain file | the task set is built by `dataset.build`, and a set built anywhere else would not be checked by `dataset.verify` — which is what asserts tag normalisation, gold presence and the leakage boundary |
| `hevo/provenance.py`, `hevo/config.py` | optional `rollout.policy_id`, folded into the endpoint identity | the endpoint check is what would otherwise halt every epoch, and it should be told the truth rather than silenced |

`harness_evolution/tests/run_all.py` continuing to pass unchanged is the assertion that
nothing else moved.

---

## 9. State, and what is re-entrant

```
<run_root>/
  config.snapshot.yaml           frozen at init; drift refuses to run
  splits/                        the uuid lists + their fingerprint
  epochs/epoch_NN.json           the phase machine
  RUN_LOG.md / .jsonl            one line per phase: what moved, by how much, under what
  epoch_00/
    policy/                      the adapter this epoch trained (or the base model pointer)
    hevo/                        a COMPLETE harness_evolution memory root (§3a)
    rl/
      episodes/step_NNN.jsonl    graded trajectories, tokens included
      verl/                      verl's own run directory and checkpoints
    STATUS.txt                   flat text: accepted pair, deltas, fingerprints
```

```
PENDING -> RL_RUNNING -> RL_DONE -> EVOLVING -> EVOLVED -> GATED -> DECIDED
                 |                      |
            RL_FAILED              EVOLVE_FAILED          (terminal, evidence kept)
```

Every phase is re-entrant, nothing daemonises, all state is on disk, and `status` prints the
exact command to advance — the same discipline `harness_evolution` uses, for the same reason:
the RL phase needs GPUs, the evolution phase needs the internet for the mutator, and the
semantic pass needs a Mathlib-loaded REPL, which on this cluster are not the same machine.

---

## 10. Known limits, stated rather than hidden

- **The RL phase is synchronous within a step.** A step waits for its slowest rollout, and the
  rollout time distribution has a long tail (the harness's own reports show ~90% of runs ending
  at the turn cap). `fully_async_policy` is the answer and is a config change, but it is not
  the default until the synchronous loop is known to be correct — an async loop that is wrong
  is much harder to debug than a slow loop that is wrong.
- **Faithfulness is a placeholder.** `reward.proof_follows_argument` returns 1.0
  unconditionally, so the top band is flat and `solved` scores exactly `rungs.solved`. When a
  real metric lands it changes past numbers, so it must go through `evolve.py rescore` on the
  harness side — and on the RL side it changes the reward mid-run, which means it may only be
  introduced at an epoch boundary.
- **The gate is one number on 500 problems.** `joint_dev` at K=1 has a standard error of the
  same order as the effects being measured. It catches a pair that got *worse*; it does not
  certify that a pair got better.
- **Nothing here has been run against a GPU.** What is tested on this host is the logic that
  does not need one: split disjointness, token/mask accounting, the reward mapping, the phase
  machine, config validation, and the shim against a fake generator. The parity check (§4) and
  the smoke phase are what must pass on the cluster before an epoch is believed.
- **A cluster of another CPU architecture needs its own builds** of the container image, the
  Mathlib `.olean`s and the vibe/mcp venvs; see ENVIRONMENT.md. This is an environment
  prerequisite, not a code one, and `verify` checks for it by name.
