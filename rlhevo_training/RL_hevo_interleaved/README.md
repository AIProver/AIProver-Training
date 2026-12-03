# RL_hevo_interleaved

Interleaved RL and harness evolution. The **policy** θ and the **harness** φ improve in
alternation, against the same task and the same score.

`DESIGN.md` is the specification and the argument for every non-obvious choice. This file is

`ENVIRONMENT.md` lists every dependency this pipeline has on a machine -- containers,
venvs, the Lean stack, the checkpoint layout, the verl patches, the environment variables
and the coupled constants -- plus the known gaps and the order to bring up a new cluster.

how to run it.

```
rollout(phi, theta, tasks)  ->  Rollouts          the ONE expensive operation
             |
     +-------+-------+
     |               |
mean reward      per-rollout
= FITNESS        (tokens, reward)
     |               |
 evolve phi      train theta

for each epoch:
    A. RL         phi frozen, theta moves     rl_train      (verl, GRPO, LoRA)
    B. EVOLUTION  theta frozen, phi moves     harness_dev   (harness_evolution, 300 problems)
    C. GATE       is the PAIR better?         joint_dev
```

Both levers are scored by one definition, `rlhevo_training/reward.py`. The mean of it over a
frozen task set **is** a harness's fitness; the same number on a single rollout **is** the RL
reward. Neither package owns it, and nothing here computes a second opinion.

---

## The starting point — what epoch 0 begins from

Two artefacts, and everything else in this loop is a function of them. Both are **frozen
inputs**: `init` snapshots them into the run's fingerprint, and `verify` refuses to start if
either has moved out from under the run.

### φ₀ — the seed harness

**`rlhevo_training/step0evolved_best_harness.py`** (`config.yaml`: `harness.seed`)

The agent scaffold every rollout executes: the prompt, the tool set, the Lean project layout,
the turn and wall-clock budgets. It is `mistral-vibe` + `lean-lsp-mcp`'s 23 Lean tools, already
evolved once — it is the winner of the standalone harness-evolution run recorded in
`ablations/C_harness_evolution_step0` (node `d05_r08`, fitness **0.7677** over a frozen 300,
up from the seed's 0.6775).

> **It is NOT byte-identical to `ablations/C_harness_evolution_step0/best_harness.py`**
> (`29bcce74` vs `310da480`, 44 lines). Three fixes were added afterwards, each paid for by a
> measured failure in an RL job: the inert `lakefile.toml` that sent the agent hunting a
> `Main.lean` it had invented, the missing `TmpProjDir.lean` root that made a bare `lake build`
> fail 1,330 times in one job, and a tool-prefix rule moved to the front of the prompt. They
> make the RL arm's environment strictly friendlier than the one C was measured in, so
> **0.7677 is a reference point, not a control.** `interleave.py verify` prints this every run
> so the caveat cannot go quiet. To compare properly, run the same PROBLEMS:
> `cluster/prepare_smoke.py --uuids-from .../C_harness_evolution_step0/memory_tree/task_set/eval_set.jsonl`.

### θ₀ — the initial policy

**`policy.path`** in `config.yaml`, `$POLICY_PATH` when set

By default this is the original run's checkpoint: Leanstral-1.5-119B-A6B converted to a
trainable Hugging Face checkpoint (222.4 GiB bf16, `Mistral3ForConditionalGeneration` over a
`deepseek_v3` backbone, MoE experts stored fused), built as `leanstral_hf/LEANSTRAL_HF.md` and
`cluster/README.md` describe, with a per-expert copy (`policy.serve_path`) that vLLM serves for
the evolution phase and the gate. The paper starts RLSF from SAM, whose run `sam_training/merge.py`
folds into the base. vLLM never reads `policy.path` during an RL phase, since
`rl.rollout_load_format` is `dummy` and the rollout engine receives its weights through verl's
FSDP sync. RL moves it with LoRA (rank 32, α 64, merged on sync), and the base checkpoint is
never written to.

### Running another model, such as Nemotron

`config.yaml` reproduces the original Leanstral run, `config.paper.yaml` overlays the paper's
settings, and another model is selected through the environment, without editing either file:

| Variable | Leanstral default | Another model |
|---|---|---|
| `POLICY_MODEL_ID` | `mistralai/Leanstral-1.5-119B-A6B` | its served name, which the harness also requests |
| `POLICY_PATH`, `POLICY_SERVE_PATH` | the fused and per-expert copies | its checkpoint, for both |
| `POLICY_TOOL_PARSER`, `POLICY_REASONING_PARSER` | `mistral`, `mistral` | the vLLM parser names in its model card's `vllm serve` command (`none` for no reasoning parser) |
| `POLICY_LORA_TARGETS` | latent attention and shared experts | `all-linear`, or a regex over its module names |
| `POLICY_MISTRAL_CONVERSION` | `true` | `false` |
| `RLHEVO_SERVE_SBATCH`, `SERVE_GPUS` | the original ClusterA script | `rlhevo_training/RL_hevo_interleaved/verl_config/serve_policy.sbatch` and its GPU count |

For a model whose chat template verl registers a token builder for, verl's builder is used;
otherwise `rlhevo/prefix_token_builder.py` encodes turns against the real conversation prefix.
`interleave.py verify --parity` checks the encoding and the tool parser against the model's
tokenizer before any reservation is spent.

---

## Quick start

```bash
cd rlhevo_training/RL_hevo_interleaved

python3 tests/test_units.py          # no cluster needed; do this first
python3 interleave.py init           # cut the splits, snapshot the frozen config
python3 interleave.py verify         # every check that needs no GPU
python3 interleave.py verify --parity  # ON THE CLUSTER: tokenization + tool-parser parity
python3 interleave.py status         # where the run is, and the exact next command

python3 interleave.py step           # advance ONE phase and stop
python3 interleave.py run            # drive every remaining epoch
python3 interleave.py report         # the run log
```

### Before spending a reservation: the four tiers

**Run them in order. Each one answers a question the next cannot, and each is cheaper than the
one after it.** The rule this encodes was paid for: three consecutive full-length allocations
once died in their first 60 seconds, and a 5.5-hour production step was used as the first test
of a change that a 15-minute smoke would have caught.

| tier | command | cost | answers |
|---|---|---|---|
| **0 · units** | `tests/run_all.py` | seconds, no cluster | the token stream, the parsers, the reward table, the workspace-path contract |
| **1 · config** | `interleave.py verify` | seconds, VM + ssh | every path resolves, the batch shapes are legal, disk and the Lean stack agree across machines, the harness sha |
| **2 · startup** | `prepare_smoke.py --preflight --real-model` then submit with `RLHEVO_STARTUP_ONLY=1` | ~3 min, **1 node on the debug queue** | the container, verl/torch/transformers, `rlhevo` imports, the config files ON the node, and that `$BASE_MODEL` is a checkpoint transformers can parse |
| **3 · real smoke** | `prepare_smoke.py --real-model --uuids-from <C's eval_set.jsonl>` | ~2 h, the production node count | everything tiers 0–2 are blind to: rollout quality, tool calls, Lean, the reward, the actor update, the checkpoint |

Tier 2 is one node because `--startup-only` returns before the trainer and never loads weights,
so every error it can catch (a path, an import, a config) is identical at 1 node and at the
production count, and a one-node debug job backfills in minutes.

**Tier 3 is not optional after any change to what the model SEES.** The stub probe
(`cluster/probe_actor_step.slurm`) answers memory questions only — it never starts vibe, never
calls a tool, never touches a workspace. Eight stubbed probes ran clean while the reward sat at
0.04, because the policy was running with thinking switched off and nothing stubbed can see that.

While a job runs, `cluster/watch_job.sh <jobid>` streams the lines worth acting on — causes,
symptoms and progress — so a failure surfaces in minutes instead of at the tail of a log. It
greps for quiet exceptions (`TokenizerException`, `Unknown tool`, a non-JSON tool argument) as
well as loud ones, because the loudest line is usually the symptom and the cause is hundreds of
lines earlier.

Nothing daemonises. All state is on disk. Every phase is re-entrant — which matters here
because the RL phase needs GPUs, the evolution phase needs the internet for its mutator, and
the semantic pass needs a Mathlib-loaded Lean REPL, and on this cluster those are not the
same machine. `step` is the everyday command; `run` is for when they happen to be.

---

## What is reused, and what is new

Reused, unmodified, so this loop and every other evaluation in the repo agree about what
"correct" means:

| | |
|---|---|
| `harness_runner/runner.py` | drives the rollouts: workspaces, containers, concurrency, resume. **Not modified.** |
| `harness_runner/grade_type_correctness.py` | the type verdict |
| `harness_runner/grade_semantic_equivalence.py` | BEq+/BEqL statement equivalence |
| `rlhevo_training/reward.py` | outcome → scalar. Shared with harness evolution. |
| `harness_evolution/` | **imported, not vendored.** The evolution phase is that package's own loop, run on a per-epoch memory root. `rlhevo/hevo_link.py` is the single seam. |
| `verl` | the RL phase end to end: rollout servers, weight sync, advantage, the update. |

New and load-bearing:

| | |
|---|---|
| `rlhevo/tokens.py` | the trajectory's token stream and the mask that says what to train on |
| `rlhevo/shim.py` | an OpenAI endpoint that is really a token recorder — see below |
| `rlhevo/agent_loop.py` | verl's `AgentLoop`: one problem → one exactly-tokenized trajectory |
| `rlhevo/reward_manager.py` | verl's reward hook: a whole batch → Lean verdicts → `reward.py` |
| `rlhevo/tool_parsing.py` | a Mistral tool-call parser; verl ships none |

---

## The one thing to understand before changing anything

**The policy is a tool-calling model, and that decides the whole RL design.**

The server runs with the model's `--tool-call-parser` and `--reasoning-parser`, so by the time
the agent sees a response, the generation has been split into `content`, `reasoning_content`
and structured `tool_calls`. **The raw tokens are gone.** verl states the consequence from
their own measurements:

> the token_ids from apply the final messages may not equal to the token_ids by concat
> prompt_ids and response_ids in each turn … critical to RL training … make PPO training
> **not even converge** in single-turn.

So this loop never reconstructs tokens from messages. The harness talks to a **shim** that is
backed by verl's token-in/token-out `generate`:

```
vibe                          shim                            verl
POST /v1/chat/completions -->  encode ONLY the new messages
  messages + tools             append to the trace, mask 0
                                              -->  server.generate(prompt_ids=...)
                                              <--  token_ids (+ logprobs)
                               append, mask 1
                               decode, parse tool calls
<-- OpenAI-shaped response     (the ONLY place text is made)
```

The tokens trained on are the tokens sampled, by construction. `tests/test_units.py` asserts
exactly that (`THE INVARIANT: trained tokens == sampled tokens, exactly`), and
`verify --parity` asserts that the incremental encoding matches the model's own chat template.

**Run `verify --parity` on the cluster before the first epoch.** It costs no GPU, and a
divergence in an observation span means every trajectory in the run would carry the same
error, silently.

---

## Splits — cut once, never re-cut

`init` partitions the 18,757 labelled LoCoLib problems into `<run_root>/splits/`, stratified
by domain, with the MoME holdout excluded:

| split | size | read by |
|---|---|---|
| `rl_train` | 17,057 | the RL phase |
| `harness_dev` | 1,000 | the pool the evolution phase samples its frozen 300 from |
| `joint_dev` | 500 | the (θ, φ) gate |
| `locolib_test` | 100 | nothing in this loop |

**`harness_dev` is disjoint from `rl_train`, and that is the point.** A harness scored on
problems the policy was just trained on measures harness × memorisation, and the memorisation
term grows every epoch — so the fitness curve would climb with no harness change at all.
`verify` re-asserts the disjointness; `splits.load` re-asserts it and the fingerprint on every
command.

---

## Reading a run

```bash
python3 interleave.py status                          # the epoch table + the next command
cat <run_root>/RUN_LOG.md                             # one line per phase
cat <run_root>/epoch_03/rl/steps/*/summary.json       # what each RL batch actually scored
cd ../harness_evolution && python3 evolve.py status --config <run_root>/epoch_03/hevo/config.yaml
```

Each epoch's `hevo/` is a **complete harness-evolution memory root**, so every tool in that
package (`status`, `tree`, `show`, `report`, `regrade`) works on it unchanged.

**Read the outcome histogram, not the mean.** Measured on `hevo_memory2`, 300 problems
(these are counts, not estimates — `d00_r00` and `d05_r08`, whose means reproduce the recorded
0.6775 and 0.7677 exactly):

| rung | seed `d00_r00` | best `d05_r08` |
|---|---|---|
| `solved` | 62.0% | 70.0% |
| `incomplete_faithful` | 0.3% | 1.0% |
| `compiles` | 11.3% | 14.7% |
| `incomplete` | 10.7% | 11.7% |
| `no_elaborate` | 11.7% | 2.3% |
| `no_answer` | 4.0% | 0.3% |
| **bottom three, share of the MEAN** | **3.2%** | **2.4%** |
| **`solved`, share of the MEAN** | **91.5%** | **91.2%** |

So the corpus is **top-heavy**: eliminating the single largest *failure* mode moves the scalar
by a few thousandths — inside the noise — because the failures were never carrying the mean.
Every step summary and every log line leads with the histogram in counts.

For RL this also fixes which zero-variance mode to worry about: at 62-70% `solved` the common
flat group is **all-K-correct** (saturation), not all-K-failed.

For an RL step there is a second number that decides whether anything happened:
**`gradient_fraction`**, the share of groups whose K rollouts did not all score the same. GRPO
normalises within a group, so a group with no spread contributes exactly zero gradient. A step
with a small gradient fraction trained on a fraction of its nominal batch, and no loss curve
will tell you that.

---

## Watching a run

```bash
python3 viz/serve.py --port 8770        # then open http://127.0.0.1:8770
```

Two routes: `/` is the dashboard, `/api/state` is the same thing as JSON. It holds no state,
so it can be started and killed at any point in a multi-day run without touching it. The page
polls every 10 s; the SLURM half of each response is cached for a few seconds so a browser
does not become an ssh round-trip per request on the socket the driver is also using.

**It binds to localhost.** This VM holds live ControlMasters to two HPC machines and the
endpoint reports queue contents and absolute paths; VS Code forwards a localhost port on its
own, which covers the intended case without opening anything. `--host 0.0.0.0` exists and is
a deliberate act.

What it shows: the phase pipeline and which epoch is in it, RL steps finished against the
target, the checkpointed step a resume would start from, the reservation and its time left
(or SLURM's current start estimate while it is queued), whether a driver process still holds
the run lock, and mean reward per step. **With no finished steps it says so** rather than
drawing an empty axis, which would read as "reward is zero".

---

## One RL phase, several reservations

A step is ~2 h and `rl.cluster.time_limit` is 24 h, so `steps_per_epoch: 20` is ~40 h and **no
single `sbatch` finishes the phase**. `rl.launch` is therefore a chain: submit, wait, and if
the wall arrived before the step target, submit again. `trainer.resume_mode: auto` picks up
the newest checkpoint under `default_local_dir`, which lives on `$SCRATCH` and outlives the
job — and `rl.save_every_steps` is what puts one there every step instead of only at the end.

**The chain advances on PROGRESS, not on the exit state.** Resubmitting on `TIMEOUT` alone
would also resubmit a job that dies in 60 seconds on a bad path, and each retry costs a fresh
~30 h queue wait to fail identically. So a reservation earns the next one only by advancing
verl's global step. A config error advances nothing and stops the chain on the first attempt.
`rl.cluster.max_reservations` caps the ones that *are* working.

A restarted driver **adopts** rather than resubmits: the job id is recorded in
`<run_dir>/slurm_job.txt` on both the VM and the cluster, and a still-queued one is waited on
instead of double-booking the allocation. So the foreground `interleave.py step` process can
be killed and restarted — for a dropped session, a reboot, or a code fix — without losing the
reservation's place in the queue.

---

## Before the first real epoch

Five things, in order. The first three cost no GPU.

1. **`tests/test_units.py`** — the token/mask accounting, the parser, the shim, the phase
   machine, and the reservation chain.
2. **`verify`** — splits, disjointness, paths, and that the generated harness-evolution config
   loads under *that package's own loader*.
3. **`verify --parity`**, on the cluster — the tokenization and tool-parser checks above.
4. **`cluster/verify_epoch_config.slurm`** — 20 minutes, and it BACKFILLS. It composes *the
   epoch's own* `verl.yaml` with `run_rl_phase.sh`'s exact overrides, resolves every path
   against the compute node, checks the token builder the agent loop will really encode with,
   and checks that the grading subprocess has an interpreter that can import `lean_interact`.
   `verify --parity` and `verify_verl_api.slurm` both check the *base* config; every defect
   that has actually killed a reservation lived in the rendered one.
5. **`evolve.py controls`** runs automatically at the start of every evolution phase, and it
   is the one that changes how everything else reads: it measures the achievable ceiling on
   the task set (score gold against gold) and the false-equivalence rate of the predicate the
   top two outcomes rest on. Without it the ceiling is *assumed* to be 1.0.

---

## Prerequisites, and the one that is not code

- a vLLM server for the epoch's policy, reachable by the evolution phase and the gate
  (`serving.backend`, default `handoff` — the same contract `harness_runner/server.sbatch`
  and `keeper.sh` already use);
- `verl` installed on the training allocation, with vLLM;
- `module load hpc-apptainer`, a prebuilt Mathlib, and `lean-interact` for the semantic pass;
- `harness_evolution`'s own prerequisites, including **`tools/fix-lean-tools.sh`** and
  `export PATH=$HOME/.local/hevo-bin:$PATH`. Sixteen of the agent's 23 Lean tools were
  silently dead once; fixing that was worth more than any harness change.

**A cluster of another CPU architecture needs its own builds.** The container image, the Mathlib
`.olean`s and the vibe/mcp venvs cannot be copied between architectures; they must be rebuilt. `verify` checks each path
in `cluster.env` and names the one that is wrong.

---

## Honest limits

Stated in full in `DESIGN.md` §10. The three worth knowing before reading any number:

- **Nothing here has been run against a GPU.** What is tested on a plain host is the logic
  that does not need one. `verify --parity` and the first epoch's smoke are what must pass on
  the cluster before an epoch is believed.
- **The gate is one number on 500 problems at K=1.** It catches a pair that got *worse*; it
  does not certify that a pair got better.
- **Faithfulness is a placeholder.** `reward.proof_follows_argument` returns 1.0
  unconditionally, so the top band is flat. A real metric changes past numbers, so it may only
  be introduced at an epoch boundary.
