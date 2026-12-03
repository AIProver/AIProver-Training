# Bring-up: getting the interleaved RL + hevo loop to run end to end

> **READ THIS BEFORE DEBUGGING ANYTHING, AND UPDATE IT AFTER EVERY CHECK.**
> This project has re-derived the same facts across sessions — which vLLM backend serves the
> checkpoint, whether verl's reward hook is `__call__` or `run_single`, what `$BASE_MODEL`
> points at — and two of those re-derivations got the WRONG answer the second time. A row here
> with a SLURM job id is evidence; a row without one is a claim.
>
> **New session? Also read the tail of `CONVERSATION_LOG.md`** (next to this file). A hook
> appends every user prompt and Claude reply to it after every turn, across sessions, so a
> disconnect no longer loses what was decided. Tool output is not in it; evidence stays here.

`PLAN.md` is the design (S1–S5). This is the execution tracker for S5c — **one complete epoch
of `interleave.py`: RL → evolution → gate.** Nothing in this repo has ever done that.

**The rule: each stage proves one thing, and is cheaper than the stage after it.** A stage that
has not passed does not unblock the next. Status is updated in place.

---

> **See also** `GRPO_CREDIT_ASSIGNMENT.md` -- why one scalar reward on a many-turn agentic
> rollout is sound, what was verified in the code (loss mask, Dr. GRPO advantage), and the one
> number that decides whether a step taught anything (`gradient_fraction`). Read it before
> touching the reward.

## Where it actually stands (2026-09-15)

| stage | proves | cost | status |
|---|---|---|---|
| **0. units** | token stream, parsers, reward table, workspace contract | seconds | **PASS** — 384 checks |
| **1. verify** | every path resolves, batch shapes legal, cross-machine agreement | seconds | **PASS** |
| **2. startup** | container, verl, imports, config + model ON a GPU node | ~3 min, 1 node | **PASS** — job 998409, exit 0 |
| **3. RL smoke** | rollouts, tools, Lean, reward, actor update, checkpoint | ~1 h, 8 nodes | **PASS (with the known TP=8 caveat) 2026-09-16 — job 999719 closed TWO full steps: reward → backprop → checkpoint → weight sync → rollouts on the updated policy, 2 checkpoints on disk; the job then exited 1 in the NEXT `wake_up` (B3, TP=8). Real-problem rollouts: 998903, 0.650 vs C 0.7677** |
| **4. A/B vs ablation C** | does the RL path reproduce C's accuracy on C's own problems | ~2 h, 16 nodes | **QUEUED** — job 998422, restaged in place 10:31 with the slot fix (PENDING before and after) |
| **5. serve a policy** | vLLM answers from `serve_path`, base + LoRA adapter | ~10 min, 8 nodes | **GREEN 2026-09-16 — job 1000538, exit 0. TP=8, the FULL 1,048,576 context, 2,076,800-token KV cache, `ready` at 10:04:10, scored 296+1019 positions and shut down clean. The LoRA-adapter path is still unproven (base only).** |
| **6. evolution phase** | hevo runs one round against the served policy | ~2 h | **NOT STARTED** |
| **7. gate** | both pairs scored on `joint_dev`, epoch kept or rolled back | ~1 h | **NOT STARTED** |
| **8. one full epoch** | `interleave.py step` × 3 with no human in the loop | ~6 h | **NOT STARTED** |

**Stages 0–2 are green. Stage 3 onward is unproven.** Everything below stage 3 is a claim about
code that has not executed since it was changed.

---

## Stage 5 (serving) — the startup failure, and what it is NOT (2026-09-16)

Four attempts, all dying in vLLM's `_check_enough_kv_cache_memory`:

| job | max_model_len | eager | died with |
|---|---|---|---|
| 1000354 | 1,048,576 | no | needed 22.5 GiB > available |
| 1000380 | 65,536 | no | **No available memory for the cache blocks** |
| 1000394 | 65,536 | **yes** | **No available memory for the cache blocks** |
| 1000430 | 1,048,576 | yes | never started — pre-flight false positive (my awk bug, fixed) |

`No available memory for the cache blocks` is the FIRST of the two raises in that function, and
it fires only on `available_memory <= 0`. `get_kv_cache_configs` checks EVERY worker, so at least
one rank profiled at or below zero while the one rank Ray chose to print (TP1) reported 26.32 GiB.

### Two hypotheses killed today

**A leftover process on a reused node.** Dead. `serve_policy_clustera.slurm` now runs an `srun`
pre-flight across the whole allocation before Ray starts; job 1000430 reported 0, 4, 2 and 5 MiB
in use on the four GPUs. Every GPU is clean. (Cost: 27 s, versus ten minutes to reach the same
verdict by loading 222 GiB first. The check stays.)

**"Job 953603 already served this at 1M, so something regressed."** False, and the claim was
mine — `serve_policy_clustera.slurm`'s header said so. 953603's own log: `'max_model_len': 8192`.
The 1,170,032 tokens everyone has been quoting is the cache's CAPACITY, not a context length.
**This model has never been demonstrated to start at `max_model_len: 1048576`.** Header corrected.

### What job 1000434 actually proved (dedup off, 1M, eager)

All four ranks healthy -- **26.11 / 25.95 / 25.36 / 25.44 GiB** -- and the engine cleared the
check it had been dying in: `GPU KV cache size: 1,181,888 tokens` at `max_model_len=1,048,576`.
Then:

    ready   : 2026-09-16T08:31:30-05:00          <- the server came up and answered /v1/models
    ... one second later, on the FIRST request ...
    RuntimeError: Worker failed with error 'CUDA out of memory. Tried to allocate 4.00 GiB.
    GPU 0 has a total capacity of 95.00 GiB of which 4.91 GiB is free.'

So **the serving path works**; the memory policy did not. The arithmetic is fixed and leaves no
choice at TP=4:

| | GiB |
|---|---|
| total per GH200 | 95.00 |
| `gpu_memory_utilization 0.9` budget | 85.50 |
| weights + non-torch (measured) | 58.30 |
| remainder, ALL of which vLLM gives to KV | 26.00 |
| one 1,048,576-token request needs (23.0 KiB/token) | ~24.70 |
| left for every transient | **4.91** |
| largest transient observed (23,747-token chunked prefill) | **4.00** |

Two conclusions that cost four jobs to learn:

1. **Lowering `--max-model-len` frees nothing.** vLLM sizes the KV cache from the *budget*, not
   from the context. 65,536 freed exactly zero bytes (1000380, 1000394). Every hour spent
   lowering that number was wasted.
2. **vLLM's profiler under-estimates MLA chunked prefill by ~2x.** It measured 1.83 GiB of peak
   activation and then the real thing asked for 4.00 GiB. A budget set from that profile is one
   that starts and cannot serve.

The fix is `--kv-cache-memory` (vLLM's own log recommends it), now a `KV_CACHE_BYTES` knob, with
both it and the context derived from TP in `serve_policy_clustera.slurm`:

* **TP=4** -> `max_model_len 524288`, `kv_cache_memory 14 GiB` (~638k tokens), ~22 GiB free.
  512k is 2.6x the harness's 200,000 compaction threshold, which is the number
  `serve-full-context-length` was actually protecting: an endpoint capped AT the threshold
  rejects a request that is already over it. It is NOT the full 1M, and that is a measured
  trade, not a preference.
* **TP=8** -> the full 1,048,576, since weights fall to 27.8 GiB/GPU and everything fits.

Job 1000467 runs the TP=4 policy end to end.

### The better answer, which TP was hiding: PP=4 keeps the full 1M

**MLA's KV cache is not sharded by tensor parallelism.** The latent has no head dimension, so
every TP rank holds a full copy. From the checkpoint's own config: `kv_lora_rank 256 +
qk_rope_head_dim 64 = 320` dims x 2 bytes x **36 layers** = 22.5 KiB/token -- which is precisely
the measured 23,570 B/token (25.95 GiB <-> 1,181,888 tokens) and precisely the "22.5 GiB is
needed" in job 1000354's error. Adding TP ranks buys weight capacity and zero KV capacity.

**Pipeline parallelism splits layers, and the KV cache goes with them.** At PP=4 each GPU holds
9 of 36 layers:

| | TP=4 | PP=4 |
|---|---|---|
| weights per GPU | 55.6 GiB | 55.6 GiB |
| KV for a full 1,048,576-token context | 22.5 GiB | **5.6 GiB** |
| total | 78.1 | 61.2 |
| free of 95.0 | 16.9 (and only 4.9 inside the 0.9 budget) | **~34** |

So the full 1M context fits on the SAME four nodes with room to spare -- the 512k compromise is
an artifact of choosing TP, not a property of the hardware. PP is also the friendlier choice
across InfiniBand: it ships layer-boundary activations, not an all-reduce per layer.

Precedent: the official fp8 Leanstral is already served on ClusterA at `--pipeline-parallel-size 2`
on 2 nodes at the full 1M (`~/leanstral_clustera_vllm.slurm`, job 940541) -- the same reason, never
named as such. The open risk is that the bf16 dir resolves as a Mistral3 vision wrapper, and PP
support is per-architecture; that failure is immediate and cheap, unlike the ten-minute ones.

### GREEN: job 1000538, TP=8, the full 1M context

    memory  : TP=8 PP=1 gpus=8 weights=28467Mi avail=45633Mi max_model_len=1048576
              need=23040Mi kv=45633Mi
    GPU KV cache size: 2,076,800 tokens
    Application startup complete.
    ready   : 2026-09-16T10:04:10-05:00
    done    : rc=0

Exit 0 in 9:36. The computed plan predicted every number. Stage 5 is green at the full context
-- no compromise on `serve-full-context-length` was needed after all, only the right topology.

**Still unproven: the LoRA-adapter path.** 1000538 served the BASE model. Epoch >= 1 serves
`--enable-lora --max-lora-rank 32`, which loads the adapter AFTER the base weights are resident.
That has never run, and it is the next serving risk.

### About the "DIVERGES" verdict -- it is the fix WORKING, not a defect

The parity scoring in the same job reported `verdict: DIVERGES`, `mean_abs_delta` 0.55, with
`median_abs_delta` 0.015 (half the positions agree to within 0.015 nats; a 6-7% tail diverges
hard). **This is expected and must not be read as a serving problem:**

    turns.json  captured  2026-09-15 13:09     <- the recording
    config.json rewritten 2026-09-15 13:43     <- fix_leanstral_config.py, 34 min LATER

The recording is of the PRE-FIX model. Scoring it against the post-fix checkpoint necessarily
diverges -- a "MATCHES" here would have meant the config fix changed nothing. The behavioural
samples in the same log make it concrete:

| | pre-fix recording | post-fix server |
|---|---|---|
| opens with `[THINK]` | no -- starts mid-thought, emits a bare `[/THINK]` | **4/4** |
| problem path | invents `/tmp/problem.txt` | **`/tmp/agent_workspace/proj/problem.txt`, 4/4** |
| `mean_rl_logprob` vs `mean_ref_logprob` | -0.449 | -0.857 (the ref did not choose these tokens) |

Both pre-fix symptoms are the known ones: thinking dropped by the shim, and the mis-converted
checkpoint's degraded behaviour. The fixed model does neither.

`parity_reference.slurm` now prints a STALE BASELINE banner when `config.json` is newer than
`turns.json`, because the script's own verdict line ("the RL engine is not computing the model
the known-good loader computes") reads like a fresh defect and would cost the next session a day.
A real parity check needs turns re-recorded on the current config.

### The correction: the transient is 14.3 GiB, and TP=4 cannot serve at ANY context

Job 1000467 ran the computed TP=4 plan. It behaved exactly as designed -- fell back to 524288,
applied `--kv-cache-memory 22831693824` (990,944 tokens), left 6 GiB in reserve -- and OOMed on
the SAME 4.00 GiB allocation. The number that matters is in the error:

    this process has 89.85 GiB memory in use     (the plan predicted 79.6)

With a 21.26 GiB cache and 58.3 GiB of weights+overhead, the prefill transient is **14.3 GiB**,
not the 1.83 GiB vLLM profiled. An **8x** under-count, not 2x. At TP=4 the full budget is then

    55.6 weights + 2.7 overhead + 22.5 KV (1M) + 14.3 transient = 95.1 GiB   on a 95.0 GiB card

short by a rounding error, which is why every TP=4 attempt died and why lowering the context
never rescued it: 262144 is the most TP=4 can serve, and that is only 1.31x the 200,000
compaction threshold -- the margin whose absence `serve-full-context-length` was written about.

**TP=8 fixes both terms at once.** The transient shards with TP (per-GPU activations shrink as
the hidden dim splits), so it halves along with the weights:

| | TP=4 | TP=8 |
|---|---|---|
| weights + overhead | 58.3 | 31.2 |
| KV for the full 1,048,576 context | 22.5 | 22.5 (replicated -- TP never shards MLA) |
| prefill transient | 14.3 | ~7.2 |
| **free of 95.0** | **-0.1** | **+34** |

So `serve_policy_clustera.slurm` is now `-N 8`, `TP=8`, full 1M, with `RESERVE_MIB=86016/TP` --
1.5x the transient measured at that width, scaled rather than guessed. This also matches the RL
phase's topology instead of diverging from it. Job 1000538 runs it.

### A hypothesis this hands to B3, for free

B3 (`rl-tp8-memory-ceiling-is-the-wake-not-util`) says the RL rollout engine sits at ~92 of 95
GiB in every configuration and fails *stochastically* in `wake_up`/`update_weights`. That is the
signature of an unbudgeted transient, and we have now measured one: 14.3 GiB at TP=4, so ~3.6
GiB at the RL phase's TP=16. Colocated, the arithmetic is 13.9 weights + 35.65 KV (`rl.rollout
.gpu_memory_utilization 0.55`) + the FSDP actor + a 3.6 GiB prefill spike nobody reserved for --
which is exactly "92/95, and it depends on timing".

If so, the lever is `kv_cache_memory` on the rollout engine, not another utilization sweep (the
memory explicitly says do not sweep util again, and this is why sweeping never converged: util
moves weights+KV together and never reserves for the transient). NOT ACTED ON -- the interleaved
loop comes first, and stage 3 is already green at TP=8. Recorded so it is not re-derived.

PP was the wrong turn and the note in the script says so: PP=4/TP=1 on four nodes saves 17 GiB of
cache and gives it straight back as transient, because with TP=1 nothing shards the hidden
dimension. PP pays only alongside TP, and TP=8 already fits.


953603's per-rank numbers are the baseline worth keeping:

    Free memory on device (90.58/95.0 GiB) on startup
    Desired GPU memory utilization is (0.9, 85.5 GiB)
    Actual usage is 58.49 GiB (weights + non-torch), 1.89 GiB peak activation
    -> Available KV cache memory: 25.11-25.74 GiB   (TP0..TP3, all four healthy)

Today's TP1 figure of 26.32 GiB sits right on that line. So the rank that printed is FINE; the
profiling is not broken in general. The failure is one specific rank, and Ray's log dedup is why
we have never seen it: identical lines collapse to `[repeated 3x across cluster]` and it prints
one sample — necessarily one of the three healthy ranks. `RAY_DEDUP_LOGS=0` is now set in the
container env, so every rank prints its own line. Job 1000434 (1M, eager, dedup off) is the run
that will finally name the starved rank.

---

## The bigger blocker, found while the serving jobs queued: THERE IS NO ADAPTER (2026-09-16)

Stage 3 is green -- job 999719 trained two real steps and checkpointed both. What it did **not**
produce is anything the rest of the loop can serve. The checkpoint contains:

    global_step_2/actor/
        model_world_size_8_rank_{0..7}.pt      29.7 GB each -- 238 GB for ONE step
        lora_train_meta.json                   {"r": 32, "lora_alpha": 64}
        huggingface/                           config.json + tekken.json. No weights.

`rl._latest_adapter` looks for `adapter_model.safetensors` *by content*, deliberately. **verl
never writes one.** Its only `save_pretrained` path is `should_save_hf_model`, and that
reconstructs a FULL base model from the config and saves that (`fsdp_checkpoint_manager.py
:422-462`) -- a 222 GB model, not an adapter. So `collect()` returns `adapter=None`,
`RLResult.ok` is False, and **every epoch would report "the policy did not move"** while the
trained weights sat on disk. Stages 6, 7 and 8 could never have run.

Three defects, one root, all fixed together:

| | symptom | fix |
|---|---|---|
| no PEFT adapter is ever written | `collect()` -> `adapter=None`, loop cannot advance | export step in `run_rl_phase.sh` |
| 238 GB per checkpoint x 3 kept x 20 steps x 9 epochs | ~43 TB of duplicated FROZEN weights on purge-eligible scratch | `actor.checkpoint.save_lora_only` |
| `Cluster.pull` rsyncs the whole run root, **no excludes, 900 s timeout** | the pull would time out and fail the phase | falls out of the above |

The base is frozen, so everything in those shards except the `lora_`/`.adapter_` keys is a
byte-identical copy of the base model. `save_lora_only` filters exactly those keys
(`fsdp_checkpoint_manager.py:322-326`), and **resume still works** -- the load path detects a
LoRA-only state dict and loads it with `strict=False` (`:216-217`). That was checked before
enabling it, not after.

The export uses the supported route, `verl.model_merger`: `save_lora_adapter` gathers the
`lora_` keys, reads rank/alpha from the `lora_train_meta.json` already sitting beside them, and
writes `adapter_model.safetensors` + `adapter_config.json` (`base_model_merger.py:311-419`). It
runs in the RL job, not on the VM, because the VM has no torch and apptainer is
compute-node-only. It runs even when training exited non-zero -- a wall-clock kill still leaves
usable steps -- but it never changes `$RC` in either direction.

Locked in by `test_actor_saves_lora_only` and `test_rl_phase_script_exports_an_adapter`
(**424 checks pass, 0 fail**).

> **Run the VM side with `/home/USER/lean_env/bin/python3`, not bare `python3`.** The system
> interpreter carries ONLY PyYAML -- no pandas, pyarrow, numpy or torch. With it,
> `prepare_trivial_smoke.py` dies at `write_dataset` ("pandas is required to write verl's
> dataset parquet") and the suite reports `413 passed, 1 failed -- torch present for the reward
> test`. That failure is NOT an environment gap to be tolerated, which is what it was called
> here earlier; it is the wrong interpreter, and under `lean_env` the reward test runs and
> contributes 11 further checks. `vibe_env`, `mcp_env` and `gauss_env` do NOT have these
> packages either.

### Two defects found IN THE FIX, before it ran (2026-09-16)

Verifying the export rather than trusting it turned up two blockers, both deterministic:

**1. `python -m verl.model_merger merge` cannot run on this model.** The documented command
assembles the sharded state dict -- cheap, and all we want -- then hands it to
`save_hf_model_and_tokenizer`, which does `from_config(...).to_empty(device="cpu")`: a FULL 119B
bf16 model, **~238 GB of host RAM on nodes that report 122.87 GiB**, followed by a
`save_pretrained` of another ~222 GB. The adapter is written as a side effect one line BEFORE
the part that OOMs (`base_model_merger.py:419`).
Replaced with `cluster/export_lora_adapter.py`, which calls verl's tested shard-merging
(`_load_and_merge_state_dicts`, DTensor placement handling included) and then `save_lora_adapter`
directly. Peak memory is the size of the LoRA tensors. Enforced by an AST check in the tests:
the exporter may not call `save_hf_model_and_tokenizer`, `merge_and_save`, `to_empty` or
`from_config`.

**2. The exported adapter would have crashed epoch 1.** verl derives `target_modules` from the
weight names it finds -- `lora_key.split(".")[-3]` -- producing a bare list:

    [q_a_proj, q_b_proj, kv_a_proj_with_mqa, kv_b_proj, o_proj, gate_proj, up_proj, down_proj]

`policy.lora_target_modules` is a REGEX STRING, and `rl._assert_adapter_matches` compares the
two: a list never equals a string, so epoch 1 dies with "the adapter targets [...] but this
config asks for (?!.*vision_tower)...". The derived list is also imprecise -- bare `gate_proj`
matches the ROUTED experts and the dense MLP, which carry no trained weights, while the regex
selects only `shared_experts.gate_proj`. The exporter now rewrites the field to the configured
regex (PEFT treats a str as a regex), preserving verl's rank/alpha.

`test_exported_adapter_round_trips_into_the_next_epoch` proves the loop closes offline: the
rewritten config is ACCEPTED by `_assert_adapter_matches`, and verl's derived list is REJECTED
by it -- so the bug was real and is now closed.

**Suite: 428 checks, 0 failures** (under `lean_env`).

### PROVEN ON HARDWARE -- job 1000674, exit 0 (2026-09-16)

    [export] world_size=8 shards=8 mesh=(8,)
    [export] 576 LoRA tensors of 576 total
    [export] wrote .../global_step_2/actor/lora_adapter/adapter_model.safetensors (104.9 MiB)
    [export] target_modules: ['gate_proj','o_proj','down_proj','kv_a_proj_with_mqa',
             'kv_b_proj','q_b_proj','up_proj','q_a_proj'] -> the configured regex
    === adapter exported: 105M
    === rlhevo RL phase exited 0

| | before | after |
|---|---|---|
| checkpoint on disk | 238 GB | **338 MB** |
| LoRA tensors in the shard | -- | **576 of 576** (nothing but LoRA is saved) |
| PEFT adapter | none, and the loop could not advance | **104.9 MiB** |
| `target_modules` | verl's 8 bare names -> epoch 1 raises | the configured regex |

verl's derived list came back as EXACTLY the eight names predicted, `gate_proj`/`up_proj`/
`down_proj` included -- so that epoch-1 blocker was real, not theoretical. Adapter config is
well formed: `r 32`, `lora_alpha 64`, `peft_type LORA`.

**Step records.** step 1 `{solved: 4, compiles: 4}` mean 0.65; step 2 `{solved: 8}` mean 1.00;
`truncated 0`, `no_model_call 0`, `groups_degenerate 0`, regrade 8/8 host-graded with 0 infra
failures, `semantic_ok`. **`gradient_fraction` was 0.0 in BOTH steps**, so NO GRADIENT WAS EVER
APPLIED: the 0.65 -> 1.00 move is sampling variance, not learning. That is expected for trivial
tasks -- `prepare_trivial_smoke.py` says so -- and it is a live demonstration of the failure
mode in `GRPO_CREDIT_ASSIGNMENT.md`: a step can report mean_reward 1.0 while training on
nothing. This run proves the PLUMBING and says nothing about whether RL improves the policy.

### A third bug, found by reading the run rather than trusting it

    WARNING: step 1: 8 rollouts called the model and none wrote a Lean file.
             ... it is ALSO what a failed FSDP->vLLM weight sync would look like.

It fired while the grader was recording 4 `solved` and 4 `compiles` with `semantic_ok`. Cause:
the check read `row["solution_lean"]`, and **nothing in the codebase has ever set that key** --
grep finds exactly one reference, the line itself. So `wrote` was permanently 0 and the warning
fired on every first step in which anything called the model. A check that cannot pass is worse
than no check, and this one points at the most expensive thing here to re-verify. It now derives
from the graded outcome (`!= "no_answer"`). Locked by
`test_dead_sync_warning_reads_the_graded_outcome`; **suite 431 checks, 0 failures**.

A sweep for other read-but-never-written keys across `rlhevo/` and `interleave.py` found no
further instances: the remaining hits are verl/OpenAI/dataset fields or intentional defaults
(`rollout_nodes` is 0 under colocation, `path_by_system` is documented as removed).

### A durability risk, NOT acted on -- it needs a human decision

`interleave.py verify` says `policy.serve_path` sits on `$SCRATCH`, which HPC purges by access
age, and advises staging it to `/work`. The numbers say do not do that blindly:

    serve_path                223 GB
    /work quota               755.7 G used of 1000 G  ->  ~244 GB free

Moving it would leave ~21 GB of a 1 TB quota, on the filesystem that also holds the FUSED
training checkpoint, the containers and `verlenv`. The purge risk is real but slow-moving and
the file is read by every serving job; filling the quota to 98% is neither. Flagged, not done.

### The full-loop smoke, staged and verified (not yet run)

`/home/USER/rlhevo_trivial/config.trivial_loop.yaml` -- one epoch, one evolution round, on the
24 trivial tasks. `interleave.py --config <that> verify` now ends `OK. Next: interleave.py run`.
It exercises every remaining stage: RL (2 steps) -> serve the ADAPTER -> evolution -> gate ->
keep or roll back.

Derived from `prepare_trivial_smoke.py`'s config, which is RL-only, so three things had to
change -- and the verifier found all three before anything ran:

| | was | now | why |
|---|---|---|---|
| `evolution.rounds`, `epochs` | 6, 9 | 1, 1 | each round drives the Opus mutator at high effort and spends real quota |
| `paths.workspace_root` | `/scratch/...` | `/home/USER/rlhevo_ws_trivial` | the loop is driven from the VM and evolution runs rollouts locally; the RL phase re-anchors it onto the node via `AGENT_WS_ROOT` (`reanchor_hevo_config.py:49`) |
| `splits` + `task_set.per_domain` | 2 / 8 | 6 / 2 | `interleave.py:1100` requires `harness_dev >= per_domain * 3` |
| `evolution.overrides.rollout.timeout` | 1200 | 5400 | **below the harness's 4900s landing budget every rollout is killed mid-landing, writes `Work.lean` but no `result.json`, and EVERY reward reads as "wrote nothing"** -- a broken harness would have looked like a broken policy |

The timeout is a ceiling, not a wait: today's trivial rollouts finished in 195-270s, so the
headroom costs nothing.

### Still not proven

* **Serving the ADAPTER** (`--enable-lora` on MLA projections and shared experts). Job 1001050
  is queued for it. vLLM applies LoRA only to layer types it supports, and that question cannot
  be answered from the login node -- vLLM lives inside the `.sif` and apptainer is
  compute-node-only.
* **That RL learns anything.** Everything green so far is plumbing.

---

## First live run of the full loop (2026-09-16, afternoon)

`interleave.py --config /home/USER/rlhevo_trivial/config.trivial_loop.yaml run` -- one epoch,
one evolution round, on the trivial corpus: RL (2 steps) -> serve the adapter -> evolution ->
gate. The first end-to-end exercise of everything previously verified only standalone.

Three things blocked the launch, none of them in the reward:

| blocker | cause | fix |
|---|---|---|
| `verify`: VM 19 GB free, needs 20 | disk at 89% | removed only regenerable scratch (a vLLM source extraction, two transformers copies, the pip cache). Now at exactly 20 -- **no headroom for a longer run** |
| RL job 1001423 went to `gh` | the trivial config inherited production's `partition: gh` -- 571/576 allocated, 408 queued, i.e. days | `gh-dev` |
| a 24 h wall that gh-dev would reject | production omits `time_limit`, so `rl.launch` falls back to `24:00:00`; gh-dev's MaxWall is 2 h | `01:00:00` for RL, `02:00:00` for serving |

The RL-only smoke never met the last two because it is submitted by a hand-written `sbatch -p
gh-dev -t 01:00:00`. The loop submits through `rl.launch`, which reads the config.
`prepare_trivial_smoke.py` now writes both keys, so a trivial config is loop-ready as generated.

The driver also recovered cleanly from being killed mid-launch: it broke the stale lock the dead
process left and resumed epoch 0 at `RL_RUNNING` rather than restarting.

**Current state:** RL job 1001428 PENDING on gh-dev (8 nodes), estimated 17:50. Two other
users' 8-node jobs are ahead of it; 8 nodes is the TP=8 floor for RL and 40% of the partition.

Found while clearing space: `/tmp/claude-908555/CONVERSATION_LOG.md.bak`, the backup taken
BEFORE the tokens were redacted, still held all four PATs. Deleted.

---

## The blockers, in the order they will bite

### B1. The serving path  ← was blocking stages 5–8; **BUILT 2026-09-15, NOT YET RUN**

`cluster/serve_policy_clustera.slurm` now exists: 4 × GH200 at TP=4, a Ray cluster spanning them
(the bring-up lifted line-for-line from `run_rl_phase.sh`, including the SIGBUS/object-store and
`python3 -m ray.scripts.scripts` lessons), vLLM inside the apptainer container, 1M context,
mistral tool+reasoning parsers, and base+LoRA via `--lora-modules`. It refuses a FUSED
checkpoint up front rather than discovering it after a four-node allocation is granted.

`serving._launch` was ALSO broken and is now fixed: it ran `subprocess.run(["sbatch", ...])`
on a VM that **has no `sbatch`**, so the `slurm` backend raised `FileNotFoundError` the moment
it was selected — and nothing selected it, so nobody noticed. It now submits through
`remote.Cluster.sbatch`, polls the handoff on the cluster, points a local forward at the compute
node with `Forwards.to_handoff` (which refuses a handoff whose jobid is not ours — that is what
stops a PREVIOUS epoch's server from answering with the wrong weights), and `release()` cancels
over ssh instead of calling a local `scancel` that also does not exist.

`config.yaml` is now `serving.backend: slurm` — `handoff` waits for an operator and is wrong for
an unattended multi-day run. **Everything in this block is unrun code.** Stage 5 is what tests it.

**Do not put serving on ClusterB.** Its queue is far worse than ClusterA's; the user ruled it out
explicitly. The only thing ClusterB had going for it was that TP=4 fits one h100 node.

### B2. The serving checkpoint is on purge-eligible scratch  ← risks stage 5
`policy.serve_path` = `/scratch/PROJECT/USER/leanstral_hf_bf16_unpacked`, 223 GB, the ONLY
per-expert copy, last accessed 2026-08-30. ClusterA `$SCRATCH` IS reachable from ClusterA, so this is
purge protection rather than a hard blocker (it would be a blocker if serving moved to
ClusterB, since `$SCRATCH` is per-cluster). Stage it to `/work` (266 GB of quota free) or
rebuild with `cluster/unpack_experts.slurm` (~3 h). Blocked while the smoke holds the one
`gh-dev` job slot (`qdevelopment` MaxJobsPU = 1).

### B3. TP=8 fails stochastically  ← affects stage 3 only
The fast smoke runs 8 nodes at TP=8, which manages 1–3 of 5 steps. Everything stage 3 is FOR
(rollouts, tools, Lean, reward) happens before the actor update, so a TP=8 OOM at the end is
not a regression. Stage 4 at TP=16 is the one that must close the step.

### B4. `gh` is 400+ jobs deep  ← affects stage 4 and everything after
16-node requests have no start estimate. `gh-dev` is capped at 8 nodes / 2 h / 1 job.
This is the throughput limit on the whole plan, not a code problem.

### B5. VM root disk — MEASURED, ACCEPTED, revisit at epoch 7

**Measured 2026-09-15, replacing a guess.** One problem workspace is **~850 KB**
(`result.json` 296 KB, `proj/` 152 KB, agent.log, problem.txt) — there is **no per-workspace
`.lake`**, because Mathlib is mounted read-only and only `Work.lean` is built. So:

    300 problems x 850 KB  ~=  250 MB / round
    x rounds: 6            ~=  1.5 GB / epoch
    x 9 epochs             ~= 13.5 GB      + 0.4-4.7 GB of memory tree  =  14-18 GB

Against ~24 GB free that **fits**, with the margin running out around **epoch 7-8**.
`want_vm_gb` accordingly moved 25 → **20**: the old number carried the "several GB per epoch of
memory tree" reasoning, which was wrong by 4-40x, and a check nobody can satisfy gets ignored.

**Why the workspaces cannot simply go on cluster scratch** (asked directly, checked directly):
the VM has **no Lustre/NFS mount and no sshfs** — `/scratch` and `/work` do not exist on it. The
evolution phase runs here because the **mutator shells out to the Claude Code CLI**, which lives
here with the user's credentials. Only the ROLLOUTS could move, which is the right long-term fix
and the same split the RL phase already uses (hevo's rollout and grading machinery ALREADY runs
on ClusterA during RL). `loop.run_round` calls `evaluate.run_rollouts` in-process, so it needs a
remote seam like `rl.launch` has.

**Decision (user, 2026-09-15): do nothing now.** It fits through ~epoch 7. Do NOT add workspace
pruning as a stopgap — deleting a workspace the host regrade still needs is what once produced
`host_graded: false` on every rollout and reported **fitness 0.0 for a batch that had compiled**.
Revisit by moving rollouts to the cluster, after stage 5.

### B6. A step is gated by ONE worker's SERIAL queue  ← measured on 1002843, 2026-09-18 15:05
`max_concurrent_rollouts: 16` over 16 agent-loop workers = **1 slot per worker**
(`rl.rollout_slots(16, 16, 32) == 1`, pinned by `tests/test_units.py::test_rollout_slots`).
verl pins all `rollout.n` sessions of a problem to one worker, so with 32 problems each worker
runs **2 problems x 8 = 16 rollouts one after another**, and there is no work-stealing.
Evidence (trace.json mtimes): `Mizar_Computability_056368` rollouts ran 11:53→13:02→14:11
(68.6 min each, back to back); `004201` likewise, six in sequence.

At 5 h 10 min into step 0: 239/256 finished, **effective concurrency 10.6** over the span
(52.8 rollout-hours / 4.98 h), finishing 52, 75, 72, 28, 12 per hour. Only 3 are in flight now,
while 14 have not started: 5 behind 056368, and 8 for a 32nd problem that has not begun. They
all sit in the same worker queues, so 13 of the 16 slots are idle. Rollout
quality is fine (203/237 finished compile, 0 truncated, median 8.9 min, max 73.3 min) —
this is purely scheduling. At this rate a step is 6–10 h, i.e. ~5–8 steps per 48 h reservation
against 177 planned.

The 16 cap is right (KV thrash, see above); the problem is that it is split per worker.
Fix options, not applied (the run is live, user: "dont do something that breaks the RL"):
a global slot pool shared across workers (Ray actor semaphore), or fewer agent workers so
each owns more slots. Either needs a relaunch.

---

## Stage 3, round 2 (2026-09-15 10:15–10:35) — 998421 read, two defects fixed, resubmitted as 998544

**What 998421 proved (its workspaces are kept on scratch):** rollouts are real. 5 finished in the
first ~45 min with genuine verdicts — 3 compile, 1 `contains sorry`, 1 `no answer written` (turn
limit 90). Thinking was on (49–70 reasoning entries per rollout). GPUs 99–100% on 7 of 8 nodes.
`[agent-loop] verl gave ContinuousTokenBuilder; encoding with MistralContinuousTokenBuilder` DID
appear, so the builder override fires — the open question below is closed.

**verl's `pending/running/finished` line counts PROMPTS, not rollouts**
(`verl/trainer/ppo/v1/replay_buffer.py:87`), and our reward barrier parks every session until all
`problems x rollouts` have arrived. So `running: 4, finished: 0` for 50 minutes is EXPECTED, not a
hang. vLLM's stats lines also stop reaching the job log after a while. Read the workspaces
(`result.json` mtimes) and `nvidia-smi`, not those two lines.

**Per-uuid vs ablation C** (`/scratch/PROJECT/USER/ablationC/d05_r08_host_grades.jsonl`, compile
level only — RL's semantic pass had not run):

| uuid | C | RL, job 998421 |
|---|---|---|
| RingTheory_018008 | compiles | compiles, compiles |
| ModelTheory_000035 | contains sorry | no answer (turn limit); 2nd rollout finished, not read |
| ModelTheory_000053 | compiles | contains sorry — **context exhausted** (prompt 148,400 > 147,456) |
| NumberTheory_007058 | compiles | still running at 51 min when cancelled |

No sign of the old 4%-vs-77% divergence, on 5 rollouts. That is not a conclusion.

**Defect 1 — rollout slots were divided by the workers that EXIST, not the ones that get WORK.**
`RLHEVO_ROLLOUT_SLOTS = ceil(cap / agent.num_workers)` = ceil(4/16) = 1. verl pins all `n` sessions
of a prompt to ONE worker (both ModelTheory_000053 rollouts ran on pid 1641720), so every problem's
2nd rollout queued behind its 1st: 4 in flight, step time doubled — and raising the cap to 8 would
STILL have given 1 slot. Fixed: `rl.rollout_slots` divides by `min(num_workers, problems_per_step)`;
production (32 problems >= 16 workers) is unchanged at 1. `prepare_smoke` now sets a smoke's cap to
`problems x rollouts`. 998421's 4th problem could not have finished both rollouts, been graded and
run the actor update before its 11:25 wall, which is why it was cancelled rather than waited out.

**Defect 2 — context exhaustion was invisible.** The shim's "no room to generate" 400 reached the
harness as `agent_error`; the session recorded no error and `truncated: None`, so the step record
would have shown an ordinary policy failure. Fixed: the shim records the error and cuts the trace
(tokens already recorded are kept). It still SCORES as whatever the harness graded — whether a
truncated rollout should be scored at all belongs to the parked reward redesign.

**Seen, not acted on:** rollouts took 747–1,466 s against C's median 232 s (TP=8 per-token latency,
plus the halved concurrency); many model-side `ToolError`s (`path` instead of `file_path`, reading
directories); one reasoning trace fought `lake build Work.lean` ("unknown target"). The last two
are harness behaviour — φ, hevo's to evolve.

**Verified before resubmitting:** 393 unit checks pass (2 new tests cover both defects); the staged
`env.sh` on ClusterA reads `RLHEVO_ROLLOUT_SLOTS=2` for fast2 (cap 8) and ab2 (cap 16); the synced
`shim.py` and `rl.py` that the jobs import carry both fixes.

**What 998544 should show:** vLLM `Running: ~8 reqs`; each problem's two workspaces created within
seconds of each other; `steps/*/summary.json` written roughly one slowest-rollout after start.

**998544, checked 11:41 (18 min in) — the slot fix works.** All 8 workspaces were created at
11:29:39, two per problem, on the same 4 uuids as 998421; 2 `[rollout] rollouts(` lines on each of
4 workers; all 8 still writing `.vibe` session files. vLLM: KV cache 1,046,064 tokens, prefix hit
97.1%, `Running: 3-4 reqs` — the other rollouts are between turns in Lean/bash, not queued.
Staged `env.sh`/`verl.yaml`/`config.yaml` diffed against 998421's: only the intended changes.

**THE JOB LOG IS NOT A RELIABLE SOURCE FOR vLLM STATS OR ROLLOUT LINES.** `slurm_998544.out` held
zero `Engine 000` and zero `[rollout]` lines at 18 min while both were being written. Ray's log
forwarding drops or delays them. Read them where they are written, on each node:
`grep -a "Engine 000: Avg" /tmp/ray/session_latest/logs/worker-*.out` (the engine's worker was on
the first node, c642-031). A watchdog on the slurm log alone can miss them, so silence there proves nothing.

**998544, 11:55 — first 5 of 8 verdicts** (compile level; C = `d05_r08_host_grades.jsonl`):

| uuid | C | 998544 |
|---|---|---|
| RingTheory_018008 | compiles | compiles (1 of 2 in) |
| ModelTheory_000053 | compiles | compiles, 888 chars / **context exhausted** at call 77 (prompt 154,698 > 147,456) |
| ModelTheory_000035 | contains sorry | no answer, turn limit 90 (1 of 2 in) |
| NumberTheory_007058 | compiles | rejected: "every declaration states `True`" (1 of 2 in) |

Elapsed 846–1,409 s; 3 of 5 hit the harness's 90-turn limit. ModelTheory_000053 has now exhausted
the 147k context in 2 of 3 attempts across both jobs.

**Defect 2's fix VERIFIED on the real artifact:** that rollout's `steps/rollouts/*63716c8487/trace.json`
reads `truncated: "context exhausted at call 77"`, the no-room error is in `errors`, and its 10,900
trained tokens are kept.

**THINKING IS ON — verified at the TOKEN level, not from config.** Decoding the recorded
`prompt_ids` of `*183a12a9fa/trace.json` with `tekken.json` (stdlib only: special ids < 1000, the
rest base64 `token_bytes`) shows `[/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]`
at char 52,184 of 61,386 (the system prompt and tool schemas occupy the first ~13k tokens — a
3,000-token window MISSES it). The response carries `[THINK]`; the rollout has 52 reasoning
entries, 33k chars; trained tokens 10.9k–13.1k per rollout.

**Defect 3 — the reasoning_effort guard was a FALSE ALARM on every session.** Every 998544 session
recorded "reasoning_effort 'high' was requested but the token builder carries no
chat_template_kwargs ... thinking OFF". verl passes those kwargs as an OmegaConf DictConfig
(`verl/experimental/agent_loop/agent_loop.py:236`), not a `dict`, so `isinstance(kw, dict)` read the
real "high" as absent — while `dict(self.chat_template_kwargs)` in the builder rendered it correctly.
Cost: any shim error sets `infrastructure_failure: True` in `_extra_info`, so the step record would
flag EVERY rollout as an infrastructure failure. Reward unaffected. Fixed: the guard accepts any
`Mapping`; the test now covers a non-dict mapping both ways. 998544 still runs the old guard —
read its `infrastructure_failure` column with this in mind.

**THE FAST SMOKE CANNOT FIT A WORST-CASE STEP IN gh-dev's 2 h, BY ARITHMETIC.** 998544's last rollout
(NumberTheory_007058 `38fb0d01d1`) was still generating at 85 min — one request at 15 tok/s, 31
turns by 12:25. The harness's 3,700 s "finalize" deadline does NOT stop an agent (it only denies
exploration calls); the runner's `--timeout 5400` (read from the live process, started 11:29:37)
is the real cap, at 12:59:37. The budget is therefore

    ~6 min startup + up to 90 min slowest rollout + grading 8 (Lean + BEq+) + actor update
        vs  120 min wall  (qdevelopment MaxWall 02:00:00, cannot be raised)

so any group with one long rollout leaves ~25 min for grading AND the update. Rollouts here are
4–6x slower than C's (TP=8: a lone request cannot batch, every token is an 8-node all-reduce).
Options, not taken yet: a smoke-only rollout cap (changes what a "killed" rollout means vs C, whose
0/300 were clock-killed), or read the fast smoke for ROLLOUTS + REWARD only and leave the actor
update to the 16-node 3 h run (998422), which is what it was already designated for (B3).

### 998544 OUTCOME (job FAILED 13:05, 1:38 elapsed) — first graded step; actor update OOM

**The step record exists** (`steps/step_0001/summary.json`, written 13:01:09) — the first graded
step of this loop on the real model. Plumbing is green: 8/8 host-graded, 0 missing, 0 infra,
BEq+ ran (`ok 4, skipped 4`), 3 of 4 groups carry gradient, 2 rollouts `truncated` (both correct).
**Then `update_actor` died: `torch.OutOfMemoryError`, tried 3.97 GiB with 3.50 GiB free** at TP=8 —
B3, expected, not a regression. No checkpoint.

**THE NUMBER IS BAD AND IT IS THE REAL FINDING.**

    mean_reward 0.144   (C fitness 0.7677)     solved 0 of 8   (C: 210/300 solved)
    histogram  no_answer 2 / no_elaborate 2 / incomplete 1 / compiles 3
    elapsed    median 1,337 s  (C 232)         history_entries median 172  (C 29)
    hit a limit 4/8  (C 0/300)                 tool mix bash 422 vs m_lean_* 123
    failed tool calls 7-27% per rollout

`read_step.py` against the real record printed all of the above.

**The agent is disoriented FROM ITS FIRST TURN, before any tool output could mislead it.** RingTheory_018008
`242986e6ee`, turn 1, no reasoning block, three parallel calls: `read_file /tmp/problem.txt`,
`/tmp/proj_dir/src/disjointness_of_primitive_type/Names.lean`, `/tmp/proj_dir/src/TacticsInLean/Problem2.lean`
— the prompt names `/tmp/agent_workspace/proj/Work.lean` explicitly; `/tmp/proj_dir` exists nowhere.
Across rollouts: invented tool names (`lean_search`, `lean_leanlocal_search`, `lean_lean_hover`),
invented paths (`/tmp/tmp_problem.txt`, `/work/.../autoformalization-lean/TmpPr...`), `Work.lean not found` repeatedly.

**What is RULED OUT, with evidence:**
* thinking off — token-level `[MODEL_SETTINGS]{"reasoning_effort": "high"}` in the recorded prompt.
* the prompt/tokenization being wrong in an obvious way — prompt decodes cleanly: `[SYSTEM_PROMPT]` ...
  `[/SYSTEM_PROMPT][AVAILABLE_TOOLS]`...`[/AVAILABLE_TOOLS][MODEL_SETTINGS]...[INST]`...`[/INST]`.
* random/noise weights — recorded vLLM logprobs are a confident model's: median −0.006 to −0.11,
  mean −0.43 to −0.81, <3% of tokens below −5.
* the unfuse patch missing — it is installed in the overlay, and without it the sync raises `KeyError`.

**What is NOT ruled out — ranked:**
1. **The synced weights are subtly wrong** (LoRA merge + `unfuse_moe_params` on the merge branch,
   upstream-untested territory, verl #4497). A confident, fluent, ungrounded model is what a
   partly mis-mapped MoE looks like. Nothing has ever compared RL's SYNCED engine to a known-good
   server; verl's `rollout_probs_diff` metrics were lost with the OOM.
2. **C and RL are not the same serving stack**: C = official fp8 via standalone vLLM (re-renders
   messages each turn, drops prior reasoning); RL = bf16 via FSDP sync + our shim's append-only
   token tape (KEEPS every prior `[THINK]` block — which is also why contexts reach 148k+).
   This cannot explain turn 1, but it can explain the long tail.
3. Harness drift 29bcce74 vs C's 310da480 (44 lines; see the RL-harness memory).

**THE DECISIVE, CHEAP TEST (proposed, not yet run):** stage 5's `serve_policy_clustera.slurm` (4 nodes,
~30 min, never run) serving the per-expert bf16 checkpoint, then `leanstral_hf/parity_vllm.py`'s
`vllm_prompt_logprobs` over RL's RECORDED prompt+response ids (`*242986e6ee/trace.json`). Same
weights on a known-good loader vs RL's recorded `response_logprobs`: if the sync is right they
match to numeric noise; if not, the divergence is the bug. It also exercises B1 for the first
time. Then sample turn 1 from that server on the same prompt: does a correct model also go to
`/tmp/proj_dir`?

**LAUNCHED 13:15 — job 998831** (`parity_serve`, gh-dev, 4 nodes, 1 h, est. start 14:17):
`serve_policy_clustera.slurm /scratch/PROJECT/USER/leanstral_hf_bf16_unpacked "" /scratch/PROJECT/USER/parity_sync/handoff.json policy`.
Input staged: `/scratch/PROJECT/USER/parity_sync/turns.json` — `242986e6ee` (prompt 15,322 + 3 turns,
296 scored positions; segment [0,93] IS the disoriented turn 1) and `da6124d811` (a rollout that
compiled; 1,019 positions). Client: `cluster/parity_sync.py --api <server> --turns <that> --sample 4`
(stdlib only; verdict AGREES iff median |Δlogprob| < 0.05 and <5% of positions > 0.5).
998422 (16-node A/B) is still PENDING; if the sync DIVERGES it will reproduce the bad number, so
decide about holding it once 998831 answers.

### LIKELY ROOT CAUSE (13:30) — RL TRAINS AND SERVES A MIS-CONFIGURED CONVERSION OF THE MODEL

**All three RL checkpoints are the community `sahilchachra/...-BF16` lineage**, which our own
`leanstral_hf/LEANSTRAL_HF.md` §6 lists as a trap ("Don't trust it without parity"). Read off the
configs on ClusterA, not inferred:

| checkpoint | text model_type | rope_parameters | bos/eos |
|---|---|---|---|
| `/work/.../leanstral_hf_fused` (policy.path, the ACTOR + synced vLLM) | deepseek_v3 | yarn 128, **no mscale, no mscale_all_dim, no llama_4_scaling_beta** | **0 / 1** |
| `/scratch/.../leanstral_hf_bf16_unpacked` (serve_path) | deepseek_v3 | same — missing all three | 0 / 1 |
| `/scratch/.../leanstral_hf_bf16` (the download) | deepseek_v3 | same | 0 / 1 |
| `/scratch/.../leanstral_hf_text` (official converter; parity-validated) | **mistral4** | yarn 128 + `mscale 1, mscale_all_dim 1, llama_4_scaling_beta 0.1, partial_rotary_factor 0.5` | **1 / 2** |

The traps it hits, per §6, each confirmed against the INSTALLED transformers 5.10.4 in the verl overlay:
* **attention scale** — `modeling_deepseek_v3.py:410` multiplies `self.scaling` by mscale² ONLY if
  `mscale_all_dim` is set; `modeling_rope_utils` yarn then infers `attention_factor = get_mscale(128) = 1.485`
  onto cos/sin because `mscale`/`mscale_all_dim` are absent. The correct model has attention_factor 1.0
  and softmax scaling ×1.485². §6: "off by ~2.2× at every position".
* **`llama_4_scaling`** — `q *= 1 + 0.1·log(1 + floor(pos/8192))`; only `mistral4`/`ministral3` modeling
  implement it, `deepseek_v3` does not, and the config lacks the key anyway. Identity below 8,192, so the
  78.1%-top-1 parity (147-token fixtures, and on `leanstral_hf_text`, NOT on this checkpoint) could never
  see it. **Every RL prompt is >= 15k tokens; the tool schemas end ~13k; the instruction naming
  `/tmp/agent_workspace/proj/Work.lean` sits past 8,192.** That is the disoriented turn 1.
* **bos/eos off by one** vs tekken (`<s>`=1, `</s>`=2).
* **router scoring** — §6 says the model is softmax while `deepseek_v3` hardcodes sigmoid (and
  `scoring_func: sigmoid` was added to the config to MATCH that). Being checked against `params.json`.

**Why every earlier check passed:** the trainer and the synced vLLM read the SAME wrong config, so they
agree with each other; C served the OFFICIAL fp8 via vLLM's mistral format, which applies `yarn.apply_scale:
false` and `llama_4_scaling` from `params.json`. **So 998831's planned parity (bf16 unpacked vs RL sync)
would report AGREES and prove nothing about this.** The reference must be C's own stack: the official fp8
`/work/PROJECT/USER/clusterb/leanstral_training/model` served with vLLM's mistral format.

**Fix routes (not started):** (a) keep the deepseek_v3 checkpoint, add `mscale`/`mscale_all_dim` to its
config (both libraries honour them), fix bos/eos, and patch `llama_4_scaling` (+ router if confirmed) into
transformers' `deepseek_v3` attention and vLLM's `deepseek_v2` — overlay patches like the existing verl ones;
or (b) move to the official `mistral4` conversion, correct by construction, and resolve its known blockers
(Auto-class registration §2, FSDP wrap class, the vLLM weight-name path). Either way the acceptance test is
long-context logprob parity against the official fp8 server — past 8,192 tokens — before any RL job.

### THE FIX, IN PROGRESS (user: "hold, do what you think best, fix fast" — 13:35)

998422 **held** (`scontrol hold`; keeps queue age). 998831 cancelled (its bf16-vs-bf16 parity was blind).

**Exact target semantics, read from vLLM 0.27.1's own source** (wheel unpacked locally; C's serving path):
params.json → `_remap_moe_args` sets `scoring_func: softmax`, `topk_method: None`; `_remap_mistral_yarn_args`
sets `rope_parameters {rope_type yarn, mscale_all_dim 1, factor, original_max_position_embeddings, beta_fast,
beta_slow, apply_yarn_scaling = yarn.apply_scale (false)}`; `llama_4_scaling` kept on the config. Then in
`deepseek_v2.py`: `apply_yarn_scaling` false → rope type `deepseek_llama_scaling` → cos/sin mscale
`yarn(128,1)/yarn(128,1) = 1.0` and NO `mscale²` on the softmax scale (that is `deepseek_yarn` only);
`q *= 1 + beta·log(1+floor(pos/8192))`; grouped_topk supports softmax + a correction bias. transformers'
own `mistral4` agrees (softmax router; `self.scaling = qk_head_dim**-0.5`, no mscale²).
The checkpoint's `e_score_correction_bias` is **all zeros (36/36 layers)** and `n_group = topk_group = 1`,
so keeping `topk_method: noaux_tc` changes nothing numerically and keeps loader/sync names intact.

**Two pieces, both written, dry-run before applying:**
* `cluster/fix_leanstral_config.py <dir>` — derives every value from that dir's `params.json`, writes the keys
  above + `llama_4_scaling` + bos/eos 1/2 into `text_config`, backs up `config.json.pre-leanstral-fix`. vLLM
  honours all of it natively. Targets: `/work/.../leanstral_hf_fused` and `/scratch/.../leanstral_hf_bf16_unpacked`.
* `cluster/patch_transformers_deepseek_v3_leanstral.py <verlenv>/transformers/models/deepseek_v3/modeling_deepseek_v3.py`
  — makes the TRAINER honour the same keys: softmax when `scoring_func == softmax`, skip mscale² when
  `apply_yarn_scaling` is false, llama_4 query scale from `position_ids`. Every branch gated on a config key.

**Acceptance test (tooling written):** `cluster/parity_reference.slurm <MODEL> <TAG> [vllm args]` serves one
checkpoint on 4 nodes and dumps per-position logprobs of RL's recorded sequences; `cluster/parity_compare.py`
compares by position bucket ([1,8192), [8192,16384), 16384+). **Job 998863 = `fp8ref`** (official fp8, mistral
format — C's model), submitted 13:45, est. start 14:40. Next: `bf16fixed` (unpacked + fixed config) after it.
Pass = bf16fixed ≈ fp8ref on confident positions in EVERY bucket, while RL's recorded logprobs diverge.

**APPLIED 13:43** (dry-run first, then real; both re-checked `OK already fixed/patched`):
* `/work/PROJECT/USER/leanstral_hf_fused/config.json` and `/scratch/PROJECT/USER/leanstral_hf_bf16_unpacked/config.json`
  fixed; originals at `config.json.pre-leanstral-fix`. Fused text_config now reads `scoring_func softmax,
  topk_method noaux_tc, llama_4_scaling {8192, 0.1}, bos 1, eos 2`, rope `{yarn, factor 128, orig 8192,
  beta_fast 32, beta_slow 1, theta 1e4, apply_yarn_scaling false, mscale 1, mscale_all_dim 1}`.
* overlay `/work/PROJECT/USER/clustera/verlenv/transformers/models/deepseek_v3/modeling_deepseek_v3.py` patched
  (3 markers; original `.rlhevo-orig-leanstral`; `__pycache__` cleared). Rehearsed first on a local copy:
  compiles under 3.12, second run is a no-op, diff is exactly the three gated edits.
* **998870 = `bf16fixed`** parity submitted, queued behind 998863.
* Next smoke already staged: `/scratch/PROJECT/USER/rlhevo_smoke_fast3` (8 nodes, same 4 C uuids) — submit
  only after parity passes. 998422 stays held until then.
* To undo: `cp config.json.pre-leanstral-fix config.json` in each dir; `cp modeling_deepseek_v3.py.rlhevo-orig-leanstral modeling_deepseek_v3.py`.
* `interleave.py verify` now runs `_check_leanstral_fix` (both configs + the overlay patch, via each script's
  `--check`) — verified live against ClusterA: `PROBLEMS: []`. Unit test `test_fix_leanstral_config` added; 405 pass.

**14:12 — QUEUE RESHAPED FOR SPEED.** 998863/998870 cancelled: qdevelopment runs ONE job per user at a time,
so the second parity job would have queued again after the first ended (15:35+). Replaced by
**998902 `parity_pair`** (`cluster/parity_pair.slurm`: fp8ref → teardown → bf16fixed → `parity_compare.py`,
one 4-node allocation, 1h15) and **998903 `rlhevo_fast3`** (the 8-node smoke on the fixed checkpoint, same 4 C
uuids, staged at `/scratch/PROJECT/USER/rlhevo_smoke_fast3`). Slurm estimated fast3 15:10 and parity 15:44;
whichever starts first runs first — deliberately not re-ordered, because the smoke tests the fix on the thing
that matters (turn-1 grounding, history length, reward vs C) and parity then gives the precise diagnosis.
Outputs: `/scratch/PROJECT/USER/parity_sync/{parity_*.txt,compare.txt}`; job log `joblogs/parity_pair_998902.out`.
**What the smoke must show if the fix works:** turn 1 reads `/tmp/agent_workspace/...`, no invented tools,
history entries far below 172 (C median 29), rollouts far faster than 1,337 s, reward well above 0.144.

**14:45 — queue checked for every faster route; none exists.** `gh` 4 or 8 nodes → 2026-09-17; new gh-dev
submissions → 17:30+; `gb` is CPU-only (no GRES); no fp8 server is still up on this VM's tunnels. The two jobs
already queued (fast3 ~16:40, parity ~16:50) are the earliest GPU time available.

**15:00 — TRAINER HALF OF THE FIX PROVEN, ON CPU.** `leanstral_hf/check_deepseek_v3_patch_cpu.py`, run in a clean
venv with transformers **5.10.4** (the overlay's version; its `modeling_deepseek_v3.py` byte-identical to the
overlay original, and after the patch byte-identical to the overlay's patched file). Tiny random model with
the real config's structure, `original_max_position_embeddings` 16, 48-token input, float32:

| trainer config | max \|Δlogit\| vs transformers' official `mistral4`, same weights |
|---|---|
| **patched deepseek_v3 + fixed config** | **0.000e+00** (below and above the 16-token threshold) |
| community config (what RL trained with before the fix) | 6.75 |
| router reverted to sigmoid | 4.77 |
| llama_4_scaling removed | 5.43 — **1.9e-6 below 16 tokens**, 5.43 above: exactly the llama_4 signature |
| apply_yarn_scaling reverted to true | 6.02 |

So the actor now computes the official model, and each of the three fixes is independently necessary.
(Gotchas for a rerun: `--system-site-packages` pulls a broken system pyOpenSSL/botocore into transformers'
import chain — build the venv clean and append lean_env's site-packages via a `.pth` for torch; transformers'
grouped-MoE CPU kernel rejects float64.) **The vLLM half is still unmeasured** — it rests on reading vLLM
0.27.1's source; job 998902 (parity) or 998903 (smoke) will show it.

### 998902 PHASE 1 (fp8ref, 15:35) — THE DIAGNOSIS IS CONFIRMED ON THE MODEL C WAS SCORED ON

`parity_pair` started 15:29 (c642-[012,021-022,081]); the official fp8 Leanstral, mistral format, was ready 15:35.
(A `RuntimeError: Cubin file saved by TritonBundler not found` in serve_fp8ref.log is a torch-inductor
**warning**-level cache miss, not a failure.)

**Same 15,322-token prompt as RL rollout `242986e6ee`, 4 samples from C's model:** all 4 open with `[THINK]`,
all 4 read `/tmp/agent_workspace/proj/problem.txt` (or `/tmp/agent_workspace/problem.txt`) and/or run `pwd`,
**0 of 4 invent `/tmp/proj_dir`**. The RL engine's own turn 1 on that prompt: `read_file /tmp/problem.txt`,
`/tmp/proj_dir/src/disjointness_of_primitive_type/Names.lean`. **The prompt and harness were never the problem.**

**RL's recorded logprobs vs C's model, at the tokens RL sampled:**

| rollout | scored | median \|Δ\| | mean \|Δ\| | frac \|Δ\|>0.5 | frac \|Δ\|>2 | mean RL lp | mean ref lp |
|---|---|---|---|---|---|---|---|
| 242986e6ee | 296 | 0.012 | 0.540 | 0.203 | 0.074 | −0.449 | −0.846 |
| da6124d811 | 1,019 | 0.007 | 0.513 | 0.217 | 0.064 | −0.366 | −0.750 |

Turn-1 segment of `242986e6ee`: mean \|Δ\| 0.994. The broken engine was also systematically MORE confident on
its own samples than C's model — consistent with a sharper, mis-scaled distribution (the ×2.2 on rope attention).
`parity_sync`'s verdict line says "SYNC DIVERGES"; read it as **"RL's engine ≠ C's model"**, which is what this
measures now that the reference is fp8. Phase 2 (bf16fixed) gives the fp8-vs-correct-bf16 baseline: the fix
passes if its frac>0.5 is far below RL-recorded's ~0.21 on the same positions.

### 998902 PHASE 2 (bf16fixed, 15:37) — CRASHED, NOT BECAUSE OF THE FIX; a real bug in the unrun serving path

vLLM **accepted the fixed config** (resolved `Mistral3ForConditionalGeneration`, max model len 1,048,576; the only
config noise is transformers' harmless `Unrecognized keys in rope_parameters: {'apply_yarn_scaling'}`) and then died
in multimodal profiling: `PixtralProcessor` on a dummy `[IMG]` → `ValueError: Mismatch in image token count between
text and input_ids. Got ids=[0] and text=[1]`. The `Bus error (core dumped)` lines on the Ray workers are the teardown
after the API server died, not a cause. The RL rollout engine never hits this — `rl.py` renders
`engine_kwargs.vllm.limit_mm_per_prompt {image: 0}` (`test_rollout_disables_images`) — which is why 998544's vLLM
started. `serve_policy_clustera.slurm` lacked it: **fixed** by adding `--limit-mm-per-prompt '{"image": 0}'` (B1 would
have hit this in stage 5). The fp8 dump (`logprobs_fp8ref.json`) is kept; only the bf16 half needs re-running.

**15:40 — 998903 (fast3 smoke) held for 2 minutes while this was read, then RELEASED**: it loads the same accepted
config through the image-disabled RL path, so it is the fastest real test of the fix. bf16fixed parity re-queued
behind it with `parity_reference.slurm` (then `parity_compare.py` offline against the saved fp8 dump).

**15:45 — queue state.** Serve fix verified before submitting (the ARGS array expands to 19 elements with
`{"image": 0}` as ONE argument; the in-array comment is ignored) and synced. **999048 = `parity_ref bf16fixed`**
(4 nodes, 50 min). 998903 (fast3, 8 nodes) re-estimated at **19:40**; 999048 has no estimate but, being 4 nodes,
will likely start first — qdevelopment runs one of our jobs at a time, so they serialise. When 999048 ends:
`python3 cluster/parity_compare.py --turns turns.json --ref logprobs_fp8ref.json --cand logprobs_bf16fixed.json`
in `/scratch/PROJECT/USER/parity_sync` (login python 3.9 is fine).

**17:15 — queue probed again: no faster shape.** Any new gh-dev submission (8 nodes 0:50–1:30, or 4 nodes
0:30–0:50) estimates 22:30; the already-queued 998903 (~19:10) and 999048 (~19:40) are earlier, so they stay.
Rollout timeout NOT capped for speed: the harness needs 3,700 + 2×600 = 4,900 s to reach its finalize path.

**17:20 — vLLM ROPE MATH VERIFIED NUMERICALLY (CPU).** vLLM 0.27.1's `DeepseekScalingRotaryEmbedding` +
`common.yarn_*` copied verbatim, vs transformers 5.10.4 `ROPE_INIT_FUNCTIONS["yarn"]`, on the REAL fixed text_config:
rotary dims 64/64; cos/sin scale **1.0 / 1.0**; inv_freq max|Δ| **0.0**; cos at positions 0…1,048,575 max|Δ| **0.0**.
Pre-fix config: both 1.4852 (rope part of attention ×2.206) — the old engines agreed with EACH OTHER, which is why no
trainer-vs-rollout check could see it. With the CPU logits test (trainer == official mistral4) and source identity
for vLLM's router (`grouped_topk` softmax + zero bias) and `_get_llama_4_scaling` (same formula), **every component
of the fix is now verified off-GPU**; what remains is the end-to-end run (999048 parity, 998903 smoke).

**WHICH PAST RESULTS THE BAD CHECKPOINT TOUCHED (17:25).** `harness_runner/server.sbatch` serves
`/work/PROJECT/USER/clusterb/leanstral_training/model` — the OFFICIAL fp8, mistral format — and `keeper.sh` drives it.
So **step0val (devset771 pass@k) and ablation C's ClusterB rounds (r06+, incl. d05_r08's 0.7677 and its
host_grades.jsonl used as the A/B reference) ran the correct model: unaffected.** Affected: every RL number on
ClusterA before today (958695's 0.0396, 998544's 0.144, any rlhevo_prod1 step) and anything served from
`leanstral_hf_bf16(_unpacked)`. C's rounds r00–r05 went to a ClusterA endpoint (`localhost:18041` ← `c620-151:8041`,
config.snapshot.yaml) — **also the official fp8**: the repo README documents that ClusterA endpoint as
`harness_runner/server.sbatch` on port 8041, naming the same node sequence `c619-012 -> c610-052 -> c620-151`,
and no serve script outside the RL pipeline references `leanstral_hf_bf16`. **Conclusion: ablation C (all 15
rounds) and step0val are clean; only RL-pipeline numbers are affected.**

### 998903 (fast3 smoke on the FIXED checkpoint) — STARTED 17:41, AND THE ROLLOUTS ARE FIXED

Both halves provably loaded the fixed config: the actor logged 15 `Unrecognized keys in rope_parameters:
{'apply_yarn_scaling'}` (that warning only appears when the new keys exist) and vLLM 21 more, plus
`--limit_mm_per_prompt {"image": 0}` (so `Failed to create processor` is expected and harmless — it is the same
Pixtral processor that killed the standalone server). `apply_chat_template_kwargs: {'reasoning_effort': 'high'}`
in the live config; FSDP wrapped `DeepseekV3DecoderLayer`. 0 errors in the job log.

**First two rollouts, 17:56:**

| uuid | 998544 (broken) | ablation C | **998903 (fixed)** |
|---|---|---|---|
| ModelTheory_000035 | no answer, turn limit 90, history 148, 846 s | contains sorry | **compiles**, history 45, 534 s |
| RingTheory_018008 | compiles, history 120, 1,338 s | compiles | **compiles**, history 28, 558 s |

Both `grounded_first3=True` (`/tmp/agent_workspace`), both `bad_path=False` (no `/tmp/proj_dir`), `stop_reason=None`
(neither hit the turn limit). **History entries 28/45 against C's median 29 and the broken run's 172**; elapsed
roughly halved. ModelTheory_000035 now compiles where C itself wrote `sorry`. The step reward is still pending.

### THE FIX IS CONFIRMED END TO END — step_0001 of 998903, 19:0x

    mean_reward 0.650      (998544 broken: 0.144   |  ablation C fitness: 0.7677)
    histogram   solved 4 / compiles 4              (998544: no_answer 2 / no_elaborate 2 / incomplete 1 / compiles 3, solved 0)
    semantic    certificates after 1 pass: ok 8    regrade host_graded 8, missing 0, infra 0
    8 of 8 rollouts compile, 0 context-exhausted, 0 hit the turn limit, all grounded in /tmp/agent_workspace

Per problem, both rollouts each: RingTheory_018008 solved+compiles; ModelTheory_000035 solved+solved (C wrote
`sorry` here); NumberTheory_007058 compiles+compiles; ModelTheory_000053 solved+compiles (it exhausted the
context TWICE before the fix). History entries 28–140 (median ~46) against 172 broken / 29 for C.

**TWO THINGS TO FIX NEXT, both visible in `scores.jsonl`:**
1. **`truncated: history rewritten at call 3 — "had 4 messages, got 2 and the common prefix differs"` on 2 of 8
   rollouts** (`a07fabcbe4`, `d480d339f5`). Both ran to a good answer (1.00 and 0.30) but their TRAINING TAPE
   stops at call 3: `n_generations` 2, `n_trained_tokens` 514 and 380 against 6.7k–45k for the others. The reward
   describes the whole episode while the gradient sees ~500 tokens.

   **ROOT CAUSE FOUND — the harness's SUB-AGENTS share one shim session.** Both traces carry, at call 3:
   `tool list changed at call 3: the model is still being shown the 33 tool(s) from call 1; the harness now
   advertises 3` and `history is not an extension of itself: had 4 messages, got 2`. That is a SUB-AGENT
   (3 tools, its own fresh conversation) arriving on the SAME `/t/<uuid>/<attempt>/v1` route, so
   `shim.session(key)` hands it the main agent's session; `_prompt_ids` sees a non-append-only history and
   correctly CUTS the main trace. The rollout keeps running and answers well (1.00 and 0.30) while the tape
   ends at call 3. `a07fabcbe4` even shows the main agent continuing to call 60 and hitting the 147k context
   at call 46 — all unrecorded. Sessions must be keyed per CONVERSATION, not per rollout: a request whose tool
   set differs from the session's belongs to a sub-agent and must be served on its own session, leaving the
   main trace recording. Not a model problem, and invisible before today because the broken policy rarely got
   far enough to delegate.

   **FIXED 19:10** — `shim._route`: the first tool-set fingerprint seen on a route owns the MAIN session; a
   request with a DIFFERENT fingerprint AND a different opening message is a sub-agent and gets
   `<key>#sub-<fp>`, served and tokenised on its own trace, never returned by `take` (which drops sub-sessions
   with the main one, so a delegating rollout cannot leak token ids). Both conditions are required: the harness
   may also change the MAIN agent's tool list mid-rollout, and that must still land on the main session, where
   the existing `tool list changed` guard records it — the first version of this fix diverted that case too and
   broke `test_shim_tool_list_change`, which is exactly what that test is for. New test
   `test_shim_subagent_session`; **413 checks pass**; synced to ClusterA.

### NEXT: THE TRIVIAL-TASK SMOKE (user's call, 19:20) — prove BACKPROP, not quality

Both real smokes proved rollouts/tools/Lean/reward and then died in `update_actor` (CUDA OOM, TP=8) ~1.5 h in,
so the optimizer step, the checkpoint and the FSDP->vLLM weight sync after it have still never executed. Their
cost is dominated by SEQUENCE LENGTH (998903 trained on 6.7k-45k tokens per rollout), so `1 + 1 = 2` problems
shrink the backward pass by ~10x and let the loop close inside one gh-dev allocation instead of waiting for 16
nodes on `gh`.

* `cluster/make_trivial_tasks.py` — 24 synthetic LoCoLib-shaped rows (`n + 0 = n`, `(a+b)^2 = ...`, `2 ∣ 6`,
  `¬¬p ↔ p`), each with an informal statement + proof and a one-line `simp`/`norm_num`/`ring`/`decide` gold.
  **Validated locally against the REAL code**: 24/24 pass `splits._usable`, `Task.from_row` builds the
  `<informal_theorem>`/`<informal_proof>` prompt (149-227 chars), gold is absent from `problem_row`, and
  `rollout.materialise`'s leak assertions pass.
* `cluster/prepare_trivial_smoke.py` — points `paths.dataset_dir` + `evolution.task_set.domains` at that one
  file so every downstream stage runs the shipped path; forced overrides, each because code would otherwise
  refuse: `excluded_uuids: []` (`_check_exclusions_matched` RAISES on zero overlap), shrunk `splits.sizes`
  (`cut()` refuses when eval splits exhaust the corpus), batch divisible by dp (verl asserts that INSIDE
  `update_actor`). `--steps 2` on purpose: step 2 can only run if step 1's update landed AND its weights were
  synced back to the rollout engine. `response_length 4096`, `max_turns_ceiling 16`, rollout timeout 1200 s.
* **Read it for:** `checkpoints/` written, TWO step records, exit 0. `groups_with_gradient: 0` is EXPECTED —
  trivial tasks have no within-group variance, so the gradient is ~0. This measures plumbing, not learning.

### 999048 (bf16fixed parity) HUNG IN A CROSS-NODE COMPILE CACHE — cancelled 19:00, and the serving fix

Weights loaded on all 4 ranks (~36 s each) and rank 0 finished `torch.compile` in 25.7 s, but ranks 1 and 2
raised `OSError: [Errno 116] Stale file handle` inside `torch/_inductor/runtime/triton_heuristics.py` and the
engine then sat on `No available shared memory broadcast block found in 60 seconds` — a collective waiting on
ranks that had fallen out of it. **Cause: the compile caches are on $HOME (Lustre), shared by all four nodes**
(`saved AOT compiled function to /home/PROJECT/USER/.cache/vllm/...`, `/tmp/torchinductor_USER`); four ranks
writing the same entries concurrently is what makes a handle go stale. The fp8 phase survived the same race
with a WARNING-level version of it (`Cubin file ... not found`), which is why phase 1 passed.

**Fixed in `serve_policy_clustera.slurm`**: `VLLM_CACHE_ROOT`, `TORCHINDUCTOR_CACHE_DIR` and `TRITON_CACHE_DIR`
now point at node-local `/tmp/<kind>_$SLURM_JOB_ID`. Costs one recompile per job (~26 s); cannot go stale under
a peer. This would have hit stage 5 (B1) identically.

**STAGED AND SUBMITTED 19:05.** `prepare_trivial_smoke.py --nodes 8 --steps 2 --problems 4 --rollouts 2`:
24 tasks -> `/home/USER/rlhevo_trivial/dataset`, splits `rl_train 19 / harness_dev 2 / joint_dev 2 /
locolib_test 1` fingerprint `dd8cff3e1a9838de`, staged to `/scratch/PROJECT/USER/rlhevo_trivial/epoch_00/rl`,
workspaces at `/scratch/PROJECT/USER/w_trivial`. One guard found while staging: `Splits.parse` refuses a size of
**0**, so `locolib_test` is 1 rather than 0 — an empty held-out split is a silent mistake in a real run, and the
check is right.

**999283 REFUSED IN 9 s BY THE REANCHOR GUARD — the guard was right, the corpus was in the wrong place.**
`[reanchor] FATAL: still VM-rooted after rewrite: ['dataset_dir=/home/USER/rlhevo_trivial/dataset']`.
`cluster/reanchor_hevo_config.py` rewrites `paths.dataset_dir` with the **repo** root mapping (`_REPO_KEYS`),
so a corpus staged under the RUN root matches no rule and stays VM-rooted — and the run-root push would not
have carried it to the node either. **Fix:** the trivial corpus now lives in the repo at
`rlhevo_training/data/trivial/train_trivial.jsonl` (mirrored by `sync.push_all`: `data/` is not in
`DEFAULT_EXCLUDES`), so the existing repo rewrite resolves it. Verified before resubmitting: 24 rows readable
on ClusterA at `/scratch/PROJECT/USER/AIProver_code/.../data/trivial/`, and the staged `hevo_config.yaml` now
carries the repo-rooted `dataset_dir`. **Resubmitted as 999495.** Cost of the guard: 9 s. Cost without it: a
4-node allocation failing deep in the evolution phase.

### GREEN 1 — THE RL STEP CLOSES. Job 999719, 2026-09-16 01:37 → 02:3x, 8 nodes TP=8, trivial tasks

    step_0001  reward 0.650  {solved 4, compiles 4}      trained_tok 7,540  groups_with_gradient 0/4
    step_0002  reward 0.881  {solved 7, no_elaborate 1}  trained_tok 5,185  groups_with_gradient 1/4
    checkpoints/: global_step_1 (02:04), global_step_2 (02:29), latest_checkpointed_iteration.txt

**THE JOB ITSELF ENDED `FAILED` (exit 1, 52:59) — AFTER both steps and both checkpoints were written.** The
failure is the NEXT weight sync: `ray::WorkerDict.actor_rollout_update_weights()` -> `vLLMHttpServer.wake_up()`
-> `CUDA Error: out of memory at cumem_allocator.cpp:161`. That is **B3**, the known TP=8 wake_up/update_weights
handshake failure (the MoE expert gather is ~4.3 GB against ~3 GiB of margin at TP=8; it halves at TP=16, where
job 960203 managed 5/5 steps, 5 checkpoints, exit 0). It is a TOPOLOGY limit, not a pipeline defect: the sync
that matters -- step 1's update reaching the rollout engine -- demonstrably worked, because step 2's rollouts ran
on the updated policy and produced a different outcome mix.

**What this proves, and it is the first time any of it has run:** reward → advantage → BACKWARD → optimizer
step → checkpoint → vLLM sleep/wake → **weight sync** → rollouts on the UPDATED policy → a second step that
also closed and checkpointed. Step 1 took 24:17. `latest_checkpointed_iteration.txt` is what makes a chained
production run resumable, which matters because a 20-step epoch cannot fit one 48 h wall.

**What it does NOT prove:** anything about learning. `groups_with_gradient` is 0 then 1 of 4 — on trivial tasks
both rollouts of a problem land on the same rung, so GRPO's within-group advantage is ~0 and the 0.650 → 0.881
move is sampling noise, not improvement. Quality was measured separately on real problems (998903: 0.650 vs
ablation C's 0.7677, 8/8 compiling).

**Why it fit at TP=8 where 998544 and 998903 both OOM'd in `update_actor`:** 5-7.5k trained tokens per rollout
against 6.7k-45k. The actor update's cost is sequence length, which is exactly what the trivial corpus shrinks.

**999495: reanchor PASSED (12 keys incl. `dataset_dir`, `hevo.config.Config.load OK`), then died at 2:14 with
`run_rl_phase: the Ray head never began listening on 203.0.113.0:6379` — and NOT ONE LINE from the head.**
Backgrounded through `srun`, its stdout never reached the job log, so the failure was undiagnosable. Two shared-
per-node states are the likely cause, both of the same family as the compile-cache hang: the fixed port 6379 and
Ray's default `/tmp/ray` session dir, on nodes this allocation shares with today's cancelled jobs.
**Fixed in `run_rl_phase.sh`:** `RAY_PORT` and `--temp-dir` now derive from `$SLURM_JOB_ID`
(`6400 + id % 200`, `/tmp/ray_<id>`), the head writes `$RUN_DIR/ray_head.log` and each worker
`$RUN_DIR/ray_worker_<node>.log`, and the "never began listening" branch prints the last 40 lines of the head
log. Next attempt is therefore diagnosable whatever happens.

**Priority call:** the trivial smoke takes the next gh-dev slot, parity is requeued behind it. The checkpoint fix
is already verified numerically on BOTH sides off-GPU (trainer == official `mistral4` logits exactly; vLLM rope
identical to transformers, cos/sin scale 1.0, inv_freq Δ 0.0) and behaviourally by 998903 (8/8 compile, 0.650).
The bf16-vs-fp8 parity would add precision, not a decision; the optimizer step has never run at all.
2. **`groups_with_gradient` 2 of 4** — GRPO normalises within a problem's K rollouts, so the two problems whose
   rollouts landed on the same rung contribute no gradient. Expected at K=2; it is the same "the corpus is
   top-heavy" effect the build memory records.

**998903 ended FAILED at 1:04:23 in `update_actor`: `torch.OutOfMemoryError` at TP=8, no checkpoint** — B3 again,
the same place 998544 died, and again AFTER the rollouts and the step record had landed. Not a regression and not
related to the checkpoint fix. Stage 3's remaining question (does a step CLOSE, i.e. actor update + checkpoint) is
therefore still open and belongs to the 16-node TP=16 run (998422, held). Everything stage 3 is FOR — rollouts,
tools, Lean, reward, grading — is now green on the fixed model.

---

## Stage 3 in flight — job 998421 (8 nodes, TP=8, 4 problems x 2 rollouts, C's uuids)

Startup milestones, all green, in order:

| milestone | result |
|---|---|
| Ray across 8 nodes | `ray cluster ready: 8.0 GPU(s), 8 wanted` |
| weight load | **5 s** for 801 tensors — the FUSED mmap working as designed (was 519 s per-expert) |
| FSDP wrap | `DeepseekV3DecoderLayer` (skipped `PixtralAttentionLayer`, correct — text-only) |
| engines | `actor and ref model engine initialized` |
| reward hook | `reward loop manager initialized` — our `LeanRewardManager` |
| **thinking** | `apply_chat_template_kwargs: {'reasoning_effort': 'high'}` **in the live trainer config** |
| vLLM args | `leanstral_hf_fused`, bf16, ctx 147456, util 0.55, TP=8 |

**The `reasoning_effort` chain is now verified hop by hop against the INSTALLED verl**, which is
the failure that cost the last run:

    config.yaml policy.reasoning_effort: high
      -> rl.render_config         verl.yaml data.apply_chat_template_kwargs
      -> agent_loop.py:236        self.apply_chat_template_kwargs = data_config.get(...)
      -> our _continuous_token_builder  MistralContinuousTokenBuilder(chat_template_kwargs=...)
      -> continuous_token.py:187  **self.chat_template_kwargs into apply_chat_template

**One thing to watch, not yet resolved:** verl logs
`No model-specific Continuous Token builder matched ... falling back to the default
ContinuousTokenBuilder`. That is EXPECTED — verl has no mistral family — and
`agent_loop._continuous_token_builder` is what replaces the generic base with ours. Its
`[agent-loop] verl gave ...` line had not appeared yet at 09:31, because it runs per rollout.
**If rollouts start and that line never appears, every multi-turn encode will fail**
(`Continuous Token messages must be append-only`). It is the first thing to grep.

### THE KV CACHE THRASH IS FIXED — measured, not inferred

The metric verl hides by default (`disable_log_stats: false` + `VLLM_LOGGING_LEVEL=INFO`):

| | collapsed run 958695 | **998421** |
|---|---|---|
| GPU KV cache size | 381,968 tokens | **1,046,064** |
| cache occupancy | ~1729% oversubscribed | **21.7%** |
| prefix cache hit rate | ~0, every prefix evicted | **96.4%**, rising |
| waiting requests | queued behind 192 concurrent | **0** |

The capacity formula was EXACT — `(0.55 x 95 - 222/8 - 2) GiB / 22.5 KiB` ~= 1.046M against
vLLM's reported 1,046,064. No fudge factor.

Rollouts write real Lean: a 1,507-byte `Work.lean` reasoning about Pell's equation with
`#check Pell`, where the collapsed run had 0 bytes after 44 model calls. Live `.vibe/config.toml`
carries `thinking = "high"`; `proj/TmpProjDir.lean` exists and `lakefile.toml` does not, so both
seed-harness fixes are active; the agent writes to the short `/tmp/agent_workspace/` path.

**At 21.7% occupancy there is headroom to raise concurrency** (C's proven regime was 71%). That
is a throughput lever for AFTER a step closes, not now.

### Tooling built for this stage
* `cluster/read_step.py` — reads the signals, not the exit code. **Its field names were read off
  a real step record after the first version invented `rung_counts`/`ai_turns` and printed all
  zeros against a real run.** Validated on the collapsed run (job 958695), where it reproduces
  the whole diagnosis: `histogram no_answer 140/256`, `median 704 s` vs C's 232, `201/248` hit
  the turn limit, `m_lean_* 278 vs bash 11945`, `reserve_calls` median 41.
* **`reasoning_effort` in a rollout record is the REQUEST, not the reality.** That run records
  `{'high': 201}` while `mean_trained_tokens` is 4,227 — thinking was off. Read the two
  together; the shim now compares them itself and reports disagreement in `shim_errors`.
* `cluster/watch_job.sh` — excludes verl's five benign optional-engine `ModuleNotFoundError`
  warnings by name (40+ events across 8 nodes would get the monitor auto-stopped, i.e. loose
  filtering loses the watch) while keeping `ModuleNotFoundError` itself, which is how a missing
  `TransferQueue` or `lean_interact` shows up.
* Ablation C's 300 verdicts staged to `/scratch/PROJECT/USER/ablationC/` — `sync.py` deliberately
  excludes that tree from the mirror, so the A/B needs it copied.

---

## The RL ↔ hevo contract — what has to agree, and what was checked

The two halves meet at five places. A mismatch at any of them produces a plausible number for
the wrong thing, which is worse than a crash.

| # | surface | how it is kept consistent | checked |
|---|---|---|---|
| 1 | **the score** | one `rlhevo_training/reward.py`. Its mean over a frozen set IS fitness; the same number on one rollout IS the reward. Neither package computes a second opinion. | **YES** — `verify` asserts the OUTCOME NAMES match, and the staged epoch's `hevo_config.yaml` `fitness.rungs` was compared byte-for-byte against `config.yaml` `reward.rungs`: identical (`no_answer 0.0 / no_elaborate 0.05 / incomplete 0.15 / compiles 0.30 / incomplete_faithful 0.50 / solved 1.0`) |
| 2 | **the policy artifact** | an RL step writes a PEFT **LoRA adapter**, not a checkpoint. hevo serves frozen base + that adapter. | **YES** — `rl._latest_adapter` looks for `adapter_model.safetensors` by CONTENT; `serve_policy_clustera.slurm` attaches it with `--lora-modules`; the adapter's target modules were hashed byte-identical across the fused and per-expert bases |
| 3 | **the workspace layout** | `$AGENT_WS_ROOT/<tag>/rollout<N>/<uuid>`, which four places must agree on | **YES** — `tests/test_units.py::test_workspace_path_matches_the_runner` asserts against hevo's own helper rather than a repeated string |
| 4 | **the harness** | hevo's champion becomes the next epoch's RL harness, frozen OUTSIDE the memory tree | **PARTIAL** — `evolution.freeze_champion` is unit-tested; never exercised in a real epoch |
| 5 | **the task sets** | `rl_train` / `harness_dev` / `joint_dev` disjoint, one cut, one fingerprint | **YES** — `verify` prints the fingerprint; `prepare_smoke` copies the real cut rather than re-drawing |

**Still unchecked on this axis:** whether hevo's `rollout.policy_id` actually records the epoch's
adapter (so a mid-epoch model change halts the round, as designed), and whether the gate reads
both pairs from the same endpoint. Both need stage 5 first.

---

## What each stage will actually be checked against

**Stage 3 — the RL smoke.** Not "did it exit 0". Read `steps/*/summary.json` and
`steps/*/eval/raw_rollouts.jsonl` for:
* `rung_counts` — anything above `no_answer`. Ablation C's distribution on the best harness was
  `solved 210 / compiles 44 / incomplete 35` of 300.
* `median_elapsed_sec` per rollout — C measured **232 s**, p90 732, 0/300 killed by the clock.
  The failed RL run measured 7,068 s median with 73% killed. This single number separates "the
  harness is working" from "the KV cache is thrashing".
* **thinking is on** — `reasoning_content` present on assistant turns. 0 of 8,872 carried it
  when the run scored 4%.
* `shim_errors` — the two new guards report here (`reasoning_effort disagreement`,
  `tool list changed`). Both are new code that has never seen real traffic.
* tool-call mix — 70 `m_lean_*` against 405 `bash` was the signature of a model that had the
  tools and would not use them.

**Stage 4 — the A/B.** Same 298 problems as ablation C, whose per-problem verdicts are already
on disk at `memory_tree/.../eval/host_grades.jsonl`. Diff per uuid. **Read the harness caveat
first:** the seed harness is `29bcce74`, C's is `310da480`, 44 lines apart, and the three
differences make RL's environment strictly friendlier. 0.7677 is a reference point, not a
control.

---

## Order of operations from here

1. **Stage 3 lands** → read the five signals above. Fix, resync, resubmit. Iterate here; it is
   the cheapest stage that can see rollout quality.
2. **Free the `gh-dev` slot** → stage the serving checkpoint to `/work` (B2).
3. **Stage 4 lands** → the A/B number, with the harness caveat attached.
4. **Build the serving path** (B1) — port `harness_runner/server.sbatch`. This is the largest
   remaining piece of NEW code and it is what unblocks stages 5–8.
5. **Stage 5, 6, 7 in order**, each on a fresh smoke run root.
6. **Stage 8** — `interleave.py step` three times against `rlhevo_prod1`, unattended.

## What is NOT in scope until stage 8 passes

### The reward function rewrite — DESIGNED, QUEUED BEHIND STAGE 8

The user's design (2026-09-15), to build once the loop is verified:

    each check  ->  (scalar, textual feedback)
                       |            |
                       |            +--> consolidated TEXT  -> the hevo MUTATOR
                       |
                       +--> combined SCALAR -> RL reward  AND  hevo fitness

One module, three outputs, no second opinion anywhere downstream.

**Why it is the right shape.** The scalar half preserves the invariant that already holds: the
mean over a frozen task set IS fitness, the same number on one rollout IS the reward — a term
added on one side only would make the two levers optimise different things and the interleaving
would measure their disagreement. The TEXT half is new and fixes a real asymmetry: the mutator
today infers what went wrong from aggregate counts (`rung_counts`, `primary_failures`,
`first_compiler_errors`), so the harness is evolved against strictly less information than the
policy is trained on. A per-check sentence is a far better gradient for a language-model mutator
than a histogram — and it comes from the same evaluation that produced the number, so the two
cannot drift apart.

**Constraints:** `OUTCOMES` are a WIRE FORMAT (renaming one invalidates every number on disk);
`reward.py` must keep importing almost nothing; the rung table stays single-source
(`reward.rungs` == `fitness.rungs`, already verified identical); textual feedback goes to the
MUTATOR only, never into the agent's own context, or the evaluation leaks into the thing being
evaluated; no shaping, length bonuses or per-turn credit.

**Sequencing is deliberate:** changing the definition of the score while the loop is unproven
would make every bring-up measurement uninterpretable. Full design in the
`reward-refactor-scalar-plus-text` memory. Two findings are parked for that work, both real and both deliberately
untouched because they change the harness, which is φ — hevo's job, not a hand edit:

* `budget_reserve` denies every exploration call past `RESERVE_HARD_SECONDS` (3700 s) with no
  cap on denials — 1,945 denials across 151 sessions, a turn-burning livelock.
* `MODEL["max_context"] = 200_000` is a member of the evolved artifact; the RL engine's
  `max_model_len` is 147,456 BELOW it deliberately, so vibe's compaction can never fire (it
  rewrites history and would raise `NotAppendOnly`). Do not "unify" these.
