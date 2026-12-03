# The RL × harness-evolution pipeline

How the interleaved loop is wired, what runs where, and the traps that have actually cost
reservations. The package is [`RL_hevo_interleaved/`](RL_hevo_interleaved/); its `DESIGN.md`
argues the design and its `README.md` is the operator's guide. **This file is the map.**

---

## 1. What the loop does

Two things improve in alternation against **one** score: the **policy** θ (the model) and the
**harness** φ (the prompt + tool scaffolding the agent runs inside).

```
round n:  (h, m)
  A. RL         harness h FROZEN, policy moves    m -> m'    rl_train      17,057 problems
  B. EVOLUTION  policy m' FROZEN, harness moves   h -> h'    harness_dev   300 (100/domain)
  C. GATE       score the PAIR (h', m')                      joint_dev     500
```

Evolution uses **m′, the policy RL just produced** — not the policy the round started with.
That is what makes it *interleaved* rather than two independent searches, and it is why the
order matters.

The gate rolls out **only the new pair** and compares against the previous round's recorded
number. Re-measuring the old pair would cost a second full arm to reproduce a number already
on disk *and* inject rollout noise into a comparison meant to isolate the levers.
`passed = delta > gate.margin`.

### One definition of "correct"

`rlhevo_training/reward.py` maps an outcome to a scalar. **The mean of it over a frozen task
set is a harness's fitness; the same number on a single rollout is the RL reward.** Neither
package owns it and nothing computes a second opinion. `reward.py` itself imports only
`dataclasses` — the verdicts come from:

| | |
|---|---|
| `harness_runner/grade_type_correctness.py` | does it compile / elaborate |
| `harness_runner/grade_semantic_equivalence.py` | BEq+/BEqL — needs `lean_interact` + Mathlib |
| `lean_interaction/run_beq_plus.py` | the equivalence metric itself, vendored verbatim |

### The splits are disjoint, and cut once

```
rl_train      17,057   the policy trains here
harness_dev    1,000 -> 300 frozen   the harness is evolved here
joint_dev        500   the gate
locolib_test     100   never touched by the loop
```

Disjoint on purpose: harness fitness measured on problems the policy already trained on is
inflated by memorisation, so the harness would be selected for the wrong reason. A unit test
rejects overlapping splits and a fingerprint detects post-hoc edits.

**Domain balance differs by lever, deliberately.** The corpus is 10,151 / 5,911 / 2,695
(algebraic_structures / foundations_logic / number_theory). Splits are stratified
*proportionally*; but each RL step and hevo's 300 are drawn **equally per domain**
(11/11/10 of 32, and 100/100/100) so a fitness change and a reward change are comparable.

---

## 2. Where each phase runs, and why

| phase | machine | why |
|---|---|---|
| **A. RL** | ClusterB **or** ClusterA | needs GPUs for training + vLLM rollout |
| **B. EVOLUTION** | the VM | its mutator needs the internet |
| **C. GATE** | the VM, against a served policy | same harness path as every other eval |

The loop is driven from a VM that is **not** a HPC login node. It reaches both clusters over
persistent ssh ControlMaster sockets (`~/.ssh/{clusterb,clustera}.sock`); **that socket is the
credential**, and when it dies ssh silently falls back to an MFA prompt nobody will answer.

### Three copies of the repo, and they must not drift

```
VM         /home/USER/AIProver_code     the git checkout, authoritative
CLUSTERB  $SCRATCH/AIProver_code        mirror
CLUSTERA      $SCRATCH/AIProver_code        mirror
           $SCRATCH/rlhevo -> .../rlhevo_training/RL_hevo_interleaved   (symlink, both)
```

`interleave.py sync` mirrors `rlhevo_training/` + `lean_interaction/` to **every** cluster by
default, and `rl.launch` does it before every submission. Only ~2.7 MB of a 572 MB tree: the
results directories are excluded.

**The layout is mirrored, not flattened, and that is load-bearing.** `rlhevo/config.py`
computes `REPO = Path(__file__).resolve().parents[3]`, so staging the package alone made
`REPO` resolve to `/scratch/PROJECT` and every repo-relative path pointed at a file that never
existed. The symlink keeps old job scripts working; `.resolve()` follows it.

**Never edit on a cluster.** Drift has happened in both directions: the cluster copy was once
missing both graders and `reward.py`, and simultaneously held a dozen probe scripts that
existed nowhere else.

---

## 3. The two clusters

Nothing binary crosses between them — ClusterA is **aarch64**, ClusterB is **x86_64** — and
`/work` is mounted on both, so the wrong machine's tree resolves perfectly and then fails.

| | ClusterB | ClusterA |
|---|---|---|
| arch | x86_64 | aarch64 |
| node | 4 × H100 ~94 GB, NVLink | 1 × GH200 96 GB |
| **host RAM per node** | **1007 GB** | **213 GB** |
| trains the policy? | **yes** | **no — see below** |
| serves / probes it? | yes | yes, and the dev queue makes it the right place for both |
| topology | 1 node, **TP=4 PP=1** | 8 nodes, TP=8 (rollout only) |
| account | `ALLOCATION_A` | `ALLOCATION_A` |
| dev queue | — | `gh-dev` (minutes) |

**ClusterA cannot TRAIN this policy, and it is a host-RAM fact, not a GPU one.** transformers
materialises the whole 223 GB checkpoint in host RAM on a rank *before* FSDP shards it, so the
peak is the load and node count cannot divide it. A GH200 node has 213 GB. Measured: Ray
OOM-killed the workers at 202.90 GB / 212.75 GB with one `WorkerDict` at 194.11 GB, six minutes
into an 8-node reservation, at `model_dtype: bf16`. Four nodes and eight nodes died at the same
number — that invariance *is* the evidence.

GPUs were never the constraint: the same 4-way shard loads fine on ClusterA for **inference**
(55.99 GiB/GPU, 1,170,032 tokens of KV cache), because vLLM streams shards straight to device
and never holds the whole model in host RAM. So ClusterA serves the policy and runs the short
probes; ClusterB trains it. `interleave.py verify` now refuses a cluster whose nodes cannot
hold the load, so this costs a message rather than a reservation.

PP is not an escape hatch: verl raises `NotImplementedError` for
`pipeline_model_parallel_size > 1` on the vLLM rollout.

**The topology is verl's, not ours.** verl sizes its pool as
`RayResourcePool(process_on_nodes=[n_gpus_per_node] * nnodes)` and shards with
`rollout.{tensor,pipeline}_model_parallel_size`. `rl.clusters.<system>` in `config.yaml`
carries those numbers per machine; `render_config` writes them into verl's config and asserts
`nnodes × gpus == TP × PP`.

The only thing SLURM needs that verl does not do itself is a **Ray cluster spanning the
nodes** — `ray.init()` alone starts a private single-node instance and verl then asks it for
GPUs on machines it cannot see. `run_rl_phase.sh` starts a head + workers and exports
`RAY_ADDRESS`, strictly inside `if [ "$NNODES" -gt 1 ]`.

---

## 4. One RL phase spans several reservations

A step is ~2 h and the wall is 24 h, so `steps_per_epoch: 20` (~40 h) **cannot** fit one
reservation. `rl.launch` therefore chains: submit → wait → if the step target is unmet,
submit again. `trainer.resume_mode: auto` resumes from the newest checkpoint, which is why
`save_every_steps` must not equal `steps_per_epoch`.

**The chain advances on PROGRESS, not on the exit state.** A reservation earns the next one
only by advancing verl's global step, so a config error that dies in 60 s stops the chain on
attempt 1 instead of burning four fresh ~30 h queue waits. A restarted driver **adopts** a
still-queued job (`slurm_job.txt`) rather than double-booking.

---

## 5. The RL design decisions, and why each is what it is

Every number below is either taken from verl's own examples or measured on this corpus. Where
a decision was changed, the superseded value is kept — a config that only records its current
state cannot stop anyone re-deriving a mistake.

### 5.1 The advantage: GRPO **without** the standard deviation (Dr. GRPO)

```yaml
algorithm.adv_estimator:          grpo
algorithm.norm_adv_by_std_in_grpo: false      # <- written by render_config
```

verl's default GRPO advantage is `(r - mean) / std` over the K rollouts of one problem
(`core_algos.py:325-328`). Dr. GRPO (arXiv:2503.20783) drops the division, and on **this**
corpus that is not a stylistic preference:

> Measured on step-0 validation, 771 problems × 4 rollouts: only **36.1 %** of problems have
> any reward spread at all under the best harness (68.2 % under the seed). Of those that do,
> most are near-degenerate — a 7-1 split at K=8 has `std ≈ 0.35`.

Dividing by a small `std` **multiplies up exactly the groups carrying the least information**.
The noisiest gradients would get the largest weight, and the effect grows as the harness
improves, because a better harness makes the policy more consistent and *removes* spread. So
the `/std` term is worst precisely when the run is going well. Removing it costs nothing and
is scale-free: the reward ladder is already bounded in `[0, 1]`.

### 5.2 Clip-higher, and the trap that made `clip_ratio` inert

```yaml
clip_ratio:      0.2
clip_ratio_low:  0.2
clip_ratio_high: 0.28
```

**The trap first.** `core_algos.py:1321-1322` reads

```python
clip_ratio_low  = cfg.clip_ratio_low  if cfg.clip_ratio_low  is not None else clip_ratio
clip_ratio_high = cfg.clip_ratio_high if cfg.clip_ratio_high is not None else clip_ratio
```

and verl's `actor.yaml` defaults **both to the number `0.2`, not `null`**. The fallback
therefore never fires and `clip_ratio` decides nothing; the two agreed only by coincidence.
`render_config` now writes all three, so editing the bound changes the bound.

**The decision.** A symmetric 0.2 clip caps how fast a *low*-probability token can gain mass,
so the policy sharpens onto what it already does — entropy collapse (DAPO, arXiv:2503.14476).
Both usual counterweights are deliberately absent here (`entropy_coeff: 0.0`, and
`kl_coef: 0.001` is weak), and the failure couples straight into §5.1's measured weak spot: as
entropy falls, the fraction of groups with spread falls toward zero, the gradient dies, and the
run reports "interleaving does not help" for a reason that has nothing to do with interleaving.
Raising only the **upper** bound leaves the downweighting of bad tokens exactly as it was.

**Watch `actor/entropy`.** verl logs it every step regardless of the coefficient
(`ray_trainer.py:1560-1573`); a monotone decline is the signal that 0.28 is not enough.

### 5.3 Learning rate: 1e-5, after a correction worth recording

| | value | |
|---|---|---|
| originally | `1.0e-6` | a full-finetune rate; the policy would not have moved |
| briefly | `5.0e-5` | **wrong — double-counted** |
| now | `1.0e-5` | verl's own LoRA-with-merge example |

The 5e-5 argument was built on "20 updates per epoch". That number predates the mini-batch
fix. `ppo_mini_batch_size: 8` is scaled by `rollout.n` inside verl
(`ray_trainer.py:1327-1328`), so an optimizer step sees 8 × 8 = 64 sequences of the 32 × 8 =
256 a step generates — **4 optimizer steps per RL step, 80 per epoch**. The mini-batch change
had already bought 4× the movement; raising the rate 50× applied the same correction twice.

What 5e-5 would have done: AdamW bounds `|ΔB| ≤ lr` per step, so over 480 steps `|ΔB| ≤ 0.024`;
with `α/r = 2`, `r = 32` and PEFT's kaiming-uniform `lora_A` (σ ≈ 0.009 at fan-in 4096) the
induced `ΔW` element scale is `2·√32·0.024·0.009 ≈ 2.4e-3` against base-weight σ ~0.01–0.02 —
a **12–25 % worst-case relative change on every MLA projection**, which is the tool-calling
surface the whole harness depends on. `lr_scheduler_type: constant` with zero warmup applies
it in full from optimizer step 1.

For reference, verl's three LoRA examples use `3e-6` (8B), `3e-6` (30B MoE, the closest
analogue) and `1e-5` (8B + merge + `kl 1e-3`, our configuration).

### 5.4 Which parameters LoRA touches

```
(?!.*vision_tower).*\.(q_a_proj|q_b_proj|kv_a_proj_with_mqa|kv_b_proj|o_proj
                       |shared_experts\.(gate_proj|up_proj|down_proj))
```

**In:** the MLA projections and the shared expert. **Out:** the vision tower, the router/gate,
and the 128 fused routed experts.

Excluding the routed experts is a **forced move, not a considered trade**, and it does cost
capacity — for proof search, *which tactic to try next* is close to what expert specialisation
encodes. PEFT can adapt 3-D expert stacks via `target_parameters`, and verl passes that through
(`transformer_impl.py:345`). The blocker is downstream: with `lora.merge: true` verl takes an
early return (`transformer_impl.py:981-986`) that **skips `unfuse_moe_params`**, and vLLM's
`deepseek_v2` loader **silently `continue`s** on names it does not recognise. A merged
expert-LoRA delta would be dropped without an error and the rollout policy would quietly
diverge from the trained one, with every metric looking healthy. Harmless today only because
the experts are frozen. Enabling `target_parameters` requires either patching the merge path or
setting `merge_on_sync: false` first.

### 5.5 `use_fused_kernels` is load-bearing, not an optimisation

```yaml
model.use_fused_kernels: true
model.fused_kernel_options.impl_backend: torch
```

At `response_length: 122880` and `vocab_size: 131072`, one sequence of logits is **30 GiB** in
bf16 and its fp32 log-softmax is 60 GiB. It is tempting to think `entropy_coeff: 0.0` avoids
the entropy copy — it does not. `_compute_old_log_prob` passes `calculate_entropy=True`
**unconditionally** (`ray_trainer.py:1275`), every step, before any training happens. Unfused,
that runs `entropy_from_logits` over the full fp32 tensor on the forward pass regardless of the
coefficient.

`use_fused_kernels` fuses the lm_head matmul with the logprob gather in 512-token chunks, so
the `[seq, vocab]` tensor is never materialised. `lm_head` is not a LoRA target, so
`vocab_weights.requires_grad` is False and no gradient buffer is allocated for it. Numerically
identical up to fp32 associativity. **Without this flag there is no margin — the run cannot
take a step.**

### 5.6 Rollout engine

| decision | why |
|---|---|
| **native vLLM path** (no `model_impl`) | the transformers backend offers `[FLASH_ATTN, TRITON_ATTN, FLEX_ATTENTION]` — **no MLA at all** — and dies in `profile_run` on a 320-vs-decompressed shape error. The native path gives `FLASH_ATTN_MLA` and `use_mla=True`. |
| **`enforce_eager: true`** | verl forces `cudagraph_mode: FULL_AND_PIECEWISE` otherwise, and verl's own docs note that pool "can not be offloaded during update policy" — under colocation it comes straight out of the FSDP actor's headroom. Nearly free here: a rollout is dominated by the Lean harness (~1351 s/problem), not generation. |
| **`gpu_memory_utilization: 0.90`** | measured, not guessed: at TP=4 the weights are 55.99 GiB of a ~94 GiB card and vLLM reported **1,170,032 tokens** of KV cache — above the full 1,048,576-token window. |
| **full 1 M context** | only reachable on the native path; MLA caches a 576-dim latent instead of full per-head K/V. |

### 5.7 Zero-variance groups are tolerated, not filtered

`filter_zero_variance_groups: false`. verl's `filter_groups` is DAPO's **evict-and-refill**: it
discards uniform groups and *regenerates* to replace them (`replay_buffer.py:165-166`), and at
~1351 s per rollout that multiplies the most expensive operation in the loop. Worse, the V1
buffer **ignores** `max_num_gen_batches`, so the regeneration is unbounded.

But do not read this as "degenerate groups are free". With `loss_agg_mode: token-mean`,
`agg_loss` divides by the token count of the **whole** mini-batch including the zero-advantage
groups, so the effective step size is scaled by the non-degenerate token fraction — which swings
between roughly 0.36 and 0.55 step to step. That is an effective learning rate jittering ~1.5×,
which is part of why §5.3 errs low.

The cheap answer is upstream of verl: `rl.sample_problems` chooses which problems enter a
batch, and biasing that toward the informative band raises the spread fraction with **zero
extra rollouts**. Untaken so far because the measurement that would drive it was made on
`devset771` (Mizar, median 6,421 chars) while `rl_train` is **mathlib** (median 1,430 chars) —
the rule does not transfer and would have to be re-measured on the training pool.

### 5.8 Batch composition: equal per domain

`rl_train` is 54 % `algebraic_structures`, 31 % `foundations_logic`, 14 % `number_theory`.
Sampling proportionally would let the largest domain dominate every gradient and make the gate's
per-domain breakdown unreadable. `sample_problems` allocates **equally across the three
domains** and only falls back to proportional filling when a domain runs short. The same
applies to the harness-evolution task set and to the gate.

### 5.9 The checkpoint, and one config key that decides whether it loads

The policy is a converted checkpoint (see `config.yaml` `policy.path`); two edits make it
usable by **both** halves of verl, and one override makes it loadable at all.

- **experts unpacked** — 72 packed 3-D tensors → 13,824 per-expert. vLLM's native loader only
  matches per-expert names; transformers re-packs them at load, so the actor is unaffected.
- **routing declared** — `topk_method: noaux_tc`, `scoring_func: sigmoid`. transformers
  hardcodes these in the class, so its config omits them; vLLM reads them from config and only
  then creates `e_score_correction_bias`.
- **`tie_word_embeddings: False`** via `model.override_config`. verl picks its init strategy
  from exactly this flag (`transformer_impl.py:247` → `fsdp_utils.py:64-74`): tied means *every*
  rank materialises the full model in host RAM; untied means only rank 0 does. The checkpoint's
  top-level config says `true` while `text_config` says `false` — and both `lm_head.weight` and
  `embed_tokens.weight` exist as separate tensors, so the flag is simply wrong. This is what
  OOM-killed the first attempt, and why adding nodes did not help: the peak is the **load**, not
  the shard.

### 5.10 The gate, and what counts as an improvement

The champion is the best **ACCEPTED** node, not the best scored one. `best_node()` maximises
over `(ACCEPT, REJECT)` — it returns the highest-fitness node whether or not it cleared the
accept bar. Harness evolution rejects a child that fails to beat its parent by
`accept_margin: 0.024` (one measured standard error) precisely because max-of-N over noisy
draws produces winners that do not replicate; the controls estimate ~1.6 such accepts per epoch
from noise alone. Selecting the best *rejected* node would re-import exactly the selection noise
that margin exists to exclude, and then freeze it as the next epoch's harness **and** seed.

---

## 6. Two bases, one pipeline: off-the-shelf and SAM-tuned

The loop must run identically on the stock policy and on one that has had semantic-alignment
SFT (`rlhevo_training/train_sam`) applied first. The requirement is stronger than "both work":
the two runs have to be **comparable**, which means they must differ in exactly one thing.

```
                          ┌─────────────────────────────── path 1
leanstral_hf_unpacked ────┤
   (canonical base)       └── SAM SFT ──> adapter ──> MERGE ──> leanstral_sam ── path 2
                                                                     │
                     both bases pass the SAME prepare+validate gate, then
                     `policy.path` is the ONLY difference between the runs
```

### 6.1 Why the base must be the `deepseek_v3` one, not `mistral4`

RL has no choice: the rollout engine is vLLM, and vLLM has no `Mistral4ForCausalLM`. SFT does
have a choice — it never generates, so it never loads vLLM — and `sam/model.py::load_base`
already resolves the model class from `cfg.architectures` rather than insisting on
`AutoModelForCausalLM`. **So the constrained side picks the format and the flexible side
follows.** Concretely, SAM should train with `--model <canonical base>` instead of the
`mistral4` checkpoint its own `convert_leanstral.py` produces.

This is not a preference. A PEFT adapter records the FULL module path of every target, so an
adapter trained against `mistral4` names (`model.layers.N.self_attn.q_a_proj`) does not apply
to the canonical model's names (`model.language_model.layers.N.self_attn.q_a_proj`). Train on
the wrong base and the adapter is simply not loadable on the right one.

### 6.2 MERGE the SFT adapter — do not continue it

The tempting design is to hand RL the SFT adapter through `model.lora_adapter_path`, which
this loop already uses to carry an adapter from one epoch to the next. **Do not.**

PEFT reads `target_modules`, `r` and `lora_alpha` from the adapter's own
`adapter_config.json`, not from ours. And the two target sets are not the same — RL's is a
strict SUPERSET:

| | q_a_proj, q_b_proj, kv_a_proj_with_mqa, kv_b_proj, o_proj | shared_experts.{gate,up,down}_proj |
|---|---|---|
| SAM SFT | yes | **no** |
| RL | yes | **yes** |

So continuing the SFT adapter does not combine the two ideas: the ADAPTER WINS, the shared
experts silently drop out of the trainable set for the whole run, and `config.yaml` goes on
describing a configuration that is not in effect. No error, no warning, a smaller model than
the one you configured. `rl._assert_adapter_matches` now refuses this outright and says why.

Merging instead is both safer and more honest to the experiment: the SFT delta becomes part
of the weights, RL starts from it with its own target set and its own rank, and the two runs
differ only in which bytes `policy.path` points at. That is also the standard reading of
"SFT then RL" — alignment moves the policy into a better regime, RL explores from there.

Merging is available without touching `train_sam`: its `train.py` already writes a standard
PEFT adapter directory (`save_pretrained(out/"adapter")`), so `merge_and_unload` produces the
new base on our side.

### 6.3 The gate both bases pass

Whatever produced it, a base is not usable until it satisfies all of:

| property | why | checked by |
|---|---|---|
| `Mistral3ForConditionalGeneration` / `deepseek_v3` | vLLM implements these natively | `verify` |
| experts **per-expert**, not packed | vLLM's loader only matches per-expert names | `unpack_experts.slurm` |
| `topk_method: noaux_tc`, `scoring_func: sigmoid` | vLLM builds `e_score_correction_bias` only when told | `unpack_experts.slurm` |
| `tie_word_embeddings: False` at load | otherwise EVERY rank materialises the whole model | `render_config` override |
| tekken + `params.json` present | `tokenizer_mode='mistral'` | `verify` |
| **loads in vLLM, `use_mla=True`, generates** | the only check that is not a proxy | `test_native_unpacked.slurm` |

Merging changes tensor VALUES, not names, shapes or config — so a merged base inherits every
one of these from the base it was merged into. It still gets re-validated, because "should
inherit" is exactly the reasoning that has been wrong most often here.

### 6.4 What SAM adds that RL does not consume

SFT trains three things: the LoRA A/B matrices, a `[PRED]` embedding row, and a projection
head `g`. Only the first is a policy change. `g` exists solely to compute InfoNCE and has no
role in generation; `[PRED]` (`<SPECIAL_999>`, an already-reserved tekken slot, so no vocab
resize) is a pooling anchor that the RL harness never emits. Merging the LoRA is therefore
sufficient, and dropping the head loses nothing the policy uses.

---

## 7. Traps that have actually cost reservations

Every one of these produced a **green exit code** or a plausible number.

**Validate the artifact that RUNS, not the template it came from.**
- Both config probes composed `verl_config/grpo.yaml`, the base. The trainer reads the
  *rendered* `<run_dir>/verl.yaml`, and four run-fatal defects lived only there.
- `verify --parity` measured `MistralContinuousTokenBuilder` while the agent loop took verl's
  default — parity was a statement about a builder the run never used.
- A probe bound the package to `/pkg`, where `parents[3]` is `IndexError`. The real run uses
  the full path.

**A returned status nobody reads is not a check.** `grade_scattered` returned `semantic_ok`
and the reward manager never looked. The semantic grader runs as a subprocess of the trainer
*inside the container*, so it needs `lean_interact` in `$VERLENV` — without it every BEq+ is
`pending`, `classify` reads that as "compiled, not equivalent", and the reward silently tops
out at the `compiles` rung with a believable mean.

**A tool that returns nothing is worse than a missing tool.** `lean_local_search` is a
ripgrep wrapper; without `rg` the harness advertises a search tool that always comes back
empty and the policy is punished for using it. `rg` is a compiled binary, so it is per-arch
(`AGENT_RG`).

**`lake build` with no target exits 0 having built nothing.** The default target is the local
library, whose root does not import Mathlib — "completed successfully (4 jobs)", 13 oleans, a
green code for a Mathlib that does not exist. Name the dependency: `lake build Mathlib`.

**`nproc` is not the core count.** HPC exports `OMP_NUM_THREADS=1` and GNU `nproc` honours
it, so anything sizing a pool from it goes single-threaded on a 72-core node. Lake 5 has no
`-j` flag, so this is the *only* lever. (Set for the Lean build **only** — the trainer's
environment sets no thread variables, so nothing here can touch torch or backprop.)

**`dirname $0` does not locate a SLURM script.** Submitted directly, SLURM runs a copy under
`/var/spool/slurmd/job*/`, so the package root resolved to garbage and the machine env file
was sought at `/var/spool/slurmd/cluster/`. Every smoke missed it because their wrapper calls
`bash <real path>`; the production path was the one path never exercised.

**Prefer a 20-minute reservation.** It backfills, so it answers in minutes what a full-length
allocation waits ~30 h in the queue to ask. Three consecutive full allocations died in their
first 60 seconds before this was written down.

---

## 8. Running it

```bash
cd rlhevo_training/RL_hevo_interleaved
python3 tests/test_units.py                  # no cluster needed
python3 interleave.py init                   # cut the splits once
python3 interleave.py verify                 # everything checkable without a GPU
python3 interleave.py sync                   # mirror to BOTH clusters
sbatch cluster/verify_epoch_config.slurm     # 20 min, on a node: config + builder + grading
python3 interleave.py step                   # advance ONE phase
python3 viz/serve.py --port 8770             # live dashboard (localhost)
```

The dashboard distinguishes the **phase machine's** state from what is **actually running**:
`RL_RUNNING` is set the moment the phase is entered and stays true for the whole queue wait,
so it must never be shown as "training".
