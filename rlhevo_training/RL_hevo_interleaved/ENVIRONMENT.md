# ENVIRONMENT — what this pipeline needs from a machine

Everything outside this directory that an RL+evolution run depends on, and how each dependency
is CHECKED. `DESIGN.md` says why the loop is shaped the way it is; `README.md` is the operator
walkthrough; this file is the one to read when moving the run to a machine it has never run on.

The rule throughout: **every dependency here is verified by `interleave.py verify`, or it is a
gap and is listed as one in §9.** A dependency that is only in someone's head is how five days
go missing.

---

## 1. Machines

| | ClusterA (`gh`) | ClusterB (`h100`) | The VM (driver) |
|---|---|---|---|
| arch | **aarch64** | x86_64 | x86_64 |
| GPUs | 8 nodes × 1 GH200 96 GB | 4 nodes × 4 H100 94 GB | none |
| host RAM/node | **212.7 GiB** | 1007 GB | — |
| account | `ALLOCATION_A` | `ALLOCATION_A` | — |
| max wall | 48 h (`qgh`) | 48 h (QOS node=4) | — |
| role | training + rollouts | alternate training | drives everything over ssh |

The two clusters share `/work` (storage) but **not an architecture**. A path that exists on
both may hold x86_64 binaries that cannot run on ClusterA — this is why every venv, elan tree and
container is named per machine (`cluster.rl_env_by_system` in `config.yaml`) rather than shared.

The VM never computes. It stages, submits, polls and grades-by-proxy. It reaches the clusters
through **ssh ControlMaster sockets**, `~/.ssh/clustera.sock` and `~/.ssh/clusterb.sock`; those
sockets ARE the credential. No agent, script or job should ever try to create them.

Repo mirroring is one-way: edit on the VM, `interleave.py sync` pushes
`rlhevo_training` + `lean_interaction` to `/scratch/$USER/AIProver_code`. Never edit on a
cluster — the next sync silently reverts it.

---

## 2. Containers

| purpose | path | arch |
|---|---|---|
| trainer (verl + vLLM 0.27.1) | `/work/PROJECT/USER/clustera/containers/vllm-arm64-v0.27.1.sif` | aarch64 |
| trainer, x86 | `/work/PROJECT/USER/x86/containers/vllm-x86_64-v0.27.1.sif` | x86_64 |
| **agent rollout** | `$AGENT_SIF` — see below | must match host |

`apptainer` comes from the module `hpc-apptainer/1.4.1`. **It is not on the login nodes**, only
compute nodes, and `module` is only on PATH in a *login* shell — a `#!/bin/bash` sbatch script
gets `command not found` while `#!/bin/bash -l` works. `run_rl_phase.sh` does
`module load hpc-apptainer 2>/dev/null || true` and then hard-fails if `apptainer` is missing,
because a rollout with no container runtime cannot start.

### The agent's container is the reason paths are short

`harness_runner/runner.py` binds exactly one writable mount:

```
--bind {MATHLIB}:/mathlib:ro   --bind {ELAN}:/elan:ro     --bind {VIBE}:/vibe:ro
--bind {MCP}:/mcp:ro           --bind {harness}:/scripts:ro --bind {grading}:/grading:ro
--bind {ws}:/work:rw           # the ONLY writable mount
--pwd /work
```

So the agent sees **`/work/problem.txt` in, `/work/proj/Work.lean` out** — one read, one write,
short stable paths. `best_harness.py` resolves every path it states in prose from `AGENT_WORK`
/ `AGENT_MATHLIB` / `AGENT_ELAN` at import time, and deliberately does not mention a path that
does not exist ("a false environment claim is worse than no claim").

**Do not run without this container.** With
`evolution.overrides.rollout.local_execution: true`, `harness_evolution/tools/apptainer-local`
stands in for `apptainer`, runs the command directly on the host, and sets `AGENT_WORK` to the
*host* workspace path. There are then two consequences, both measured:

1. **No isolation at all** — the agent runs as this user, on this node, with `bash`. If
   `gold/gold.jsonl` is on disk at the same time, the policy can read the answer key and be
   *rewarded* for it. `run_rl_phase.sh` refuses to start in that combination.
2. **The agent is shown a ~140-character path** instead of `/work`. Job 956725: the model spent
   all 90 turns hunting for `problem.txt`, mistyped the path, created a phantom workspace
   directory with `bash` while guessing, and wrote no answer — 10 of 10 finished rollouts
   `rejected_because: "no answer written"`, 0 compiles, reward 0.0.

`AGENT_SIF` defaults (inside the harness) to `/scratch/PROJECT/USER/py312.sif`. **That image does
not currently exist on ClusterA** — see §9.

---

## 3. Python environments

All are **CPython 3.12** and per-architecture (`.so` files are `cpython-312-aarch64-linux-gnu`).

| env | ClusterA | ClusterB | VM |
|---|---|---|---|
| `vibe` (the agent runtime) | `/work/PROJECT/USER/clustera/vibe_env` | `/work/PROJECT/USER/clusterb/vibe_env` | `/home/USER/vibe_env` |
| lean MCP server | `/work/PROJECT/USER/clustera/mcp_env` | `/work/PROJECT/USER/clusterb/mcp_env` | `/home/USER/mcp_env` |
| driver / tests | — | — | `/home/USER/lean_env/bin/python3` |

Mounted read-only into the rollout container as `/vibe` and `/mcp`. The container's interpreter
must be able to import from them, so **its Python minor version must match (3.12)** — a venv
holding `cpython-312-aarch64` extensions cannot be imported by a 3.11 or x86 interpreter.

`ripgrep` is exposed to the agent through `AGENT_RG` (a directory containing **only** `rg`, so
that adding it to PATH cannot also expose `apptainer-local` — see the comment at
`run_rl_phase.sh:75-90`).

---

## 4. The Lean stack

Pinned, and `interleave.py verify` compares the cluster against the VM and refuses on drift:

```
toolchain     leanprover/lean4:v4.23.0     (from the project's lean-toolchain)
mathlib       37df177aaa77
lean_interact 0.11.5
```

| | ClusterA | ClusterB | VM |
|---|---|---|---|
| elan | `/work/PROJECT/USER/clustera/.elan` | `/home/PROJECT/USER/.elan` | `/home/USER/.elan` |
| Mathlib project (`AGENT_MATHLIB`) | `/work/PROJECT/USER/clustera/autoformalization-lean/TmpProjDir` | `/work/PROJECT/USER/clusterb/.../TmpProjDir` | `/home/USER/autoformalization-lean/tmpFolder/.../TmpProjDir` |
| semantic grader (`BEQ_MATHLIB_ROOT`) | same as above | same as above | `/home/USER/hevo_lean/TmpProjDir` |

Mathlib is **prebuilt and read-only**. A rollout workspace is only ~1.5 MB (its `proj/` is
~190 KB) because the library is mounted, not copied — which is what makes shared-filesystem
workspaces cheap (§6).

`grade_type_correctness.py` compiles a canary first; `result.json.type_correctness.canary_ok`
tells you whether a `compiles: false` is the model's fault or the toolchain's.

---

## 5. The policy checkpoint

```
801 tensors · 38 shards · 222.4 GiB bf16 · Mistral3ForConditionalGeneration over deepseek_v3
36 layers · 128+1 experts, top-4 · hidden 4096 · vocab 131072
```

**`/work/PROJECT/USER/leanstral_hf_fused`** — one path, both machines.

storage `/work` is cross-mounted on ClusterA and ClusterB, so both clusters name the same bytes
and the RL phase can move between them without a re-stage. `config.yaml`'s `policy.path` is the
single source of truth: `rl.render_config` writes it into the rendered `verl.yaml` (what the
trainer loads) **and** into `env.sh` as `$BASE_MODEL` (what `--startup-only` and
`cluster/check_epoch_builder.py` check), so the run and its preflight cannot disagree.

> There used to be a `policy.path_by_system` override sending ClusterA to
> `/scratch/PROJECT/USER/leanstral_hf_fused`, and `$BASE_MODEL` was additionally hard-coded in
> `cluster/{clustera,clusterb}.env`. The two drifted: the env files named `leanstral_hf_unpacked`,
> which exists on neither machine, long after the run had moved to the fused layout — so the
> preflight was validating a checkpoint nothing trains from. The `/scratch` copy is byte-identical
> and purge-eligible; prefer `/work`.

**It must be the FUSED-expert layout** (`[E, 2I, H]`), built
by `cluster/fuse_experts.slurm` (x86: `fuse_experts_clusterb.slurm`) and verified bitwise
including a gate/up swap test. The unfused per-expert layout makes verl re-pack on load, which
is what exhausted a 212.7 GiB ClusterA node.

Also required on the checkpoint, and easy to miss when copying it:

- `config.json` — a mistral-native checkpoint with no `config.json` cannot be trained; `verify`
  checks for it plus at least one `.safetensors`.
- `chat_template.jinja` — defines the **tool-call wire format**, one marker per call:
  `[TOOL_CALLS]` + `name` + `[ARGS]` + `arguments`. `rlhevo/mistral_tools.py` parses this and the
  older `[TOOL_CALLS][{...}]` array dialect. If a future checkpoint changes the template, that
  parser and `interleave.py verify --parity`'s samples must change with it.
- `tekken.json` — the tokenizer. vLLM decides v11+ vs pre-v11 parsing by testing whether
  `"[ARGS]"` is in `tokenizer.get_vocab()`, so a checkpoint that hides that token silently
  switches the parser into the wrong dialect.

---

## 6. Environment variables

`cluster.env` is the shared base; `cluster.rl_env` overlays it for the RL phase; and
`cluster.rl_env_by_system.<system>` overlays that. An unknown system inherits **nothing** rather
than silently taking the other machine's paths.

| variable | what it is | trap |
|---|---|---|
| `AGENT_SIF` | rollout container image | empty ⇒ no isolation + long paths (§2) |
| `AGENT_WS_ROOT` | root of rollout workspaces | **must be on a SHARED filesystem** — see below |
| `AGENT_MATHLIB` / `AGENT_MATHLIB_HOST` | prebuilt Mathlib | must match the pinned revision |
| `AGENT_ELAN` / `AGENT_ELAN_HOST` | toolchain | per-arch |
| `AGENT_VIBE_HOST` / `AGENT_MCP_HOST` | venvs mounted as `/vibe`, `/mcp` | cp312, per-arch |
| `AGENT_RG` | dir containing only `rg` | must not contain `apptainer` |
| `BEQ_MATHLIB_ROOT` | semantic grader's Mathlib | separate from `AGENT_MATHLIB` on the VM |
| `AGENT_WORK` | set by the container from the `/work` bind | never set by hand |
| `RAY_memory_monitor_refresh_ms` | `"0"` | Ray's monitor kills the trainer otherwise |
| `RLHEVO_ROLLOUT_SLOTS` | derived, `ceil(max_concurrent_rollouts / num_workers)` | it is **per worker**; the total is slots × workers |

### `AGENT_WS_ROOT` must be shared, not node-local

The reward manager runs as **one** actor (`reward.num_workers = 1`, so a single Mathlib REPL
serves a whole step) while rollouts run in agent-loop actors spread across all 16 nodes. With
`AGENT_WS_ROOT=/tmp/...` the grader can only see the ~1/8 of workspaces on its own node; the
rest come back `host_graded: false`, `"workspace does not exist"`, and score `no_answer` — a
plausible-looking low mean reward rather than an error. It is now
`/scratch/PROJECT/USER/w` (`cluster.rl_env_by_system.<system>.AGENT_WS_ROOT`, which is applied
last and so overrides `cluster.rl_env`'s `/tmp/rlhevo_ws`), and `runner.py` was written for Lustre (`mkdir` is atomic
there, which is how it makes claims race-free).

The workspace layout is fixed by `runner.prepare` and **four** places must agree on it:

```
$AGENT_WS_ROOT/<tag>/rollout<N>/<uuid>/
```

`runner.py:98`, `runner.py:575`, `hevo/regrade.py:252` (`workspace_path`) and
`rlhevo/agent_loop.py:_workspace`. A single divergent copy (`<tag>/1/<uuid>`) zeroed **every**
reward in the run while the trajectories themselves were fine.
`tests/test_units.py::test_workspace_path_matches_the_runner` asserts against hevo's own helper
rather than a repeated string, because a repeated string is how they drifted apart.

---

## 7. verl patches

verl 0.9.0 is patched **in place on the cluster**, and `verify` confirms each is present before
a phase starts. Re-run them after any verl reinstall.

| script | what it fixes |
|---|---|
| `cluster/patch_verl_fsdp2_lm_head.py` | FSDP2 `_unsharded_param` on the tied `lm_head` |
| `cluster/patch_verl_merge_unfuse.py` | fused `[E,2I,H]` → per-expert during live weight sync |
| `cluster/patch_verl_strip_modules.py` | drops the unused Pixtral vision tower (dotted paths: `model.vision_tower`) |
| `cluster/patch_verl_dcp_load.py` | `dcp.load` + `HuggingFaceStorageReader` so each rank reads only its own slices |

`cluster/reanchor_hevo_config.py` rewrites the generated `hevo_config.yaml`'s VM paths for the
cluster and validates its own output through `hevo.config.Config.load`. It rewrites **paths
only** — `rollout.timeout` and the other operational knobs pass through untouched.

---

## 8. Coupled constants — the class of bug that costs reservations

Values in `config.yaml` that are only correct relative to a constant inside a Python file.
Each one here is machine-checked; add the check when you add the coupling.

**Rollout cap ↔ the harness's own clock.** `best_harness.py` reads its deadlines from the
environment with defaults in its source:

```
AGENT_RESERVE_SOFT      2900   stops exploring
AGENT_RESERVE_HARD      3700   refuses to explore
AGENT_FINALIZE_DEADLINE 3700   must have landed
AGENT_COMPILE_TIMEOUT    600   one compile
```

It needs `FINALIZE + 2 × COMPILE = 4900 s` before the kill, or it dies mid-landing with a
complete `Work.lean` and no `result.json` — which every downstream reader scores as "wrote
nothing". `evolution.overrides.rollout.timeout` is **7200**.
`interleave._check_rollout_budget` parses those four numbers **out of the harness source** (it
is evolved, so a copied constant would describe a harness that no longer exists), fails loudly
if it cannot read them, and runs both in `verify` and in `rl_phase` — the function that spends
the reservation.

Nothing in this pipeline overrides those four variables, so the source defaults apply.
`max_turns` is 90 from the harness and is deliberately **not** passed by `rollout.py`: the turn
budget is part of the evolution search space. In practice the turn cap binds before the clock —
measured rollouts ended at 90 turns in 1014–1570 s, never reaching `RESERVE_SOFT`.

**Barrier idle window ↔ the rollout cap.** `reward_manager._idle_flush_seconds` is
`timeout + 1800`, not a constant. It was 600 s while the cap was 2700; at 7200 two legitimate
arrivals can be 7200 s apart, so 600 s fires the barrier early — and `_grade` writes
`gold.jsonl`, putting the answer key on disk beside still-running agents (§2), as well as
reopening `scores.jsonl` in mode `"w"` for the same step so the second flush overwrites the
first.

**Length budget.** `rl.max_model_len` is the only declared length; `prompt_length` and
`response_length` are derived properties with a cross-check. Serve the **full** context (1M for
Leanstral); 200 k is hardcoded in three separate layers and each one has to be overridden.

**Workspace tags.** Never truncate an identifier into a tag. `purpose=f"rl_{uid[:24]}"` cut
`dataset_mathlib_Computability_005677` to `dataset_mathlib_Computab`; with no container the
agent saw it, read the chopped word as a typo, and "corrected" it. Tags now carry an 8-hex hash
(`agent_loop._short`); the full uuid is still the workspace's own subdirectory.

---

## 9. Known gaps on ClusterA

Honest list. These are not yet satisfied, and each one changes behaviour.

1. **No per-rollout container.** `AGENT_SIF` is empty and `local_execution: true`, so agents run
   uncontained and see long host paths (§2). `py312.sif` does not exist for aarch64. The
   trainer image `vllm-arm64-v0.27.1.sif` is aarch64 and has a 3.12 interpreter, but the RL job
   *itself* runs inside it, so per-rollout containers means **nested** apptainer. `unshare
   --user --mount` succeeds on a `gh` node and `max_user_namespaces` is 120515, so a private
   mount namespace per agent call is a viable fallback that would restore `/work` semantics
   without apptainer. **Unresolved — this is the top open item.**
2. **Host RAM is not reported by ClusterA's scheduler** (`verify` prints 1 MB and proceeds), so the
   222 GiB load cannot be pre-checked there. `cluster/probe_host_ram_clustera.slurm` measures it
   directly instead.
3. **`rl.filter_zero_variance_groups` is parsed and read by nothing** — with all-equal reward
   groups, whether a zero-gradient step is skipped or trained on is verl's default, not this
   config's value.
4. **`reward.semantic.workers` is inert**; the real value is `grading_workers`, default 8.
5. **Nothing deletes a workspace.** 20 steps × 256 rollouts leaves ~5,120 project trees per
   reservation. Small individually (§4), but unbounded.
6. **A mid-step wall-clock kill loses that step's rollouts.** Resume is at step granularity
   (`save_freq: 1`, `resume_mode: auto`, `progress.jsonl` written per step); there is no
   mid-step rollout checkpoint.

---

## 10. Replicating on a new machine — order of operations

1. Open an ssh ControlMaster socket to it and add it to `remote.py`'s hosts.
2. Add a `rl.clusters.<system>` block (partition, account, nodes, GPUs, TP size) and a
   `cluster.rl_env_by_system.<system>` block with **that architecture's** elan, Mathlib, vibe,
   mcp and `rg` paths.
3. Build the arch-matched trainer image and an `AGENT_SIF` whose Python minor version matches
   the venvs (3.12).
4. Build Mathlib at the pinned revision; install `lean_interact 0.11.5`.
5. Copy or rebuild the **fused** checkpoint; keep `config.json`, `chat_template.jinja` and
   `tekken.json` with it. Set `policy.path_by_system.<system>`.
6. Apply the four verl patches (§7).
7. Point `AGENT_WS_ROOT` at a **shared** filesystem on that machine (§6).
8. `interleave.py sync`, then `interleave.py verify` — it checks the checkpoint, both verl
   patches, the Lean stack against the VM, disk on both filesystems, the rollout budget against
   the harness's own clock, and that the generated hevo config loads.
9. `python3 tests/run_all.py` on the VM (no cluster needed), then
   `interleave.py verify --parity` for the encoding, and `harness_evolution/tests/run_all.py`
   for the Lean verdicts.
10. `interleave.py init`, then `run`. Changing split sizes requires a **new run root** — a
    frozen root records the sizes it was cut with.
