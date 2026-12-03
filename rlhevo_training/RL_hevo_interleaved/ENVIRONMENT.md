# What the co-evolution loop needs from a machine

This file lists every dependency outside this directory that a run of interleaved HarnessEvolve
and Agentic RLSF relies on, and how `interleave.py verify` checks it, for any model and cluster.
`ENVIRONMENT_LEANSTRAL.md` records the exact environment of the original Leanstral run, and
`leanstral_hf/LEANSTRAL_HF.md` how its trainable checkpoint was built. `DESIGN.md` explains why
the loop is shaped as it is, and `README.md` is the operator walkthrough.

## 1. Machines

The loop splits the work between a control host and a GPU cluster. The control host computes
nothing heavy: it stages epochs, submits Slurm jobs, forwards ports, and runs the HarnessEvolve
mutator, which needs internet access. It reaches each cluster through an ssh ControlMaster socket
at `~/.ssh/<name>.sock`, opened once by hand with `ssh -fNM -S ~/.ssh/<name>.sock <host>`; the
socket is the credential, and no script creates it. `sites.yaml` (from `sites.example.yaml`)
names each cluster with its login host, shared scratch, allocation, partitions, and CPU
architecture, and `RLHEVO_CLUSTER` selects one. Code is mirrored one way, from the control host to
`<scratch>/rlhevo`, by `interleave.py sync`; an edit made on the cluster is overwritten by the
next sync.

A cluster of a different CPU architecture needs its own builds of everything compiled: the
container, the Mathlib `.olean` files, and the agent environments. A path that resolves on both
machines of a shared filesystem may hold binaries for the other one.

## 2. Containers

The RL phase runs inside a trainer image built from `vllm/vllm-openai` with verl installed as an
overlay (`cluster/build_x86_container.sbatch`, then `cluster/install_verl.slurm`), and each agent
rollout runs inside `$AGENT_SIF`, whose Python minor version must match the agent environments
(3.12). `apptainer` is often available only on compute nodes, so the job scripts load it and
fail when it is missing.

The rollout container binds exactly one writable mount, so the agent sees `/work/problem.txt` as
input and `/work/proj/Work.lean` as output, with Mathlib, elan, and the agent environments mounted
read-only. Running without it (`evolution.overrides.rollout.local_execution: true`) has two
consequences: the agent runs unisolated as the current user, so it could read a gold file on the
same disk, and it is shown long host paths instead of `/work`. `run_rl_phase.sh` refuses to start
an RL phase without isolation while gold answers are on disk.

## 3. Python environments

| Environment | Contents | Built by |
|---|---|---|
| `.venv` (Python 3.12) | The driver, the graders, and the tests; vLLM's flashinfer needs 3.12 | `./setup.sh` |
| `.venv` additions | SAM and RLSF: verl 0.9.0, vLLM 0.27.1, transformers below 5.11 | `./setup.sh train` (`requirements-train.txt`) |
| `envs/vibe` (Python 3.12) | `mistral-vibe`, the agent runtime the harness drives | `./setup.sh train` (`cluster/envs/`) |
| `envs/mcp` (Python 3.12) | `lean-lsp-mcp`, the Lean tools the agent calls | `./setup.sh train` (`cluster/envs/`) |

The agent environments are mounted into the rollout container as `/vibe` and `/mcp`, which is why
their Python minor version and architecture must match the container's. Their pins are exact,
since a different resolution is a different harness. `ripgrep` reaches the agent through
`AGENT_RG`, a directory holding only `rg`, so that adding it to `PATH` cannot expose anything else.

## 4. The Lean stack

The toolchain is `leanprover/lean4:v4.23.0` with the matching Mathlib and `lean_interact` 0.11.5;
`verify` compares the cluster's stack against the control host's and refuses to start on a
difference. Mathlib is prebuilt and mounted read-only, so a rollout workspace stays near 1.5 MB.
`grade_type_correctness.py` compiles a canary first, and `type_correctness.canary_ok` tells
whether a failed compile is the model's fault or the toolchain's.

## 5. The policy checkpoint

`policy.path` names a Hugging Face checkpoint directory that transformers can load, on storage
the training nodes share: the base model, or the SAM-merged one that `sam_training/merge.py`
writes. `rl.render_config` writes it into the rendered `verl.yaml` and into the job environment as
`$BASE_MODEL`, so the run and its preflight read one value. The directory must hold
`config.json`, the weights as `.safetensors`, the tokenizer, and the chat template, since the
template defines the tool-call format that `policy.tool_parser` must name. When vLLM cannot load
the training layout, `policy.serve_path` names a second copy of the same weights for the policy
server.

## 6. Environment variables

`config.yaml` reads site values from the environment (`${VAR}`) on the control host, and every
copy written for the cluster (the run's `config.yaml` and the generated HarnessEvolve config) is
written expanded, since the compute nodes do not carry that environment. `cluster.rl_env`
overlays `cluster.env` for the RL phase, and `cluster.env` passes `POLICY_MODEL_ID` to the harness
as `AGENT_MODEL`, the model name it requests.

| Variable | Meaning |
|---|---|
| `POLICY_MODEL_ID`, `POLICY_PATH` | The served model name the harness pins, and the checkpoint |
| `POLICY_TOOL_PARSER`, `POLICY_REASONING_PARSER` | vLLM's parser names for the model |
| `RLHEVO_CLUSTER`, `RLHEVO_ROOT`, `RLHEVO_SCRATCH` | The cluster in `sites.yaml`, the local run root, and the cluster's shared scratch |
| `LEAN_PROJECT`, `ELAN_HOME` | The built Mathlib project and the elan install |
| `AGENT_SIF`, `AGENT_VIBE_ENV`, `AGENT_MCP_ENV` | The rollout container and the two agent environments |
| `AGENT_WS_ROOT` | Root of rollout workspaces; on a filesystem every node shares |
| `RAY_memory_monitor_refresh_ms` | `0`, since Ray's memory monitor otherwise kills the trainer |

`AGENT_WS_ROOT` must be shared because the reward manager runs as one actor with one Mathlib
REPL, while rollouts run on every node; a node-local root leaves most workspaces invisible to the
grader, and those rollouts score `no_answer`. The workspace layout
`$AGENT_WS_ROOT/<tag>/rollout<N>/<uuid>/` is fixed by `runner.prepare`, and
`tests/test_units.py` asserts that the agent loop derives it from the same helper.

## 7. verl patches

verl 0.9.0 is patched in place, and `verify` confirms the `lm_head` patch before a phase starts;
re-run the patches after any verl reinstall.

| Script | What it fixes | Applies to |
|---|---|---|
| `patch_verl_fsdp2_lm_head.py` | FSDP2 leaves an untied `lm_head` sharded where the fused log-prob path reads it | Models with untied embeddings |
| `patch_verl_dcp_load.py` | Each rank reads only its own slices of the checkpoint | Checkpoints too large for one host's RAM |
| `patch_verl_merge_unfuse.py` | Unfuses packed MoE parameters on the LoRA merge path | Mixture-of-experts models |
| `patch_verl_moe_wrapper.py` | Unwraps a multimodal wrapper around an MoE backbone for the weight sync | Multimodal MoE checkpoints |
| `patch_verl_strip_modules.py` | Drops modules the run never executes, such as a vision tower | Multimodal checkpoints |

`cluster/reanchor_hevo_config.py` rewrites the control host's paths in the generated HarnessEvolve
config for the cluster, and only paths.

## 8. Coupled constants

Some values in `config.yaml` are correct only relative to a constant elsewhere, and each coupling
is checked. The rollout timeout must exceed the harness's own finalize deadline plus two compile
timeouts (3,700 s + 2 × 600 s in the released seed harness), or a slow rollout is killed while
writing its answer; `interleave._check_rollout_budget` reads those numbers from the harness source
and fails when it cannot. The reward barrier's idle window is the rollout timeout plus 1,800 s, so
two legitimate arrivals cannot trigger an early flush. `rl.max_model_len` is the only declared
length, with the prompt and response budgets derived from it, and it stays below the harness's
compaction threshold, whereas `serving.max_model_len` stays above it. Workspace tags carry a hash
rather than a truncated identifier, so the agent never sees a clipped problem name.

## 9. Known gaps

First, `rl.filter_zero_variance_groups` is parsed but read by nothing, so whether a group with
equal rewards contributes a zero-gradient step is verl's default. Second, `reward.semantic.workers`
is inert, and the effective value is `grading_workers` (default 8). Third, nothing deletes rollout
workspaces, which grow by one small project tree per rollout. Finally, resumption is per step, so
a wall-clock kill in the middle of a step loses that step's rollouts.

## 10. Bringing up a new cluster

1. Describe the cluster in `sites.yaml` and its paths in `cluster/site.env`, and open its ssh
   socket.
2. Build the trainer image and the verl overlay for the cluster's architecture, and apply the
   verl patches of section 7 that apply to the model.
3. Build Mathlib at the pinned revision, the agent environments, and an `AGENT_SIF` with Python
   3.12, and point `AGENT_WS_ROOT` at a shared filesystem.
4. Stage the policy checkpoint and set the environment variables of section 6.
5. Run `python3 tests/run_all.py` on the control host, then `interleave.py sync` and
   `interleave.py verify`, which checks the checkpoint, the Lean stack against the control host,
   disk, the rollout budget, and the generated HarnessEvolve config.
6. Run `interleave.py verify --parity` on the cluster, which checks the token encoding and the
   tool parser against the model's tokenizer, and the smoke tests of `cluster/README.md`.
7. Run `interleave.py init`, then `interleave.py run`. A change of split sizes needs a new run
   root, since a run root records the sizes its splits were cut with.
