# `cluster/` — what runs on a HPC machine

Seventy-odd scripts accumulated here over three weeks of bringing a 222 GB MoE policy up on two
architectures. Most are **settled questions**: each was written to answer one thing that could
not be answered by reading source, it answered it, and the answer is now a line in
`ENVIRONMENT.md` or a memory note. Keeping them is deliberate — several conclusions in this
project were re-litigated from source and got the wrong answer the second time — but without an
index the directory reads as noise, and the live tooling is invisible inside it.

**Five groups. If you are running the pipeline, you need group 1 and nothing else.**

---

## 1. Live — the pipeline invokes these

| file | role |
|---|---|
| `clustera.env`, `clusterb.env` | every machine fact one phase needs. `run_rl_phase.sh` sources one, selected by `$HPC_SYSTEM`. **36 and 17 inbound references** — the two most load-bearing files here. |
| `reanchor_hevo_config.py` | rewrites the VM's paths in `hevo_config.yaml` to the node's. Runs inside every RL job. |
| `prepare_smoke.py` | stages a small end-to-end run: `--preflight` (tier 2), `--real-model` (tier 3), `--uuids-from` for a controlled A/B against ablation C. |
| `watch_job.sh` | follows a running job and prints only the lines worth acting on — causes, symptoms **and** progress. |
| `patch_verl_*.py` | five patches applied to the installed verl. Not optional: MoE weight loading, the fused-kernel `lm_head`, the merge-path unfuse. |
| `check_grading_env.py` | proves Lean, Mathlib, elan and `lean_interact` resolve **on this node**, and fails any path naming a *different* cluster (storage is cross-mounted, so the wrong tree resolves perfectly). |
| `check_epoch_config.py` / `check_epoch_builder.py` / `check_epoch_instantiate.py` | validate the **epoch-rendered** `verl.yaml` — the file the trainer reads — not the base `grpo.yaml`. `instantiate` exists because *compose* never runs verl's `__post_init__`, which is where four run-fatal defects were hiding. |
| `verify_epoch_config.slurm` / `verify_verl_api.slurm` | the two above, as jobs, on the CPU queue. |
| `probe_actor_step.{py,slurm}` | reach `update_actor` in ~20 min with rollouts and reward stubbed. **Memory questions only** — see the caveat below. |
| `grant_checkpoint_access.sh` | share named `/work` trees with one named user. |
| `dump_hang.sh` | py-spy every rank of a hung verl worker. |
| `go_live_clustera.sh` | the unattended bring-up driver. |

> **The probe's blind spot, and it cost five hours.** `probe_actor_step` never starts vibe,
> never calls a tool, never touches a workspace. It cannot see a broken `lake build`, a
> mis-parsed tool call, or `reasoning_effort` being dropped so the policy runs with thinking
> off. Eight stubbed probes ran clean while the reward sat at 0.04. After any change to what
> the model SEES, run `prepare_smoke.py --real-model` instead.

## 2. Environment construction — run once per machine, needed to rebuild one

`build_clustera_lean_stack.slurm` (elan + Lean 4.23.0 + Mathlib → 7,220 oleans, idempotent) ·
`build_x86_container.sbatch` (ClusterB's vLLM image; ClusterA's is aarch64 and **cannot** be
copied) · `install_verl.slurm` (builds `$VERLENV`, pruning everything the container already
provides) · `install_overlay_deps.slurm` (`lean_interact`, `transferqueue`) ·
`resolve_verl.slurm` (works out *which* distributions are missing) · `fetch_leanstral_hf.slurm`
· `fetch_smoke_model.slurm` · `smoke_startup.sbatch` / `smoke_startup_clustera.sbatch` (single- and
multi-node startup paths) · `smoke_full_pipeline.sh` · `make_smoke_config.py` /
`make_debug_config.py`.

`ENVIRONMENT.md` §10 is the order to run them in.

## 3. Checkpoint construction — how `leanstral_hf_fused` came to exist

Run in this order, once. The current checkpoint is the **fused** one; the rest are the path that
led to it and are what you would re-run to rebuild from the original weights.

`fetch_and_test_leanstral.slurm` → `convert_official{,_clusterb}.{slurm,sbatch}` (transformers'
OWN converter — a hand-rolled one scored 61–68% on logit parity) → `extract_text.slurm` (drop
the vision tower) → `unpack_experts.slurm` (packed → per-expert, and declare
`topk_method: noaux_tc` / `scoring_func: sigmoid`, which upstream omits and vLLM requires) →
`fuse_experts.slurm` / `fuse_experts_clusterb.slurm` (**per-expert → fused, the current
layout**) → `stage_fused_checkpoint.slurm` (onto shared `/work`).

Also here: `convert_{full,smoke}.slurm`, `stage_checkpoint.slurm`, `parity_logits{,_clustera}` and
`parity_tokens.slurm` (the acceptance tests for the conversion), `build_tiny_leanstral.slurm` and
`build_tiny_fused.slurm` (Leanstral's exact architecture at toy scale, for rehearsing on a dev
queue), `merge_sam_adapter.slurm`.

> The two directions look redundant and are not. `unpack` satisfies **vLLM's native loader**,
> which only generates per-expert names; `fuse` satisfies **transformers**, which re-packs
> per-expert weights at load with a `torch.stack` into anonymous memory and peaked rank 0 at
> 220.3 GB on a 212.75 GB node. Fused wins because `rollout.load_format: dummy` means vLLM
> never reads the directory at all.

## 4. Settled questions — kept as evidence, not run again

Each of these answered one question that is now recorded elsewhere. **Do not re-litigate any of
them from source; they were measured.**

| file | the question it settled |
|---|---|
| `test_backend_matrix.slurm` | which vLLM backend serves this checkpoint. Native `deepseek_v2` + `FLASH_ATTN_MLA`; the `transformers` backend is **dead on this model**, not a fallback. |
| `test_native_unpacked.slurm` / `test_transformers_load.slurm` | the two halves of the layout question above. |
| `probe_host_ram{,_clustera}.slurm` | what a non-zero FSDP rank costs in host RAM — the number that decided 8 GPUs vs 16. |
| `check_trainability.slurm` / `check_hf_mapping.slurm` | can the FSDP actor use this checkpoint, without loading 238 GB. |
| `check_fp8.slurm` | fp8 dequantization, settled by inspection. |
| `probe_8bit.slurm` | would quantization put ClusterA back in play. |
| `probe_fused_and_sdpa.slurm` | two things that would otherwise fail *inside* a 24 h reservation. |
| `probe_hidden_size_safe.slurm` | is a duplicated top-level `hidden_size` inert for vLLM. |
| `load_leanstral_vllm.slurm` | load the real 238 GB and emit one token. |
| `probe_sam_*.slurm`, `probe_cross_layout_adapter.slurm`, `test_rl_compat_checker.slurm` | the SAM-adapter → RL seam. |
| `probe_startup_clusterb.slurm` | a one-hour debug reservation outside the driver. |

## 5. `adhoc/` — scratch

One-off probes kept with their outputs (`adhoc/resolve/` holds the pip resolution logs that
`install_verl.slurm` was derived from). Nothing here is referenced by anything.

---

## The rule these files exist to enforce

**Build the cheap probe first.** Three consecutive full-length allocations died in their first
60 seconds; a 20-minute reservation *backfills* and answers in minutes what a 24 h one waits
~30 h in the queue to ask. Every `check_*`, `probe_*` and `verify_*` here is that lesson, and
the tier ladder in the top-level `README.md` is its current form.

**And validate the artifact that RUNS.** More than one probe here was, at some point, testing a
file the run does not read — the base `grpo.yaml` instead of the epoch's `verl.yaml`, a builder
constructed with different kwargs than production, a `$BASE_MODEL` naming a checkpoint that no
longer exists. A green probe against the wrong artifact is worse than no probe.
