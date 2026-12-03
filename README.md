# AIProver: Training and Evaluation

This repository contains the training and evaluation code of *AIProver: Agentic
Auto-Formalization of Mathematical Research via Certificate-Driven Evolving Harness* (ICLR 2027
submission). AIProver is an agent built from an open-weight model, Leanstral-1.5-119B-A6B, and
the harness that drives it through the Lean 4 tools. The model is first fine-tuned as a
Semantic Alignment Model (SAM), whereas the harness is improved by HarnessEvolve, a
certificate-driven evolutionary search; the two are then co-evolved, alternating HarnessEvolve
with Agentic Reinforcement Learning via Symbolic Feedback (RLSF). A single verifier-based reward
scores both, and its certificates guide the harness mutations. The data lives in the
[AIProver-Data](https://huggingface.co/datasets/AIProver/AIProver-Data) submodule, hosted on Hugging Face, and the released harness
and coding-agent skill live in the
[AIProver-Harness](https://github.com/AIProver/AIProver-Harness) submodule. The trained
model is released as [aiprover-119b](https://huggingface.co/AIProver/aiprover-119b). The trained
model is released as [aiprover-119b](https://huggingface.co/AIProver/aiprover-119b).

```mermaid
flowchart LR
    D[(data/<br>LoCoBench)] --> G[distillation/<br>synthetic traces]
    G --> S[sam_training/<br>SAM fine-tuning]
    D --> H0[harness_initial/<br>seed harness H0]
    H0 --> E[rlhevo_training/<br>HarnessEvolve]
    S --> R[rlhevo_training/<br>Agentic RLSF]
    E <--> R
    V[rlhevo_training/<br>reward and certificate] -.-> E
    V -.-> R
    R --> C[harness_evolved/<br>model + evolved harness]
    C --> X[evaluation/<br>LoCoBench-Val, OOD]
```

## Layout

| Directory | Contents | Paper |
|---|---|---|
| `data/` | Submodule: LoCoBench, distilled traces, training sets, splits | Sec. 5.1, App. A.2, E |
| `locobench/` | LoCoBench extraction, informalization, and statistics scripts | App. A.2 |
| `distillation/` | Synthetic data generation with Pantograph verification and repair | App. E |
| `sam_training/` | SAM and SFT fine-tuning, the merge into the RL policy, latent-space tests | Sec. 4.1, App. F |
| `rlhevo_training/` | Reward ladder and certificate, HarnessEvolve, Agentic RLSF, co-evolution driver | Sec. 4.2 |
| `harness_initial/` | Seed harness H0 | App. G.1 |
| `harness_evolved/` | Evolved harness used for all reported AIProver results | App. G.2 |
| `harness_runner/` | Harness rollouts and the type-correctness and BEq+ graders | Sec. 4.2.1 |
| `lean_interaction/` | Lean 4.23.0 project builder, REPL type-checker, BEq+ | App. A.4.2 |
| `evaluation/` | Inference and evaluation of every system: pass@k, dual LLM judge, cost | Sec. 5.2, App. A.4 |
| `results/` | Metrics, cost ledgers, judge audit, and research-paper experiments | Sec. 5.3, 5.4 |
| `vendor/AIProver-Harness/` | Submodule: AIProver as a skill for Claude Code and Codex | App. B, G.3 |

## Setup

The setup script initializes both submodules, creates the Python 3.12 environment in `.venv`,
and builds Lean 4.23.0 with Mathlib (about 10 GB); it requires git-lfs. The optional argument
`distill` adds the Pantograph environment of `distillation/`, `agents` adds the agent
environments of the harness, and `train` adds the training stack (verl 0.9.0, vLLM 0.27.1,
PEFT) and the two Python 3.12 environments of the rollout agent, for a Linux host with GPUs.

```bash
git clone --recurse-submodules https://github.com/AIProver/AIProver-Training
cd AIProver-Training && ./setup.sh
```

Credentials are read from the environment only: `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`,
`OPENROUTER_API_KEY`, `HF_TOKEN`, and `WANDB_API_KEY`, each needed only by the stages that call
the corresponding service.

## Running the pipeline

Each directory documents its stage in its own README. The defaults reproduce the released
model: Leanstral-1.5-119B-A6B with the settings of the original run. Each stage also has the
paper's settings as a `config.paper.yaml` profile, and another base model such as Nemotron is
selected through environment variables, listed in `rlhevo_training/RL_hevo_interleaved/README.md`
and `sam_training/README.md`. Models are served through vLLM's OpenAI-compatible endpoint,
which every harness reads from `AGENT_API_BASE`. The distilled traces are released in `data/`,
so training starts from SAM.

1. Fine-tune SAM and merge it into the base, which becomes the starting policy:
   ```bash
   export SAM_MODEL=<base checkpoint> SAM_RUN_ROOT=<runs>
   (cd sam_training && SAM_LAM=1 SAM_TP=1 SAM_NAME=sam sbatch -N 8 scripts/train.sbatch)
   (cd sam_training && python merge.py $SAM_RUN_ROOT/sam <merged checkpoint>)
   ```
2. Describe the cluster in `rlhevo_training/RL_hevo_interleaved/sites.yaml` and
   `cluster/site.env` (from the `.example` files), and set `POLICY_PATH` to the merged checkpoint;
   for another model, also set the variables of the table in that directory's README.
3. Run the co-evolution, rounds of HarnessEvolve followed by Agentic RLSF, each kept only if a
   held-out gate improves (add `--config config.paper.yaml` for the paper's settings):
   ```bash
   cd rlhevo_training/RL_hevo_interleaved
   python interleave.py init && python interleave.py verify && python interleave.py run
   ```
4. Score any system on LoCoBench-Val with four attempts per instance (`evaluation/README.md`).

The original run used 8 GPUs for SAM, 16 GH200 GPUs for each RLSF phase, and 4 GPUs to serve
the policy during HarnessEvolve and the gate, with the loop driven from a CPU host over ssh.
The HarnessEvolve mutator runs Claude Code, and the evaluation judges call the Anthropic and
OpenAI APIs. The released weights (FP8, about 120 GB) are served as follows:

```bash
vllm serve AIProver/aiprover-119b \
    --tokenizer-mode mistral --config-format mistral --load-format mistral
```

The test suites below need neither a GPU nor Lean:

```bash
(cd rlhevo_training/harness_evolution && python tests/run_all.py)
(cd rlhevo_training/RL_hevo_interleaved && python tests/run_all.py)
(cd rlhevo_training && python -m reward_checks.test_checks)
(cd sam_training && python -m unittest tests.test_all)
(cd harness_runner && python test_statement_extraction.py)
```

## Results

All results are pass@4 on LoCoBench-Val (771 instances). A candidate is semantically correct
(SC) when at least one judge accepts the formal comparison with the Mizar gold and both judges
accept the informal comparison, which is the `or_fl_and_nl` scorer of `evaluation/metrics.py`.
`results/README.md` maps every reported number to its metrics file.

| System | TC | TC+SC | TC+SC, full proofs |
|---|---:|---:|---:|
| Leanstral-1.5, seed harness H0 | 57.6 | 19.8 | 15.7 |
| Leanstral-1.5, HarnessEvolve | 84.4 | 28.7 | 22.6 |
| AIProver, standalone | 94.8 | 39.0 | 36.7 |
| AIProver + Codex (GPT-5.6-Sol) | 98.7 | 62.4 | 62.4 |
| AIProver + Claude Code (Claude Opus 5) | 100.0 | 79.8 | 79.8 |
| Numina-Lean-Agent + Claude Code (Claude Opus 5) | 100.0 | 72.6 | 72.5 |
| Claude Code (Claude Opus 5) | 92.2 | 41.9 | 41.9 |

On out-of-distribution benchmarks, AIProver with Claude Code reaches TC+SC of 82.7% on
ShadowBench (98 instances), 68.3% on MathAtlas-Test (142), and 34.5% on MathAtlas-Hard (328).

## License

LoCoBench derives from Mathlib and CSLib (Apache-2.0), the Mizar Mathematical Library, and a
textbook on bounded arithmetic, each under its own terms. `lean_interaction/run_beq_plus.py`
vendors the BEq+ implementation of Poiroux et al. (2025), and `harness_initial/lean_harness.py`
vendors the Lean agent prompt of `mistral-vibe`. The model weights are released under AGPL-3.0.
