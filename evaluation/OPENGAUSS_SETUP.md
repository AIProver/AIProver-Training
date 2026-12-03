# OpenGauss inference backend (step1)

This documents how the `opengauss` inference backend is set up and run, how the
Claude Code backend it spawns is configured, and the non-obvious fixes that make
non-interactive (headless) runs work reliably.

`INFERENCE_BACKEND="opengauss"` drives [math-inc/OpenGauss](https://github.com/math-inc/OpenGauss)'s
*managed Lean autoformalize workflow* once per sample and captures the produced
Lean 4 text. The glue lives in [opengauss_utils.py](opengauss_utils.py); it is
called from [gpu_inference.py](gpu_inference.py), launched by
[step1_run_inference.sh](step1_run_inference.sh), and configured by
[CONFIG.conf](CONFIG.conf).

## How it works (one sample)

OpenGauss normally runs as an interactive tmux orchestrator that spawns the
workflow in a detached daemon thread, so a plain `gauss -q` returns before the
proof is done and the output is never captured. We bypass only that wrapper and
call OpenGauss's own staging entrypoint directly:

```
gauss_cli.autoformalize.resolve_autoformalize_request(...)
```

That does the full real setup — Lean project discovery, `lean4-skills` plugin
staging, the `lean-lsp` MCP server, the startup-context file, backend selection
(`claude-code` vs `codex`), and the child environment — and returns a
ready-to-run argv + env. We then run that backend **synchronously in the
foreground in headless mode** (`claude -p` / `codex exec`) and capture the
`.lean` file it writes.

Two managed backends are supported via `OPENGAUSS_BACKEND`:
- `claude-code` — the Claude Code CLI (`claude`).
- `codex` — the OpenAI Codex CLI (`codex`).

## Prerequisites

Install once and make sure all are on `PATH`:

| Tool | Why | Install |
|------|-----|---------|
| OpenGauss checkout | provides the `gauss_cli` Python package | `git clone https://github.com/math-inc/OpenGauss.git ~/OpenGauss` |
| `elan` (→ `lake`, `lean`) | the `lean-lsp` MCP server shells out to `lake`/`lean` for real Lean feedback | `curl https://elan.lean-lang.org/elan-init.sh -sSf \| sh` then ensure `~/.elan/bin` is on `PATH` |
| `uv` / `uvx` | runs the `lean-lsp` MCP server | `pip install --user uv` |
| `git` | stages the `lean4-skills` plugin | system package |
| `rg` (ripgrep) | Lean local search inside the workflow | system package |
| `claude` **or** `codex` CLI | the managed backend that actually generates Lean | see below |

The Python env (`gpu_inference.py` and deps) should be active before running —
e.g. a virtualenv with the project requirements.

`ensure_opengauss_backend_ready()` in [opengauss_utils.py](opengauss_utils.py)
checks most of these and fails fast with actionable messages.

## Setting up the Claude Code backend

1. **Install the Claude Code CLI** so `claude` is on `PATH`. Verify with
   `claude --version`.
2. **Authenticate.** Either `claude login` (interactive, cached for later
   headless runs) or export `ANTHROPIC_API_KEY` in the shell. Unset any
   conflicting auth env vars so the intended one is used.
3. **Smoke-test before a long run:**
   ```bash
   claude --model <model-id> -p "reply with OK only"
   ```
   It should print `OK`. If this fails, the full run will fail on every sample.
4. **Pin the model in CONFIG.conf** via `OPENGAUSS_CLAUDE_MODEL`. This is passed
   as `claude --model <id>`. If left empty, OpenGauss falls back to its built-in
   default model id, which may not be valid on your setup — so set it explicitly.

How the claude argv is built: [`_headless_claude_argv`](opengauss_utils.py)
turns OpenGauss's interactive argv into a captured `claude -p
--permission-mode bypassPermissions` run, and passes the staged `lean4-skills`
plugin (`--plugin-dir`) and the `lean-lsp` MCP config (`--mcp-config`)
explicitly. The prompt is fed via **stdin** (not as a positional arg), because
`--plugin-dir` / `--mcp-config` are variadic and would otherwise swallow a
trailing positional prompt.

## Key config knobs (CONFIG.conf)

```sh
INFERENCE_BACKEND="opengauss"

OPENGAUSS_REPO="$HOME/OpenGauss"          # checkout containing gauss_cli/
OPENGAUSS_BACKEND="${OPENGAUSS_BACKEND:-codex}"   # codex | claude-code
OPENGAUSS_WORKFLOW="autoformalize"        # autoformalize|prove|formalize|draft|autoprove
OPENGAUSS_PROJECT_DIR="../opengauss_mathlib"      # see "Project dir" below
OPENGAUSS_LEAN_TOOLCHAIN="leanprover/lean4:v4.23.0"
OPENGAUSS_AUTH_MODE="login"               # reuse the CLI's own cached auth
OPENGAUSS_TIMEOUT=600                      # per-sample wall-clock seconds (see below)
OPENGAUSS_MAX_RETRIES=3                    # retries on TRANSIENT failures only
OPENGAUSS_CLAUDE_MODEL="<model-id>"       # claude-code backend: set explicitly
```

### Choosing `OPENGAUSS_TIMEOUT`

This is the **per-sample** wall-clock cap (one row = `NUM_SAMPLES_K` samples run
sequentially, so a row's worst case is roughly `K * OPENGAUSS_TIMEOUT`). The
managed agent run is network-bound on the model provider, not CPU-bound, so
a single hard theorem can otherwise ramble right up to the cap.

Measured on LoCoLib `claude-code`: typical samples land in **~240-430s**.
`OPENGAUSS_TIMEOUT=600` (10 min) gives normal proofs ~1.4-2.5x headroom while
capping a stuck/rambling sample at half the original 1200s. Net effect: faster
tail rows, with a small risk of truncating an unusually long legitimate proof.

- A sample cut at the timeout still keeps any `.lean` file the agent had already
  written (so a timed-out sample is not always a loss).
- If you see *more* `ERROR [...]` / empty samples in the step1 output after
  lowering it, the cap is too tight for this dataset — raise back toward 1200.
- This value is read **once at launch** into each worker's environment; changing
  it requires restarting step1 (or the sharded workers). Resume is near-lossless
  — completed rows are skipped; only the in-flight rows restart.

The `OPENGAUSS_BACKEND="${OPENGAUSS_BACKEND:-codex}"` form means a value already
exported in the environment **wins** over the file default. That lets two
backends run concurrently in separate tmux panes:

```bash
OPENGAUSS_BACKEND=claude-code ./step1_run_inference.sh   # one pane
OPENGAUSS_BACKEND=codex       ./step1_run_inference.sh   # another pane
```

**Project dir matters for fidelity.** If `OPENGAUSS_PROJECT_DIR` points at a
real, pre-built Lean project (e.g. a Mathlib checkout with prebuilt `.olean`
cache), it is reused as-is for all samples and the agent's `lean-lsp` gets real,
fast feedback (`import Mathlib` resolves instantly). If it points at a non-Lean
dir, step1 scaffolds a fresh minimal project per sample (no Mathlib; the agent
flies blind on imports — slower, lower fidelity). step2 always does the
authoritative type-check either way.

Output files are named by the model the chosen backend **actually calls** (not
`MODEL_ID`), e.g. `<model>-opengauss-claude-code-...` vs
`<model>-opengauss-codex-...`, so the two backends never collide on disk.

## Running and resuming

```bash
cd evaluation
OPENGAUSS_BACKEND=claude-code bash step1_run_inference.sh </dev/null 2>&1 \
  | tee ../LOGS/step1_opengauss_cc.log
```

Run inside a detached tmux/screen session for long jobs. The `</dev/null` is
**required** — see the fixes below.

**Resume is automatic and free.** `prepare_jsonl_to_evaluation` in
[gpu_inference.py](gpu_inference.py) reuses an existing `*_output.jsonl` if
present ("Output file already exists, resuming!"), and the main loop skips any
row already marked `INFERENCE_DONE == "yes"`. So re-running step1 picks up
exactly where it stopped — completed rows are skipped instantly, only the
remaining rows call the model.

**To resume, the backend must match the existing output files.** The on-disk
file prefix encodes the backend (`...-opengauss-claude-code-...`). If the
CONFIG default backend differs (e.g. `codex`), you must export
`OPENGAUSS_BACKEND=claude-code` so the resume targets the same files — otherwise
it starts a fresh, separate `codex` run instead of continuing the claude one.

## Fixes / gotchas (the non-obvious bits)

### 1. Headless runs MUST redirect stdin from `/dev/null`

OpenGauss's **staging** step runs `claude plugin marketplace add <lean4-skills>`.
If that marketplace is already registered, the command prompts interactively. In
a tmux pane the child inherits the pane's tty as stdin and **blocks forever**
waiting for input. Staging has **no timeout** in the code (only the backend
*run* has `OPENGAUSS_TIMEOUT`), so the whole job hangs on the first sample.

Symptom: the run looks alive but makes no progress; the wedged `claude plugin
marketplace add` child has accumulated **0s of CPU** over many minutes (state
`Sl+`, `%cpu 0.0`).

Fix: launch step1 with `</dev/null`. With closed stdin the command returns
immediately (`Marketplace '…' already on disk`, exit 0). Verify in isolation:
```bash
timeout 20 claude plugin marketplace add <path> </dev/null   # should exit 0 fast
```

### 2. The tqdm `0/N` progress bar can be a stale render

Right after launch the bar may still read `0/471` even though resume is working.
The skipped (already-done) rows `continue` through the loop instantly without
repainting the bar. The **authoritative** progress signal is the per-dataset
`*_LOG.txt`, which writes a `NUM<n>` marker for **every** row (skipped or not):

```bash
grep -oE "NUM[0-9]+" <dataset>_LOG.txt | sed 's/NUM//' | sort -n | tail -1
```

If that highest `NUM` equals (rows already done + 1), resume skipped correctly
and is now generating the first not-yet-done row.

### 3. Transient-failure retries vs. hard failures

`OPENGAUSS_MAX_RETRIES` only retries **transient** backend failures (throttling,
5xx, stream resets, brief auth-shim lapses — see `_TRANSIENT_MARKERS` in
[opengauss_utils.py](opengauss_utils.py)). Genuine config errors are not retried
and surface immediately. A sample that produces no Lean is recorded as
`ERROR [...]` so `pass@k` tolerates a fraction without re-spending tokens.

### 4. A `.lean` file is accepted even if the CLI returns non-zero

The real artifact is the `.lean` file the workflow writes, not stdout. A file
created/modified during the run is accepted regardless of return code (a good
file can land even when transient throttling makes `rc != 0`). On a clean
finish (`rc == 0`) it also accepts inline Lean from stdout. This is why even a
timed-out sample can still yield a valid result.

### 5. `LOGS/` dir must exist for the `tee` console log

`tee ../LOGS/step1_*.log` silently does nothing if `../LOGS/` doesn't exist —
the run is unaffected (the per-dataset `*_LOG.txt` is the real log) but you lose
the console capture. `mkdir -p ../LOGS` first if you want it.

## Quick health check while running

```bash
# Is it alive and what's it doing?
tmux attach -t <session>                      # or:
pstree -p $(pgrep -f gpu_inference.py | head -1)

# Which row is each dataset on? (authoritative)
grep -oE "NUM[0-9]+" <dataset>_LOG.txt | sed 's/NUM//' | sort -n | tail -1

# How many rows are done?
python3 -c 'import json,sys; d=[json.loads(l) for l in open(sys.argv[1])]; \
print(sum(x.get("INFERENCE_DONE")=="yes" for x in d), "/", len(d))' <output>.jsonl
```
A backend that is genuinely working shows a `claude`/`codex` child with its MCP
servers spawned and **growing** CPU time; a hung staging child shows 0s CPU.
