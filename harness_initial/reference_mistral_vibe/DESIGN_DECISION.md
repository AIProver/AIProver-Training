# What we take from Mistral, what we keep, and why

Evidence from `mistral-vibe` 2.24.2 and `lean-lsp-mcp` 0.30.0, both installed and
inspected. **No copies of their files are kept here** -- the prompt is vendored into
`../seed_harness/lean_agent.py` (with its upstream sha256 recorded), and their four model
settings are constants there. To see their originals again:

```bash
V=/work/PROJECT/USER/clusterb/vibe_env/lib/python3.12/site-packages/vibe
cat $V/core/prompts/lean.md          # the system prompt
sed -n '/^LEAN = AgentProfile/,/^)/p' $V/core/agents/models.py   # the agent profile
```

Evidence gathered from `mistral-vibe` 2.24.2 and `lean-lsp-mcp` 0.30.0, both installed and
inspected (not read from docs).

## Take from Mistral

| what | where | why |
|---|---|---|
| the Lean system prompt | `vibe/core/prompts/lean.md` | tuned for this exact model by the people who trained it; contains Lean knowledge ours lacked (`grind` on >= 4.22.0, avoid `native_decide`, break loops after 2 attempts, "tools may differ from training") |
| the 23 LSP tools, exact names | `lean-lsp-mcp` | `lean_goal` / `lean_term_goal` give proof state, which our harness has no way to see. Names kept because Leanstral was shipped alongside this server and has likely seen them |
| model settings | `LEAN` AgentProfile | `thinking: high`, `temperature: 1.0`, `auto_compact_threshold: 200_000` — these already match ours, so it is validation rather than change |
| ablation knobs | `--disable-tools`, `--tool-descriptions`, `--instructions` | better than ours: a tool ablation becomes a flag, and tool descriptions (which ARE prompt text) can be swapped without forking code |

## Keep ours

**The scaffold.** Their `ConversationMiddleware` protocol exposes `before_turn()` only, and
their hook system has exactly three events (`PRE_TOOL`, `POST_TOOL`, `POST_AGENT`). That
covers our repetition guard, exploration budget and truncation — but **not** the two
behaviours that matter most:

- **Forced finalisation** withdraws tools as the turn cap approaches. Needs a per-model-call
  tool override; vibe has only static `disabled_tools`.
- **Persistence pushback** fires after the model stops calling tools, and sends it back if
  what it is about to hand in is not an answer. Needs an after-model hook with control flow;
  vibe has none.

**The evaluation shell.** Vibe is an interactive CLI; `lean-lsp-mcp` states outright *"This
MCP does NOT edit files."* Neither provides per-problem isolation, the graded-file contract,
`sorry`/vacuity/axiom checking, the single-json record, resumability across 3,084 runs, or
schema-identical scoring against condition A.

## The prompt is VENDORED, not read at runtime

An earlier version of `lean_agent.py` read `lean.md` from the installed package so upgrades
would be inherited. That is wrong for an ablation: `pip install -U mistral-vibe` would
silently change the condition mid-study, and the measured effect would move with it.

So the prompt is vendored into our tree, freely editable, with the upstream sha256 recorded
(`20bcaaf5b581daa0` for 2.24.2). `check_upstream()` compares against the installed package
and reports drift, so a fork is deliberate rather than accidental.

## What was removed from their prompt, and why

`lean.md` is an interactive coding-agent prompt. Three rules break a headless batch run:

- *"If unclear, default to investigate ... Do not edit files."* — with no conversation to
  disambiguate a bare theorem, "unclear" is always true, so the agent is told not to write.
- *"Wait for the user to confirm before exploring any files."* — waits forever.
- *"If stuck, ask the user one specific question."* — no user; the turn is wasted.

Two repository-oriented sections were also dropped (project creation / `lake exe cache get`,
and git-commit hygiene): our task is one theorem into one file, already built.
