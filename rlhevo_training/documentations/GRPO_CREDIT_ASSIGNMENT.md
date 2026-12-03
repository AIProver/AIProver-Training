# One reward, many turns: does GRPO still work here?

**The question.** A rollout calls the model many times inside the agent -- assistant turn, tool
result, assistant turn, ... -- and only the final artifact is graded. One scalar for the whole
trajectory. Is that a problem for GRPO?

**The short answer.** No. That is the shape GRPO was designed for. It is outcome-supervised by
construction: the group mean replaces the critic (DeepSeekMath, arXiv:2402.03300), so a single
scalar per trajectory is the intended input, not a compromise. There is no per-turn reward to
be missing.

Whether it works *in this pipeline* is decided by three mechanics, none of which is the
algorithm. All three were read in the code on 2026-09-16; file:line references are given so
each claim can be re-checked rather than believed.

---

## 1. The loss mask -- CORRECT

This is the mechanic that most often silently breaks multi-turn RL, so it is worth stating
plainly. `rlhevo/tokens.py:22-32` keeps ONE append-only token stream per rollout with a
parallel mask:

    runtime_ids     [ ...initial prompt... | assistant | observation | assistant | ... ]
    response_mask                          [    1 1 1  |    0 0 0    |   1 1 1   | ... ]

`1` = a token the model generated, `0` = a token the environment supplied. That is exactly
`verl.experimental.agent_loop.AgentLoopOutput`'s contract.

Observation tokens are **masked, not dropped**: they must stay in the sequence because the next
assistant turn is conditioned on them, but they contribute no gradient. Had they been left
unmasked, training would teach the policy to predict Lean compiler output. They are not.

A related correctness point the same module documents: the stream is reconstructed from parsed
messages, never re-rendered from chat history. The policy is served with `--tool-call-parser
mistral --reasoning-parser mistral`, and a tool parser REWRITES the assistant message it
extracts calls from -- so re-encoding the history does not reproduce what the model emitted.
verl measured that this makes "PPO training not even converge in single-turn".

## 2. The advantage -- CORRECT, and deliberately better than the default

`rlhevo/rl.py:725-734` sets Dr. GRPO (arXiv:2503.20783): the advantage is `reward - mean`, with
**no division by the group standard deviation**, overriding verl's default
(`core_algos.py:325-328`).

The reason is measured, not stylistic: only ~36-55% of problem groups have any reward spread at
all (step0val, k=4), and most that do are near-degenerate -- a 7-1 split at 8 rollouts has
std ~0.35. Dividing by a small std multiplies up exactly the groups carrying the least
information, so the noisiest gradients would get the largest weight.

## 3. Degenerate groups -- THE ACTUAL LIMITING FACTOR

With one scalar per trajectory, a group whose rollouts all score the same contributes **zero
gradient**: every advantage is `reward - mean = 0`. At `rollouts_per_problem: 8`, that is an
entire problem's compute producing nothing.

Measured: **only ~36-55% of groups have spread.** So on the order of half the rollout budget
teaches nothing. This is not GRPO failing -- it is the price of outcome supervision, and it is
the single most important number to watch.

**The rung structure is the mitigation, and this is why it matters so much:**

    no_answer 0.0 | no_elaborate 0.05 | incomplete 0.15 | compiles 0.30
                  | incomplete_faithful 0.50 | solved 1.0

Partial credit manufactures spread where a binary solved/unsolved reward would produce none. A
group where 8 rollouts all fail to solve still separates into `compiles` vs `incomplete` vs
`no_answer` and still teaches something. **Any change to the reward that collapses rungs
directly destroys gradient**, and that is the lens the planned reward refactor should be judged
through.

**This is already instrumented, and the two counters mean different things.**
`rlhevo/reward_manager.py:494` and `:504-511`:

    groups_with_gradient   len(set(rewards)) > 1  -- the group had SPREAD, so it teaches
    gradient_fraction      groups_with_gradient / groups  -- THE metric for this question
    groups_degenerate      len(rewards) < 2       -- the group LOST rollouts (structural)

`gradient_fraction` is the empirical answer to "will GRPO work ok". It is printed every step and
appended to `progress.jsonl`; it does not need to be argued about.

`groups_degenerate` is a different and nastier failure, and it is worth understanding why it is
counted separately. If a group shrinks to ONE trajectory, verl takes
`mean=0.0, std=1.0` (`core_algos.py:314-316`) -- so the advantage becomes the **raw uncentered
reward**. That is a genuinely biased gradient, and a silent one, because the step still reports
a perfectly plausible mean reward. It should be impossible: `agent_loop._empty_output` returns
one masked token for a failed rollout rather than nothing, so a dead rollout keeps its place in
the group. The counter exists to prove that assumption still holds, because the failure it
guards against is invisible from the loss curve.

**The consequence that is easy to miss: the effective batch is not the nominal batch.** At
`problems_per_step: 32` x `rollouts_per_problem: 8` the nominal batch is 256 rollouts, but only
the groups with spread contribute. If half the groups are flat, the effective batch is half the
nominal one -- and **a learning rate tuned against the nominal number is tuned against a number
that is wrong by an unknown factor.** Read `gradient_fraction` before reading the loss curve.

---

## Open decisions (not bugs -- choices worth making on purpose)

### Sub-agent tokens receive NO gradient

`rlhevo/shim.py:137-146`. When the harness delegates, the sub-agent's conversation is routed to
its own session, and `take()` **drops sub-sessions**: "served but never trained on."

Consequence: delegated reasoning shapes the reward but produces no learning signal -- only the
orchestrator is trained. This is defensible (it sidesteps attributing one final reward across
several independent token streams, and it stops a long-lived actor leaking a rollout's worth of
ids per delegation), but it has a consequence specific to THIS project: **harness evolution can
quietly move work out of the trainable path.** A child harness that delegates more will look
better on fitness while giving RL less to learn from. Worth watching as a co-evolution failure
mode.

### `loss_agg_mode` is verl's default `token-mean`

Nothing in the repo overrides it (`verl/workers/config/actor.py:167`). It normalizes the loss by
token count, which introduces a length bias -- and Dr. GRPO, whose std argument was adopted
above, argues against length normalization for the same family of reasons. The two positions are
arguably inconsistent. A refinement, not a bug; listed so the inconsistency is deliberate rather
than accidental.

### Truncation is counted, not scored

`reward_manager.py:514` tracks `truncated`, but a truncated rollout is graded on whatever it
produced. So "ran out of context" and "answered wrongly" are the same signal to the optimizer.
Reasonable -- a context blowout IS a real failure the policy should learn to avoid -- but it
means the model cannot distinguish the two, and a systematic truncation problem would read as a
quality problem.

### Credit assignment across turns is weak, and that is expected

One scalar spread over a ~24k-token, many-turn trajectory means every token in a winning rollout
receives the same positive advantage, including the turns that wasted time. That is **variance,
not bias**: it makes learning slow, not wrong. It is also what essentially all agentic RL does
today. No action; recorded so it is not mistaken for a defect later.

---

## Verdict

GRPO is sound for this setup, and the two things that would have made it unsound -- an
unmasked observation stream and std-normalized advantages on a low-spread corpus -- are both
already handled correctly and for stated reasons.

The risk is not correctness. It is **sample efficiency**: roughly half the groups are expected
to carry no gradient, so `gradient_fraction` is the number that decides whether a run is worth
its node-hours. Watch it from step 1 of the first real phase.

*Written 2026-09-16 from a read of the code at that date. Claims are file:line-referenced so
they can be revalidated rather than trusted.*
