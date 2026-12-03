#!/usr/bin/env python3
"""The token stream of one agent trajectory, and the mask that says what to train on.

This is the smallest module here and the one most worth being paranoid about. Everything else
can be wrong in a way that shows up as a bad number; this can be wrong in a way that shows up
as a model that stops emitting tool calls.

THE ONE RULE
    The tokens trained on are the tokens the engine sampled. Never re-tokenized, never
    reconstructed from a parsed message, never rendered from a chat history.

    verl documents why, from their own measurements (`docs/advance/agent_loop.rst`): a tool
    parser rewrites the assistant message it extracts calls from, so re-encoding that message
    does not reproduce what the model emitted -- and "apply_chat_template to the final chat
    history messages make PPO training not even converge in single-turn". Our policy is a
    TOOL-CALLING model served with `--tool-call-parser mistral --reasoning-parser mistral`, so
    every assistant turn goes through exactly that rewrite before the agent ever sees it.

WHAT A TRACE IS
    One append-only token stream per rollout, plus a parallel mask:

        runtime_ids     [ ...initial prompt... | assistant | observation | assistant | ... ]
        response_mask                          [    1 1 1  |    0 0 0    |   1 1 1   | ... ]

    `response_mask` covers everything after the initial prompt and nothing before it, which is
    exactly `verl.experimental.agent_loop.AgentLoopOutput`'s contract: 1 for a token the model
    generated, 0 for a token the environment supplied. The split back into
    (prompt_ids, response_ids) is arithmetic -- see `to_output()`.

    Observation tokens are masked to 0 rather than dropped because they must still be IN the
    sequence: they are what the next assistant turn is conditioned on. Training on them would
    teach the policy to predict Lean compiler output.

WHY THE ENCODER IS INJECTED
    The delta encoding -- "given the previous messages, the updated messages and the current
    token stream, what tokens were appended" -- is model-family-specific boundary handling and
    verl already owns a tested implementation of it (`ContinuousTokenBuilder`). This module
    therefore does the bookkeeping and NOT the encoding: it takes any object with
    `build_initial_tokens`, `merge_non_assistant_tokens`, `merge_assistant_tokens` and
    `align_response_metadata`. That keeps verl's tested boundary logic in the path and keeps
    this file runnable, and unit-testable, on a host with no GPU and no verl.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


class TokenBuilder(Protocol):
    """The subset of `verl.utils.tokenizer.continuous_token.ContinuousTokenBuilder` used here.

    Declared as a Protocol rather than imported so this module has no verl dependency: the
    tests substitute a builder over a toy tokenizer, and the RL phase passes verl's real one.
    """

    def build_initial_tokens(self, messages: list[dict], *, tools: list[dict] | None = None) -> list[int]: ...

    def merge_non_assistant_tokens(self, previous_messages: list[dict], updated_messages: list[dict],
                                   runtime_token_ids: list[int], *,
                                   tools: list[dict] | None = None) -> Any: ...

    def merge_assistant_tokens(self, runtime_token_ids: list[int],
                               assistant_token_ids: list[int]) -> Any: ...

    def align_response_metadata(self, merge_result: Any, response_mask: list[int],
                                response_logprobs: list[float] | None = None, *,
                                assistant_logprobs: list[float] | None = None
                                ) -> tuple[list[int], list[float] | None]: ...


class NotAppendOnly(Exception):
    """The conversation stopped being an extension of itself.

    vibe compacts its context at `auto_compact_threshold`, and a compaction rewrites history
    rather than extending it. There is then no delta to encode: the new prompt is a DIFFERENT
    sequence that happens to mean something similar. Encoding it as an append would silently
    produce a token stream that was never sampled, which is the one thing this module exists
    to prevent -- so it is raised, caught by the trace, and counted (see `Trace.truncated`).
    """


@dataclass
class Trace:
    """One rollout's token stream. Append-only, and it says so when it is not.

    Lifecycle, one call to the model per (observe -> emit) pair:

        t = Trace(builder, tools)
        ids = t.open(messages)           # first call: the whole prompt
        t.emit(token_ids, logprobs)      # what the engine sampled
        ids = t.observe(messages)        # next call: encode only what is new
        t.emit(...)
        ...
        out = t.to_output()              # prompt_ids / response_ids / response_mask
    """

    builder: TokenBuilder
    tools: list[dict] | None = None

    runtime_ids: list[int] = field(default_factory=list)
    """The whole sequence: initial prompt followed by every appended token."""

    response_mask: list[int] = field(default_factory=list)
    """1 = the model generated this token, 0 = the environment supplied it. Aligned to the
    LAST len(response_mask) entries of `runtime_ids`; the rest is the initial prompt."""

    logprobs_are_real: bool = False
    """Did the engine actually RETURN logprobs, or is `response_logprobs` the zero-fill?"""

    response_logprobs: list[float] = field(default_factory=list)
    """The BEHAVIOUR policy's logprob per token, 0.0 on observation tokens. Kept because an
    importance ratio needs the logprobs of the policy that actually sampled, and recomputing
    them from the trained weights after an update measures something else."""

    messages: list[dict] = field(default_factory=list)
    """The message list as of the last call, for the append-only delta."""

    n_generations: int = 0
    """Assistant turns recorded. Not the harness's turn count: the harness may run turns this
    trace never saw, after truncation."""

    truncated: str | None = None
    """Set when recording STOPPED EARLY, with the reason. A truncated trace is still a valid
    prefix of a real trajectory -- every token in it was sampled -- but its reward was earned
    partly after it ends, so `episodes.py` drops it from training by default and counts it."""

    # -- the three operations ------------------------------------------------

    def open(self, messages: list[dict]) -> list[int]:
        """First call. Returns the prompt token ids to hand the engine."""
        if self.runtime_ids:
            raise RuntimeError("Trace.open() called twice; use observe() for later turns")
        self.runtime_ids = list(self.builder.build_initial_tokens(messages, tools=self.tools))
        self.messages = _copy(messages)
        return list(self.runtime_ids)

    def observe(self, messages: list[dict]) -> list[int]:
        """A later call. Encodes ONLY what is new and returns the full prompt token ids.

        Raises `NotAppendOnly` when the history was rewritten rather than extended. The caller
        must still serve the request -- the rollout has to finish so that its REWARD is real --
        but it must stop recording, which is what `cut()` is for.
        """
        if not self.runtime_ids:
            raise RuntimeError("Trace.observe() before open()")
        prev, new = self.messages, _copy(messages)
        if len(new) < len(prev) or new[:len(prev)] != prev:
            raise NotAppendOnly(
                f"history is not an extension of itself: had {len(prev)} messages, got "
                f"{len(new)} and the common prefix differs")
        if len(new) == len(prev):
            # No new message and the last turn already generated: the agent is re-asking the
            # same question. Nothing to encode; the engine gets the same prompt again.
            return list(self.runtime_ids)

        # THE ASSISTANT TURNS IN `new` ARE ALREADY ON THE TAPE.
        #
        # `emit()` appends the SAMPLED tokens to `runtime_ids` but deliberately does not add a
        # message dict to `self.messages` -- we never reconstruct an assistant message from
        # text, because re-rendering a generation is the exact thing this design exists to
        # avoid. So the next `observe()` legitimately arrives with assistant turns in its
        # appended slice, and verl's builder rejects them:
        #
        #     ValueError: Continuous Token only supports appending roles
        #                 ['system', 'tool', 'user'], got 'assistant'
        #
        # Measured 2026-08-28: this fires on the SECOND tool call of every rollout.
        #
        # The fix is to move the diff boundary past them. Those turns are already encoded, so
        # they belong in the PREFIX, not the append -- and taking the dicts from `new` means
        # the caller's own rendering of the assistant turn is used on both sides of the
        # subtraction. The delta is therefore independent of how that turn renders, which is
        # what makes it safe to use a template render of a turn whose real tokens came from
        # the sampler. This is only sound because the template is prefix-stable; the builder
        # still asserts that, so a template where it does not hold raises rather than drifts.
        split = len(prev)
        while split < len(new) and new[split].get("role") == "assistant":
            split += 1
        merge = self.builder.merge_non_assistant_tokens(new[:split], new, self.runtime_ids,
                                                        tools=self.tools)
        self.response_mask, logprobs = self.builder.align_response_metadata(
            merge, self.response_mask, self.response_logprobs)
        self.response_logprobs = list(logprobs or [])
        self.runtime_ids = list(merge.token_ids)
        self.messages = new
        return list(self.runtime_ids)

    def emit(self, token_ids: list[int], logprobs: list[float] | None = None) -> None:
        """Record what the engine sampled. These are the tokens the update trains on."""
        if not self.runtime_ids:
            raise RuntimeError("Trace.emit() before open()")
        token_ids = list(token_ids)
        if logprobs is not None and len(logprobs) != len(token_ids):
            raise ValueError(f"logprobs/token_ids length mismatch: "
                             f"{len(logprobs)} vs {len(token_ids)}")
        # Whether these are the ENGINE's numbers or the zero-fill below. A full-length vector
        # of 0.0 is not distinguishable downstream from real logprobs -- it is a valid float
        # per token and it is TRUTHY -- so the fact has to be carried explicitly rather than
        # re-derived by looking at the values.
        self.logprobs_are_real = self.logprobs_are_real or logprobs is not None
        merge = self.builder.merge_assistant_tokens(self.runtime_ids, token_ids)
        self.response_mask, aligned = self.builder.align_response_metadata(
            merge, self.response_mask, self.response_logprobs,
            assistant_logprobs=list(logprobs) if logprobs is not None else [0.0] * len(token_ids))
        self.response_logprobs = list(aligned or [])
        self.runtime_ids = list(merge.token_ids)
        self.n_generations += 1

    def cut(self, reason: str) -> None:
        """Stop recording, keep what is on the tape. Idempotent; the FIRST reason wins."""
        if self.truncated is None:
            self.truncated = reason

    # -- the result ----------------------------------------------------------

    @property
    def recording(self) -> bool:
        return self.truncated is None

    @property
    def n_response_tokens(self) -> int:
        return len(self.response_mask)

    @property
    def n_trained_tokens(self) -> int:
        """Tokens that will carry loss. The honest measure of what a rollout contributed."""
        return sum(self.response_mask)

    def to_output(self) -> "TraceOutput":
        """Split the stream into verl's (prompt_ids, response_ids, response_mask).

        The arithmetic is the only thing to get right: `response_mask` covers the tail of
        `runtime_ids`, so the prompt is everything before that tail. Mirrors
        `recipe/langgraph_agent/chat_model.convert_to_agent_output`.
        """
        n = len(self.response_mask)
        if n > len(self.runtime_ids):
            raise RuntimeError(f"mask ({n}) longer than the stream ({len(self.runtime_ids)}); "
                               f"the trace is corrupt and must not be trained on")
        if len(self.response_logprobs) not in (0, n):
            raise RuntimeError(f"logprobs ({len(self.response_logprobs)}) do not align with "
                               f"the mask ({n})")
        split = len(self.runtime_ids) - n
        return TraceOutput(
            prompt_ids=list(self.runtime_ids[:split]),
            response_ids=list(self.runtime_ids[split:]),
            response_mask=list(self.response_mask),
            response_logprobs=list(self.response_logprobs),
            logprobs_are_real=self.logprobs_are_real,
            n_generations=self.n_generations,
            truncated=self.truncated,
        )


@dataclass(frozen=True)
class TraceOutput:
    """A trace, in the shape `verl.experimental.agent_loop.AgentLoopOutput` wants.

    Deliberately NOT an `AgentLoopOutput`: that type lives in verl and this one has to be
    constructible, serialisable and assertable on a host with no verl installed.
    `episodes.py` is the single place that converts.
    """

    prompt_ids: list[int]
    response_ids: list[int]
    response_mask: list[int]
    response_logprobs: list[float]
    n_generations: int
    truncated: str | None = None
    logprobs_are_real: bool = False
    """False means `response_logprobs` is zero-fill and must NOT be handed to the trainer."""

    def __post_init__(self) -> None:
        if len(self.response_ids) != len(self.response_mask):
            raise ValueError(f"response_ids ({len(self.response_ids)}) and response_mask "
                             f"({len(self.response_mask)}) must be the same length")

    @property
    def n_trained_tokens(self) -> int:
        return sum(self.response_mask)

    def check_prompt_fits(self, prompt_length: int) -> None:
        """The PROMPT side of the budget, which nothing else enforces.

        `truncate_to` bounds the response; the prompt was left unbounded, and verl does not
        bound it either. Its `_pad_token_ids` calls `tokenizer.pad(padding="max_length",
        max_length=<prompt_length>)` with NO `truncation=True`, so an over-long prompt is
        padded to itself and passed through. The sample then has a longer `input_ids` than
        every other sample in the step and `DataProto.concat` fails at the join -- AFTER all
        256 harness runs of that step have finished, i.e. at the most expensive possible
        moment, with an error that names tensor shapes and not the harness that caused them.

        Raising instead is deliberate. Truncating a prompt silently deletes the front of the
        system prompt -- the tool schema, the instructions -- and the rollout then trains on a
        task it was never actually given, scored by a reward that describes the whole one. And
        the system prompt here is the artifact harness evolution is MUTATING, so an over-long
        one is a real finding about a real candidate, not noise to absorb.
        """
        if len(self.prompt_ids) > prompt_length:
            raise ValueError(
                f"prompt is {len(self.prompt_ids)} tokens, over the trainer's budget of "
                f"{prompt_length} (`rl.prompt_length`). verl pads without truncating, so this "
                f"would fail at DataProto.concat once the whole step had already run. The "
                f"harness's system prompt and tool schema are what occupy this budget.")

    def truncate_to(self, response_length: int) -> "TraceOutput":
        """Cap the response at the trainer's `response_length`, and SAY SO.

        A trajectory longer than the budget is not an error -- Lean agents are long -- but
        cutting it drops the end of the episode, which is where the answer is, while the
        reward still describes the whole thing. So the cut is recorded in `truncated` and
        counted by the step report rather than being invisible padding behaviour.
        """
        if len(self.response_ids) <= response_length:
            return self
        return TraceOutput(
            prompt_ids=self.prompt_ids,
            response_ids=self.response_ids[:response_length],
            response_mask=self.response_mask[:response_length],
            response_logprobs=self.response_logprobs[:response_length],
            logprobs_are_real=self.logprobs_are_real,
            n_generations=self.n_generations,
            truncated=self.truncated or f"response exceeded {response_length} tokens",
        )


def _copy(messages: list[dict]) -> list[dict]:
    """A deep-enough copy that the caller mutating its own list cannot rewrite our history.

    vibe hands the same list object back on the next call with entries appended; without this,
    `self.messages` would alias it and the append-only check would compare a list to itself
    and always pass.
    """
    import copy as _c
    return _c.deepcopy(list(messages))
