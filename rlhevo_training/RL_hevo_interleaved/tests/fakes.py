#!/usr/bin/env python3
"""Stand-ins for the three things this package cannot have on a host with no GPU.

    FakeTokenizer   a toy, reversible word tokenizer
    FakeBuilder     the `ContinuousTokenBuilder` protocol `tokens.Trace` consumes
    fake_generate   a `Shim.generate` that returns a scripted response

FakeBuilder is deliberately a REAL implementation of the protocol, not a mock: it renders a
message list to tokens, computes the delta of an append, and reports boundary edits the same
way verl's does. That is what makes the token/mask assertions meaningful -- a mock that
returned canned lists would only test the assertions.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any


class FakeTokenizer:
    """Word-level, reversible, with a stable vocabulary. `decode(encode(x)) == x`."""

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}
        self.inv: dict[int, str] = {}

    def encode(self, text: str) -> list[int]:
        out = []
        for w in text.split(" "):
            if w not in self.vocab:
                i = len(self.vocab) + 1000
                self.vocab[w] = i
                self.inv[i] = w
            out.append(self.vocab[w])
        return out

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        del skip_special_tokens
        return " ".join(self.inv.get(i, "<unk>") for i in ids)

    def apply_chat_template(self, messages, *, tokenize=True, add_generation_prompt=False,
                            tools=None, **kw):
        """The template surface `parity.check` needs.

        Extra kwargs (`reasoning_effort`, ...) are accepted and ignored: the point of the fake
        is prefix-consistency -- adding a message must APPEND -- which is the property the
        delta encoding relies on. Returns a plain list, unlike transformers 5.x which returns a
        BatchEncoding; `parity._ids` handles both, and the fake covers the simpler branch.
        """
        del kw
        text = render(list(messages), tools, generation_prompt=add_generation_prompt)
        ids = self.encode(text)
        return ids if tokenize else text


# The marker this toy template puts where the model is expected to generate. Named so the
# builder can recognise -- and remove -- a stale one, instead of hardcoding the string twice.
GENERATION_PROMPT = "[ASSISTANT]"


def render(messages: list[dict], tools: list[dict] | None, *, generation_prompt: bool) -> str:
    """A chat template: one line per message, tools once at the top."""
    parts = []
    if tools:
        parts.append("[TOOLS] " + json.dumps([t.get("name", "?") for t in tools]))
    for m in messages:
        body = str(m.get("content") or "")
        if m.get("tool_calls"):
            body += " [CALLS] " + json.dumps([c["function"]["name"] for c in m["tool_calls"]])
        parts.append(f"[{m['role'].upper()}] {body}")
    if generation_prompt:
        parts.append(GENERATION_PROMPT)
    return " ".join(parts)


@dataclass
class _Merge:
    token_ids: list[int]
    appended_token_count: int
    kind: str = "non_assistant"
    inserted_token_ids: list[int] = field(default_factory=list)
    removed_prefix_token_count: int = 0


class FakeBuilder:
    """The `tokens.TokenBuilder` protocol, over `FakeTokenizer`.

    `merge_non_assistant_tokens` computes the append the way the real builder does: render the
    new messages plus the generation prompt, and drop the prefix the previous render already
    accounted for. It also mimics the real one's boundary behaviour -- the previous turn's
    generation-prompt tokens are REMOVED before the new observation is appended, which is
    exactly the `removed_prefix_token_count` case the mask alignment has to survive.
    """

    def __init__(self, tokenizer: FakeTokenizer | None = None) -> None:
        self.tok = tokenizer or FakeTokenizer()

    # -- the protocol --------------------------------------------------------
    def build_initial_tokens(self, messages, *, tools=None, **_kw) -> list[int]:
        return self.tok.encode(render(messages, tools, generation_prompt=True))

    def merge_non_assistant_tokens(self, previous_messages, updated_messages,
                                   runtime_token_ids, *, tools=None) -> _Merge:
        """The delta the way a real builder computes it: keep the live stream, drop the stale
        generation prompt, append an encoding of only the NEW messages.

        WHAT IT MUST NOT DO, and the reason the whole package exists:
            it must not re-render the conversation. The live stream contains the tokens the
            ENGINE ACTUALLY SAMPLED for each assistant turn; a template re-render replaces them
            with the template's idea of that turn, which is how "the tokens trained on are the
            tokens sampled" stops being true. (An earlier version of this fake did exactly that
            and the invariant test caught it: the first generation vanished from the mask.)

        WHAT WAS MISSING BEFORE:
            the stream ends with a GENERATION PROMPT -- correct when it was added, since the
            model generated right after it, but an observation belongs BEFORE the next one. The
            previous version appended blindly and returned `removed_prefix_token_count=0`, so
            the stream accumulated one stale marker per turn while the docstring claimed
            otherwise. That left the `removed_prefix_token_count` branch of
            `align_response_metadata` -- the exact branch the mask alignment exists to survive
            -- unexecuted by the entire suite.
        """
        if len(updated_messages) < len(previous_messages) or \
                updated_messages[:len(previous_messages)] != previous_messages:
            raise ValueError("messages must be append-only")
        if len(updated_messages) == len(previous_messages):
            return _Merge(token_ids=list(runtime_token_ids), appended_token_count=0)

        runtime = list(runtime_token_ids)
        # Remove the STALE generation prompt, if the stream ends with one. It was correct when
        # it was added -- the model generated right after it -- but an observation belongs
        # BEFORE the next generation prompt, not after the last one.
        removed = 0
        gp = self.tok.encode(GENERATION_PROMPT)
        if len(runtime) >= len(gp) and runtime[-len(gp):] == gp:
            removed = len(gp)
            runtime = runtime[:-removed]

        # ONLY the non-assistant messages, as the method's name says. An assistant message in
        # the appended slice is already represented in the stream by the tokens the ENGINE
        # SAMPLED for it -- vibe's history contains that turn, but re-rendering it would append
        # the template's version alongside the real one and duplicate the turn.
        fresh = [m for m in updated_messages[len(previous_messages):]
                 if m.get("role") != "assistant"]
        appended = self.tok.encode(render(fresh, None, generation_prompt=True))
        return _Merge(token_ids=runtime + appended,
                      appended_token_count=len(appended),
                      removed_prefix_token_count=removed)

    def merge_assistant_tokens(self, runtime_token_ids, assistant_token_ids) -> _Merge:
        return _Merge(token_ids=list(runtime_token_ids) + list(assistant_token_ids),
                      appended_token_count=len(assistant_token_ids), kind="assistant")

    def align_response_metadata(self, merge, response_mask, response_logprobs=None, *,
                                assistant_logprobs=None):
        """Byte-for-byte the same rule as verl's, because the mask has to survive both edits."""
        mask = list(response_mask)
        lp = list(response_logprobs) if response_logprobs is not None else None
        if merge.removed_prefix_token_count:
            mask = mask[:-merge.removed_prefix_token_count]
            if lp is not None:
                lp = lp[:-merge.removed_prefix_token_count]
        n_ins = len(merge.inserted_token_ids)
        mask += [0] * n_ins
        if lp is not None:
            lp += [0.0] * n_ins
        if merge.kind == "assistant":
            mask += [1] * merge.appended_token_count
            if lp is not None:
                lp += list(assistant_logprobs or [0.0] * merge.appended_token_count)
        else:
            mask += [0] * merge.appended_token_count
            if lp is not None:
                lp += [0.0] * merge.appended_token_count
        return mask, lp


class ScriptedGenerator:
    """A `Shim.generate`: returns the next scripted text, tokenized. Records every prompt."""

    def __init__(self, tokenizer: FakeTokenizer, responses: list[str]) -> None:
        self.tok = tokenizer
        self.responses = list(responses)
        self.prompts: list[list[int]] = []
        self.params: list[dict] = []
        # What it actually emitted, so a test can assert that the tokens TRAINED ON are the
        # tokens SAMPLED without re-deriving them from the same code under test.
        self.generated: list[list[int]] = []

    async def __call__(self, prompt_ids, params, request_id) -> tuple[list[int], list[float]]:
        del request_id
        self.prompts.append(list(prompt_ids))
        self.params.append(dict(params))
        if not self.responses:
            raise AssertionError("the agent made more model calls than the script has")
        ids = self.tok.encode(self.responses.pop(0))
        self.generated.append(list(ids))
        return ids, [-0.5] * len(ids)


def user(text: str) -> dict:
    return {"role": "user", "content": text}


def tool(text: str, name: str = "m_lean_goal") -> dict:
    return {"role": "tool", "name": name, "content": text}


def assistant(text: str, calls: list[str] | None = None) -> dict:
    m: dict[str, Any] = {"role": "assistant", "content": text}
    if calls:
        m["tool_calls"] = [{"id": f"c{i}", "type": "function",
                            "function": {"name": n, "arguments": "{}"}}
                           for i, n in enumerate(calls)]
    return m
