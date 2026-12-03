#!/usr/bin/env python3
"""A `ContinuousTokenBuilder` for chat templates verl has no model-specific builder for.

It applies to any template whose renders are token-level prefix extensions of one another,
which `verify --parity` checks; Mistral's template is the case it was written for.

WHY VERL'S DEFAULT BUILDER CANNOT BE USED
    verl 0.9.0 registers 14 builder families -- qwen*, minimax*, glm*, gemma4, deepseekv4,
    gptoss and `default` -- and an unregistered model resolves to `default`. For Mistral's
    template that builder raises on the first user turn:

        ValueError: Continuous Token token-id suffix diff failed for roles: ['user']

    The cause is not the template being unusable. It is that `_tokenize_single_non_tool`
    renders each appended message against a SYNTHETIC two-message prefix:

        render_delta_token_id([_SYNTHETIC_SYSTEM_MESSAGE, _SYNTHETIC_USER_MESSAGE], [message])

    That is correct for ChatML-shaped templates, where every message renders to an
    independent `<|im_start|>role ... <|im_end|>` block and rendering is CONTEXT-FREE. Mistral
    wraps user turns in `[INST] ... [/INST]`, so appending a second user message to a prefix
    that already ends in a user message REWRITES that block rather than extending it. The
    suffix diff then legitimately fails.

    Measured on the real checkpoint (2026-08-28): rendering the parity conversation turn by
    turn, every step IS a strict token-level prefix extension of the one before --

        k=1 system    len=16
        k=2 user      16 -> 49  PREFIX-OK
        k=3 assistant 49 -> 63  PREFIX-OK
        k=4 tool      63 -> 67  PREFIX-OK
        k=5 assistant 67 -> 73  PREFIX-OK
        k=6 user      73 -> 85  PREFIX-OK

    -- so incremental token-exact encoding is possible for this model. It just has to diff
    against the REAL conversation prefix, which `tokenize_non_assistant_incremental_messages`
    already receives as `previous_messages` and the default builder simply discards.

WHAT THIS CLASS CHANGES, AND NOTHING ELSE
    One override. The whole append group is diffed against the real prefix in a single
    `render_delta_token_id` call, which is the base class's own method and enforces the same
    prefix assertion -- so a template that genuinely is not prefix-stable still raises here
    rather than silently producing wrong tokens. Every other behaviour, including
    `merge_assistant_tokens` and the MergeResult bookkeeping, is inherited untouched.
"""
from __future__ import annotations

from typing import Any

from verl.utils.tokenizer.continuous_token import ContinuousTokenBuilder


class PrefixContinuousTokenBuilder(ContinuousTokenBuilder):
    """Incremental encoding for `[INST]`-wrapped templates, diffed against the real prefix."""

    def _render_tokens(
        self,
        messages: list[dict[str, Any]],
        *,
        add_generation_prompt: bool,
        tools: list[dict[str, Any]] | None = None,
    ) -> list[int]:
        """Every render, with a trailing assistant turn declared as a prefix.

        THE ONE CHOKE POINT. `build_initial_tokens`, `render_delta_token_id` and the
        generation-prompt delta all reach the chat template through here, so marking here covers
        all of them -- including the PREFIX-ONLY render that the incremental encoder performs to
        compute a delta, which is the one that kept failing:

            InvalidMessageStructureException: Expected last role User or Tool (or Assistant with
            prefix or continue_final_message set to True) for serving but got assistant

        Mistral validates message structure on every render and refuses an assistant message in
        final position unless it declares itself a continuation. That is legitimate for a
        conversation being SERVED, but these renders are for TOKEN ACCOUNTING -- the prefix of a
        conversation that already happened -- and every prefix of a multi-turn agent trajectory
        ends with an assistant turn. Guarding the individual call sites kept missing one; this
        cannot.
        """
        # `continue_final_message=True`, NOT a `prefix` field on the message.
        #     The exception names both mechanisms, and only the second one survives the trip:
        #     `tokenization_mistral_common` rebuilds each dict into a mistral_common message
        #     object and DROPS keys it does not recognise, so `{"role": "assistant", "prefix":
        #     True}` arrives at the validator without its flag. Measured -- with the marking in
        #     place and this builder confirmed in use, `prefix` never appeared as a message
        #     field anywhere in job 956278's log, and the validator kept refusing.
        #     `continue_final_message` is a TEMPLATE argument, so it goes through untouched.
        #
        #     It is also mutually exclusive with `add_generation_prompt` in transformers, which
        #     is fine: a conversation ending in an assistant turn is being CONTINUED, so there
        #     is no generation prompt to add.
        # THE TOKENIZER DIRECTLY, NOT verl'S WRAPPER, and the wrapper is why.
        #     `verl.utils.tokenizer.chat_template.apply_chat_template` catches ANY failure and
        #     retries with a dummy USER message prepended -- a workaround for Qwen3.5, whose
        #     template needs at least one user turn. It forwards **kwargs unchanged, so
        #     `continue_final_message=True` goes along with a list whose last message is now
        #     that dummy user, and every first-call failure resurfaces as a misleading
        #     `InvalidMessageStructureException: Cannot continue final message if it is not an
        #     assistant message` (measured, job 956490). The real error is swallowed.
        #
        #     Mistral's template needs no dummy user, so the wrapper only adds a way to lose
        #     information about what actually went wrong.
        from verl.utils.tokenizer.continuous_token import normalize_token_ids

        continuing = bool(messages) and (messages[-1] or {}).get("role") == "assistant"
        kw = dict(self.chat_template_kwargs)
        if continuing:
            kw["continue_final_message"] = True
        tokenized = self.tokenizer.apply_chat_template(
            list(messages),
            tokenize=True,
            add_generation_prompt=False if continuing else add_generation_prompt,
            tools=tools,
            **kw,
        )
        return normalize_token_ids(tokenized)

    def tokenize_non_assistant_incremental_messages(
        self,
        previous_messages: list[dict[str, Any]],
        updated_messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
    ) -> list[int]:
        self._assert_append_only(previous_messages, updated_messages)
        appended = updated_messages[len(previous_messages):]
        if not appended:
            return []

        # THE ONE DIFFERENCE: the real prefix, not `[synthetic system, synthetic user]`.
        #
        # Rendering the whole append group at once rather than per message is deliberate.
        # Mistral merges CONSECUTIVE same-role turns into one `[INST]` block, so encoding two
        # appended user messages separately and concatenating would emit two blocks where the
        # template produces one -- the same class of error, one level down.
        # EVERY LIST THAT GETS RENDERED NEEDS ITS TRAILING ASSISTANT TURN MARKED.
        #     `render_delta_token_id` renders the PREFIX ALONE and then prefix+appended, and
        #     diffs the two. Once the model has replied, the prefix ends with an assistant
        #     message -- and Mistral's validator refuses to render that:
        #
        #         InvalidMessageStructureException: Expected last role User or Tool (or
        #         Assistant with prefix or continue_final_message set to True) for serving
        #         but got assistant
        #
        #     The shim marks the trailing assistant of the FULL conversation
        #     (`Shim._mark_assistant_prefix`), which is necessary but not sufficient: it does
        #     nothing for the prefix-only render happening in here. Job 956167 reached four
        #     turns and two successful tool calls before losing every rollout to it.
        appended_ids = list(self.render_delta_token_id(
            list(previous_messages), list(appended), tools=tools))

        # `add_generation_prompt` is a NO-OP in this template (LEANSTRAL_HF.md section 5), so
        # the generation-prompt delta is empty. It is still computed rather than assumed away:
        # if a future template revision makes it meaningful, this picks it up instead of
        # silently dropping tokens the model was actually served.
        appended_ids.extend(self._tokenize_generation_prompt_delta(updated_messages, tools=tools))
        return appended_ids

    def _tokenize_generation_prompt_delta(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
    ) -> list[int]:
        """The tokens `add_generation_prompt=True` adds, diffed against the REAL messages.

        The base class computes this against a synthetic prefix too, and would raise for the
        same reason as above. Here it is a genuine two-render comparison of the actual
        conversation, so an empty result is a measurement rather than an assumption.
        """
        without = self._render_tokens(messages, add_generation_prompt=False, tools=tools)
        with_ = self._render_tokens(messages, add_generation_prompt=True, tools=tools)
        if with_[:len(without)] != without:
            raise ValueError(
                "add_generation_prompt=True is not a token-level extension of the same "
                "messages rendered without it; this template cannot be encoded incrementally")
        return list(with_[len(without):])


def build(tokenizer: Any, **kwargs: Any) -> PrefixContinuousTokenBuilder:
    """Construct the builder, passing only the kwargs THIS verl's `__init__` accepts.

    The constructor signature is not part of verl's public API and it is not the same as
    `create_continuous_token_builder`'s: passing that factory's arguments straight through
    raised `unexpected keyword argument 'model_path'` on 0.9.0. Filtering against the real
    signature means a verl upgrade that adds or drops a constructor argument degrades to
    ignoring it rather than crashing every rollout -- and the accepted set is printed, so a
    silently-dropped argument is visible rather than inferred.
    """
    import inspect
    params = inspect.signature(ContinuousTokenBuilder.__init__).parameters
    accepted = {k: v for k, v in kwargs.items() if k in params}
    dropped = sorted(set(kwargs) - set(accepted))
    if dropped:
        print(f"[prefix-builder] ContinuousTokenBuilder.__init__ does not accept {dropped}; "
              f"accepts {sorted(k for k in params if k not in ('self', 'tokenizer'))}")
    return PrefixContinuousTokenBuilder(tokenizer, **accepted)
