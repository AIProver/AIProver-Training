#!/usr/bin/env python3
"""An OpenAI endpoint that is really a token recorder.

The harness is not modified and is not asked to be: it speaks OpenAI chat completions to
whatever `--api-base` it is handed, exactly as it does in evaluation and in deployment. During
an RL phase that endpoint is this shim, and the substitution is invisible to it.

    vibe                          shim                            verl
    ----                          ----                            ----
    POST /v1/chat/completions --> encode ONLY the new messages
      messages + tools            append to the trace, mask 0
                                                     --> server.generate(prompt_ids=...)
                                                     <-- token_ids (+ logprobs)
                                  append, mask 1
                                  decode, parse tool calls
    <-- OpenAI-shaped response    (the ONLY place text is made)

WHY NOT JUST PROXY TO A NORMAL vLLM SERVER AND READ THE TOKEN IDS BACK
    Because the policy is a TOOL-CALLING model. Between the engine and the HTTP response sits
    the server's `--tool-call-parser` and `--reasoning-parser`, which rewrite the generation into
    `content` + `reasoning_content` + structured `tool_calls`. The raw token sequence is gone,
    and re-encoding what comes out does not reproduce it. verl measured the consequence and
    states it plainly: training on re-rendered chat history makes PPO "not even converge".

    So the shim does not observe generation, it PERFORMS it -- through
    `LLMServerClient.generate(prompt_ids=...)`, verl's token-in/token-out API, which exists for
    exactly this reason. The tokens trained on are the tokens sampled, by construction rather
    than by careful recovery.

ONE SERVER, MANY ROLLOUTS
    An AgentLoopWorker runs many rollouts concurrently and each is a separate `vibe` process.
    They share one shim on one port and are told apart by the URL:

        http://127.0.0.1:<port>/t/<uuid>/<attempt>/v1/chat/completions

    That URL is handed to `runner.py` as an ordinary `--api-base`, because verl invokes the
    agent loop once per (problem, rollout) -- so each rollout is already its own invocation
    and there is no fan-out to disambiguate. Attribution is a fact about the route, not an
    inference from message content, and NOTHING in `runner.py` had to change for it.

    `<attempt>` is a unique token rather than the rollout index: verl does not tell the agent
    loop which of a problem's K repetitions it is running, and the index is assigned later by
    `scoring.combine_results`. A route only needs uniqueness.

WHAT THIS DELIBERATELY DOES NOT IMPLEMENT
    Streaming, `n > 1`, logit_bias, and the completions (non-chat) endpoint. `vibe` uses none
    of them, and a half-working implementation of any of them would be a silent behaviour
    difference between an RL rollout and an evaluation rollout of the same harness.
"""
from __future__ import annotations

import json
import time
import uuid as _uuid
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from . import tool_parsing
from .tokens import NotAppendOnly, Trace

# (prompt_ids, sampling_params, request_id) -> (token_ids, logprobs | None)
Generate = Callable[[list[int], dict, str], Awaitable[tuple[list[int], list[float] | None]]]


class ShimError(RuntimeError):
    pass


@dataclass
class Session:
    """One rollout's conversation with the model. Owns its trace and nothing else."""

    key: str
    trace: Trace
    request_id: str = field(default_factory=lambda: _uuid.uuid4().hex)
    calls: int = 0
    errors: list[str] = field(default_factory=list)
    # How many tool names `_repair_tool_names` mapped onto the published alias. Counted, not
    # silent: if this is large the PROMPT is losing the argument and should be fixed, and if
    # it drops to zero the repair can be removed.
    alias_repairs: int = 0
    # Reported once per session, not once per call: a tool list that changed at call 3 is still
    # changed at call 40, and forty identical errors bury the one that matters.
    tools_changed: bool = False
    first_seen: float = field(default_factory=time.time)
    last_seen: float = field(default_factory=time.time)
    # A signature of the conversation's FIRST message, so a sub-agent's fresh history can be told
    # from the main agent continuing with a changed tool list. See `_route`.
    first_sig: str = ""


class Shim:
    """The recorder. `chat()` is the whole thing; `app()` is routing over it.

    `chat()` is deliberately free of any web framework so it can be tested directly, with a
    fake `generate` and a toy tokenizer, on a host with neither verl nor a GPU. Every bug this
    module could have is a bug in `chat()`.
    """

    def __init__(self, *, generate: Generate, make_trace: Callable[[list[dict] | None], Trace],
                 decode: Callable[[list[int]], str], model_id: str,
                 sampling: dict | None = None, vllm_parser: Any = None,
                 parse_fallback: bool = True,
                 max_response_tokens: int | None = None,
                 max_model_len: int | None = None):
        self._generate = generate
        self._make_trace = make_trace
        self._decode = decode
        self.model_id = model_id
        # The CONTROL VARIABLES. Set from config, never from the request: `policy.temperature`
        # and `policy.reasoning_effort` are frozen for the whole run (harness evolution's
        # validator rejects a harness that changes them), so a request that asks for a
        # different temperature is asking for a different experiment and is overridden here.
        # The CONFIG's settings, kept apart from the trainer's so that adopting the
        # trainer's can never clobber them. See `adopt_trainer_sampling`.
        self._config_sampling = dict(sampling or {})
        self.sampling = dict(self._config_sampling)
        self.vllm_parser = vllm_parser
        # Whether the Mistral text fallback may stand in for a missing vLLM parser.
        self.parse_fallback = parse_fallback
        self.max_response_tokens = max_response_tokens
        # The engine's total context. Without it, `_sampling_params` cannot bound a request by
        # the remaining window and the "no room to generate" guard is dead code.
        self.max_model_len = max_model_len
        self.sessions: dict[str, Session] = {}
        # The tool set each rollout's MAIN agent was created with. See `_route`.
        self._main_tools: dict[str, str] = {}

    # -- sessions ------------------------------------------------------------
    def session(self, key: str, tools: list[dict] | None = None,
                messages: list[dict] | None = None) -> Session:
        s = self.sessions.get(key)
        if s is None:
            s = Session(key=key, trace=self._make_trace(tools),
                        first_sig=self._first_sig(messages))
            self.sessions[key] = s
        s.last_seen = time.time()
        return s

    def take(self, key: str) -> Session | None:
        """Remove and return a finished rollout's MAIN session. Called when the agent exits.

        Its sub-agent sessions (see `_route`) go with it: they are served but never trained on, and
        keeping them would leak a rollout's worth of token ids per delegation in a long-lived actor.
        """
        self._main_tools.pop(key, None)
        for k in [k for k in self.sessions if k.startswith(f"{key}#sub-")]:
            self.sessions.pop(k, None)
        return self.sessions.pop(key, None)

    @staticmethod
    def _tools_fingerprint(tools: list[dict] | None) -> str:
        """A stable id for a tool SET -- names only, order-insensitive (see the tool-list guard)."""
        import hashlib
        names = set()
        for t in (tools or []):
            fn = t.get("function") if isinstance(t, dict) else None
            nm = (fn or {}).get("name") if isinstance(fn, dict) else (t.get("name") if isinstance(t, dict) else None)
            if isinstance(nm, str) and nm:
                names.add(nm)
        return hashlib.sha1(",".join(sorted(names)).encode()).hexdigest()[:8]

    @staticmethod
    def _first_sig(messages: list[dict] | None) -> str:
        """A signature of the conversation's opening message -- its role and the head of its text."""
        m = (messages or [{}])[0]
        c = m.get("content") if isinstance(m, dict) else ""
        c = c if isinstance(c, str) else json.dumps(c)
        return f"{(m or {}).get('role')}:{(c or '')[:200]}"

    def _route(self, key: str, tools: list[dict] | None,
               messages: list[dict] | None = None) -> str:
        """Which SESSION this request belongs to: the rollout's main agent, or a SUB-AGENT of it.

        THE HARNESS DELEGATES, AND EVERY SUB-AGENT ARRIVES ON THE SAME ROUTE.
            One rollout has one `/t/<uuid>/<attempt>/v1` endpoint, so a sub-agent's conversation used
            to land on the main agent's session. It opens with its OWN short history and its OWN small
            tool set, `_prompt_ids` sees a history that is not an extension of the main one, and it
            CUTS the main trace -- correctly, given what it was told, but the main agent then runs on
            unrecorded. Job 998903: 2 of 8 rollouts stopped recording at call 3
            (`had 4 messages, got 2`, `33 tool(s) -> 3`) and trained on 514 and 380 tokens while
            scoring 1.00 and 0.30 over 60 and 108 calls. The reward described the whole episode; the
            gradient saw the first two turns.

        The tool SET is what separates them: the harness gives a sub-agent a different, smaller set,
        and the main agent's own set is fixed for the rollout (`Trace.tools`). So the first fingerprint
        seen for a key owns the main session, and any other fingerprint gets its own session, served
        and tokenised normally but never returned by `take`. A request carrying no `tools` at all is
        the main agent (nothing to distinguish it, and the harness always sends its own set).
        """
        if tools is None:
            return key
        fp = self._tools_fingerprint(tools)
        main = self._main_tools.setdefault(key, fp)
        if fp == main:
            return key
        # A DIFFERENT TOOL SET IS NOT ENOUGH, because the harness may also change the MAIN agent's
        # tools mid-rollout -- which is a real event worth recording against that session (the
        # `tool list changed` guard) and must NOT silently split the trace in two. The two cases
        # differ in the conversation: a sub-agent opens its own, the main agent continues the one
        # it has. So divert only when the opening message is also different.
        held = self.sessions.get(key)
        if held is not None and held.first_sig == self._first_sig(messages):
            return key
        return f"{key}#sub-{fp}"

    # -- the whole thing -----------------------------------------------------
    async def chat(self, key: str, body: dict) -> dict:
        """One chat completion. Records the exact tokens on both sides of it."""
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ShimError("request has no `messages`")
        tools = body.get("tools") or None

        key = self._route(key, tools, messages)
        s = self.session(key, tools, messages)
        s.calls += 1

        # A TOOL LIST THAT CHANGES MID-ROLLOUT IS RECORDED, NOT ACTED ON.
        #     `Trace.tools` is fixed when the session is created, and EVERY render uses it --
        #     `_prompt_ids` passes `s.trace.tools` to the builder on the first call and on all
        #     later ones. So the tape and the generation can never disagree about tools: the
        #     prompt the engine sees IS the prompt the trace records. (An earlier version of
        #     this check claimed the opposite and CUT the trace on a difference. That was
        #     wrong twice over -- the tokens were never at risk, and cutting threw away a
        #     rollout's worth of valid training data to fix a problem that did not exist.)
        #
        #     What a difference DOES mean is that the harness advertised one tool set while the
        #     model was shown another, so the model may call something it was never offered, or
        #     not know about something new. That is worth SEEING -- it would explain a burst of
        #     `Unknown tool` errors -- and not worth discarding the episode over.
        #
        #     Compared by NAME SET, deliberately order-insensitive. `json.dumps(sort_keys=True)`
        #     sorts dict keys but NOT list order, so comparing the serialised lists reports a
        #     reordering of the same 23 tools as a change. The names are what describes the
        #     model's capabilities; the order is not.
        if tools is not None and s.calls > 1 and not s.tools_changed:
            def _names(ts):
                out = set()
                for t in (ts or []):
                    fn = t.get("function") if isinstance(t, dict) else None
                    nm = (fn or {}).get("name") if isinstance(fn, dict) else (
                        t.get("name") if isinstance(t, dict) else None)
                    if isinstance(nm, str) and nm:
                        out.add(nm)
                return out
            before, after = _names(s.trace.tools), _names(tools)
            if before != after:
                s.tools_changed = True
                added, gone = sorted(after - before), sorted(before - after)
                s.errors.append(
                    f"tool list changed at call {s.calls}: the model is still being shown the "
                    f"{len(before)} tool(s) from call 1; the harness now advertises "
                    f"{len(after)} (added {added}, removed {gone}). Tokens are unaffected.")

        # THINKING MUST BE ON, AND THE TWO SIDES MUST AGREE ABOUT IT.
        #     This is the check for the single most expensive bug this pipeline has had. The
        #     chat template emits [MODEL_SETTINGS]{"reasoning_effort": "<v>"} and DEFAULTS <v>
        #     to 'none'. vibe asks for "high" by putting `reasoning_effort` at the TOP LEVEL of
        #     the request body; a real vLLM server in mistral tokenizer mode forwards that into
        #     `apply_chat_template`. This shim does not -- the value the trace renders comes
        #     from ONE place, `data.apply_chat_template_kwargs`, and for a long time nothing set
        #     it. So the RL arm ran a reasoning model with reasoning switched off and scored 4%
        #     where the eval arm scored 55.6% on the same weights and the same harness.
        #
        #     Nothing raised, and nothing could: both sides were internally consistent. The
        #     only way to catch it is to compare them, which is what this does -- once per
        #     session, recorded as a session error so it lands in the step's shim_errors rather
        #     than in a log nobody greps.
        #
        #     Deliberately NOT a fix-up. Silently adopting the request's value would make the
        #     rendered prompt depend on the harness, and `policy.reasoning_effort` is a FROZEN
        #     control variable -- harness evolution's validator rejects a child that changes it.
        #     If these disagree the config is wrong and a human should see it.
        if s.calls == 1:
            want = body.get("reasoning_effort")
            from collections.abc import Mapping
            kw = getattr(getattr(s.trace, "builder", None), "chat_template_kwargs", None)
            # A MAPPING, NOT A `dict`. verl hands this over as an OmegaConf DictConfig
            # (`agent_loop.py:236`, `self.data_config.get(...)`), which is not a dict subclass.
            # `isinstance(kw, dict)` read the real "high" as absent and flagged EVERY rollout of
            # job 998544 as thinking-off while the recorded prompt carried
            # `[MODEL_SETTINGS]{"reasoning_effort": "high"}` -- and any shim error marks the
            # rollout `infrastructure_failure` in the step record.
            got = kw.get("reasoning_effort") if isinstance(kw, Mapping) else None
            if want is not None and got is not None and str(want) != str(got):
                s.errors.append(
                    f"reasoning_effort disagreement: the harness asked for {want!r} but the "
                    f"trace renders {got!r} (data.apply_chat_template_kwargs). The recorded "
                    f"prompt is not the one the harness intended.")
            elif want is not None and got is None:
                s.errors.append(
                    f"reasoning_effort {want!r} was requested but the token builder carries no "
                    f"chat_template_kwargs, so the template will fall back to its default of "
                    f"'none' -- i.e. thinking OFF. Set data.apply_chat_template_kwargs.")

        prompt_ids = self._prompt_ids(s, messages)
        try:
            params = self._sampling_params(body, len(prompt_ids))
        except ShimError as e:
            # OUT OF CONTEXT IS A TRUNCATION, AND THE STEP RECORD MUST SAY SO.
            #     The 400 alone reached the harness as `agent_error`, the harness graded the
            #     half-finished Work.lean as an ordinary failure, and the session carried no
            #     error and `truncated: None` -- so the step record could not tell it from a
            #     model that gave up (job 998421: 1 of the first 5 rollouts). Cutting keeps
            #     every token already on the tape; it only stops recording.
            s.errors.append(f"call {s.calls}: {e}")
            s.trace.cut(f"context exhausted at call {s.calls}")
            raise

        token_ids, logprobs = await self._generate(prompt_ids, params, s.request_id)

        if s.trace.recording:
            s.trace.emit(token_ids, logprobs)

        text = self._decode(token_ids)
        parsed = tool_parsing.parse(text, vllm_parser=self.vllm_parser,
                                    fallback=self.parse_fallback,
                                     id_prefix=f"c{s.calls}")
        if parsed.parse_error:
            # Recorded, not raised. A generation we could not read is still a real generation
            # and its tokens are already on the tape; failing the request would abort a rollout
            # over a formatting problem and lose the whole trajectory.
            s.errors.append(f"call {s.calls}: {parsed.parse_error}")

        n_fixed = _repair_tool_names(parsed, s.trace.tools)
        if n_fixed:
            s.alias_repairs += n_fixed

        return self._response(s, parsed, prompt_ids, token_ids,
                              budget=params.get("max_tokens"))

    # -- streaming ----------------------------------------------------------
    # WHY THIS EXISTS AT ALL
    #     `vibe/app_server/_runtime.py` builds the ROOT session's policy with
    #     `enable_streaming=True`, hardcoded. There is no field in AgentConfig/SessionOptions to
    #     turn it off, so the harness cannot opt out: every request the agent makes carries
    #     `"stream": true`. A shim that answers with a single JSONResponse makes vibe's SSE
    #     consumer raise `ValueError: Stream chunk improperly formatted`, the harness catches it,
    #     and the rollout lands as a well-formed `no_answer` worth 0.0 -- for every rollout of
    #     every step, with no crash and nothing in `shim_errors`. Silent total failure.
    #
    # WHY ONE CHUNK IS CORRECT, not a shortcut
    #     verl's `generate` is not incremental: the shim only has an answer once the whole
    #     generation is done, so there is nothing genuine to stream. That is fine, because
    #     vibe's adapter validates each chunk's `delta` as a COMPLETE LLMMessage
    #     (`LLMMessage.model_validate(msg_dict)` in
    #     `vibe/core/llm/backend/generic.py:_parse_message`) rather than as a text fragment.
    #     So the whole message in one chunk is exactly as valid as fifty partial ones, and the
    #     OpenAI spec puts no lower bound on chunk size.
    #
    #     Streaming is therefore purely a RESPONSE ENCODING concern. `chat()` is untouched, so
    #     the token bookkeeping -- the thing the whole design exists to protect -- cannot differ
    #     between the streaming and non-streaming paths.
    #
    # THE WIRE FORMAT, read from vibe's own consumer rather than assumed:
    #     lines are `data: <json>`; blank lines and lines starting with ':' are skipped; the
    #     key must be exactly `data`; `[DONE]` ends the stream; the value must be valid JSON
    #     (so it must contain no raw newline -- json.dumps guarantees that).
    @staticmethod
    def wants_stream(body: dict) -> bool:
        return bool(body.get("stream"))

    async def chat_sse(self, key: str, body: dict):
        """Yield the SSE lines for one chat completion.

        The generation happens BEFORE the first byte is yielded, on purpose: an error must be
        reportable as a 400 with an OpenAI error envelope, which is impossible once a 200 and a
        `text/event-stream` header have gone out.
        """
        full = await self.chat(key, body)
        choice = full["choices"][0]
        delta = dict(choice["message"])
        # EVERY tool_call DELTA NEEDS AN `index`, and the whole rollout dies without it.
        #     In OpenAI's STREAMING schema a tool call arrives in fragments, so `index` is what
        #     tells the client which call a fragment belongs to. It is optional in a
        #     non-streaming response and REQUIRED in a chunk, and vibe enforces it:
        #         AppServerTurnError: ... Tool call chunk missing index
        #     The whole reply is emitted as one chunk here, so the indices are just positions --
        #     but they still have to be present. Measured on the real model, job 956114: the
        #     agent reached FOUR turns and then lost every one of them to this.
        tool_calls = delta.get("tool_calls")
        if isinstance(tool_calls, list):
            delta["tool_calls"] = [
                {**tc, "index": tc.get("index", i)} for i, tc in enumerate(tool_calls)]
        chunk = {
            "id": full["id"], "object": "chat.completion.chunk",
            "created": full["created"], "model": full["model"],
            "choices": [{"index": 0, "delta": delta,
                         "finish_reason": choice["finish_reason"], "logprobs": None}],
        }
        yield f"data: {json.dumps(chunk)}\n\n"

        # `stream_options: {"include_usage": true}` is what vibe's adapter always sends
        # (generic.py `prepare_request`), and its usage accounting only counts a chunk that
        # actually reports usage. An empty `choices` on the usage chunk is the OpenAI
        # convention and `_parse_message` tolerates it -- it falls back to an empty assistant
        # message, which the aggregator adds nothing from.
        if (body.get("stream_options") or {}).get("include_usage"):
            yield "data: " + json.dumps({
                "id": full["id"], "object": "chat.completion.chunk",
                "created": full["created"], "model": full["model"],
                "choices": [], "usage": full["usage"]}) + "\n\n"
        yield "data: [DONE]\n\n"

    def _prompt_ids(self, s: Session, messages: list[dict]) -> list[int]:
        """The token ids to hand the engine, and the trace bookkeeping that goes with them.

        The three outcomes, in the order they matter:

          first call        the whole prompt, tools included, from the model's own template
          an append         encode ONLY the new messages; everything before is already on the
                            tape as the tokens the engine actually saw
          NOT an append     vibe compacted its context, so there is no delta. Recording STOPS
                            and the trace keeps its valid prefix. The request is still served,
                            because the rollout must finish for its REWARD to be real.
        """
        if s.trace.n_generations == 0 and not s.trace.runtime_ids:
            return s.trace.open(messages)
        if not s.trace.recording:
            # Already cut. Rebuild a prompt for serving only; nothing here is recorded.
            return s.trace.builder.build_initial_tokens(messages, tools=s.trace.tools)
        try:
            return s.trace.observe(messages)
        except NotAppendOnly as e:
            s.trace.cut(f"history rewritten at call {s.calls}: {e}")
            s.errors.append(str(e))
            return s.trace.builder.build_initial_tokens(messages, tools=s.trace.tools)
        except Exception as e:                                    # noqa: BLE001
            # ANY encode failure is contained the same way a rewritten history is.
            #     `mistral_common` validates the WHOLE conversation on every render, so one
            #     unencodable turn -- a bad tool-call name, a nine-character id that is not,
            #     an assistant turn with no content -- makes every subsequent render raise.
            #     Without this branch that surfaces as a bare 500, the harness retries the same
            #     poisoned history, and the worker dies. Job 958394 lost a 5-hour step exactly
            #     so, after the rollouts had already been generated and graded.
            #
            #     Cutting keeps the trace honest: what was recorded before the fault is still
            #     trained on, and the rest of the episode is served but not recorded.
            s.trace.cut(f"unencodable history at call {s.calls}: {type(e).__name__}: {e}")
            s.errors.append(f"{type(e).__name__}: {e}")
            return s.trace.builder.build_initial_tokens(messages, tools=s.trace.tools)

    def adopt_trainer_sampling(self, params: dict | None) -> None:
        """Take verl's own sampling settings as the BASE, with config's kept on top.

        verl builds `sampling_params` per request (`agent_loop.py`: temperature, top_p, top_k,
        repetition_penalty, and `logprobs=calculate_log_probs`) and hands them to the agent
        loop. This shim ACCEPTED that argument and never read it, so every one of those knobs
        silently reverted to vLLM's defaults -- and `logprobs` was dropped with the rest.

        That last one is not a tuning detail. With no `logprobs` in the request, verl's server
        returns none, `Trace.emit` substitutes `0.0` for every token, and the trajectory
        carries a full-length ZERO VECTOR that is indistinguishable, downstream, from real
        logprobs. It reaches `batch["rollout_log_probs"]`, where today it makes the
        rollout-vs-actor debug metrics report numbers computed against zeros, and where
        `rollout_correction.bypass_mode` would turn every importance ratio into
        `exp(logp_new - 0)`.

        Merge order is deliberate: config LAST. `temperature` and the reasoning effort are the
        control variables every fitness in this project was measured against, so they win; the
        knobs config says nothing about come from the trainer, which is the only party that
        knows what it is training against.
        """
        if not params:
            return
        self.sampling = {**{k: v for k, v in params.items() if v is not None},
                         **self._config_sampling}

    def _sampling_params(self, body: dict, n_prompt: int) -> dict:
        """The frozen sampling settings, plus a max_tokens bounded by BOTH budgets.

        `temperature` and the reasoning effort come from config and are not negotiable -- they
        are the control variables every fitness in this project was measured against. The
        length budget is different, and it has two independent ceilings:

          the TRAINER's   `rl.response_length`. The harness legitimately shortens it (its own
                          reserve logic does); letting it lengthen would produce a trajectory
                          that must then be truncated, dropping the end of the episode while
                          the reward still describes all of it.

          the ENGINE's    `max_model_len - len(prompt)`. THIS ONE WAS MISSING. The prompt grows
                          every turn -- that is what `Trace` is for -- so asking for the full
                          122,880-token response budget on top of a 150k-token prompt exceeds
                          a 200k context. vLLM then either rejects the request (the rollout
                          dies and scores 0.0, indistinguishable from a policy failure) or
                          clamps it silently. Neither is acceptable, and the guard below was
                          previously unreachable because `cap` was a positive constant.
        """
        params = dict(self.sampling)
        want = body.get("max_tokens") or body.get("max_completion_tokens")
        caps = [c for c in (self.max_response_tokens, int(want) if want else None)
                if c is not None]
        if self.max_model_len:
            caps.append(int(self.max_model_len) - n_prompt)
        if caps:
            params["max_tokens"] = min(caps)
        if params.get("max_tokens") is not None and params["max_tokens"] < 1:
            raise ShimError(
                f"no room to generate: the prompt is {n_prompt} tokens and max_model_len is "
                f"{self.max_model_len}. The conversation has outgrown the engine's context; a "
                f"rollout cannot continue and must be recorded as truncated, not scored as a "
                f"policy failure.")
        return params

    def _response(self, s: Session, parsed: tool_parsing.ParsedMessage,
                  prompt_ids: list[int], token_ids: list[int],
                  budget: int | None = None) -> dict:
        # `finish_reason` could previously only be "stop" or "tool_calls", because the parser
        # infers it from the TEXT and the text of a cut-off generation looks like prose. A turn
        # that hit the token budget mid-tool-call therefore reached the agent as a model that
        # chose to answer in prose -- a systematic behavioural divergence from the production
        # server, which would have said "length". The engine's own budget is the only thing
        # that can tell the difference, and only this layer knows it.
        finish = parsed.finish_reason
        if budget is not None and len(token_ids) >= budget:
            finish = "length"
        return {
            "id": f"chatcmpl-{s.request_id}-{s.calls}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": self.model_id,
            "choices": [{"index": 0, "message": parsed.to_openai(),
                         "finish_reason": finish, "logprobs": None}],
            "usage": {"prompt_tokens": len(prompt_ids),
                      "completion_tokens": len(token_ids),
                      "total_tokens": len(prompt_ids) + len(token_ids)},
        }

    # -- probes --------------------------------------------------------------
    def models(self) -> dict:
        """`GET /v1/models`. Real clients probe it; so does the harness, before dispatching."""
        return {"object": "list",
                "data": [{"id": self.model_id, "object": "model", "owned_by": "rlhevo"}]}

    # -- the HTTP surface ----------------------------------------------------
    def app(self):
        """A FastAPI app routing `/t/<uuid>/<attempt>/v1/...` onto `chat()`.

        Thin on purpose: everything worth testing is in `chat()`, and this function is
        untestable on a host without FastAPI, so nothing that matters may live in it.
        """
        from fastapi import Body, FastAPI
        from fastapi.responses import JSONResponse, StreamingResponse

        api = FastAPI(title="rlhevo-shim")

        @api.get("/v1/models")
        @api.get("/t/{uid}/{k}/v1/models")
        async def _models(uid: str = "", k: str = ""):          # noqa: ANN202
            del uid, k
            return self.models()

        # `body: dict`, NOT `request: Request`, AND THAT IS THE WHOLE BUG THIS FILE HAD.
        #
        # This module uses `from __future__ import annotations`, so every annotation is a
        # STRING that FastAPI resolves with `typing.get_type_hints()` against the MODULE's
        # globals. `Request` was imported INSIDE this function, so it was not there to resolve,
        # and FastAPI's fallback for an unresolvable annotation is "it must be a query
        # parameter". Every chat completion therefore died before reaching `chat()`:
        #
        #     422 Unprocessable Entity
        #     {"detail":[{"type":"missing","loc":["query","request"],"msg":"Field required"}]}
        #
        # The harness reports that as `agent_error: ... LLM backend error [local-vllm]`, the
        # rollout writes no answer, and the step records `no_model_call` for every sample --
        # which is exactly what was mistaken for "a random-weight fixture cannot generate".
        # The shim had never served a single request in the RL phase (found in job 955682).
        #
        # `dict` is a builtin, so it resolves from module globals whatever the import style,
        # and FastAPI parses the JSON body itself -- which is all `await request.json()` did.
        @api.post("/t/{uid}/{k}/v1/chat/completions")
        async def _chat(uid: str, k: str, body: dict = Body(...)):    # noqa: ANN202
            try:
                if self.wants_stream(body):
                    # The generation is awaited before the response starts, so a ShimError is
                    # still a 400 rather than a truncated event stream.
                    lines = [x async for x in self.chat_sse(f"{uid}/{k}", body)]

                    async def _emit():                          # noqa: ANN202
                        for line in lines:
                            yield line

                    return StreamingResponse(_emit(), media_type="text/event-stream")
                return await self.chat(f"{uid}/{k}", body)
            except ShimError as e:
                # OpenAI's error envelope, because that is what vibe knows how to read. A 400
                # here surfaces in the harness's agent.log as a model error, which is where a
                # human will look for it.
                return JSONResponse(status_code=400,
                                    content={"error": {"message": str(e), "type": "shim_error"}})

        @api.get("/healthz")
        async def _health():                                    # noqa: ANN202
            return {"ok": True, "sessions": len(self.sessions), "model": self.model_id}

        return api


def session_key(uuid: str, attempt: str) -> str:
    """The routing key, in one place, so the server and the agent loop cannot disagree.

    `attempt` is a unique token, NOT the rollout index: verl does not tell the agent loop which
    of a problem's K repetitions it is running, and the index is assigned later by
    `scoring.combine_results`. Uniqueness is all a route needs.
    """
    return f"{uuid}/{attempt}"


def dump_session(s: Session) -> dict:
    """A session, as the step record stores it. Tokens included -- that IS the record."""
    out = s.trace.to_output()
    return {
        "key": s.key, "request_id": s.request_id, "calls": s.calls,
        "errors": s.errors,
        "n_generations": out.n_generations,
        "truncated": out.truncated,
        "prompt_ids": out.prompt_ids,
        "response_ids": out.response_ids,
        "response_mask": out.response_mask,
        "response_logprobs": out.response_logprobs,
        "logprobs_are_real": out.logprobs_are_real,
        "n_trained_tokens": out.n_trained_tokens,
        "seconds": round(s.last_seen - s.first_seen, 1),
    }


def load_session(d: dict):
    """The inverse of `dump_session`, for offline inspection and for the tests."""
    from .tokens import TraceOutput
    return TraceOutput(prompt_ids=list(d["prompt_ids"]), response_ids=list(d["response_ids"]),
                       response_mask=list(d["response_mask"]),
                       response_logprobs=list(d.get("response_logprobs") or []),
                       logprobs_are_real=bool(d.get("logprobs_are_real", False)),
                       n_generations=int(d.get("n_generations") or 0),
                       truncated=d.get("truncated"))


def _repair_tool_names(parsed: Any, tools: list[dict] | None) -> int:
    """Rewrite an unprefixed Lean tool name onto the alias the server actually published.

    vibe publishes MCP tools as `f"{alias}_{name}"` and offers no way to suppress the prefix,
    so the 23 Lean tools are advertised as `m_lean_goal`, `m_lean_loogle`, and so on. The model
    knows lean-lsp-mcp's REAL names and keeps calling `lean_goal` / `lean_loogle` /
    `lean_local_search`, which come back `Unknown tool` and cost a turn each. Measured in job
    961242 -- WITH thinking on, so this is not a reasoning artefact -- 89 of 332 tool errors
    (27%) were exactly this, and the harness prompt already devotes its first block to the rule.

    This is the same repair the id check above already performs, and for the same reason: a
    call that is well-formed apart from a known, mechanical naming difference is worth
    REPAIRING rather than throwing away. Only ever maps ONTO a name the server advertised, so
    it cannot invent a tool, and only when the literal name was not advertised -- an exact
    match is always left alone.
    """
    calls = getattr(parsed, "tool_calls", None)
    if not calls or not tools:
        return 0
    advertised = set()
    for t in tools:
        fn = t.get("function") if isinstance(t, dict) else None
        nm = (fn or {}).get("name") if isinstance(fn, dict) else None
        if isinstance(nm, str) and nm:
            advertised.add(nm)
    if not advertised:
        return 0

    fixed = 0
    for c in calls:
        fn = c.get("function") or {}
        name = fn.get("name") or ""
        if not name or name in advertised:
            continue
        # Try the whole name first, then progressively drop LEADING underscore-separated
        # segments. Two shapes show up in the traces and both are mechanical:
        #     lean_loogle       -- the real lean-lsp-mcp name, missing the `m_` alias
        #     lean_lean_loogle  -- the alias applied a second time, as `lean_` not `m_`
        # Job 961535: 69 of 76 `Unknown tool` errors were one of these, dominated by the
        # DOUBLED form (lean_lean_loogle 11, lean_lean_hover_info 9, lean_lean_local_search 7),
        # which a plain suffix match on the full name cannot see.
        #
        # Unique match only, at every depth. `lean_search` finds nothing -- the advertised name
        # is `m_lean_leansearch`, which is a different word, not a prefix difference -- and
        # that is the correct outcome: guessing there would dispatch the wrong tool.
        # ONLY two candidates, and NOT arbitrary suffixes.
        #     Stripping any leading segment is too loose: `lean_search` would then match
        #     `m_lean_local_search` (it ends with `_search`) and we would dispatch the WRONG
        #     tool -- strictly worse than the Unknown-tool error we set out to remove. Caught
        #     by this function's own test before it ever ran.
        parts = name.split("_")
        cands = [name]
        if len(parts) > 2 and parts[0] == parts[1]:
            cands.append("_".join(parts[1:]))       # lean_lean_loogle -> lean_loogle
        for cand in cands:
            hits = [a for a in advertised if a == cand or a.endswith("_" + cand)]
            if len(hits) == 1:
                fn["name"] = hits[0]
                fixed += 1
                break
    return fixed
