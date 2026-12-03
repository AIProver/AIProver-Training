#!/usr/bin/env python3
"""Everything checkable without a GPU, verl, Lean or a model.

That is a real subset, and the parts it covers are the parts where a mistake is silent:
the token/mask accounting, the tool-call parsing, the shim's append-only discipline, split
disjointness, rollout renumbering, and the phase machine's two refusals.

What it deliberately does NOT cover, because a fake would only test the fake:
    - anything that needs Lean (the verdicts are `harness_evolution`'s and are tested there)
    - anything that needs verl (the trainer, the servers, the weight sync)
    - the real chat template (see `interleave.py verify --parity`, which runs where the
      tokenizer is)
"""
from __future__ import annotations

import asyncio
import json
import sys
import tempfile
from types import SimpleNamespace
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from rlhevo import mistral_tools, scoring, shim as shim_mod, state, tokens   # noqa: E402
from tests.fakes import (FakeBuilder, FakeTokenizer, ScriptedGenerator,      # noqa: E402
                         assistant, tool, user)

PASS, FAIL = [], []


def check(name: str, ok: bool, detail: str = "") -> None:
    (PASS if ok else FAIL).append(name)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"   [{detail}]" if detail else ""))


# ===========================================================================
# tokens.Trace
# ===========================================================================
def test_trace() -> None:
    print("\n=== tokens.Trace ===")
    tok = FakeTokenizer()
    b = FakeBuilder(tok)
    t = tokens.Trace(builder=b, tools=[{"name": "m_lean_goal"}])

    msgs = [user("formalize this")]
    p0 = t.open(msgs)
    check("open returns the whole prompt", len(p0) > 0 and t.runtime_ids == p0)
    check("nothing is trainable before the first generation", t.response_mask == [])

    a1 = tok.encode("let me check the goal")
    t.emit(a1, [-0.1] * len(a1))
    check("generated tokens are masked 1",
          t.response_mask == [1] * len(a1), f"mask={t.response_mask}")
    check("the stream is prompt + generation", t.runtime_ids == p0 + a1)

    msgs = msgs + [assistant("let me check the goal", ["m_lean_goal"]), tool("no goals")]
    p1 = t.observe(msgs)
    n_obs = len(p1) - len(p0) - len(a1)
    check("observation tokens are masked 0",
          t.response_mask == [1] * len(a1) + [0] * n_obs, f"n_obs={n_obs}")
    check("observe returns the FULL prompt, not the delta", p1 == t.runtime_ids)

    a2 = tok.encode("done")
    t.emit(a2, [-0.2] * len(a2))
    out = t.to_output()
    check("prompt_ids is exactly the pre-first-generation prefix", out.prompt_ids == p0)
    check("response_ids is everything after it",
          out.response_ids == t.runtime_ids[len(p0):])
    check("prompt + response reconstructs the stream",
          out.prompt_ids + out.response_ids == t.runtime_ids)
    check("mask aligns with response_ids",
          len(out.response_mask) == len(out.response_ids))
    check("only generated tokens are trained on",
          out.n_trained_tokens == len(a1) + len(a2),
          f"{out.n_trained_tokens} vs {len(a1) + len(a2)}")
    check("logprobs align with the mask",
          len(out.response_logprobs) == len(out.response_mask))
    trained = [i for i, m in zip(out.response_ids, out.response_mask) if m]
    check("the trained tokens ARE the sampled tokens", trained == a1 + a2)

    # Append-only
    t2 = tokens.Trace(builder=FakeBuilder(tok))
    t2.open([user("a")])
    t2.emit(tok.encode("x"))
    try:
        t2.observe([user("DIFFERENT")])
        check("a rewritten history raises", False)
    except tokens.NotAppendOnly:
        check("a rewritten history raises NotAppendOnly", True)

    # Truncation
    long = tokens.TraceOutput(prompt_ids=[1, 2], response_ids=list(range(100)),
                              response_mask=[1] * 100, response_logprobs=[0.0] * 100,
                              n_generations=1)
    cut = long.truncate_to(10)
    check("truncate_to caps every parallel list",
          len(cut.response_ids) == len(cut.response_mask) == 10)
    check("truncation is RECORDED, not silent", bool(cut.truncated), str(cut.truncated))
    check("truncate_to is a no-op below the cap", long.truncate_to(1000) is long)

    try:
        tokens.TraceOutput(prompt_ids=[], response_ids=[1, 2], response_mask=[1],
                           response_logprobs=[], n_generations=1)
        check("a misaligned mask is rejected", False)
    except ValueError:
        check("a misaligned mask is rejected", True)


# ===========================================================================
# mistral_tools
# ===========================================================================
def test_parser() -> None:
    print("\n=== mistral_tools ===")
    m = mistral_tools.parse_fallback(
        '[TOOL_CALLS][{"name": "m_lean_goal", "arguments": {"line": 3}}]')
    check("a tool call is extracted",
          [c["function"]["name"] for c in m.tool_calls] == ["m_lean_goal"])
    check("arguments are a JSON STRING, as OpenAI wants",
          json.loads(m.tool_calls[0]["function"]["arguments"]) == {"line": 3})
    check("finish_reason is tool_calls", m.finish_reason == "tool_calls")

    m = mistral_tools.parse_fallback("[THINK]weighing options[/THINK]here is the answer")
    check("reasoning is split out", m.reasoning == "weighing options")
    check("content excludes the reasoning", m.content == "here is the answer")
    check("reasoning_content reaches the wire",
          m.to_openai().get("reasoning_content") == "weighing options")

    m = mistral_tools.parse_fallback("[THINK]cut off mid-thought")
    check("an unterminated think block is all reasoning",
          m.reasoning == "cut off mid-thought" and m.content == "")

    m = mistral_tools.parse_fallback('prose [TOOL_CALLS][{"name": "a"}] trailing')
    check("prose before the marker is content", m.content == "prose")
    check("trailing text after the array does not break the parse",
          [c["function"]["name"] for c in m.tool_calls] == ["a"])

    m = mistral_tools.parse_fallback("[TOOL_CALLS] not json at all")
    check("a malformed call is reported", m.parse_error is not None)
    check("a malformed call is NOT dropped -- it becomes content",
          "[TOOL_CALLS]" in m.content, m.content[:40])

    m = mistral_tools.parse_fallback('[TOOL_CALLS][{"name":"a","arguments":{"s":"]"}}]')
    check("a bracket inside a string does not end the array",
          [c["function"]["name"] for c in m.tool_calls] == ["a"])

    m = mistral_tools.parse_fallback("just talking")
    check("plain text is plain content",
          m.content == "just talking" and not m.tool_calls and m.finish_reason == "stop")


# ===========================================================================
# shim
# ===========================================================================
def test_shim() -> None:
    print("\n=== shim ===")
    tok = FakeTokenizer()
    gen = ScriptedGenerator(tok, [
        '[TOOL_CALLS][{"name": "m_lean_goal", "arguments": {}}]',
        "[THINK]that settles it[/THINK] final answer",
    ])
    s = shim_mod.Shim(generate=gen,
                      make_trace=lambda tools: tokens.Trace(builder=FakeBuilder(tok),
                                                            tools=tools),
                      decode=lambda ids: tok.decode(ids),
                      model_id="test/model",
                      sampling={"temperature": 1.0},
                      max_response_tokens=4096)

    key = shim_mod.session_key("uuid-1", "ab12")
    msgs = [user("formalize this")]
    r1 = asyncio.run(s.chat(key, {"messages": msgs, "tools": [{"name": "m_lean_goal"}],
                                  "temperature": 0.2, "max_tokens": 999999}))
    check("the response is OpenAI-shaped",
          r1["choices"][0]["message"]["role"] == "assistant" and "usage" in r1)
    check("a tool call reaches the agent",
          r1["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "m_lean_goal")
    check("finish_reason says tool_calls", r1["choices"][0]["finish_reason"] == "tool_calls")
    check("the request cannot change the frozen temperature",
          gen.params[0]["temperature"] == 1.0, str(gen.params[0]))
    check("max_tokens is capped at the trainer's budget",
          gen.params[0]["max_tokens"] == 4096, str(gen.params[0]))

    msgs = msgs + [assistant("", ["m_lean_goal"]), tool("no goals")]
    r2 = asyncio.run(s.chat(key, {"messages": msgs, "tools": [{"name": "m_lean_goal"}]}))
    check("reasoning reaches the agent",
          r2["choices"][0]["message"]["reasoning_content"] == "that settles it")

    check("the second prompt extends the first",
          gen.prompts[1][:len(gen.prompts[0])] == gen.prompts[0],
          "the delta must be an APPEND or the tokens were never sampled")

    sess = s.take(key)
    out = sess.trace.to_output()
    check("the session is removed once taken", s.take(key) is None)
    check("two generations were recorded", out.n_generations == 2)
    check("nothing was truncated", out.truncated is None)

    # The claim the whole design rests on.
    trained = [i for i, m in zip(out.response_ids, out.response_mask) if m]
    sampled = tok.encode('[TOOL_CALLS][{"name": "m_lean_goal", "arguments": {}}]') + \
        tok.encode("[THINK]that settles it[/THINK] final answer")
    check("THE INVARIANT: trained tokens == sampled tokens, exactly",
          trained == sampled, f"{len(trained)} vs {len(sampled)}")
    check("the prompt the engine saw is the trace's own prefix",
          gen.prompts[0] == out.prompt_ids)

    # Compaction
    tok2 = FakeTokenizer()
    gen2 = ScriptedGenerator(tok2, ["one", "two"])
    s2 = shim_mod.Shim(generate=gen2,
                       make_trace=lambda tools: tokens.Trace(builder=FakeBuilder(tok2),
                                                             tools=tools),
                       decode=lambda ids: tok2.decode(ids), model_id="m")
    k2 = shim_mod.session_key("u", "x")
    asyncio.run(s2.chat(k2, {"messages": [user("a"), user("b")]}))
    asyncio.run(s2.chat(k2, {"messages": [user("COMPACTED SUMMARY")]}))
    sess2 = s2.take(k2)
    check("a compaction stops recording rather than mis-encoding",
          sess2.trace.truncated is not None, str(sess2.trace.truncated)[:60])
    check("a compaction is still SERVED (the rollout must finish to be graded)",
          len(gen2.prompts) == 2)
    check("the kept prefix is still valid",
          sess2.trace.to_output().n_trained_tokens == len(tok2.encode("one")))


# ===========================================================================
# shim streaming -- against vibe's OWN parsing rules
# ===========================================================================
def _parse_sse_like_vibe(payload: str) -> list[dict]:
    """Vibe's SSE loop, reimplemented exactly, from
    `vibe/core/llm/backend/generic.py:_send_streaming_request`:

        blank lines are skipped; lines starting with ':' are skipped; the line MUST contain
        ": "; the key must be exactly "data"; "[DONE]" ends the stream; the value must parse
        as JSON.

    Reimplemented rather than imported because vibe lives in its own venv and the unit suite
    must run on a bare host. If vibe's rules change, this test is the thing that should be
    updated -- and a mismatch here is exactly the bug it exists to catch: the shim previously
    answered with a single JSONResponse, which made vibe raise
    `ValueError: Stream chunk improperly formatted` and turned every rollout into a
    well-formed 0.0 with no error recorded anywhere.
    """
    chunks: list[dict] = []
    for line in payload.split("\n"):
        if line.strip() == "" or line.startswith(":"):
            continue
        if ": " not in line:
            raise ValueError("Stream chunk improperly formatted. Expected `key: value`.")
        i = line.find(":")
        key, value = line[:i], line[i + 2:]
        if key != "data":
            continue
        if value.strip() == "[DONE]":
            return chunks
        chunks.append(json.loads(value.strip()))
    raise ValueError("stream ended without [DONE]")


def test_shim_reasoning_effort_agreement() -> None:
    """The shim must NOTICE when the harness asks for thinking and the trace renders none.

    The regression this guards is the largest one this pipeline has had: vibe sends
    `reasoning_effort` as a top-level body field, the shim renders from
    `data.apply_chat_template_kwargs` instead, nothing set it, and the template's default is
    'none'. Both sides stayed internally consistent while the policy ran with thinking OFF --
    4% type-correct against 55.6% for the same weights and harness. Only a COMPARISON finds it.
    """
    print("\n=== shim: reasoning_effort agreement ===")

    class _B(FakeBuilder):
        def __init__(self, tok, kw):
            super().__init__(tok)
            self.chat_template_kwargs = kw

    def _run(kw, asked):
        tok = FakeTokenizer()
        sh = shim_mod.Shim(generate=ScriptedGenerator(tok, ["x"]),
                           make_trace=lambda tools: tokens.Trace(builder=_B(tok, kw),
                                                                 tools=tools),
                           decode=lambda ids: tok.decode(ids), model_id="m",
                           sampling={"temperature": 1.0}, max_response_tokens=64)
        key = shim_mod.session_key("u", "ab")
        body = {"messages": [user("go")]}
        if asked is not None:
            body["reasoning_effort"] = asked
        asyncio.run(sh.chat(key, body))
        return sh.sessions[key].errors

    check("agreement is silent", _run({"reasoning_effort": "high"}, "high") == [])

    from collections.abc import Mapping

    class _DictConfigLike(Mapping):
        """Not a `dict` subclass -- like OmegaConf's DictConfig, which is what verl passes."""
        def __init__(self, d):
            self._d = dict(d)

        def __getitem__(self, k):
            return self._d[k]

        def __iter__(self):
            return iter(self._d)

        def __len__(self):
            return len(self._d)

    errs = _run(_DictConfigLike({"reasoning_effort": "high"}), "high")
    check("verl's non-dict mapping saying 'high' is silent (job 998544's false alarm)",
          errs == [], str(errs))
    errs = _run(_DictConfigLike({"reasoning_effort": "none"}), "high")
    check("and a non-dict mapping that disagrees is still caught",
          any("reasoning_effort disagreement" in e for e in errs), str(errs))
    errs = _run({"reasoning_effort": "none"}, "high")
    check("a disagreement is recorded",
          any("reasoning_effort disagreement" in e for e in errs), str(errs))
    errs = _run({}, "high")
    check("NO template kwargs at all is the real bug, and is caught",
          any("thinking OFF" in e for e in errs), str(errs))
    check("a harness that asks for nothing is not second-guessed",
          _run({"reasoning_effort": "high"}, None) == [])


def test_shim_tool_list_change() -> None:
    """A tool list that changes mid-rollout is RECORDED, and must not cost the episode.

    The prompt is always built from `trace.tools`, so the tape and the generation agree no
    matter what a later request carries -- the tokens are never at risk. What the difference
    means is that the harness advertised one tool set while the model was shown another, which
    is worth seeing and not worth discarding a rollout over.

    The order case is the one that matters in practice: `json.dumps(sort_keys=True)` sorts dict
    keys but NOT list order, so an earlier version of this check reported a reordering of the
    same 23 tools as a change and cut the trace.
    """
    print("\n=== shim: the tool list changing mid-rollout ===")
    tok = FakeTokenizer()
    gen = ScriptedGenerator(tok, ["a", "b", "c", "d"])
    s = shim_mod.Shim(generate=gen,
                      make_trace=lambda tools: tokens.Trace(builder=FakeBuilder(tok),
                                                            tools=tools),
                      decode=lambda ids: tok.decode(ids), model_id="m",
                      sampling={"temperature": 1.0}, max_response_tokens=512)
    key = shim_mod.session_key("uuid-tools", "ab12")
    goal = {"function": {"name": "m_lean_goal"}}
    loog = {"function": {"name": "m_lean_loogle"}}

    msgs = [user("go")]
    asyncio.run(s.chat(key, {"messages": msgs, "tools": [goal, loog]}))
    sess = s.sessions[key]
    check("recording while the tool list is stable", sess.trace.recording)

    msgs = msgs + [assistant("a", []), user("again")]
    asyncio.run(s.chat(key, {"messages": msgs, "tools": [loog, goal]}))
    check("THE SAME TOOLS REORDERED IS NOT A CHANGE", sess.errors == [], str(sess.errors))
    check("and it certainly does not cut the trace", sess.trace.recording)

    msgs = msgs + [assistant("b", []), user("more")]
    r = asyncio.run(s.chat(key, {"messages": msgs, "tools": [goal]}))
    check("the request is still served", r["choices"][0]["message"]["role"] == "assistant")
    check("a REAL change is recorded",
          any("tool list changed" in e for e in sess.errors), str(sess.errors))
    check("and it names what went missing",
          any("m_lean_loogle" in e for e in sess.errors), str(sess.errors))
    check("the trace is NOT cut -- the tokens were never at risk", sess.trace.recording)

    n = len(sess.errors)
    msgs = msgs + [assistant("c", []), user("yet more")]
    asyncio.run(s.chat(key, {"messages": msgs, "tools": [goal]}))
    check("reported once per session, not once per call", len(sess.errors) == n)


def test_shim_context_exhausted() -> None:
    """A request the engine has no room to answer is a TRUNCATION, and the session must say so.

    `_sampling_params` refuses once the prompt fills `max_model_len`. The 400 alone reached the
    harness as `agent_error`, the harness graded the half-finished answer as an ordinary
    failure, and the session carried no error and `truncated: None` -- so the step record
    could not tell an engine limit from a model that gave up (job 998421, 1 of the first 5
    rollouts). The tokens already recorded are valid and must survive the cut.
    """
    print("\n=== shim: context exhausted ===")
    tok = FakeTokenizer()
    gen = ScriptedGenerator(tok, ["first answer", "never generated"])
    s = shim_mod.Shim(generate=gen,
                      make_trace=lambda tools: tokens.Trace(builder=FakeBuilder(tok),
                                                            tools=tools),
                      decode=lambda ids: tok.decode(ids), model_id="m",
                      sampling={"temperature": 1.0}, max_response_tokens=512,
                      max_model_len=100_000)
    key = shim_mod.session_key("uuid-ctx", "cd34")
    msgs = [user("go")]
    asyncio.run(s.chat(key, {"messages": msgs}))
    sess = s.sessions[key]
    n_gen, n_mask = sess.trace.n_generations, len(sess.trace.response_mask)
    check("the first call is served and recorded", n_gen == 1 and sess.trace.recording)

    s.max_model_len = 1                       # the conversation has outgrown the engine
    msgs = msgs + [assistant("first answer", []), user("again")]
    refused = ""
    try:
        asyncio.run(s.chat(key, {"messages": msgs}))
    except shim_mod.ShimError as e:
        refused = str(e)
    check("the request is refused with the no-room error", "no room to generate" in refused,
          refused[:80])
    check("the refusal is recorded in the session's errors",
          any("no room to generate" in e for e in sess.errors), str(sess.errors)[:120])
    check("the trace is marked truncated, naming why",
          bool(sess.trace.truncated) and "context exhausted" in sess.trace.truncated,
          str(sess.trace.truncated))
    check("every token already on the tape is kept",
          sess.trace.n_generations == n_gen and len(sess.trace.response_mask) >= n_mask)
    check("the step record sees it", bool(shim_mod.dump_session(sess)["truncated"]))


def test_rollout_slots() -> None:
    """`rl.max_concurrent_rollouts` is a TOTAL, split over the workers that actually get work.

    verl pins every `rollout.n` session of a problem to one agent-loop worker. Dividing by all
    16 workers gave job 998421 (4 problems x 2, cap 4) one slot per worker: each problem's
    second rollout queued behind its first, and a larger cap would have been a no-op.
    """
    print("\n=== rl.rollout_slots ===")
    from rlhevo import rl
    check("smoke: 4 problems on 16 workers, cap 8 -> 2 per busy worker, all 8 in flight",
          rl.rollout_slots(8, 16, 4) == 2, str(rl.rollout_slots(8, 16, 4)))
    check("A/B: 8 problems, cap 16 -> 2 per busy worker, all 16 in flight",
          rl.rollout_slots(16, 16, 8) == 2, str(rl.rollout_slots(16, 16, 8)))
    check("production: 32 problems >= 16 workers -> unchanged at 1",
          rl.rollout_slots(16, 16, 32) == 1, str(rl.rollout_slots(16, 16, 32)))
    check("never zero slots, however small the total", rl.rollout_slots(1, 16, 1) == 1)
    check("with every worker busy the total is what the config says",
          16 * rl.rollout_slots(48, 16, 32) == 48)


def test_fix_leanstral_config() -> None:
    """The community deepseek_v3 config is rewritten into LEANSTRAL's, from params.json, exactly once.

    Job 998544 trained and served a checkpoint whose config lacked `llama_4_scaling`, carried the
    wrong yarn attention factor, routed with sigmoid and set bos/eos 0/1. Nothing crashed; the
    policy was simply a different model. The fix must derive every value from the checkpoint's own
    params.json, be idempotent, keep the original, and REFUSE rather than guess when params.json is
    incomplete.
    """
    print("\n=== cluster/fix_leanstral_config.py ===")
    import subprocess
    script = HERE.parent / "cluster" / "fix_leanstral_config.py"
    params = {"rope_theta": 10000.0, "yarn": {"original_max_position_embeddings": 8192, "factor": 128,
              "apply_scale": False, "beta": 32, "alpha": 1},
              "llama_4_scaling": {"original_max_position_embeddings": 8192, "beta": 0.1}}
    community = {"architectures": ["Mistral3ForConditionalGeneration"], "model_type": "mistral3",
                 "text_config": {"model_type": "deepseek_v3", "scoring_func": "sigmoid",
                                 "topk_method": "noaux_tc", "bos_token_id": 0, "eos_token_id": 1,
                                 "rope_parameters": {"beta_fast": 32, "beta_slow": 1, "factor": 128,
                                                     "original_max_position_embeddings": 8192,
                                                     "rope_theta": 10000.0, "rope_type": "yarn"}}}

    def run(d, *extra):
        r = subprocess.run([sys.executable, str(script), str(d), *extra], capture_output=True, text=True)
        return r.returncode, r.stdout + r.stderr

    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / "params.json").write_text(json.dumps(params))
        (d / "config.json").write_text(json.dumps(community))
        rc, out = run(d, "--check")
        check("the community config is detected as NOT fixed", rc == 1 and "NOT fixed" in out, out[-120:])
        check("--check changes nothing", json.loads((d / "config.json").read_text()) == community)
        rc, out = run(d)
        t = json.loads((d / "config.json").read_text())["text_config"]
        rp = t["rope_parameters"]
        check("the fix applies", rc == 0 and "fixed" in out, out[-120:])
        check("router becomes softmax, bias method kept", t["scoring_func"] == "softmax"
              and t["topk_method"] == "noaux_tc")
        check("llama_4_scaling comes from params.json",
              t["llama_4_scaling"] == {"original_max_position_embeddings": 8192, "beta": 0.1})
        check("yarn apply_scale false -> apply_yarn_scaling false, mscale 1/1",
              rp["apply_yarn_scaling"] is False and rp["mscale"] == 1.0 and rp["mscale_all_dim"] == 1.0
              and rp["factor"] == 128.0 and rp["beta_fast"] == 32.0 and rp["beta_slow"] == 1.0, str(rp))
        check("bos/eos become tekken's 1/2", (t["bos_token_id"], t["eos_token_id"]) == (1, 2))
        check("the original is kept", (d / "config.json.pre-leanstral-fix").exists()
              and json.loads((d / "config.json.pre-leanstral-fix").read_text()) == community)
        rc, out = run(d)
        check("a second run is a no-op", rc == 0 and "already fixed" in out, out[-120:])

        (d / "config.json").write_text(json.dumps(community))
        (d / "params.json").write_text(json.dumps({k: v for k, v in params.items() if k != "llama_4_scaling"}))
        rc, out = run(d)
        check("an incomplete params.json is REFUSED, not guessed", rc != 0 and "refusing to guess" in out
              and json.loads((d / "config.json").read_text()) == community, out[-120:])


def test_shim_subagent_session() -> None:
    """A sub-agent must get its OWN session, leaving the main agent's trace recording.

    The harness delegates, and every sub-agent arrives on the rollout's single endpoint with its own
    short history and its own smaller tool set. Job 998903: 2 of 8 rollouts had the main trace CUT at
    call 3 (`had 4 messages, got 2`, `33 tool(s) -> 3`) and trained on 514 and 380 tokens while the
    rollout ran to 60 and 108 calls and scored 1.00 and 0.30 -- the reward described the whole
    episode, the gradient saw two turns.
    """
    print("\n=== shim: a sub-agent gets its own session ===")
    tok = FakeTokenizer()
    gen = ScriptedGenerator(tok, ["a", "b", "c", "d"])
    sh = shim_mod.Shim(generate=gen,
                       make_trace=lambda tools: tokens.Trace(builder=FakeBuilder(tok), tools=tools),
                       decode=lambda ids: tok.decode(ids), model_id="m",
                       sampling={"temperature": 1.0}, max_response_tokens=64)
    key = shim_mod.session_key("uuid-sub", "ab")
    big = [{"function": {"name": n}} for n in ("bash", "read_file", "m_lean_goal")]
    small = [{"function": {"name": "m_lean_local_search"}}]

    msgs = [user("go")]
    asyncio.run(sh.chat(key, {"messages": msgs, "tools": big}))
    main = sh.sessions[key]
    msgs = msgs + [assistant("a", []), user("again")]
    asyncio.run(sh.chat(key, {"messages": msgs, "tools": big}))
    n_main = len(main.trace.response_mask)

    r = asyncio.run(sh.chat(key, {"messages": [user("sub task")], "tools": small}))
    check("the sub-agent is served", r["choices"][0]["message"]["role"] == "assistant")
    check("on its OWN session", any(k.startswith(key + "#sub-") for k in sh.sessions), str(list(sh.sessions)))
    check("THE MAIN TRACE IS STILL RECORDING", main.trace.recording, str(main.trace.truncated))
    check("and was not touched", len(main.trace.response_mask) == n_main)
    check("no error is charged to the main session", main.errors == [], str(main.errors))

    msgs = msgs + [assistant("b", []), user("more")]
    asyncio.run(sh.chat(key, {"messages": msgs, "tools": big}))
    check("the main agent keeps training tokens after delegating",
          len(main.trace.response_mask) > n_main and main.trace.recording)

    taken = sh.take(key)
    check("take() returns the main session", taken is main)
    check("and drops the sub-agent's", not any(k.startswith(key) for k in sh.sessions), str(list(sh.sessions)))


def test_shim_streaming() -> None:
    print("\n=== shim streaming ===")
    tok = FakeTokenizer()
    gen = ScriptedGenerator(tok, ['[TOOL_CALLS][{"name": "m_lean_goal", "arguments": {}}]',
                                  "[THINK]that settles it[/THINK] final answer"])
    s = shim_mod.Shim(generate=gen,
                      make_trace=lambda tools: tokens.Trace(builder=FakeBuilder(tok),
                                                            tools=tools),
                      decode=lambda ids: tok.decode(ids),
                      model_id="test/model", sampling={"temperature": 1.0},
                      max_response_tokens=4096)

    check("a streaming request is detected",
          shim_mod.Shim.wants_stream({"stream": True})
          and not shim_mod.Shim.wants_stream({}))

    body = {"messages": [user("formalize this")], "tools": [{"name": "m_lean_goal"}],
            "stream": True, "stream_options": {"include_usage": True}}

    async def collect() -> str:
        return "".join([x async for x in s.chat_sse(shim_mod.session_key("u", "a1"), body)])

    payload = asyncio.run(collect())
    try:
        chunks = _parse_sse_like_vibe(payload)
        ok = True
    except Exception as e:                                       # noqa: BLE001
        chunks, ok = [], False
        check("vibe's SSE parser accepts the stream", False, f"{type(e).__name__}: {e}")
    if ok:
        check("vibe's SSE parser accepts the stream", True, f"{len(chunks)} chunks")
        check("the stream terminates with [DONE]", payload.rstrip().endswith("[DONE]"))
        first = chunks[0]["choices"][0]
        check("the chunk carries a delta, not a message", "delta" in first)
        # vibe validates the delta as a COMPLETE LLMMessage, so it must be a whole message.
        check("the delta is a complete assistant message",
              first["delta"].get("role") == "assistant")
        check("the tool call survives streaming",
              first["delta"]["tool_calls"][0]["function"]["name"] == "m_lean_goal",
              json.dumps(first["delta"])[:120])
        check("finish_reason survives streaming", first["finish_reason"] == "tool_calls")
        check("object is a chunk type", chunks[0]["object"] == "chat.completion.chunk")
        usage = [c for c in chunks if c.get("usage")]
        check("include_usage yields a usage chunk with empty choices",
              bool(usage) and usage[0]["choices"] == [],
              f"{len(usage)} usage chunk(s)")

    # THE POINT: streaming must not change a single token of the record, because it is a
    # response ENCODING and nothing else.
    sess = s.take(shim_mod.session_key("u", "a1"))
    out = sess.trace.to_output()
    check("streaming records exactly one generation", out.n_generations == 1)
    check("streaming records the sampled tokens",
          [i for i, m in zip(out.response_ids, out.response_mask) if m] == gen.generated[0],
          "trained tokens must equal sampled tokens on the streaming path too")


# ===========================================================================
# parity: the check must be ABLE to fail
# ===========================================================================
def test_parity() -> None:
    """The old version could not report an observation-span divergence and never looked at the
    mask, so it would have passed a corrupt encoding. These are the two cases it missed."""
    print("\n=== parity ===")
    from rlhevo import parity

    tok = FakeTokenizer()

    # 1. A faithful builder: the incremental encoding must equal the one-shot rendering.
    rep = parity.check(tok, FakeBuilder(tok))
    check("a faithful builder agrees with the template",
          rep.agree and rep.ok,
          f"agree={rep.agree} divergences={len(rep.divergences)} mask={rep.mask_errors}")
    check("the report counts trained and response tokens",
          rep.trained_tokens > 0 and rep.response_tokens >= rep.trained_tokens,
          f"{rep.trained_tokens}/{rep.response_tokens}")

    # 2. A builder that appends ONE extra token when encoding an observation. That is exactly
    #    the "generic builder frames the boundaries slightly differently" failure, and it must
    #    be reported as an OBSERVATION-span divergence -- the verdict that means DO NOT TRAIN.
    class DriftingBuilder(FakeBuilder):
        def merge_non_assistant_tokens(self, prev, upd, runtime, *, tools=None):
            m = super().merge_non_assistant_tokens(prev, upd, runtime, tools=tools)
            if m.appended_token_count:
                m.token_ids = list(m.token_ids) + [999999]
                m.appended_token_count += 1
            return m

    drift = parity.check(tok, DriftingBuilder(tok))
    check("an observation-span divergence is REPORTED",
          bool(drift.observation_divergences) and not drift.ok,
          f"{len(drift.divergences)} divergence(s), "
          f"{len(drift.observation_divergences)} in observation spans")
    check("the report says where",
          drift.divergences and isinstance(drift.divergences[0].index, int))
    check("render() names the verdict", "FAIL" in parity.render(drift))

    # 3. A builder whose MASK slides relative to the tokens. The stream is identical, so every
    #    token-level check passes; only the mask comparison can see it. Nothing checked this.
    class MaskSlidingBuilder(FakeBuilder):
        def align_response_metadata(self, merge, response_mask, response_logprobs=None, *,
                                    assistant_logprobs=None):
            mask, lp = super().align_response_metadata(
                merge, response_mask, response_logprobs,
                assistant_logprobs=assistant_logprobs)
            if merge.kind == "assistant" and len(mask) >= 2:
                mask = mask[1:] + [mask[-1]]        # slide by one, same length
            return mask, lp

    slid = parity.check(tok, MaskSlidingBuilder(tok))
    check("a slid mask is caught even though the tokens agree",
          bool(slid.mask_errors) and not slid.ok,
          "; ".join(slid.mask_errors) or "no mask error reported")


# ===========================================================================
# scoring.combine_results
# ===========================================================================
def test_combine() -> None:
    print("\n=== scoring.combine_results ===")
    import types
    # `combine_results` writes through hevo's io_utils; stub it so this test needs no checkout.
    from rlhevo import hevo_link
    written = {}

    def fake_write_jsonl(path, rows):
        written["path"], written["rows"] = path, rows
    hevo_link.io_utils = lambda: types.SimpleNamespace(write_jsonl=fake_write_jsonl)

    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        files = []
        for i in range(3):
            p = d / f"r{i}.jsonl"
            # Every per-rollout runner invocation writes `rollout: 1`. That is the trap.
            p.write_text(json.dumps({"uuid": "problem-A", "domain": "nt",
                                     "rollouts": [{"rollout": 1, "solution_lean": f"v{i}"}]})
                         + "\n")
            files.append(p)
        p = d / "other.jsonl"
        p.write_text(json.dumps({"uuid": "problem-B",
                                 "rollouts": [{"rollout": 1, "solution_lean": "b"}]}) + "\n")
        files.append(p)

        rows, assignment = scoring.combine_results(files, d / "out.jsonl")

    by_uuid = {r["uuid"]: r for r in rows}
    check("one row per problem", sorted(by_uuid) == ["problem-A", "problem-B"])
    check("K rollouts are merged into one row",
          len(by_uuid["problem-A"]["rollouts"]) == 3)
    ks = [r["rollout"] for r in by_uuid["problem-A"]["rollouts"]]
    check("rollout indices are RENUMBERED, not left at 1", sorted(ks) == [1, 2, 3], str(ks))
    check("each rollout keeps its own answer",
          sorted(r["solution_lean"] for r in by_uuid["problem-A"]["rollouts"])
          == ["v0", "v1", "v2"])
    check("the assignment maps every source file", len(assignment) == 4)
    check("the assignment is onto the renumbered indices",
          sorted(k for u, k in assignment.values() if u == "problem-A") == [1, 2, 3])
    check("problem-B is numbered independently",
          [k for u, k in assignment.values() if u == "problem-B"] == [1])


# ===========================================================================
# state
# ===========================================================================
def test_state() -> None:
    print("\n=== state ===")
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        e = state.Epoch.open(root, 0)
        check("a fresh epoch is PENDING", e.phase == state.PENDING)
        e.advance(state.RL_RUNNING).advance(state.RL_DONE, rl={"steps": 3})
        check("advance moves forward", e.phase == state.RL_DONE)
        e.advance(state.RL_RUNNING)
        check("advance NEVER moves backwards", e.phase == state.RL_DONE)
        check("fields merge across advances", e.data["rl"]["steps"] == 3)

        again = state.Epoch.open(root, 0)
        check("state round-trips through disk", again.phase == state.RL_DONE)
        check("at_least is the re-entrancy predicate",
              again.at_least(state.RL_DONE) and not again.at_least(state.EVOLVED))

        try:
            e.fail(state.EVOLVED, "boom")
            check("fail refuses a happy-path phase", False)
        except state.StateError:
            check("fail refuses a happy-path phase", True,
                  "recording a failure as a success is how a dead harness gets a full arm")

        e.fail(state.EVOLVE_FAILED, "the mutator produced nothing")
        check("a terminal epoch reports why", e.failed and "mutator" in e.data["failure_reason"])
        try:
            e.advance(state.DECIDED)
            check("a terminal epoch cannot advance", False)
        except state.StateError:
            check("a terminal epoch cannot advance", True)

        with state.Lock(root):
            second = state.Lock(root)
            try:
                second.acquire()
                check("the lock is exclusive", False)
            except state.StateError:
                check("the lock is exclusive", True)
        check("the lock is released on exit", not (root / ".lock").exists())

    # --- the three ways the lock was NOT exclusive -------------------------------------
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)

        # 1. CHECK-THEN-ACT: a lock directory with no owner.json yet is a process mid-acquire,
        #    not a stale lock. Previously `_stale({})` was unconditionally True, so a second
        #    process broke a lock that had just been taken and both believed they held it.
        (root / ".lock").mkdir()
        mid = state.Lock(root)
        try:
            mid.acquire()
            check("an owner-less lock is not treated as stale", False,
                  "acquire() should have refused: the holder is mid-acquire")
        except state.StateError:
            check("an owner-less lock is not treated as stale", True)
        # ...but a genuine orphan (older than the grace) is breakable, or the run wedges.
        orphan = state.Lock(root, orphan_grace=0)
        try:
            orphan.acquire()
            check("a genuinely orphaned lock is still breakable", orphan.held)
            orphan.release()
        except state.StateError as e:
            check("a genuinely orphaned lock is still breakable", False, str(e))

    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        # 2. RELEASE WITHOUT OWNERSHIP: A holds the lock, B breaks it (stale_after=0 forces
        #    that), then A releases. A must NOT remove B's lock -- otherwise a third process
        #    walks in while B is still working.
        a = state.Lock(root)
        a.acquire()
        b = state.Lock(root, stale_after=0)
        # Make A look like it is on another host so age, not liveness, decides.
        import json as _j
        owner = _j.loads((root / ".lock" / "owner.json").read_text())
        owner["host"] = "some-other-node"
        owner["at"] = 0
        (root / ".lock" / "owner.json").write_text(_j.dumps(owner))
        b.acquire()
        check("a stale lock can be taken over", b.held)
        a.release()
        check("releasing a lock we no longer own does not delete it",
              (root / ".lock").exists(), "A must not remove B's lock")
        b.release()
        check("the new owner can release its own lock", not (root / ".lock").exists())

    # 3. STALENESS MUST EXCEED THE LONGEST PHASE. rl.cluster.time_limit is 24 h and the gate's
    #    derived wall limit is ~19.7 h; a 12 h bound broke into live remote phases.
    check("the staleness bound exceeds a 24-hour phase",
          state.Lock.DEFAULT_STALE_AFTER > 24 * 3600,
          f"{state.Lock.DEFAULT_STALE_AFTER}s")


# ===========================================================================
# re-entrancy of the read-only artifacts
# ===========================================================================
def test_readonly_reentrancy() -> None:
    """Every phase in this design is supposed to survive being interrupted and re-run.

    Three artifacts were written and then chmod'ed 0444/0400 -- the staged harness, the gold
    file, the frozen champion -- and the SECOND call could not open its own file for writing.
    So the first resume of any interrupted phase raised PermissionError before doing any work:
    recorded as a TERMINAL failure under `run`, and a raw traceback under `step`.
    """
    print("\n=== read-only re-entrancy ===")
    from rlhevo.rollout import write_readonly

    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "nested" / "artifact.txt"
        write_readonly(f, lambda p: p.write_text("first"))
        check("the artifact is created read-only",
              f.read_text() == "first" and not (f.stat().st_mode & 0o200))
        try:
            write_readonly(f, lambda p: p.write_text("second"))
            check("a second write succeeds (this is the resume path)",
                  f.read_text() == "second")
        except PermissionError as e:
            check("a second write succeeds (this is the resume path)", False, str(e))
        check("it is read-only again afterwards", not (f.stat().st_mode & 0o200))

        g = Path(d) / "gold.jsonl"
        write_readonly(g, lambda p: p.write_text("{}"), mode=0o400)
        check("mode 0400 is honoured", (g.stat().st_mode & 0o777) == 0o400,
              oct(g.stat().st_mode & 0o777))
        write_readonly(g, lambda p: p.write_text("{}"), mode=0o400)
        check("0400 is re-writable too", (g.stat().st_mode & 0o777) == 0o400)


# ===========================================================================
# the gate must not ratchet downwards
# ===========================================================================
def test_gate_baseline() -> None:
    """A rejected epoch must not become the bar for the next one.

    The old `_previous_gate` returned the last RECORDED fitness, so a rolled-back epoch lowered
    the bar and `roll_back` -- the conservative-looking option -- progressively weakened the
    only check on the pair.
    """
    print("\n=== gate baseline ===")
    import interleave

    class FakeCtx:
        def __init__(self, epochs):
            self.run = type("R", (), {"epochs": epochs})()

    def ep(**data):
        return type("E", (), {"data": data})()

    # epoch 0 accepted at 0.50; epoch 1 measured 0.40 and was rolled back.
    epochs = [ep(gate={"fitness": 0.50}, accepted=True, incumbent_fitness=0.50),
              ep(gate={"fitness": 0.40}, accepted=False, incumbent_fitness=0.50)]
    base = interleave._previous_gate(FakeCtx(epochs), 2)
    check("a rolled-back epoch does not lower the bar", base == 0.50, f"baseline={base}")

    # An epoch whose gate was skipped carries the incumbent through untouched.
    epochs2 = epochs + [ep(gate={"skipped": True}, incumbent_fitness=0.50)]
    check("a skipped gate does not lose the incumbent",
          interleave._previous_gate(FakeCtx(epochs2), 3) == 0.50)

    # And the first epoch has no baseline, so it cannot be compared.
    check("epoch 0 has no baseline", interleave._previous_gate(FakeCtx([]), 0) is None)


# ===========================================================================
# splits (pure part)
# ===========================================================================
def test_splits() -> None:
    print("\n=== splits ===")
    from rlhevo.splits import _allocate, _assert_disjoint, fingerprint_of
    from rlhevo.config import ConfigError

    got = _allocate(10, {"a": 100, "b": 50, "c": 50})
    check("allocation sums exactly", sum(got.values()) == 10, str(got))
    check("allocation is proportional", got["a"] == 5, str(got))
    got = _allocate(7, {"a": 1, "b": 1, "c": 1})
    check("a remainder is distributed, not dropped", sum(got.values()) == 7, str(got))

    try:
        _assert_disjoint({"train": ["a", "b"], "dev": ["b", "c"]})
        check("overlapping splits are rejected", False)
    except ConfigError as e:
        check("overlapping splits are rejected", "harness_dev" in str(e) or "BOTH" in str(e))

    try:
        _assert_disjoint({"train": ["a", "a"]})
        check("duplicate uuids within a split are rejected", False)
    except ConfigError:
        check("duplicate uuids within a split are rejected", True)

    a = fingerprint_of({"x": ["1", "2"], "y": ["3"]})
    b = fingerprint_of({"y": ["3"], "x": ["2", "1"]})
    check("the fingerprint ignores order", a == b)
    check("the fingerprint sees membership",
          a != fingerprint_of({"x": ["1", "2"], "y": ["4"]}))


# ===========================================================================
# config
# ===========================================================================
def test_config() -> None:
    print("\n=== config ===")
    from rlhevo.config import ConfigError, Reward, RL

    good = {"rungs": {"no_answer": 0.0, "no_elaborate": 0.05, "incomplete": 0.15,
                      "compiles": 0.30, "incomplete_faithful": 0.50, "solved": 1.0}}
    check("the default ladder parses", Reward.parse(good).rungs["solved"] == 1.0)

    bad = json.loads(json.dumps(good))
    bad["rungs"]["compiles"] = 0.15          # equal to `incomplete`: no gradient
    try:
        Reward.parse(bad)
        check("a flat rung is rejected", False)
    except ConfigError as e:
        check("a flat rung is rejected", "increase" in str(e), str(e)[:60])

    missing = {"rungs": {k: v for k, v in good["rungs"].items() if k != "solved"}}
    try:
        Reward.parse(missing)
        check("a missing rung is rejected", False)
    except ConfigError:
        check("a missing rung is rejected", True)

    try:
        RL.parse({"steps_per_epoch": 1, "problems_per_step": 4, "rollouts_per_problem": 1})
        check("GRPO with K=1 is rejected", False)
    except ConfigError as e:
        check("GRPO with K=1 is rejected", "WITHIN" in str(e) or "group" in str(e))


# ===========================================================================
# rl.launch's reservation chain
# ===========================================================================
class _FakeCluster:
    """Just enough of `remote.Cluster` to drive `launch`'s loop.

    `steps` is what each successive reservation leaves in the checkpoint directory, so a
    scenario is written as the progress the wall clock allowed -- which is the only thing
    the chain is allowed to decide on.
    """

    name, scratch = "fake", "/scratch/fake"

    def __init__(self, steps: list[int], state: str = "TIMEOUT",
                 live: str | None = None) -> None:
        self._steps, self._state = list(steps), state
        self.submitted: list[str] = []
        self.adopted: list[str] = []
        self.reached = 0
        self.staged = True         # did the run dir survive the push?
        self._live = live          # a job already in the queue when the driver restarts

    def alive(self) -> bool:
        return True

    def state(self, job: str) -> str:
        return "PENDING" if job == self._live else "COMPLETED"

    def sh(self, cmd: str, timeout: int = 120, check: bool = False):
        if "global_step" in cmd:
            return (0, str(self.reached))
        if cmd.startswith("ls -1 "):
            # The post-staging check. `staged` is what this scenario says survived.
            return (0, "\n".join(cmd[len("ls -1 "):].split(" 2>&1")[0].split()
                                  if self.staged else []))
        return (0, "")

    def push(self, *a, **k) -> None:
        pass

    def pull(self, *a, **k) -> None:
        pass

    def sbatch(self, script: str, args: str = "", extra: str = "") -> str:
        job = f"job{len(self.submitted) + 1}"
        self.submitted.append(job)
        return job

    def wait(self, job: str, **k) -> str:
        if job == self._live:
            self.adopted.append(job)
            self._live = None                       # it is finished once waited on
        i = len(self.submitted) + len(self.adopted) - 1
        self.reached = self._steps[i] if i < len(self._steps) else self.reached
        return self._state


def test_reservation_chain() -> None:
    import types
    from rlhevo import rl

    with tempfile.TemporaryDirectory() as td:
        run_dir = Path(td) / "epoch_00" / "rl"
        run_dir.mkdir(parents=True)
        cfg = types.SimpleNamespace(rl=types.SimpleNamespace(
            steps_per_epoch=20,
            cluster={"system": "clusterb", "trainer_nodes": 1, "max_reservations": 4}))

        def drive(steps, state="TIMEOUT", live=None):
            # SUBSTITUTE THE PACKAGE ATTRIBUTE, NOT JUST sys.modules.
            #
            # `launch` reaches the cluster through `from . import remote`, and once
            # `rlhevo.remote` has been imported anywhere that statement reads the ATTRIBUTE
            # off the package object -- it never consults `sys.modules` again. Patching only
            # `sys.modules` therefore looks like it works right up until something else
            # imports the real module first, at which point this test submits REAL SLURM
            # jobs. It did, once. Both are patched, and both are restored.
            import rlhevo
            from rlhevo.remote import ADOPTABLE, LIVE   # the real state vocabulary, not an invented one
            c = _FakeCluster(steps, state, live)
            fake = types.SimpleNamespace(clusterb=lambda: c, clustera=lambda: c, LIVE=LIVE,
                                         ADOPTABLE=ADOPTABLE)
            # `launch` mirrors the repo before it submits. That is a real rsync to a real
            # cluster, so it is stubbed -- and recorded, because "synced BEFORE submitting"
            # is the property worth having: a reservation that waits ~30 h and then runs
            # stale code is the expensive failure this ordering exists to prevent.
            c.synced = []
            fake_sync = types.SimpleNamespace(
                CLUSTERS=("clusterb", "clustera"),
                push=lambda cfg_, c_, **k: {"root": "/fake", "changed": 0},
                push_all=lambda cfg_, **k: (c.synced.append(len(c.submitted)),
                                            {"clusters": {}, "changed": 0, "failed": []})[1])
            saved = {}
            for name, obj in (("rlhevo.remote", fake), ("rlhevo.sync", fake_sync)):
                saved[name] = (sys.modules.get(name), getattr(rlhevo, name.split(".")[1], None))
                sys.modules[name] = obj
                setattr(rlhevo, name.split(".")[1], obj)
            try:
                return rl.launch(cfg, run_dir, local=False), c
            finally:
                for name, (mod, attr) in saved.items():
                    if mod is not None:
                        sys.modules[name] = mod
                    if attr is not None:
                        setattr(rlhevo, name.split(".")[1], attr)

        # The phase that actually needs the chain: two walls, then the target.
        rc, c = drive([9, 17, 20])
        check("a phase spanning three reservations succeeds", rc == 0, f"rc={rc}")
        check("it submitted exactly three", len(c.submitted) == 3, str(len(c.submitted)))
        check("the repo was mirrored BEFORE anything was submitted",
              c.synced == [0], f"synced at submit counts {c.synced}")

        # The config error. Three of these in a row is what motivated the guard.
        rc, c = drive([0, 0, 0], state="FAILED")
        check("a reservation that advances no step stops the chain", rc == 1, f"rc={rc}")
        check("and it costs exactly ONE reservation, not the budget",
              len(c.submitted) == 1, str(len(c.submitted)))

        # Progress that runs out of budget is a failure, not a silent partial success.
        rc, c = drive([2, 4, 6, 8])
        check("exhausting max_reservations reports failure", rc == 1, f"rc={rc}")
        check("having spent the whole budget", len(c.submitted) == 4, str(len(c.submitted)))

        # One reservation that reaches the target must not submit a second.
        rc, c = drive([20], state="COMPLETED")
        check("a phase that fits in one reservation submits once",
              rc == 0 and len(c.submitted) == 1, f"rc={rc} n={len(c.submitted)}")

        # A RESTARTED DRIVER MUST NOT DOUBLE-BOOK. The reservation it was waiting on is still
        # queued, so it is adopted; submitting alongside it would put two jobs in the same
        # checkpoint directory.
        (run_dir / "slurm_job.txt").write_text("3447538\n")
        try:
            rc, c = drive([20], state="COMPLETED", live="3447538")
            check("a restarted driver adopts the queued job",
                  c.adopted == ["3447538"], f"adopted={c.adopted}")
            check("and submits nothing beside it", not c.submitted, str(c.submitted))
            check("adopting still finishes the phase", rc == 0, f"rc={rc}")
        finally:
            (run_dir / "slurm_job.txt").unlink()

        # A RUN DIR THAT DID NOT SURVIVE STAGING MUST NOT BE SUBMITTED AGAINST. $SCRATCH is
        # shared and purged, and epoch 0's run dir was once found emptied with a reservation
        # already queued against it -- ~30 h of queue to die on a missing verl.yaml.
        import rlhevo.rl as _rl
        try:
            c = _FakeCluster([20], "COMPLETED")
            c.staged = False
            fake = types.SimpleNamespace(clusterb=lambda: c, clustera=lambda: c,
                                         LIVE=__import__("rlhevo.remote",
                                                         fromlist=["LIVE"]).LIVE,
                                         ADOPTABLE=__import__("rlhevo.remote",
                                                              fromlist=["ADOPTABLE"]).ADOPTABLE)
            fake_sync = types.SimpleNamespace(
                CLUSTERS=("clusterb", "clustera"),
                push=lambda *a, **k: {"root": "/f", "changed": 0},
                push_all=lambda *a, **k: {"clusters": {}, "changed": 0, "failed": []})
            import rlhevo as _pkg
            sm, sa = sys.modules.get("rlhevo.remote"), getattr(_pkg, "remote", None)
            sm2, sa2 = sys.modules.get("rlhevo.sync"), getattr(_pkg, "sync", None)
            sys.modules["rlhevo.remote"], _pkg.remote = fake, fake
            sys.modules["rlhevo.sync"], _pkg.sync = fake_sync, fake_sync
            try:
                _rl.launch(cfg, run_dir, local=False)
                check("an unstaged run dir refuses to submit", False, "no error raised")
            except _rl.RLError as e:
                check("an unstaged run dir refuses to submit",
                      "NOTHING HAS BEEN SUBMITTED" in str(e))
                check("and it submitted nothing", not c.submitted, str(c.submitted))
            finally:
                if sm: sys.modules["rlhevo.remote"] = sm
                if sa: _pkg.remote = sa
                if sm2: sys.modules["rlhevo.sync"] = sm2
                if sa2: _pkg.sync = sa2
        finally:
            pass

        # A job id left behind by a FINISHED reservation is not adopted.
        (run_dir / "slurm_job.txt").write_text("3447538\n")
        try:
            rc, c = drive([20], state="COMPLETED")
            check("a dead job id is ignored, not adopted",
                  not c.adopted and len(c.submitted) == 1,
                  f"adopted={c.adopted} submitted={c.submitted}")
        finally:
            (run_dir / "slurm_job.txt").unlink()


# ===========================================================================
# rl.sample_problems -- equal per domain
# ===========================================================================
def test_equal_domain_sampling() -> None:
    from rlhevo import rl

    alloc = rl._allocate_equally
    check("32 over three domains is 11/11/10",
          sorted(alloc(32, {"a": 999, "b": 999, "c": 999}).values()) == [10, 11, 11],
          str(alloc(32, {"a": 999, "b": 999, "c": 999})))
    check("an exact multiple splits evenly",
          set(alloc(30, {"a": 99, "b": 99, "c": 99}).values()) == {10})

    # The batch must keep its SIZE when a domain cannot fill its share -- otherwise a small
    # domain silently shrinks every step.
    got = alloc(32, {"a": 999, "b": 999, "c": 4})
    check("a short domain hands its share back, batch size preserved",
          sum(got.values()) == 32 and got["c"] == 4, str(got))
    check("and never over-draws from the short one", got["c"] <= 4, str(got))

    # Fewer problems than domains: no domain gets two before every domain has one.
    got = alloc(2, {"a": 9, "b": 9, "c": 9})
    check("n < domains gives at most one each", sorted(got.values()) == [0, 1, 1], str(got))

    # Nothing available at all must terminate rather than spin.
    check("an empty corpus terminates", alloc(5, {"a": 0, "b": 0}) == {"a": 0, "b": 0})


# ===========================================================================
# the LoRA target regex
# ===========================================================================
def test_lora_targets() -> None:
    """What the adapter attaches to, checked against REAL module names.

    `all-linear` was wrong once the checkpoint gained a vision tower: 218 tensors whose
    q_proj/o_proj/gate_proj/up_proj/down_proj collide by NAME with the text stack, so an
    adapter would train parameters that cannot influence a Lean proof. The regex has to
    exclude those while still matching in BOTH checkpoint layouts -- ours has no
    `language_model` prefix, the wrapper's does.
    """
    import re as _re
    from rlhevo.config import Config

    pat = Config.load(Path(__file__).resolve().parents[1] / "config.yaml") \
        .policy.lora_target_modules

    should = [
        "model.layers.0.self_attn.q_a_proj",
        "model.layers.0.self_attn.kv_a_proj_with_mqa",
        "model.layers.0.mlp.shared_experts.gate_proj",
        "model.language_model.layers.0.self_attn.q_b_proj",
        "model.language_model.layers.0.mlp.shared_experts.down_proj",
    ]
    should_not = [
        "model.vision_tower.transformer.layers.0.attention.o_proj",
        "model.vision_tower.transformer.layers.0.feed_forward.gate_proj",
        "model.language_model.layers.0.mlp.gate",                 # the router
        "model.language_model.layers.0.mlp.experts.gate_up_proj",  # fused 128 experts
        "model.multi_modal_projector.linear_1",
    ]
    check("LoRA targets MLA attention and shared experts",
          all(_re.fullmatch(pat, m) for m in should))
    check("LoRA skips vision, router and fused experts",
          not any(_re.fullmatch(pat, m) for m in should_not))


def test_logprob_provenance() -> None:
    """A zero-fill logprob vector must never reach the trainer wearing real numbers.

    verl hands the agent loop `sampling_params` containing `logprobs=calculate_log_probs`.
    The shim used to accept that argument and drop it, so the engine returned no logprobs,
    `Trace.emit` substituted 0.0 per token, and `response_logprobs or None` -- a NON-EMPTY
    list of floats, therefore truthy -- passed the zeros on as though they were measured.
    """
    from rlhevo import tokens as T

    b = FakeBuilder(FakeTokenizer())
    t = T.Trace(builder=b)
    t.open([user("formalize this")])
    t.emit([4, 5])                                   # engine returned NO logprobs
    out = t.to_output()
    check("zero-fill logprobs are marked unreal", out.logprobs_are_real is False)
    check("zero-fill is still length-aligned",
          len(out.response_logprobs) == len(out.response_mask))

    t2 = T.Trace(builder=b)
    t2.open([user("formalize this")])
    t2.emit([4, 5], [-0.5, -1.5])                    # engine DID return logprobs
    check("engine logprobs are marked real", t2.to_output().logprobs_are_real is True)

    # Truncation must not lose the provenance -- a truncated trace is still a trained-on one.
    check("truncation keeps provenance",
          t2.to_output().truncate_to(1).logprobs_are_real is True)


def test_trainer_sampling_adopted() -> None:
    """The trainer's knobs are the base; config's control variables stay on top."""
    from rlhevo import shim as S

    sh = S.Shim(generate=None, make_trace=lambda tools: None, decode=lambda ids: "",
                model_id="m", sampling={"temperature": 0.7}, max_response_tokens=64,
                max_model_len=1024)
    sh.adopt_trainer_sampling({"temperature": 1.0, "top_p": 0.95, "top_k": 20,
                               "repetition_penalty": 1.0, "logprobs": True})
    check("config temperature survives the trainer's",
          sh.sampling["temperature"] == 0.7)
    check("trainer's top_p is adopted", sh.sampling["top_p"] == 0.95)
    check("logprobs are requested", sh.sampling["logprobs"] is True)

    sh.adopt_trainer_sampling(None)
    check("adopting nothing changes nothing", sh.sampling["top_p"] == 0.95)
    sh.adopt_trainer_sampling({"top_p": 0.5})
    check("adoption is not cumulative -- it re-bases",
          sh.sampling["top_p"] == 0.5 and sh.sampling["temperature"] == 0.7)


def test_step_dirs_are_per_step() -> None:
    """Each RL step gets its own directory, so `collect()` can count more than one."""
    import os as _os
    from rlhevo import reward_manager as RM

    class _Data:
        def __init__(self, gs): self.meta_info = {"global_steps": gs} if gs else {}

    with tempfile.TemporaryDirectory() as td:
        _os.environ["RLHEVO_STEP_DIR"] = td
        m = RM.__dict__[[k for k, v in RM.__dict__.items()
                         if isinstance(v, type) and hasattr(v, "_step_dir")][0]]
        mgr = m.__new__(m)
        mgr._graded = 0
        a = mgr._step_dir(_Data(1))
        b = mgr._step_dir(_Data(2))
        check("verl's global step names the directory", a.name == "step_0001")
        check("a later step is a DIFFERENT directory", a != b and b.name == "step_0002")
        check("the directory is created", a.is_dir() and b.is_dir())

        # No `global_steps` -> the manager's own call count, still monotonic.
        c = mgr._step_dir(_Data(None))
        d = mgr._step_dir(_Data(None))
        check("the fallback counter still separates steps", c != d)

        # THE REGRESSION THIS GUARDS: `collect()` counts steps by globbing for summaries.
        for x in (a, b):
            (x / "summary.json").write_text("{}")
        check("collect() would now see every step",
              len(sorted(Path(td).glob("*/summary.json"))) == 2)


def test_adoption_is_cluster_aware() -> None:
    """A job id recorded on one machine must never be adopted on another.

    Real case: epoch 0 was submitted to ClusterB as 3449065, that job FAILED, and the phase
    moved to ClusterA. SLURM ids are per-cluster, so asking ClusterA about 3449065 is at best
    meaningless and at worst a live, unrelated job that this loop would wait on.
    """
    from rlhevo import rl as RL

    class _C:
        def __init__(self, name): self.name = name
        def sh(self, cmd, timeout=120, check=False): return 1, ""
        def state(self, job): return "RUNNING"

    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / "slurm_job.txt").write_text("clusterb 3449065\n")
        check("a foreign machine's job is refused",
              RL._adopt(_C("clustera"), d, "/remote") is None)
        check("the same machine's job is adopted",
              RL._adopt(_C("clusterb"), d, "/remote") == "3449065")

        # Records written before job files carried a machine name still work.
        (d / "slurm_job.txt").write_text("3449065\n")
        check("a legacy bare id is still adopted",
              RL._adopt(_C("clustera"), d, "/remote") == "3449065")


def test_rollout_disables_images() -> None:
    """The rendered config must disable images through `engine_kwargs`, not `limit_images`.

    The checkpoint is a multimodal wrapper, so vLLM profiles with a dummy `[IMG]` and dies
    with `Mismatch in image token count` before the first step. verl's `limit_images` knob
    cannot express this: it is read with a TRUTHY test, so `0` is silently a no-op.
    """
    import yaml as _yaml
    from rlhevo import rl as RL
    from rlhevo.config import Config

    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        cfg = Config.load(Path(__file__).resolve().parents[1] / "config.yaml")
        out = RL.render_config(cfg, epoch=0, run_dir=d, dataset=d / "train.parquet",
                               hevo_config=d / "hevo.yaml", adapter_in=None)
        doc = _yaml.safe_load(out.read_text())
        ro = doc["actor_rollout_ref"]["rollout"]
        ek = (ro.get("engine_kwargs") or {}).get("vllm") or {}
        check("images are limited to zero",
              ek.get("limit_mm_per_prompt") == {"image": 0})
        check("limit_images is NOT used (0 would be falsy and ignored)",
              not ro.get("limit_images"))


def test_actor_saves_lora_only() -> None:
    """The rendered config must ask verl to checkpoint ONLY the LoRA parameters.

    verl's FSDP manager defaults to saving the full sharded model: job 999719 wrote 29.7 GB per
    rank x 8 ranks = 238 GB for ONE step, of which everything but the `lora_` keys is a
    byte-identical copy of a FROZEN base. This loop saves every step and keeps 3, and `Cluster
    .pull` rsyncs the whole run root back with no excludes and a 900 s timeout -- so the default
    does not merely waste disk, it makes the pull time out and fail the phase.

    Resume is unaffected: verl's load path detects a LoRA-only state dict and loads it with
    `strict=False` (`fsdp_checkpoint_manager.py:216-217`).
    """
    import yaml as _yaml
    from rlhevo import rl as RL
    from rlhevo.config import Config

    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        cfg = Config.load(Path(__file__).resolve().parents[1] / "config.yaml")
        out = RL.render_config(cfg, epoch=0, run_dir=d, dataset=d / "train.parquet",
                               hevo_config=d / "hevo.yaml", adapter_in=None)
        doc = _yaml.safe_load(out.read_text())
        actor = doc["actor_rollout_ref"]["actor"]
        check("the actor checkpoints LoRA parameters only",
              (actor.get("checkpoint") or {}).get("save_lora_only") is True)
        # The optim block is set through the same `setdefault` chain; a careless `update` here
        # would wipe it, which is the mistake `render_config` documents at the same line.
        check("and setting it did not clobber the optim block",
              (actor.get("optim") or {}).get("lr") == cfg.rl.learning_rate)


def test_rl_phase_script_exports_an_adapter() -> None:
    """The RL job must export a PEFT adapter, because nothing else in the pipeline does.

    `rl._latest_adapter` looks for `adapter_model.safetensors`. verl never writes one -- its
    `hf_model` save path rebuilds a FULL base model from config -- so without this step
    `collect()` returns `adapter=None` and EVERY epoch reports "the policy did not move" while
    trained weights sit on disk (job 999719, two real steps, no adapter).
    """
    root = Path(__file__).resolve().parents[1]
    sh = (root / "verl_config" / "run_rl_phase.sh").read_text()
    check("the phase script invokes the exporter", "cluster/export_lora_adapter.py" in sh)
    check("the exporter exists", (root / "cluster" / "export_lora_adapter.py").is_file())
    # `verl.model_merger merge` assembles the state dict and then materialises a FULL 119B bf16
    # model on CPU (`save_hf_model_and_tokenizer` -> `to_empty(device="cpu")`, ~238 GB) on nodes
    # with 122.87 GiB of RAM, then writes another ~222 GB base model. It must never be the path.
    # Match the INVOCATION, not the prose: both files name these deliberately, to say why they
    # are avoided. A substring test would be satisfied by deleting the explanation.
    code = "\n".join(ln for ln in sh.splitlines() if not ln.lstrip().startswith("#"))
    check("it does NOT invoke `verl.model_merger`, which would OOM the host",
          "verl.model_merger" not in code)
    exp = (root / "cluster" / "export_lora_adapter.py").read_text()
    import ast as _ast
    called = {_ast.unparse(n.func).split(".")[-1]
              for n in _ast.walk(_ast.parse(exp)) if isinstance(n, _ast.Call)}
    check("the exporter never materialises the base model",
          not ({"save_hf_model_and_tokenizer", "merge_and_save", "to_empty",
                "from_config"} & called))
    check("but it does call verl's tested shard merging and the adapter save",
          {"_load_and_merge_state_dicts", "save_lora_adapter"} <= called)
    check("it fails loudly when the checkpoint holds no LoRA parameters",
          "no LoRA parameters" in exp)
    check("it writes the adapter next to the checkpoint it came from", "lora_adapter" in sh)
    check("it warns loudly when no adapter appeared",
          "no adapter_model.safetensors" in sh)
    # A failed export must not rewrite the phase's own exit code in either direction.
    tail = sh[sh.index("RC=${PIPESTATUS[0]}"):]
    check("the export never overwrites RC", "RC=" not in tail.replace("RC=${PIPESTATUS[0]}", "", 1))


def test_exported_adapter_round_trips_into_the_next_epoch() -> None:
    """The exported adapter must satisfy `_assert_adapter_matches`, or epoch 1 cannot start.

    verl derives `target_modules` from the weight NAMES it found (`split(".")[-3]`), producing a
    bare list. `policy.lora_target_modules` is a REGEX STRING. A list never equals a string, so
    the guard fires and the epoch dies -- and the derived list is imprecise anyway: bare
    `gate_proj` matches the routed experts and the dense MLP, which carry no trained weights.
    """
    import json as _json, sys as _sys
    import yaml as _yaml
    from rlhevo import rl as RL
    from rlhevo.config import Config

    root = Path(__file__).resolve().parents[1]
    _sys.path.insert(0, str(root / "cluster"))
    try:
        import export_lora_adapter as EXP
    finally:
        _sys.path.pop(0)

    cfg = Config.load(root / "config.yaml")
    want = cfg.policy.lora_target_modules
    with tempfile.TemporaryDirectory() as td:
        run = Path(td)
        (run / "verl.yaml").write_text(_yaml.safe_dump(
            {"actor_rollout_ref": {"model": {"target_modules": want}}}))
        actor = run / "checkpoints" / "global_step_2" / "actor"
        lora = actor / "lora_adapter"
        lora.mkdir(parents=True)
        # exactly what verl's `save_lora_adapter` would leave behind
        (lora / "adapter_config.json").write_text(_json.dumps(
            {"r": 32, "lora_alpha": 64, "peft_type": "LORA", "task_type": "CAUSAL_LM",
             "target_modules": ["q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj",
                                "o_proj", "gate_proj", "up_proj", "down_proj"]}))

        EXP._fix_target_modules(actor, lora)
        got = _json.loads((lora / "adapter_config.json").read_text())["target_modules"]
        check("the exporter writes the CONFIGURED regex, not verl's derived list", got == want)
        check("and the rank/alpha verl wrote survive the rewrite",
              _json.loads((lora / "adapter_config.json").read_text())["r"] == 32)

        # The real proof: the next epoch's guard accepts it.
        ok = True
        try:
            RL._assert_adapter_matches(cfg, lora)
        except Exception:                                        # noqa: BLE001
            ok = False
        check("the next epoch's _assert_adapter_matches ACCEPTS the exported adapter", ok)

        # And it would have rejected what verl wrote unaided.
        (lora / "adapter_config.json").write_text(_json.dumps(
            {"r": 32, "target_modules": ["q_a_proj", "gate_proj"]}))
        rejected = False
        try:
            RL._assert_adapter_matches(cfg, lora)
        except Exception:                                        # noqa: BLE001
            rejected = True
        check("and it REJECTS verl's derived list, which is the bug this guards", rejected)


def test_serve_script_survives_the_sbatch_spool_copy() -> None:
    """The serving script must find its env file when sbatch has COPIED it into the spool dir.

    Serving job 1001996 waited hours in the queue and died in 6 seconds on
    `/var/spool/slurmd/job1001996/clustera.env: No such file or directory`: its BASH_SOURCE-relative
    lookup pointed into SLURM's copy. Every earlier serving test ran the script as a child with
    `bash <real path>`, which keeps BASH_SOURCE honest, so the sbatch path was never exercised.
    """
    root = Path(__file__).resolve().parents[1]
    sh = (root / "cluster" / "serve_policy_clustera.slurm").read_text()
    code = "\n".join(l for l in sh.splitlines() if not l.lstrip().startswith("#"))
    check("the serve script trusts RLHEVO_PKG_DIR first", '"${RLHEVO_PKG_DIR:-}"' in code)
    check("...falls back to the path SLURM itself recorded", "_pkg_from_scontrol" in code)
    check("...and refuses rather than guessing", "cannot locate the rlhevo package" in code)
    check("clustera.env is sourced from the located package, not from BASH_SOURCE's dir",
          'ENV_DIR="$PKG/cluster"' in code)
    srv = (root / "rlhevo" / "serving.py").read_text()
    scode = "\n".join(l for l in srv.splitlines() if not l.lstrip().startswith("#"))
    check("the serving launcher passes RLHEVO_PKG_DIR, as rl.launch does",
          "--export=ALL,RLHEVO_PKG_DIR=" in scode)


def test_serving_queue_time_is_not_a_failure() -> None:
    """Time a serving job spends PENDING must not count as the server failing to answer.

    The first live loop lost epoch 0 to this: `ready_timeout` started at SUBMISSION, job 1001996
    sat in the gh-dev queue for the whole 5400 s without ever starting, and the epoch was closed
    as the terminal EVOLVE_FAILED -- although its RL phase had already exported an adapter.
    """
    from rlhevo import serving as SV
    src = (Path(__file__).resolve().parents[1] / "rlhevo" / "serving.py").read_text()
    code = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith("#"))
    check("a never-scheduled server has its own exception", issubclass(SV.ServingNotScheduled, SV.ServingError))
    check("the readiness clock starts at RUNNING, not at submission",
          'if st == "RUNNING" and deadline is None:' in code
          and "deadline = time.time() + ready_timeout" in code)
    check("queue time has its own, separate bound", "queue_timeout" in code)
    check("a still-queued serving job is ADOPTED rather than resubmitted",
          "serving_job.txt" in code and "adopting" in code)
    check("a timed-out job is cancelled rather than orphaned in the queue",
          code.count("c.scancel(job)") >= 2)
    loop = (Path(__file__).resolve().parents[1] / "interleave.py").read_text()
    lcode = "\n".join(l for l in loop.splitlines() if not l.lstrip().startswith("#"))
    check("the epoch loop leaves a never-scheduled server RETRYABLE, not terminal",
          "isinstance(exc, ServingNotScheduled)" in lcode)


def test_adapter_path_is_translated_to_the_cluster() -> None:
    """The adapter handed to the serving job must be a CLUSTER path, never the VM's.

    `rl.collect` reads the PULLED copy of the run, so the adapter it finds is under the VM's run
    root. The first live loop submitted serving job 1001995 with
    `/home/USER/rlhevo_trivial/.../lora_adapter` -- on a ClusterA node, where `/home/USER` does
    not exist. `serving._launch`'s own docstring listed three paths that "must be the cluster's"
    and missed this one.
    """
    from rlhevo.rl import cluster_run_path

    class _C:
        scratch = "/scratch/PROJECT/USER"

    rr = Path("/home/USER/rlhevo_trivial")
    ad = rr / "epoch_00" / "rl" / "checkpoints" / "global_step_2" / "actor" / "lora_adapter"
    got = cluster_run_path(_C, rr, ad)
    check("a VM adapter path becomes the cluster path",
          got == "/scratch/PROJECT/USER/rlhevo_trivial/epoch_00/rl/checkpoints/global_step_2/actor/lora_adapter",
          got)
    check("no VM path survives the translation", "/home/" not in got)
    # The RL launcher uses the SAME mapping, and must produce exactly what its old inline
    # f-string did, or a resumed run would look for its checkpoints somewhere new.
    rd = rr / "epoch_00" / "rl"
    check("the RL run dir maps exactly as launch always computed it",
          cluster_run_path(_C, rr, rd)
          == f"{_C.scratch}/{rd.parent.parent.name}/{rd.parent.name}/rl")
    check("a path outside the run root is passed through untouched",
          cluster_run_path(_C, rr, "/scratch/elsewhere/a") == "/scratch/elsewhere/a")
    src = (Path(__file__).resolve().parents[1] / "rlhevo" / "serving.py").read_text()
    code = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith("#"))
    check("serving translates the adapter before submitting",
          "cluster_run_path(c, cfg.paths.run_root, adapter)" in code)
    check("...and proves it exists on the cluster before paying for a queue",
          "adapter_model.safetensors" in code and "test -f" in code)


def test_certificate_reaches_the_step_record_but_not_the_batch() -> None:
    """The four checks' text must reach disk, and must NOT ride in verl's batch.

    ON DISK because that is what a harness mutator reads; a reward it cannot account for is
    the thing this rebuild exists to fix. `_verdicts` builds the score dict BY HAND, so a
    field absent from that literal is silently dropped -- which is how `facts` (and with it
    the certificate) went missing in the first place.

    NOT IN THE BATCH because `_extra_info` becomes `reward_extra_info`, which verl carries in
    memory for every sample and flattens into metric logging. The certificate is multi-kB of
    prose per rollout.
    """
    from rlhevo import reward_manager as RM

    src = (Path(__file__).resolve().parents[1] / "rlhevo" / "reward_manager.py").read_text()
    code = "\n".join(ln for ln in src.splitlines() if not ln.lstrip().startswith("#"))
    check("the verdict dict carries the certificate",
          '"certificate": s.facts.get("reward_certificate")' in code)
    check("a rollout with no graded record still carries the key",
          code.count('"certificate"') >= 2)

    got = RM._extra_info({"n_trained_tokens": 5},
                         {"outcome": "solved", "value": 1.0,
                          "certificate": "x" * 5000})
    check("_extra_info does NOT carry the certificate into the batch",
          "certificate" not in got and not any(
              isinstance(v, str) and len(v) > 500 for v in got.values()),
          f"keys={sorted(got)}")


def test_dead_sync_warning_reads_the_graded_outcome() -> None:
    """The first-step "no Lean file" warning must be derivable from what a step actually records.

    It read `row["solution_lean"]` until 2026-09-16 and nothing ever set that key, so `wrote`
    was always 0 and the warning fired on every first step where anything called the model --
    including job 1000674, where the grader simultaneously recorded 4 `solved` and 4 `compiles`.
    The warning's own text invites the reader to suspect a dead FSDP->vLLM weight sync, which is
    among the most expensive things here to re-verify, so a check that cannot pass is worse than
    no check at all.
    """
    src = (Path(__file__).resolve().parents[1] / "rlhevo" / "reward_manager.py").read_text()
    code = "\n".join(ln for ln in src.splitlines() if not ln.lstrip().startswith("#"))
    check("the warning no longer reads a key nothing writes",
          "solution_lean" not in code)
    check("it derives 'wrote' from the graded outcome instead",
          'sc.get("outcome") or "no_answer"' in code)
    # And the semantics it now relies on: `no_answer` is the rung meaning "no answer file",
    # so every other rung implies one. That is the "minimum of life" the guard is testing for.
    check("`no_answer` is the rung the guard excludes", '!= "no_answer"' in code)


def test_task_index_found_from_step_dir() -> None:
    """The English text for faithfulness must be found from a per-STEP directory.

    `rl.prepare` writes one index per PHASE; the reward manager runs in `steps/step_NNNN`.
    When the two disagreed, `_task_index` returned {} -- no error -- and every reward was
    silently capped at `compiles`, with `solved` unreachable.
    """
    import json as _json
    from rlhevo import reward_manager as RM

    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "steps"
        step = root / "step_0001"
        step.mkdir(parents=True)
        (root / "tasks.jsonl").write_text(
            _json.dumps({"uuid": "u1", "nl": "the english"}) + "\n")

        got = RM._task_index(step)
        check("index at the step ROOT is found from a step dir", got.get("u1") is not None)
        check("and carries the english", (got.get("u1") or {}).get("nl") == "the english")

        # A per-step copy still wins, so nothing regresses if one is ever written there.
        (step / "tasks.jsonl").write_text(
            _json.dumps({"uuid": "u1", "nl": "step-local"}) + "\n")
        check("a step-local index takes precedence",
              RM._task_index(step)["u1"]["nl"] == "step-local")

        check("a missing index is still empty, not an error",
              RM._task_index(Path(td) / "nope") == {})


def test_reward_barrier() -> None:
    """`run_single` grades a STEP, not a rollout, however many callers arrive concurrently.

    verl 0.9's v1 trainer scores each rollout as it finishes, on a one-row slice
    (`agent_loop.py:1020` -> `reward_loop.py:198`). Grading them one at a time would start a
    Mathlib REPL per rollout and OOM the node, so `run_single` parks every caller until the
    step is complete and then grades once. The properties that matter:

        * `_grade` is called EXACTLY ONCE for the whole step
        * every caller gets ITS OWN score back, in its own slot -- not the batch mean, and
          not another rollout's
        * a step that never fills still completes, via the idle flush, rather than hanging
          the run on one crashed container
        * a step-level grading fault reaches every caller, instead of being swallowed into a
          batch of fabricated zeros
    """
    print("\n=== reward_manager.run_single (the barrier) ===")
    from rlhevo import reward_manager as RM

    class _Data:
        """The one-row slice verl hands to `run_single`."""
        def __init__(self, uuid, value):
            self.non_tensor_batch = {"uuid": [uuid], "results_file": [f"/tmp/{uuid}.jsonl"],
                                     "n_trained_tokens": [7], "truncated": [False],
                                     "runner_returncode": [0]}
            self.meta_info = {"global_steps": 3}
            self._v = value
        def __len__(self):
            return 1

    def _manager(expected, grade, idle=0.05):
        m = RM.LeanRewardManager.__new__(RM.LeanRewardManager)
        m.kwargs = {"idle_flush_seconds": idle}
        m._graded, m._waiting, m._flush_task, m._grading = 0, [], None, False
        m._expected_override = expected
        type(m)._expected = property(lambda self: self._expected_override)
        m._grade = grade
        m._step_dir = lambda data: Path(tempfile.mkdtemp())
        m._write_step_record = lambda *a, **k: None
        return m

    calls = []
    def grade_ok(rows, step_dir):
        calls.append(len(rows))
        return [{"outcome": "solved", "value": 0.1 * (i + 1), "complete": True} for i in range(len(rows))]

    async def full_batch():
        m = _manager(4, grade_ok)
        return await asyncio.gather(*[m.run_single(_Data(f"u{i}", i)) for i in range(4)])

    got = asyncio.run(full_batch())
    check("the whole step is graded in ONE pass", calls == [4], f"{calls}")
    check("every caller gets its own score",
          [round(g["reward_score"], 3) for g in got] == [0.1, 0.2, 0.3, 0.4],
          str([g["reward_score"] for g in got]))
    check("and its own extra info", all(g["reward_extra_info"]["outcome"] == "solved" for g in got))

    # A rollout that dies never reaches the reward loop, so the count never closes.
    calls.clear()
    async def short_batch():
        m = _manager(4, grade_ok)                      # expects 4, only 2 ever arrive
        return await asyncio.gather(*[m.run_single(_Data(f"u{i}", i)) for i in range(2)])

    got = asyncio.run(short_batch())
    check("an incomplete step still completes, via the idle flush", calls == [2], f"{calls}")
    check("and those callers are scored", len(got) == 2 and got[0]["reward_score"] == 0.1)

    # A step-level fault is not a batch of zeros.
    def grade_raises(rows, step_dir):
        raise RuntimeError("the Lean canary does not compile on this host")

    async def failing_batch():
        m = _manager(2, grade_raises)
        return await asyncio.gather(*[m.run_single(_Data(f"u{i}", i)) for i in range(2)],
                                    return_exceptions=True)

    got = asyncio.run(failing_batch())
    check("a grading fault reaches EVERY caller, not just one",
          len(got) == 2 and all(isinstance(g, RuntimeError) for g in got),
          str([type(g).__name__ for g in got]))


def test_reward_manager_loads_by_path() -> None:
    """verl loads this module BY PATH, so it must not contain a relative import.

    `reward.reward_manager.source=importlib` sends verl to `load_extern_object(module_path=...)`,
    which builds a spec from the file. The module then has no `__package__`, and every
    `from .config import ...` inside it raises `ImportError: attempted relative import with no
    known parent package` -- on every rollout, at reward time, hours into a reservation.

    The ordinary `import rlhevo.reward_manager` the rest of this file does CANNOT catch that,
    because it supplies the package the real loader does not. So this loads it the way verl
    does, and then touches the lazy properties, which is where the imports actually live.
    """
    print("\n=== reward_manager under verl's by-path loader ===")
    import importlib.util

    path = HERE.parent / "rlhevo" / "reward_manager.py"
    spec = importlib.util.spec_from_file_location("custom_reward_manager", path)
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
        loaded, err = True, ""
    except Exception as e:                                       # noqa: BLE001
        loaded, err = False, f"{type(e).__name__}: {e}"
    check("the module imports with no package context", loaded, err)

    if not loaded:
        return
    m = mod.LeanRewardManager(tokenizer=None)
    # The relative imports were INSIDE the lazy properties, so importing the module was never
    # enough to prove they resolve. Reach them, and accept only the failure that means "the
    # import worked but there is no config here".
    import os as _os
    old = _os.environ.get("RLHEVO_CONFIG")
    _os.environ["RLHEVO_CONFIG"] = str(HERE.parent / "config.yaml")
    try:
        m.cfg
        ok, why = True, ""
    except ImportError as e:
        ok, why = False, f"ImportError: {e}"
    except Exception as e:                                       # noqa: BLE001
        ok, why = True, f"(non-import failure, fine here: {type(e).__name__})"
    finally:
        if old is None:
            _os.environ.pop("RLHEVO_CONFIG", None)
        else:
            _os.environ["RLHEVO_CONFIG"] = old
    check("and its lazy config import resolves", ok, why)


def test_workspace_root_prefers_the_environment() -> None:
    """On a compute node `AGENT_WS_ROOT` is the only thing that knows where to write.

    `cfg.paths.workspace_root` is the VM's path. The RL phase runs on a cluster node where it
    does not exist and `/home/USER` is READ-ONLY, so `cluster.rl_env` exports a node-local
    `AGENT_WS_ROOT`. `rollout.py` assigned over it, and every rollout of job 954946 died with
    `OSError: [Errno 30] Read-only file system`.
    """
    print("\n=== AGENT_WS_ROOT precedence ===")
    import os as _os

    def resolve(env_has: str | None, cluster_env: dict) -> str:
        """The three lines from `rollout.py` that decide it, in order."""
        env = dict(_os.environ)
        env.pop("AGENT_WS_ROOT", None)
        if env_has is not None:
            env["AGENT_WS_ROOT"] = env_has
        env.update(cluster_env)
        env.setdefault("AGENT_WS_ROOT", "/home/USER/rlhevo_ws")   # the VM config fallback
        return env["AGENT_WS_ROOT"]

    check("the cluster's node-local root survives",
          resolve("/tmp/rlhevo_ws", {}) == "/tmp/rlhevo_ws")
    check("the evolution phase still falls back to the config",
          resolve(None, {}) == "/home/USER/rlhevo_ws")
    check("an explicit cluster_env entry still wins",
          resolve("/tmp/rlhevo_ws", {"AGENT_WS_ROOT": "/scratch/ws"}) == "/scratch/ws")

    # And the real source must not contain the assignment that caused it.
    src = (HERE.parent / "rlhevo" / "rollout.py").read_text()
    check("rollout.py no longer assigns over it",
          'env["AGENT_WS_ROOT"] = str(cfg.paths.workspace_root)' not in src)


def test_reanchor_hevo_config() -> None:
    """`hevo_config.yaml` is written on the VM; it has to mean something on a compute node.

    Every path in it is a VM path -- repo, run root, Mathlib, elan, workspace, split pool --
    and on a cluster node `/home/USER` is read-only when it is mounted at all. The reward
    manager loads this file on EVERY rollout just to read the rung table, so a stale path in
    it fails the whole step. Job 954976:

        HevoError: `task_set.uuid_pool` /home/USER/.../harness_dev.uuids.txt does not exist
    """
    print("\n=== cluster/reanchor_hevo_config.py ===")
    import subprocess as _sp
    import os as _os
    import yaml as _yaml

    script = HERE.parent / "cluster" / "reanchor_hevo_config.py"
    with tempfile.TemporaryDirectory() as td:
        node = Path(td)
        run_dir = node / "run" / "epoch_00" / "rl"
        run_dir.mkdir(parents=True)
        pkg = node / "repo" / "rlhevo_training" / "RL_hevo_interleaved"
        pkg.mkdir(parents=True)
        (run_dir / "harness_dev.uuids.txt").write_text("u1\n")     # staged beside the config

        (run_dir / "hevo_config.yaml").write_text(_yaml.safe_dump({
            "env": {"AGENT_WS_ROOT": "/home/USER/rlhevo_ws",
                    "AGENT_ELAN": "/home/USER/.elan"},
            "paths": {
                "seed_harness": "/home/USER/AIProver_code/rlhevo_training/h/best.py",
                "runner": "/home/USER/AIProver_code/harness_runner/runner.py",
                "dataset_dir": "/home/USER/AIProver_code/data/locobench/train",
                "memory_root": "/home/USER/rlhevo_run/epoch_00/hevo",
                "gold_root": "/home/USER/rlhevo_run/epoch_00/hevo.gold",
                "host_elan": "/home/USER/.elan",
            },
            "rollout": {"workspace_root": "/home/USER/rlhevo_ws"},
            "task_set": {"uuid_pool": "/home/USER/rlhevo_run/splits/harness_dev.uuids.txt"},
        }, sort_keys=False))

        env = dict(_os.environ)
        env.update({"RLHEVO_VM_REPO": "/home/USER/AIProver_code",
                    "RLHEVO_VM_RUN_ROOT": "/home/USER/rlhevo_run",
                    "AGENT_WS_ROOT": "/tmp/rlhevo_ws",
                    "AGENT_ELAN_HOST": "/home/PROJECT/USER/.elan",
                    "AGENT_ELAN": "/home/PROJECT/USER/.elan"})
        r = _sp.run([sys.executable, str(script), str(run_dir), str(pkg)],
                    capture_output=True, text=True, env=env)
        check("the rewrite succeeds", r.returncode == 0,
              (r.stderr or r.stdout).strip()[:200])
        if r.returncode != 0:
            return

        got = _yaml.safe_load((run_dir / "hevo_config.yaml").read_text())
        pth, ts = got["paths"], got["task_set"]
        check("repo paths follow the staged package",
              pth["runner"] == str(node / "repo" / "harness_runner" / "runner.py"),
              pth["runner"])
        check("run paths follow this node's run root",
              pth["memory_root"] == str(run_dir.parent / "hevo"), pth["memory_root"])
        check("the workspace root comes from the environment",
              got["rollout"]["workspace_root"] == "/tmp/rlhevo_ws",
              str(got.get("rollout")))
        # hevo's validator REJECTS an unknown key in `paths` rather than ignoring it, so a
        # rewrite that puts a key in the wrong section fails every rollout (job 954997).
        check("and is NOT smuggled into `paths`", "workspace_root" not in pth,
              str(sorted(pth)))
        check("elan comes from this cluster's env",
              pth["host_elan"] == "/home/PROJECT/USER/.elan", pth["host_elan"])
        check("the env block is refreshed too",
              got["env"]["AGENT_WS_ROOT"] == "/tmp/rlhevo_ws", str(got["env"]))
        check("the split pool points at the staged copy",
              ts["uuid_pool"] == str(run_dir / "harness_dev.uuids.txt"), ts["uuid_pool"])
        check("and nothing is left VM-rooted",
              not [v for v in {**pth, **ts}.values()
                   if isinstance(v, str) and v.startswith("/home/USER/rlhevo_run")])

        # Missing roots must FAIL, not quietly leave VM paths in place.
        env2 = {k: v for k, v in env.items() if k != "RLHEVO_VM_RUN_ROOT"}
        r2 = _sp.run([sys.executable, str(script), str(run_dir), str(pkg)],
                     capture_output=True, text=True, env=env2)
        check("a missing VM root is refused, not ignored", r2.returncode != 0)


def test_failed_rollout_is_representable() -> None:
    """A rollout that produced nothing must not kill the STEP.

    verl puts the reward on the last response position (`agent_loop.py:146`):

        rm_scores = torch.zeros_like(output["response_mask"]); rm_scores[-1] = reward_score

    A zero-length mask makes that `IndexError: index -1 is out of bounds for dimension 0 with
    size 0`, which fails the whole batch and then trips the sampler:
    `Sync replay buffer selected terminal groups with no materializable trajectories`. Job
    955003. In production ANY rollout whose container dies would do it.

    The fix must keep BOTH properties: representable to verl, and contributing no gradient.
    """
    print("\n=== a failed rollout still has a place in the batch ===")
    from rlhevo import agent_loop as AL

    out = AL._empty_output()
    check("it has a response position at all", len(out.response_mask) >= 1,
          f"len={len(out.response_mask)}")
    check("which is what verl indexes", bool(out.response_mask))
    check("but it trains on nothing", out.n_trained_tokens == 0,
          str(out.n_trained_tokens))
    check("ids and mask stay aligned", len(out.response_ids) == len(out.response_mask))
    # `engine_workers.py:706` asserts prompt_len > 0 while computing sequence offsets, and
    # that failure takes down the whole `update_actor` call, not just this sample (job 955402).
    check("the prompt is non-empty too", len(out.prompt_ids) >= 1, str(out.prompt_ids))
    check("logprobs stay aligned", len(out.response_logprobs) == len(out.response_mask))
    check("and it is marked as a non-call", out.n_generations == 0 and bool(out.truncated),
          str(out.truncated))

    # The exact operation that crashed, on the exact object.
    scores = [0.0] * len(out.response_mask)
    try:
        scores[-1] = 0.25
        placed, err = True, ""
    except IndexError as e:
        placed, err = False, str(e)
    check("verl's `rm_scores[-1] = reward` now succeeds", placed, err)

    # THE CALL SIGNATURE MUST MATCH THE CALL SITE.
    #     `_to_output` builds `extra_fields`, which includes the policy-version tags -- and
    #     those need `kwargs` from `run()`. When the parameter was missing, every rollout that
    #     reached this point died with `NameError: name 'kwargs' is not defined` (job 956243),
    #     after the model had already generated four turns and made two tool calls.
    import inspect as _inspect
    sig = _inspect.signature(AL.AgentLoop._to_output if hasattr(AL, "AgentLoop")
                             else [v for k, v in vars(AL).items()
                                   if k.endswith("AgentLoop")][0]._to_output)
    check("_to_output accepts kwargs", "kwargs" in sig.parameters, str(sig))

    # A prompt can be carried through when one exists, without changing the above.
    out2 = AL._empty_output([7, 8, 9])
    check("a known prompt is preserved", out2.prompt_ids == [7, 8, 9], str(out2.prompt_ids))
    check("and it still trains on nothing", out2.n_trained_tokens == 0)

    # THE BATCH MUST BE UNIFORM. `use_rollout_log_probs` makes verl read `rollout_log_probs`
    # for every sample, so one rollout returning None breaks the whole step -- job 955028,
    # where 3 of 8 made no model call:
    #     KeyError: 'key "rollout_log_probs" not found in TensorDict'
    # This mirrors the branch in `_to_output` that decides what that field carries.
    def logprobs_for(out):
        lp = out.response_logprobs if out.logprobs_are_real else None
        if lp is None and out.n_generations == 0:
            lp = [0.0] * len(out.response_mask)
        return lp

    lp = logprobs_for(out)
    check("a no-call rollout still carries a logprob per token",
          lp is not None and len(lp) == len(out.response_mask), str(lp))

    # ...but a rollout that DID call the model and came back without them must still fail
    # loudly, rather than train against a zero vector.
    from rlhevo.tokens import TraceOutput
    real_but_missing = TraceOutput(prompt_ids=[1], response_ids=[5, 6], response_mask=[1, 1],
                                   response_logprobs=[0.0, 0.0], n_generations=3,
                                   logprobs_are_real=False)
    check("a real rollout with no logprobs is NOT papered over",
          logprobs_for(real_but_missing) is None)


def test_extra_fields_from_both_layouts() -> None:
    """The reward manager must find `extra_fields` however verl hands them over.

    The batch hook gets them FLATTENED into one object column per key. The per-sample hook
    does not -- `agent_loop.py:1010` nests the whole dict under a single `tool_extra_fields`
    column. Reading only the flat layout is silent and catastrophic: every field comes back
    None, so there is no `results_file`, so no rollout has a graded record, so all of them
    score `no_answer` and the step reports mean_reward 0.0 with `groups_with_gradient: 0`.
    Nothing raises. `uuid` survives via verl's `kwargs`, which is what made job 955098 look
    like a model that would not generate rather than a column that was dropped.
    """
    print("\n=== reward manager reads both batch layouts ===")
    from rlhevo import reward_manager as RM

    class _D:
        def __init__(self, ntb, n=2):
            self.non_tensor_batch = ntb
            self._n = n
        def __len__(self):
            return self._n

    fields = [{"uuid": "u1", "results_file": "/r/1.jsonl", "n_generations": 4,
               "runner_returncode": 0, "workspace": "/ws/1"},
              {"uuid": "u2", "results_file": "/r/2.jsonl", "n_generations": 7,
               "runner_returncode": 0, "workspace": "/ws/2"}]

    # per-sample layout: nested, with only `uuid` also present flat (as verl does)
    nested = RM._extra(_D({"tool_extra_fields": fields, "uuid": ["u1", "u2"]}))
    check("nested extra_fields are unpacked",
          [r.get("results_file") for r in nested] == ["/r/1.jsonl", "/r/2.jsonl"],
          str([r.get("results_file") for r in nested]))
    check("and the numeric fields survive",
          [r.get("n_generations") for r in nested] == [4, 7])

    # batch layout: flat columns, no nesting
    flat = RM._extra(_D({k: [f[k] for f in fields] for k in fields[0]}))
    check("flat columns still work",
          [r.get("results_file") for r in flat] == ["/r/1.jsonl", "/r/2.jsonl"])

    # both present: the flat column is authoritative where it has a value
    both = RM._extra(_D({"tool_extra_fields": fields,
                         "uuid": ["u1", "u2"],
                         "results_file": ["/flat/1.jsonl", None]}))
    check("a real flat value wins",
          both[0]["results_file"] == "/flat/1.jsonl", both[0].get("results_file"))
    check("and a None flat value does not clobber the nested one",
          both[1]["results_file"] == "/r/2.jsonl", both[1].get("results_file"))


def test_weights_version_tags() -> None:
    """Every rollout must report which policy version generated it, and never None.

    verl reads it back with NO default (`trainer_base.py:1742`):
        np.array([tag["min_global_steps"] for tag in batch.tags], dtype=int)
    so a missing value is a TypeError -- raised in `_compute_metrics`, i.e. AFTER the optimizer
    has stepped and the checkpoint has been written. Job 955682 trained successfully and then
    threw the step away on this.
    """
    print("\n=== weights-version tags ===")
    from rlhevo import agent_loop as AL

    # No generation recorded (a rollout that never reached the model) -> the scheduling step.
    AL._WEIGHTS_VERSION.set({"min_global_steps": None, "max_global_steps": None})
    got = AL._weights_version_tags({"global_steps": 7})
    check("a no-call rollout is attributed to the scheduling step",
          got == {"min_global_steps": 7, "max_global_steps": 7}, str(got))

    # Several turns, all on the same weights -- the synchronous case.
    AL._WEIGHTS_VERSION.set({"min_global_steps": None, "max_global_steps": None})
    for _ in range(3):
        AL._note_weights_version({"global_steps": 4})
    got = AL._weights_version_tags({"global_steps": 9})
    check("turns on one policy version collapse to it",
          got == {"min_global_steps": 4, "max_global_steps": 4}, str(got))

    # A trajectory that spanned a weight update keeps both ends.
    AL._WEIGHTS_VERSION.set({"min_global_steps": None, "max_global_steps": None})
    AL._note_weights_version({"min_global_steps": 4, "max_global_steps": 4})
    AL._note_weights_version({"min_global_steps": 5, "max_global_steps": 5})
    got = AL._weights_version_tags({})
    check("a span across a sync keeps min and max",
          got == {"min_global_steps": 4, "max_global_steps": 5}, str(got))

    # Nothing set at all must still be an int, not None.
    got = AL._weights_version_tags({})
    check("the value is always an int", all(isinstance(v, int) for v in got.values()), str(got))


def test_shim_route_signature() -> None:
    """The chat route must take its payload from the BODY, not from a query parameter.

    `shim.py` uses `from __future__ import annotations`, so FastAPI resolves annotations as
    strings against the MODULE's globals. A `request: Request` parameter whose class is
    imported INSIDE `_app()` cannot be resolved there, and FastAPI's fallback is "query
    parameter" -- so every chat completion returned

        422 {"detail":[{"type":"missing","loc":["query","request"],"msg":"Field required"}]}

    before reaching `chat()`. The harness logged it as an opaque `LLM backend error`, the step
    recorded `no_model_call` for every rollout, and it was mistaken for a fixture that could
    not generate. The shim had never served one request in the RL phase (job 955682).

    FastAPI is not installed on this host, so the app cannot be built here. What CAN be
    checked, and what would have caught this, is the source: the handler must not annotate a
    parameter with a name that is only imported inside the function.
    """
    print("\n=== shim chat route signature ===")
    import ast as _ast

    src = (HERE.parent / "rlhevo" / "shim.py").read_text()
    tree = _ast.parse(src)

    # Names imported at MODULE scope are the only ones FastAPI can resolve.
    module_names = set()
    for node in tree.body:
        if isinstance(node, (_ast.Import, _ast.ImportFrom)):
            for al in node.names:
                module_names.add(al.asname or al.name.split(".")[0])
    module_names |= set(dir(__builtins__) if isinstance(__builtins__, dict) else dir(__builtins__))
    module_names |= {"dict", "list", "str", "int", "float", "bool"}

    chat = None
    for node in _ast.walk(tree):
        if isinstance(node, _ast.AsyncFunctionDef) and node.name == "_chat":
            chat = node
    check("the chat handler exists", chat is not None)
    if chat is None:
        return

    bad = []
    for arg in chat.args.args:
        if arg.annotation is None:
            continue
        ann = _ast.unparse(arg.annotation).split("[")[0].strip('"\'')
        if ann not in module_names:
            bad.append(f"{arg.arg}: {ann}")
    check("every annotation resolves at module scope", not bad,
          f"unresolvable: {bad}" if bad else "")

    # And it must actually take a body.
    names = [a.arg for a in chat.args.args]
    check("it takes a `body` parameter", "body" in names, str(names))
    check("and no `request` parameter", "request" not in names, str(names))


def test_prompt_budget_is_attributable() -> None:
    """An over-budget harness must fail the step, not be scored as a bad harness.

    `rl.prompt_length` bounds the HARNESS's system prompt plus its tool schemas -- and the
    harness is exactly what harness evolution mutates, so a child that adds a tool grows it.
    Measured at 15,774-15,793 tokens for the seed against a budget of 8192 (job 955706): every
    rollout would have failed `check_prompt_fits`, scored the bottom rung, and been recorded as
    a BAD HARNESS at full confidence. Evolution would then select against a candidate for a
    reason unrelated to its quality -- a corrupted fitness, which is worse than a lost step.
    """
    print("\n=== prompt budget is attributable to the harness ===")
    from rlhevo import reward_manager as RM

    def summarise(rows):
        m = RM.LeanRewardManager.__new__(RM.LeanRewardManager)
        m._graded = 5                      # past the step-1 liveness guard
        m._last_grading = None
        import tempfile as _tf
        d = Path(_tf.mkdtemp())
        scores = [{"outcome": "no_answer", "value": 0.0, "complete": False, "why": None}
                  for _ in rows]
        try:
            m._write_step_record(d, rows, scores)
        except RuntimeError as e:
            return None, str(e)
        return json.loads((d / "summary.json").read_text()), ""

    ok_rows = [{"uuid": "u1", "prompt_tokens": 15800, "prompt_over_budget": False},
               {"uuid": "u1", "prompt_tokens": 15790, "prompt_over_budget": False}]
    summ, err = summarise(ok_rows)
    check("a fitting harness records its prompt size", summ is not None, err[:120])
    if summ:
        check("and the maximum observed", summ["prompt_tokens_max"] == 15800,
              str(summ.get("prompt_tokens_max")))
        check("with nothing over budget", summ["prompt_over_budget"] == 0)

    bad_rows = [{"uuid": "u1", "prompt_tokens": 30000, "prompt_over_budget": True},
                {"uuid": "u1", "prompt_tokens": 15790, "prompt_over_budget": False}]
    summ, err = summarise(bad_rows)
    check("an over-budget harness FAILS the step", summ is None, "no error raised")
    check("and the error names the budget to raise",
          "rl.prompt_length" in err and "30000" in err, err[:160])
    check("and says a harness that does not fit is not one that does not work",
          "does not WORK" in err, err[-120:] if err else "")


def test_length_budget_is_derived() -> None:
    """One declared length, two derived -- so they cannot drift apart.

    There used to be three numbers for one degree of freedom, held consistent by an assertion,
    and `prompt_length: 8192` was a guess nobody had measured. The harness's prompt is ~15,800
    tokens (job 955706), so every rollout would have failed. The harness is also what evolution
    MUTATES, which makes a hand-set constant the wrong shape of answer.
    """
    print("\n=== length budget is derived from the window ===")
    from rlhevo.config import RL

    def budget(window, override=None):
        r = object.__new__(RL)
        object.__setattr__(r, "max_model_len", window)
        object.__setattr__(r, "prompt_length_override", override)
        return r.prompt_length, r.response_length

    pl, rl_ = budget(147456)
    check("the two halves exactly fill the window", pl + rl_ == 147456, f"{pl}+{rl_}")
    check("the prompt ceiling clears the measured harness by ~2x", pl >= 2 * 15800, str(pl))
    check("and the response keeps its floor", rl_ >= RL.RESPONSE_FLOOR, str(rl_))

    # A small window still yields a usable split rather than a negative one.
    pl, rl_ = budget(65536)
    check("a small window still fills exactly", pl + rl_ == 65536, f"{pl}+{rl_}")
    check("and still respects the response floor", rl_ >= RL.RESPONSE_FLOOR, str(rl_))

    # A big window scales the prompt ceiling rather than pinning it.
    pl_big, _ = budget(1_048_576)
    check("a larger window raises the ceiling", pl_big > 32768, str(pl_big))

    # An explicit override is still honoured, for the case the automatic answer is wrong.
    pl, rl_ = budget(147456, override=40000)
    check("an override wins", pl == 40000 and pl + rl_ == 147456, f"{pl}+{rl_}")

    # And config.yaml must not be hand-setting them any more.
    cfg = (HERE.parent / "config.yaml").read_text()
    import re as _re
    check("config.yaml declares no prompt_length",
          not _re.search(r"^\s*prompt_length\s*:", cfg, _re.M))
    check("config.yaml declares no response_length",
          not _re.search(r"^\s*response_length\s*:", cfg, _re.M))


def test_vllm_parser_name_is_validated_too() -> None:
    """The SAME name rule must be applied to vLLM's parser output, not only to our fallback.

    Measured on ClusterA job 956575. The model emitted Mistral's `[TOOL_CALLS]` marker and then a
    DIFFERENT tool-call dialect (`<invoke name=...><parameter ...></tool_calls>`), so vLLM's
    MistralToolParser -- which splits on the marker and does not require a JSON array after it
    -- returned one call whose `function.name` was the whole remaining blob. Recorded into the
    history, that name raised InvalidFunctionCallException on EVERY later turn and killed the
    episode (1 of 2 finished rollouts became an agent_error, 0 wrote Lean).

    `parse_fallback` had validated the name since job 956490. `parse` (the vLLM path, and the
    one production RL actually uses) did not -- so the guard was in the branch that was not
    running. This test pins the vLLM path specifically.
    """
    print("\n=== vllm parser name validation ===")
    from types import SimpleNamespace as NS

    from rlhevo import mistral_tools as MT

    class FakeVllm:
        """Returns exactly what vLLM's MistralToolParser returned on job 956575."""

        def __init__(self, name: str, content: str = "") -> None:
            self.name, self.content = name, content

        def extract_tool_calls(self, text, request=None):   # noqa: ANN001, ARG002
            return NS(content=self.content,
                      tool_calls=[NS(id="c0", function=NS(name=self.name, arguments="{}"))])

    raw = ('Let me look at the actual workspace file first.[TOOL_CALLS]read_file\n'
           '<invoke name="read_file">\n'
           '<parameter name="file_path">/tmp/rlhevo_ws/rlhevo_ws_1.txt</parameter>\n'
           '</tool_calls>\n')
    blob = 'tool_calls>\n<invoke name="read_file">\n<parameter name="file_path">/tmp/x</parameter>'

    bad = MT.parse(raw, vllm_parser=FakeVllm(blob))
    check("a rejectable vllm name yields NO tool call", bad.tool_calls == [],
          str(bad.tool_calls)[:80])
    check("it is recorded as a parse error", bool(bad.parse_error), str(bad.parse_error))
    check("the error names vllm as the source", "vllm" in (bad.parse_error or "").lower(),
          str(bad.parse_error))
    check("and the model's words survive as content", "workspace file" in (bad.content or ""),
          (bad.content or "")[:80])

    # The whole point is that the episode stays ENCODABLE: every recorded name must satisfy
    # mistral_common's rule, which is what the validator will check on each later turn.
    for m in (bad, MT.parse(raw, vllm_parser=FakeVllm("read_file", content="hi"))):
        for c in m.tool_calls:
            n = c["function"]["name"]
            check(f"recorded name {n!r} is encodable",
                  bool(MT._VALID_TOOL_NAME.fullmatch(n)), n)

    good = MT.parse('[TOOL_CALLS]x', vllm_parser=FakeVllm("read_file", content="reading"))
    check("a valid vllm name passes straight through",
          len(good.tool_calls) == 1
          and good.tool_calls[0]["function"]["name"] == "read_file"
          and not good.parse_error, str(good.parse_error))
    check("and its content is vllm's, not re-parsed", good.content == "reading", good.content)

    # A name that is empty, or None, must not slip past `fullmatch` either.
    for weird in ("", None, "tool_calls>", "a" * 65, "has space"):
        r = MT.parse(raw, vllm_parser=FakeVllm(weird))          # type: ignore[arg-type]
        check(f"vllm name {str(weird)[:12]!r} is refused", r.tool_calls == [],
              str(r.tool_calls)[:60])


def test_rollout_budget_matches_the_harness_clock() -> None:
    """The rollout cap must be checked against the harness's OWN deadlines, from its source.

    The cap is a hard kill; the harness plans against RESERVE_SOFT / FINALIZE_DEADLINE /
    COMPILE_TIMEOUT, which are defaults inside the harness FILE. The two are coupled and
    nothing checked it: config.yaml carried 2700 s while the seed harness needs
    FINALIZE 3700 + 2 x COMPILE 600 = 4900 s, and 2700 is below even the 2900 s soft notice.
    Every production rollout would have been killed while still exploring -- Work.lean on disk,
    no result.json, every reward reading as "wrote nothing". hevo_step0val/BUDGET_CHANGE.md
    records ~30% of runs lost exactly this way at that cap.

    The clock is parsed from the source rather than hardcoded because the harness is EVOLVED: a
    later generation may carry different reserves, and a copied number would silently describe
    a harness that no longer exists. If the names change, the check must FAIL, not skip.
    """
    print("\n=== rollout budget vs the harness clock ===")
    import tempfile
    from pathlib import Path
    from types import SimpleNamespace as NS

    import interleave as IL

    src = ('''
COMPILE_TIMEOUT = int(os.environ.get("AGENT_COMPILE_TIMEOUT", "600"))
RESERVE_SOFT_SECONDS = int(os.environ.get("AGENT_RESERVE_SOFT", "2900"))
RESERVE_HARD_SECONDS = int(os.environ.get("AGENT_RESERVE_HARD", "3700"))
FINALIZE_DEADLINE = int(os.environ.get("AGENT_FINALIZE_DEADLINE", "3700"))
''')
    with tempfile.TemporaryDirectory() as td:
        h = Path(td) / "best_harness.py"
        h.write_text(src)

        clock = IL._harness_clock(h, {})
        check("the source defaults are read", clock == {"AGENT_COMPILE_TIMEOUT": 600,
                                                        "AGENT_RESERVE_SOFT": 2900,
                                                        "AGENT_RESERVE_HARD": 3700,
                                                        "AGENT_FINALIZE_DEADLINE": 3700},
              str(clock))
        over = IL._harness_clock(h, {"AGENT_FINALIZE_DEADLINE": "900",
                                     "AGENT_COMPILE_TIMEOUT": "not a number"})
        check("an env override wins", over["AGENT_FINALIZE_DEADLINE"] == 900,
              str(over.get("AGENT_FINALIZE_DEADLINE")))
        check("a non-numeric override falls back to the source",
              over["AGENT_COMPILE_TIMEOUT"] == 600, str(over.get("AGENT_COMPILE_TIMEOUT")))

        def cfg_at(cap, env=None, seed=h):
            return NS(evolution=NS(overrides={"rollout": {"timeout": cap}}),
                      cluster_env=dict(env or {}), rl_cluster_env={}, harness_seed=seed)

        for cap in (1500, 2700, 4899):
            probs = IL._check_rollout_budget(cfg_at(cap))
            check(f"cap {cap}s is refused", bool(probs), str(probs)[:70])
            check(f"cap {cap}s says why in seconds",
                  any("4900" in x for x in probs), str(probs)[:70])
        for cap in (4900, 7200):
            check(f"cap {cap}s is accepted", IL._check_rollout_budget(cfg_at(cap)) == [],
                  str(IL._check_rollout_budget(cfg_at(cap)))[:70])

        # Below the soft notice is a DISTINCT failure: the harness is never even told to land.
        low = IL._check_rollout_budget(cfg_at(2000))
        check("below the soft notice is reported separately",
              any("RESERVE_SOFT" in x for x in low), str(low)[:70])

        # Lowering the harness's own deadlines is a legitimate way to fit a smaller cap.
        check("a shortened harness clock makes a small cap legal",
              IL._check_rollout_budget(cfg_at(1500, {"AGENT_FINALIZE_DEADLINE": "600",
                                                      "AGENT_COMPILE_TIMEOUT": "300",
                                                      "AGENT_RESERVE_SOFT": "400"})) == [])

        # A harness whose constants cannot be read must FAIL LOUDLY, never pass by default.
        blind = Path(td) / "renamed.py"
        blind.write_text("LANDING_BY = 3700\n")
        probs = IL._check_rollout_budget(cfg_at(7200, seed=blind))
        check("an unreadable harness clock fails the check", bool(probs), str(probs)[:70])
        check("and names what it could not read",
              any("AGENT_FINALIZE_DEADLINE" in x for x in probs), str(probs)[:90])

        check("a missing cap is refused",
              bool(IL._check_rollout_budget(
                  NS(evolution=NS(overrides={}), cluster_env={}, rl_cluster_env={},
                     harness_seed=h))))

    # And the REAL config must satisfy its REAL harness -- the bug this test exists for.
    from rlhevo.config import Config
    real = Config.load(str(Path(IL.__file__).resolve().parent / "config.yaml"))
    check("the shipped config.yaml passes against the shipped harness",
          IL._check_rollout_budget(real) == [], str(IL._check_rollout_budget(real))[:150])


def test_workspace_path_matches_the_runner() -> None:
    """The grader must look where `runner.prepare` actually wrote, or every reward is 0.0.

    `runner.prepare` writes `WS_ROOT/<tag>/f"rollout{rollout}"/<uuid>` (runner.py:98; the same
    spelling at runner.py:575 and in hevo's `regrade.workspace_path`). `agent_loop._workspace`
    was the one divergent copy and produced `<tag>/1/<uuid>`.

    Measured cost of that one token, step_0001 of the ClusterA run: 16 of 16 rollouts came back
    `host_graded: false`, "workspace does not exist", every outcome `no_answer`, every reward
    exactly 0.0 -- while the trajectories were real (90 turns, 1014-1570 s, 3.2 MB of records).
    Identical rewards mean zero within-group std, so GRPO's advantages were all zero and the
    adapter trained on nothing while reporting a plausible "mean reward 0.0".

    Asserted against hevo's own `workspace_path` rather than a string repeated here, because a
    repeated string is exactly how the two drifted apart in the first place.
    """
    print("\n=== workspace path vs the runner ===")
    import os
    from pathlib import Path
    from types import SimpleNamespace as NS

    from rlhevo import agent_loop as AL

    cfg = NS(paths=NS(workspace_root="/ws"))
    old = os.environ.pop("AGENT_WS_ROOT", None)
    try:
        got = AL._workspace(cfg, "tag123", "uuid456")
        check("the rollout component is 'rollout1', not '1'",
              got == Path("/ws/tag123/rollout1/uuid456"), str(got))
        check("no bare '1' component survives", "1" not in [p for p in got.parts], str(got.parts))

        # The authority, imported rather than restated.
        try:
            from hevo.regrade import workspace_path
        except Exception:                                       # noqa: BLE001
            sys.path.insert(0, str(Path(AL.__file__).resolve().parents[2]
                                   / "harness_evolution"))
            from hevo.regrade import workspace_path
        check("it agrees with hevo's workspace_path",
              got == workspace_path(Path("/ws"), "tag123", 1, "uuid456"),
              f"{got} != {workspace_path(Path('/ws'), 'tag123', 1, 'uuid456')}")

        os.environ["AGENT_WS_ROOT"] = "/scratch/ws"
        check("AGENT_WS_ROOT still wins over the config root",
              AL._workspace(cfg, "t", "u") == Path("/scratch/ws/t/rollout1/u"),
              str(AL._workspace(cfg, "t", "u")))
    finally:
        os.environ.pop("AGENT_WS_ROOT", None)
        if old is not None:
            os.environ["AGENT_WS_ROOT"] = old


def test_idle_flush_follows_the_rollout_cap() -> None:
    """The barrier's idle window must exceed the spread between two REAL arrivals.

    It was a flat 600 s while the rollout cap was 2700. At a 7200 s cap two legitimate arrivals
    can be 7200 s apart, so 600 s fires the barrier EARLY -- and `_grade` writes `gold.jsonl`,
    putting the answer key on disk beside agent containers that are still running, uncontained,
    with `bash`. A policy that reads it is rewarded for reading it. Firing early also reopens
    `scores.jsonl` in mode "w" for the same step, so the second flush overwrites the first.

    Deriving it from the cap is the same lesson as the rollout budget: a constant coupled to
    another constant goes stale silently.
    """
    print("\n=== idle flush vs the rollout cap ===")
    from types import SimpleNamespace as NS

    from rlhevo import reward_manager as RM

    def window(cap=None, explicit=None, with_cfg=True):
        # A plain namespace, not a real manager: `cfg` is a read-only property on the class, and
        # the getter only ever touches `kwargs` and `cfg`.
        m = NS(kwargs={} if explicit is None else {"idle_flush_seconds": explicit})
        if with_cfg:
            m.cfg = NS(evolution=NS(overrides={"rollout": {"timeout": cap}} if cap else {}))
        return RM.LeanRewardManager._idle_flush_seconds.fget(m)

    check("it tracks a 7200 s cap", window(cap=7200) == 9000.0, str(window(cap=7200)))
    check("and a 2700 s cap", window(cap=2700) == 4500.0, str(window(cap=2700)))
    check("it always exceeds the cap itself", window(cap=7200) > 7200)
    check("an explicit window still wins", window(cap=7200, explicit=0.05) == 0.05)
    # Evaluated inside an ensure_future task, so a missing attribute must not raise: that kills
    # the task, the flush never fires, and the barrier hangs forever instead of failing.
    check("a manager with no cfg does not raise", window(with_cfg=False) == 9000.0,
          str(window(with_cfg=False)))


def test_shortwork_gives_the_agent_a_typable_path() -> None:
    """Without a container the agent is told its ~125-char workspace path, and cannot type it.

    `runner.py` binds `{ws}:/work` so a containerised agent reads `/work/problem.txt`. Under
    `rollout.local_execution` there is no mount and `apptainer-local` sets AGENT_WORK to the host
    path instead, which the harness then correctly states in its prompt. Measured over 24
    rollouts of job 957679: 422 of 815 tool calls failed, the model invented `/scratchpad/`, ran
    `find / -name problem.txt` into the 300 s timeout, mistyped the hex tag, and 23 of 24 wrote
    no answer -- while reasoning about the mathematics perfectly well whenever it did find the
    file. Shortening the tag 149 -> 125 chars did not help; the shape is the problem.

    The wrapper repoints the `/work` bind at a short node-local symlink, so the harness states a
    path the model can reproduce and every byte still lands in the real workspace the reward
    manager grades.
    """
    print("\n=== shortwork /work path ===")
    import tempfile
    from pathlib import Path

    from rlhevo import apptainer_shortwork as SW

    old_root = SW.SHORT_ROOT
    with tempfile.TemporaryDirectory() as td:
        SW.SHORT_ROOT = Path(td) / "rlw"
        try:
            ws = Path(td) / ("scratch/PROJECT/USER/w/rlhevo_e00_e00_rl_1663609d_310da480_661ba3d7"
                             "_d7668385c1/rollout1/dataset_mathlib_ModelTheory_000263")
            ws.mkdir(parents=True)
            (ws / "problem.txt").write_text("theorem t : 1 = 1 := rfl")
            argv = ["exec", "--bind", "/host/mathlib:/mathlib:ro", "--bind", f"{ws}:/work:rw",
                    "--pwd", "/work", "img.sif", "bash", "-c", "true"]
            out = SW.rewrite(list(argv))
            i = [n for n, a in enumerate(out) if a == "--bind" and out[n + 1].split(":")[1:2] == ["/work"]][0]
            short = out[i + 1].split(":")[0]

            check("the /work bind is shortened", len(short) < len(str(ws)) // 2,
                  f"{len(short)} vs {len(str(ws))}")
            check("it still resolves to the same directory", Path(short).resolve() == ws.resolve())
            check("the agent can read problem.txt through it",
                  (Path(short) / "problem.txt").read_text().startswith("theorem"))
            # The whole point: the grader reads the REAL workspace, so a write through the short
            # path has to land there, not beside it.
            (Path(short) / "proj").mkdir()
            (Path(short) / "proj" / "Work.lean").write_text("theorem x : 1 = 1 := rfl")
            check("a write through the link lands in the real workspace",
                  (ws / "proj" / "Work.lean").is_file())
            check("the rw mode is preserved", out[i + 1].endswith(":rw"), out[i + 1])
            check("other binds are untouched", out[2] == "/host/mathlib:/mathlib:ro", out[2])
            check("re-running reuses the same link, it does not accumulate",
                  SW.rewrite(list(argv))[i + 1] == out[i + 1])
            check("a bind whose host side is missing is left alone",
                  SW.rewrite(["exec", "--bind", "/nope/missing:/work:rw"])[2]
                  == "/nope/missing:/work:rw")
            # Never silently drop the mount: a link we cannot create must fall back to the long
            # path, which merely reads badly, rather than to no /work at all.
            SW.SHORT_ROOT = Path("/proc/nonexistent/rlw")
            check("an unmakeable link falls back to the long path",
                  SW.rewrite(list(argv))[i + 1] == f"{ws}:/work:rw")

            # The namespace path cannot be exercised here -- `unshare --user` is blocked on the VM
            # (/proc/self/uid_map: Operation not permitted) and works on a gh node, verified by
            # probe 958203: PWD and PWD_PHYSICAL both `/tmp/w`, writes reaching the real workspace,
            # and a child shell inheriting the mount. What MUST hold everywhere is that a failed
            # mount degrades instead of losing the bind, because a rollout with no /work is a
            # rollout that cannot even read its problem.
            before = ["exec", "--bind", f"{ws}:/work:rw", "--pwd", "/work", "img.sif"]
            after = SW.bind_short(list(before))
            check("a failed bind mount leaves the /work bind intact",
                  after[2].split(":")[0] in (str(ws), str(SW.MOUNTPOINT)), after[2])
            check("and never drops the mount entirely", "/work" in after[2], after[2])
            check("a bind-less argv is returned unchanged",
                  SW.bind_short(["exec", "img.sif", "true"]) == ["exec", "img.sif", "true"])
        finally:
            SW.SHORT_ROOT = old_root


def test_assistant_turn_is_always_encodable() -> None:
    """An assistant turn with neither content nor tool calls cannot be encoded, ever again.

    `encode_assistant_message` raises `TokenizerException: Invalid assistant message:
    role='assistant' content=''`, and because mistral_common validates the WHOLE conversation
    on every render, the turn poisons the episode: every later render raises too. Measured, job
    958394 -- after 5 hours and 256 rollouts, 118 of which wrote Lean and 2 of which compiled,
    the agent-loop worker died on this and took the Ray actor with it.

    Two defences, both tested here: the message is never BUILT empty, and an encode failure of
    any kind cuts the trace rather than escaping as a 500 the harness will retry forever.
    """
    print("\n=== assistant turns stay encodable ===")
    from rlhevo import mistral_tools as MT

    empty = MT.ParsedMessage(content="", tool_calls=[], raw="")
    msg = empty.to_openai()
    check("a wholly empty turn still has content", bool(msg.get("content")), str(msg))
    check("and it is not the empty string", msg.get("content") != "", repr(msg.get("content")))

    # The model DID say something unparseable -- show the agent that, not a placeholder.
    raw = MT.ParsedMessage(content="", tool_calls=[], raw="[TOOL_CALLS]")
    check("the raw generation is preferred over a marker",
          raw.to_openai()["content"] == "[TOOL_CALLS]", str(raw.to_openai()))

    # A turn that only calls tools is legitimately content-free and must stay that way.
    tc = MT.ParsedMessage(content="", raw="", tool_calls=[
        {"id": "abcdefghi", "type": "function",
         "function": {"name": "read_file", "arguments": "{}"}}])
    check("a tool-only turn keeps content None", tc.to_openai()["content"] is None,
          str(tc.to_openai()))
    check("and keeps its tool call", len(tc.to_openai()["tool_calls"]) == 1)

    # Containment: any encode error cuts, exactly as a rewritten history does.
    import inspect

    from rlhevo import shim as SH
    src = inspect.getsource(SH.Shim._prompt_ids)
    check("the shim catches encode failures, not just NotAppendOnly",
          "except Exception" in src, src[-200:])
    check("and cuts the trace rather than raising",
          "unencodable history" in src)


def test_assistant_prefill_is_continued() -> None:
    """A conversation ending in an assistant turn must render as a CONTINUATION.

    Mistral validates message structure on every render and refuses a trailing assistant turn:

        InvalidMessageStructureException: Expected last role User or Tool (or Assistant with
        prefix or continue_final_message set to True) for serving but got assistant

    That is correct for a conversation being SERVED, but these renders are token accounting over
    a conversation that already happened -- and every prefix of a multi-turn agent trajectory
    ends with an assistant turn.

    The exception names two mechanisms and only ONE survives the trip. Setting `prefix: True` on
    the message does not: `tokenization_mistral_common` rebuilds each dict into a mistral_common
    object and drops unrecognised keys, so the flag never reaches the validator -- confirmed in
    job 956278, where the marking was in place, this builder was in use, and `prefix` appeared
    nowhere in the log as a message field. `continue_final_message` is a template argument and
    passes through untouched.
    """
    print("\n=== assistant continuation ===")
    src = (HERE.parent / "rlhevo" / "mistral_token_builder.py").read_text()

    check("_render_tokens is overridden (the one choke point every render uses)",
          "def _render_tokens(" in src)
    check("it sets continue_final_message for a trailing assistant turn",
          'kw["continue_final_message"] = True' in src)
    check("and suppresses add_generation_prompt when continuing",
          "add_generation_prompt=False if continuing else add_generation_prompt" in src)
    check("the message-field approach is gone, so there is one mechanism not two",
          "_mark_trailing_assistant" not in src)
    check("and the shim no longer marks messages either",
          "_mark_assistant_prefix" not in (HERE.parent / "rlhevo" / "shim.py").read_text())

    # The predicate itself.
    def continuing(msgs):
        return bool(msgs) and (msgs[-1] or {}).get("role") == "assistant"

    check("a trailing assistant turn is a continuation",
          continuing([{"role": "user"}, {"role": "assistant"}]))
    for role in ("user", "tool"):
        check(f"a trailing {role} turn is not",
              not continuing([{"role": "assistant"}, {"role": role}]))
    check("an empty conversation is not", not continuing([]))


def test_quantization_override() -> None:
    """8-bit and 4-bit reach `from_pretrained` through the HF config, or not at all.

    verl has no quantization passthrough on the FSDP path, but `from_pretrained` reads
    `config.quantization_config` and verl applies `model.override_config` to that config. The
    override must land under the right key and name a real `quant_method`, or it is silently
    ignored and the run trains in bf16 while the config says otherwise.

    Note what this does NOT buy: bitsandbytes quantises on-device, and verl's FSDP path passes
    no `device_map`, so the whole model lands on one card and FSDP never shards it -- measured,
    jobs 955993 and 955994, CUDA OOM with 1.5 GiB free on a 95 GiB card. `none` is the default
    for that reason.
    """
    print("\n=== quantization override ===")
    from rlhevo import rl as RL

    class _P:
        def __init__(self, q): self.quantization = q
    class _C:
        def __init__(self, q): self.policy = _P(q)

    check("none produces no override", RL._quantization_override(_C("none")) == {})
    check("an empty value is also none", RL._quantization_override(_C("")) == {})

    o = RL._quantization_override(_C("8bit"))
    qc = o.get("quantization_config", {})
    check("8bit lands under quantization_config", bool(qc))
    check("8bit names bitsandbytes", qc.get("quant_method") == "bitsandbytes")
    check("8bit sets load_in_8bit", qc.get("load_in_8bit") is True)

    qc = RL._quantization_override(_C("4bit"))["quantization_config"]
    check("4bit uses nf4 with double quant",
          qc.get("bnb_4bit_quant_type") == "nf4" and qc.get("bnb_4bit_use_double_quant") is True)
    check("and computes in bf16", qc.get("bnb_4bit_compute_dtype") == "bfloat16")

    for name in ("8bit", "4bit"):
        skip = RL._quantization_override(_C(name))["quantization_config"]["llm_int8_skip_modules"]
        # The router picks WHICH experts fire, so noise there changes routing, not precision.
        check(f"{name} skips the router", "mlp.gate" in skip, str(skip))
        check(f"{name} skips lm_head (the fused kernel reads it directly)", "lm_head" in skip)
        check(f"{name} does NOT skip the experts (116B of 119B params)",
              not any("experts" in m for m in skip))

    try:
        RL._quantization_override(_C("fp13"))
        check("an unknown value is refused", False, "no error")
    except Exception as e:
        check("an unknown value is refused", "none/8bit/4bit" in str(e), str(e)[:80])


def test_sse_tool_calls_carry_index() -> None:
    """Every streamed tool_call delta must carry an `index`, or the harness discards the turn.

    In OpenAI's STREAMING schema a tool call arrives in fragments and `index` says which call a
    fragment belongs to. It is optional in a non-streaming response and REQUIRED in a chunk, and
    vibe enforces it: `AppServerTurnError: ... Tool call chunk missing index`. Job 956114 -- the
    first ClusterA run to reach real generation -- got FOUR turns out of the model and lost all of
    them to this.
    """
    print("\n=== SSE tool_call index ===")
    src = (HERE.parent / "rlhevo" / "shim.py").read_text()
    check("chat_sse builds a delta it can modify", 'delta = dict(choice["message"])' in src)
    check("and stamps an index on each tool call", '"index": tc.get("index", i)' in src)
    check("it no longer streams the message object directly",
          '"delta": choice["message"]' not in src)

    def stamp(msg):
        d = dict(msg)
        tc = d.get("tool_calls")
        if isinstance(tc, list):
            d["tool_calls"] = [{**c, "index": c.get("index", i)} for i, c in enumerate(tc)]
        return d

    out = stamp({"role": "assistant", "tool_calls": [{"id": "a"}, {"id": "b"}]})
    check("indices are positional", [c["index"] for c in out["tool_calls"]] == [0, 1])
    check("an existing index is preserved",
          stamp({"role": "assistant", "tool_calls": [{"id": "a", "index": 7}]})["tool_calls"][0]["index"] == 7)
    check("a message with no tool calls is untouched",
          stamp({"role": "assistant", "content": "hi"}) == {"role": "assistant", "content": "hi"})


def test_steps_jsonl_is_idempotent() -> None:
    """One line per (epoch, step), rebuilt rather than appended.

    `collect()` runs after EVERY reservation, and a 20-step phase normally spans several -- so a
    naive append would write each step again on every resume. Resume is the normal case here,
    not the exception, so the file is keyed by (epoch, step) and rewritten.
    """
    print("\n=== STEPS.jsonl ===")
    from rlhevo import rl as RL

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        class _Cfg:
            run_root = root
        cfg = _Cfg()

        def summary(step, reward, grad):
            d = root / "steps" / f"step_{step:04d}"
            d.mkdir(parents=True, exist_ok=True)
            (d / "summary.json").write_text(json.dumps({
                "rollouts": 256, "groups": 32, "groups_with_gradient": grad,
                "gradient_fraction": grad / 32, "mean_reward": reward,
                "histogram": {"solved": 10}, "truncated": 0, "no_model_call": 0,
                "mean_trained_tokens": 900.0, "prompt_tokens_max": 15800,
                "groups_degenerate": 0}))
            return d / "summary.json"

        first = [summary(1, 0.10, 12), summary(2, 0.20, 14)]
        RL._write_steps_jsonl(cfg, 0, first)
        lines = (root / "STEPS.jsonl").read_text().strip().splitlines()
        check("one line per step", len(lines) == 2, str(len(lines)))
        rows = [json.loads(x) for x in lines]
        check("in step order", [r["step"] for r in rows] == [1, 2], str([r["step"] for r in rows]))
        check("carries groups_with_gradient",
              [r["groups_with_gradient"] for r in rows] == [12, 14])

        # A resumed reservation re-reads the SAME summaries plus new ones.
        again = first + [summary(3, 0.30, 9)]
        RL._write_steps_jsonl(cfg, 0, again)
        lines = (root / "STEPS.jsonl").read_text().strip().splitlines()
        check("a resume does NOT duplicate earlier steps", len(lines) == 3, str(len(lines)))

        # A second epoch extends rather than replaces.
        RL._write_steps_jsonl(cfg, 1, first)
        rows = [json.loads(x) for x in (root / "STEPS.jsonl").read_text().strip().splitlines()]
        check("epochs are kept separate", len(rows) == 5, str(len(rows)))
        check("and ordered by (epoch, step)",
              [(r["epoch"], r["step"]) for r in rows] == [(0,1),(0,2),(0,3),(1,1),(1,2)],
              str([(r["epoch"], r["step"]) for r in rows]))

        # A reservation killed mid-write leaves a truncated line; it must not be fatal.
        with (root / "STEPS.jsonl").open("a") as fh:
            fh.write('{"epoch": 1, "step": 3, "mean_rew')
        RL._write_steps_jsonl(cfg, 1, first)
        check("a truncated line is skipped, not fatal",
              len((root / "STEPS.jsonl").read_text().strip().splitlines()) == 5)


def test_progress_jsonl_written_per_step() -> None:
    """A line lands the moment a step is graded, not when the reservation ends.

    `STEPS.jsonl` is projected by `collect()`, which runs at reservation boundaries -- so across
    a 20-step phase spanning up to four 48-hour jobs it is stale for hours. This one is appended
    by the reward manager on the cluster as each step is scored, so a run can be watched.

    It is NOT what resume uses: that is verl's `checkpoints/global_step_N` plus
    `latest_checkpointed_iteration.txt`, written every step because `save_freq: 1`. A run that
    dies at step 13 resumes at 13 whether or not this file exists.
    """
    print("\n=== progress.jsonl (per step, live) ===")
    from rlhevo import reward_manager as RM

    with tempfile.TemporaryDirectory() as td:
        run = Path(td) / "rl"
        step = run / "steps" / "step_0007"
        step.mkdir(parents=True)
        summary = {"rollouts": 256, "groups": 32, "groups_with_gradient": 11,
                   "gradient_fraction": 0.34, "mean_reward": 0.42,
                   "histogram": {"solved": 9}, "truncated": 1, "no_model_call": 0,
                   "mean_trained_tokens": 812.5, "prompt_tokens_max": 15800,
                   "groups_degenerate": 0}
        RM._append_progress(step, summary)

        out = run / "progress.jsonl"
        check("it lands beside checkpoints/, in the phase run dir", out.is_file(), str(out))
        row = json.loads(out.read_text().strip())
        check("the step number comes from the directory", row["step"] == 7, str(row.get("step")))
        check("it carries groups_with_gradient", row["groups_with_gradient"] == 11)
        check("and mean_reward", abs(row["mean_reward"] - 0.42) < 1e-9)
        check("and a timestamp", bool(row.get("at")), str(row.get("at")))

        # A re-run step APPENDS -- that a step ran twice is information, not noise.
        RM._append_progress(step, summary)
        check("a re-graded step appends rather than overwriting",
              len(out.read_text().strip().splitlines()) == 2)

        # A logging failure must never lose a step that trained.
        bad = Path(td) / "gone" / "steps" / "step_0001"
        try:
            RM._append_progress(bad, summary)
            check("an unwritable path is survivable", True)
        except Exception as e:
            check("an unwritable path is survivable", False, f"{type(e).__name__}: {e}")


def test_malformed_tool_name_is_content() -> None:
    """A tool name mistral_common would reject must become CONTENT, not a recorded call.

    A malformed generation can yield JSON that parses with a nonsense name -- job 956490 saw
    `Function name was file_contains.md "/tmp/tmp9lujz6yq/problem.txt"}`, the name having
    absorbed part of the arguments. Recorded verbatim it is re-encoded on EVERY later turn, and
    the validator refuses it (`must be a-z, A-Z, 0-9, _ or -`), so one bad generation makes the
    whole trajectory unencodable. Validating at parse time keeps the damage to one turn.
    """
    print("\n=== malformed tool name ===")
    from rlhevo import mistral_tools as MT

    ok = MT.parse('[TOOL_CALLS][{"name": "read_file", "arguments": {"path": "/tmp/x"}}]')
    check("a valid call still parses", len(ok.tool_calls) == 1 and not ok.parse_error,
          str(ok.parse_error))
    check("and keeps its name", ok.tool_calls[0]["function"]["name"] == "read_file")

    bad = MT.parse('[TOOL_CALLS][{"name": "file_contains.md \\"/tmp/p.txt\\"}", '
                   '"arguments": {}}]')
    check("a rejectable name yields NO tool call", bad.tool_calls == [], str(bad.tool_calls))
    check("it is recorded as a parse error", bool(bad.parse_error), str(bad.parse_error))
    check("and the text survives as content", "file_contains" in (bad.content or ""),
          (bad.content or "")[:60])

    for name in ("has space", "dot.name", "brace}", "x" * 65):
        r = MT.parse('[TOOL_CALLS][{"name": "%s", "arguments": {}}]' % name)
        check(f"{name[:12]!r} is refused", r.tool_calls == [], str(r.tool_calls))
    for name in ("read_file", "lean-goal", "m_lean_goal", "a1_b2"):
        r = MT.parse('[TOOL_CALLS][{"name": "%s", "arguments": {}}]' % name)
        check(f"{name!r} is accepted", len(r.tool_calls) == 1, str(r.parse_error))


def test_probe_stub_shapes() -> None:
    """The actor-step probe must present the shapes the real step presents.

    A probe that shrinks the sequence passes for the wrong reason: the open question is
    whether the MoE backward fits in 96 GB alongside vLLM's reservation, and that is decided
    by sequence length and by how much of the response is masked IN. Job 958695 measured
    prompt_tokens_max 15,303, median context 30,556 and mean_trained_tokens 4,228; the worst
    case is verl's own cap, max_prompt_length + max_response_length = 147,456.
    """
    print("\n=== probe stubs: shapes ===")
    import os
    from rlhevo import probe_stubs as PS

    for k in (PS.ENV_WORST_CASE, PS.ENV_PROMPT_LEN, PS.ENV_RESPONSE_LEN,
              PS.ENV_TURNS, PS.ENV_TRAINED_FRAC):
        os.environ.pop(k, None)

    p, r, t = PS.shapes()
    d = PS.synthetic_rollout("u1", 131072)
    total = len(d["prompt_ids"]) + len(d["response_ids"])
    trained = sum(d["response_mask"])
    check("prompt is the measured max", len(d["prompt_ids"]) == 15303, str(len(d["prompt_ids"])))
    check("response is EXACTLY response_len", len(d["response_ids"]) == r, f"{len(d['response_ids'])} vs {r}")
    check("ids and mask are the same length", len(d["response_ids"]) == len(d["response_mask"]))
    check("total is near the measured median context", 29000 <= total <= 34000, str(total))
    check("trained tokens near mean_trained_tokens 4228", 3800 <= trained <= 4600, str(trained))
    check("turns match the measured median", d["num_turns"] == 43, str(d["num_turns"]))
    check("ids are inside the vocab", all(0 < v < 131072 for v in d["response_ids"][:2000]))

    # SAME uuid, same ids: a probe whose shapes wander cannot be compared across reservations.
    check("deterministic per uuid",
          PS.synthetic_rollout("u1", 131072)["response_ids"] == d["response_ids"])
    check("varies across uuids",
          PS.synthetic_rollout("u2", 131072)["response_ids"] != d["response_ids"])

    # WORST CASE MUST LAND ON THE CAP, NOT PAST IT. An earlier draft made the observation
    # share a multiple of the reply share, which overshot 147,456 by 3.3x -- verl would have
    # rejected or truncated the batch and the probe would have failed for its own reason.
    os.environ[PS.ENV_WORST_CASE] = "1"
    try:
        w = PS.synthetic_rollout("u1", 131072)
        wt = len(w["prompt_ids"]) + len(w["response_ids"])
        check("worst case is EXACTLY verl's cap", wt == 32768 + 114688, str(wt))
    finally:
        os.environ.pop(PS.ENV_WORST_CASE, None)

    os.environ[PS.ENV_TRAINED_FRAC] = "0.5"
    try:
        h = PS.synthetic_rollout("u1", 131072)
        frac = sum(h["response_mask"]) / len(h["response_mask"])
        check("trained fraction is honoured", 0.45 <= frac <= 0.55, f"{frac:.3f}")
    finally:
        os.environ.pop(PS.ENV_TRAINED_FRAC, None)


def test_probe_reward_is_usable_by_grpo() -> None:
    """Random, on the last VALID token, with real within-group variance.

    A CONSTANT reward would give every GRPO group zero advantage; the backward could then be
    skipped or degenerate and the probe would "pass" without ever computing a gradient --
    exactly the failure it exists to detect. And a scalar parked past the response's valid
    length is silently dropped from the advantage, so the index matters as much as the value.
    """
    print("\n=== probe stubs: reward ===")
    try:
        import torch
    except ImportError:                                          # pragma: no cover
        check("torch present for the reward test", False, "torch is not importable")
        return
    from rlhevo.probe_stubs import ProbeRewardManager

    class _Data:
        def __init__(self, batch, n): self.batch, self._n = batch, n
        def __len__(self): return self._n

    B, P, R = 8, 100, 50
    valid = [50, 37, 1, 0, 25, 50, 12, 44]
    am = torch.zeros(B, P + R, dtype=torch.long)
    am[:, :P] = 1
    for i, v in enumerate(valid):
        am[i, P:P + v] = 1
    data = _Data({"prompts": torch.zeros(B, P, dtype=torch.long),
                  "responses": torch.zeros(B, R, dtype=torch.long),
                  "attention_mask": am}, B)

    out = ProbeRewardManager(tokenizer=None)(data, return_dict=True)
    t = out["reward_tensor"]
    check("shape matches responses", tuple(t.shape) == (B, R), str(tuple(t.shape)))
    check("dtype is float32", t.dtype == torch.float32, str(t.dtype))
    nz = (t != 0).sum(dim=-1).tolist()
    check("one scalar per non-empty row", nz == [1, 1, 1, 0, 1, 1, 1, 1], str(nz))
    check("an empty response gets nothing", nz[3] == 0)
    idx = t.argmax(dim=-1).tolist()
    check("the scalar sits on the last valid token",
          idx == [max(v - 1, 0) for v in valid], str(idx))
    vals = [float(t[i].sum()) for i in range(B) if valid[i] > 0]
    check("the group carries non-zero variance",
          torch.tensor(vals).var().item() > 1e-6, f"{torch.tensor(vals).var().item():.4f}")

    d2 = _Data({"prompts": torch.zeros(B, P, dtype=torch.long),
                "responses": torch.zeros(B, R, dtype=torch.long),
                "attention_mask": am}, B)
    check("returns a bare tensor when return_dict is False",
          isinstance(ProbeRewardManager()(d2, return_dict=False), torch.Tensor))

    # `run_single` IS THE LIVE PATH, and its absence cost two 8-node reservations.
    #     Under `trainer.use_v1` the v1 trainer reaches rewards through
    #     `RewardLoopWorker.compute_score`, which awaits `manager.run_single(one_row_slice)`.
    #     `__call__` -- the documented AbstractRewardManager contract, and the one
    #     `check_verl_api.py` confirms -- is never called. Jobs 959799/959800 died with
    #     `AttributeError: 'ProbeRewardManager' object has no attribute 'run_single'`, once
    #     per rollout, after the 222 GB checkpoint had loaded. `reward_manager.py` implements
    #     both; anything standing in for it must too.
    rm2 = ProbeRewardManager()
    check("run_single exists and is a coroutine function",
          asyncio.iscoroutinefunction(getattr(rm2, "run_single", None)))
    async def _many():
        return await asyncio.gather(*[rm2.run_single(object()) for _ in range(64)])
    outs = asyncio.run(_many())
    check("run_single returns verl's two keys",
          all(set(o) == {"reward_score", "reward_extra_info"} for o in outs))
    scores = [o["reward_score"] for o in outs]
    check("run_single scores are floats in [0,1]",
          all(isinstance(s, float) and 0.0 <= s <= 1.0 for s in scores))
    check("run_single scores actually vary", len(set(scores)) > 32, str(len(set(scores))))


def test_probe_routes_to_a_different_agent() -> None:
    """The probe's agent name must NOT be the production one.

    verl routes by the dataset's `agent_name` column. If the probe reused `lean_harness`, a
    stub agent.yaml left in place would silently send a real epoch's rollouts to the random
    generator -- and the run would look healthy for four hours before producing a step trained
    on noise. Distinct names make a misroute a hard failure instead.
    """
    print("\n=== probe stubs: routing ===")
    from rlhevo import agent_loop as AL, probe_stubs as PS
    check("probe agent name differs from production",
          PS.AGENT_NAME != AL.AGENT_NAME, f"{PS.AGENT_NAME} vs {AL.AGENT_NAME}")
    check("production name is unchanged", AL.AGENT_NAME == "lean_harness", AL.AGENT_NAME)

    # THE TAGS verl READS BACK WITH NO DEFAULT. `trainer_base.py:1742` builds
    # `np.array([tag["min_global_steps"] ...], dtype=int)`; a missing key is a TypeError in
    # `_compute_metrics`, which runs AFTER the optimizer step and the checkpoint write. A
    # probe missing these would test the actor step and then discard its own verdict.
    src = (Path(__file__).resolve().parent.parent / "rlhevo" / "probe_stubs.py").read_text()
    for key in ("min_global_steps", "max_global_steps"):
        check(f"the stub supplies {key}", f'"{key}"' in src)


def test_jsonl_survives_exotic_line_separators() -> None:
    """A record containing U+2028 must round-trip, not split in half.

    `write_jsonl` serialises with `ensure_ascii=False`, so a LINE SEPARATOR the agent emits
    inside its Lean or its prose is written RAW. `read_jsonl` used `str.splitlines()`, which
    breaks on \v \f \x1c \x1d \x1e \x85 \u2028 \u2029 as well as \n -- so one stray
    character cut a record in two and BOTH halves failed to parse.

    Job 960143: 4 stray U+2028 turned 32 records into 36 lines with 5 parse failures,
    `grade_scattered` raised, and a 256-rollout step -- 5.5 hours of rollouts that had
    otherwise all succeeded -- was thrown away with no gradient step and no checkpoint.
    """
    print("\n=== jsonl vs exotic line separators ===")
    # The REAL module, not `hevo_link.io_utils()` -- that returns an off-cluster stub with
    # only the writers, and a stub cannot exhibit the reader bug this test exists for.
    import importlib.util
    _p = HERE.parent.parent / "harness_evolution" / "hevo" / "io_utils.py"
    if not _p.is_file():
        check("hevo io_utils is present", False, str(_p))
        return
    _spec = importlib.util.spec_from_file_location("_hevo_io", _p)
    io = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(io)

    exotic = ["\u2028", "\u2029", "\x85", "\v", "\f", "\x1c", "\x1d", "\x1e"]
    rows = [{"uuid": f"p{i}", "solution_lean": f"theorem t{i} : True := by{ch}trivial"}
            for i, ch in enumerate(exotic)]
    rows.append({"uuid": "clean", "solution_lean": "theorem ok : True := trivial"})

    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "raw_rollouts.jsonl"
        io.write_jsonl(f, rows)
        got = io.read_jsonl(f)
        check("every record survives the round trip", got == rows,
              f"{len(got)} of {len(rows)}")
        check("iter_jsonl agrees with read_jsonl", list(io.iter_jsonl(f)) == rows)
        raw = f.read_text(encoding="utf-8")
        check("the exotic characters really are raw in the file",
              any(ch in raw for ch in exotic))
        check("splitlines() WOULD have corrupted it",
              len(raw.splitlines()) > len(rows), str(len(raw.splitlines())))


def test_vllm_parser_arguments_are_validated_too() -> None:
    """Arguments from vLLM's parser must be JSON, or the call goes to the fallback.

    `_split_calls` (the fallback) does `json.loads(obj)` and takes the first BALANCED object,
    so trailing prose cannot break it. The vLLM branch did neither, and its
    `getattr(fn, "arguments", "") or "{}"` turned anything unparseable into EMPTY arguments.

    Measured over 1,023 sessions of job 960143: 588 calls arrived with non-JSON argument
    strings, and the harness reported `write_file: Invalid arguments ... input_value={}`
    roughly 1,145 times -- the model had written a whole Lean file and the tool got nothing.
    An empty-argument call is worse than a refused one: it looks like the agent made a
    mistake, so the failure is attributed to the policy instead of to the parser.
    """
    print("\n=== vllm parser argument validation ===")
    from types import SimpleNamespace as NS

    from rlhevo import mistral_tools as MT

    class FakeVllm:
        def __init__(self, args: str) -> None:
            self.args = args

        def extract_tool_calls(self, text, request=None):   # noqa: ANN001, ARG002
            return NS(content="",
                      tool_calls=[NS(id="abc123xyz",
                                     function=NS(name="write_file", arguments=self.args))])

    good = '{"file_path": "/tmp/agent_workspace/proj/Work.lean", "content": "theorem t : True := trivial"}'
    r = MT.parse("[TOOL_CALLS]write_file" + good, vllm_parser=FakeVllm(good))
    ok = r.tool_calls and json.loads(r.tool_calls[0]["function"]["arguments"]).get("content")
    check("valid arguments pass through untouched", bool(ok), str(r.parse_error))

    # Trailing prose after a balanced object: recovered, not discarded.
    prose = good + "\n\nNow, let me write the file properly:"
    r = MT.parse("[TOOL_CALLS]write_file" + prose, vllm_parser=FakeVllm(prose))
    got = ""
    if r.tool_calls:
        try:
            got = json.loads(r.tool_calls[0]["function"]["arguments"]).get("content", "")
        except Exception:                                        # noqa: BLE001
            got = ""
    check("trailing prose is stripped, content survives", got.startswith("theorem"), repr(got)[:60])

    # Unparseable: must NOT become {} silently.
    bad = '{"file_path": "a.lean", "content": "x'          # unterminated string
    r = MT.parse("[TOOL_CALLS]write_file" + bad, vllm_parser=FakeVllm(bad))
    empty = bool(r.tool_calls) and r.tool_calls[0]["function"]["arguments"] in ("{}", "")
    check("unparseable arguments do NOT silently become {}", not empty,
          str(r.tool_calls)[:70])
    check("and the fallback is recorded in parse_error",
          bool(r.parse_error) and "fallback" in (r.parse_error or ""), str(r.parse_error)[:70])


def test_unprefixed_lean_tool_names_are_repaired() -> None:
    """`lean_goal` maps onto the published `m_lean_goal`; anything else is left to fail.

    vibe publishes MCP tools as `f"{alias}_{name}"` with no way to suppress the prefix, so the
    23 Lean tools are advertised as `m_lean_*`. The model knows lean-lsp-mcp's real names and
    keeps calling `lean_goal` / `lean_loogle` / `lean_local_search`, which return `Unknown
    tool` and cost a turn each. Job 961242, WITH thinking on: 89 of 332 tool errors (27%) were
    exactly this, so it is not a reasoning artefact and the prompt is not winning the argument.

    The repair may only map ONTO an advertised name -- it cannot invent a tool -- and an exact
    match is never touched. An ambiguous suffix match is left alone so it fails loudly.
    """
    print("\n=== unprefixed lean tool names ===")
    from rlhevo.shim import _repair_tool_names

    tools = [{"function": {"name": n}} for n in
             ("m_lean_goal", "m_lean_loogle", "m_lean_local_search", "bash", "read_file")]

    def parsed(*names):
        return SimpleNamespace(tool_calls=[{"function": {"name": n}} for n in names])

    p = parsed("lean_goal", "lean_loogle", "bash", "m_lean_goal", "no_such_tool")
    n = _repair_tool_names(p, tools)
    got = [c["function"]["name"] for c in p.tool_calls]
    check("both unprefixed names are repaired", n == 2, str(n))
    check("they map onto the published alias",
          got[:2] == ["m_lean_goal", "m_lean_loogle"], str(got[:2]))
    check("an exact match is untouched", got[2] == "bash" and got[3] == "m_lean_goal")
    check("an unknown tool is NOT invented", got[4] == "no_such_tool")

    # THE DOUBLED PREFIX, which is what the traces actually contain.
    #     Job 961535: 69 of 76 `Unknown tool` errors were `lean_lean_*` -- the alias applied a
    #     second time as `lean_` rather than `m_` -- which a suffix match on the FULL name
    #     cannot see. Dominated by lean_lean_loogle (11), lean_lean_hover_info (9),
    #     lean_lean_local_search (7).
    p3 = parsed("lean_lean_loogle", "lean_lean_local_search")
    check("a doubled prefix is repaired", _repair_tool_names(p3, tools) == 2)
    check("and maps to the right tool",
          [c["function"]["name"] for c in p3.tool_calls] == ["m_lean_loogle", "m_lean_local_search"],
          str([c["function"]["name"] for c in p3.tool_calls]))

    # AND THE MIS-DISPATCH THIS ALMOST CAUSED. An earlier draft stripped ANY leading segment,
    # so `lean_search` matched `m_lean_local_search` (it ends with `_search`) and would have
    # called the wrong tool -- worse than the error it replaced.
    p4 = parsed("lean_search")
    check("a near-miss is NOT dispatched to a different tool",
          _repair_tool_names(p4, tools) == 0
          and p4.tool_calls[0]["function"]["name"] == "lean_search",
          p4.tool_calls[0]["function"]["name"])

    # Ambiguity must not be guessed at.
    amb = [{"function": {"name": n}} for n in ("a_probe", "b_probe")]
    p2 = parsed("probe")
    check("an ambiguous suffix match is left alone",
          _repair_tool_names(p2, amb) == 0 and p2.tool_calls[0]["function"]["name"] == "probe")
    check("no tools advertised means no repair",
          _repair_tool_names(parsed("lean_goal"), None) == 0)


def test_rl_only_skips_evolution_without_a_server() -> None:
    """`evolution.rounds: 0` is an RL-only run: no policy server, harness carried forward."""
    print("\n=== rl-only: evolution skipped ===")
    import interleave
    from rlhevo import serving as _serving
    with tempfile.TemporaryDirectory() as td:
        e = state.Epoch.open(Path(td), 0)
        e.advance(state.RL_RUNNING).advance(state.RL_DONE, rl={"adapter": "/a"})
        ctx = SimpleNamespace(cfg=SimpleNamespace(evolution=SimpleNamespace(rounds=0)))
        lev = interleave.Levers(harness=Path("/seed.py"), adapter=Path("/a"), policy_id="p")
        called = []
        orig = _serving.endpoint
        _serving.endpoint = lambda *a, **k: called.append(1)
        try:
            out = interleave.evolution_phase(ctx, e, lev)
        finally:
            _serving.endpoint = orig
        check("rounds=0 starts no policy server", not called)
        check("rounds=0 carries the harness and adapter forward", out == lev)
        check("rounds=0 records EVOLVED as skipped",
              e.phase == state.EVOLVED and e.data["evolution"].get("skipped") is True
              and e.data["evolution"]["harness"] == "/seed.py")


def test_adapter_is_repacked_for_vllm_exactly() -> None:
    """vLLM fuses q_a_proj + kv_a_proj_with_mqa; the served adapter must match, bit-exactly."""
    print("\n=== adapter repacked for vLLM's fused_qkv_a_proj ===")
    import importlib.util
    import torch
    spec = importlib.util.spec_from_file_location("vllm_adapter", HERE.parent / "cluster" / "vllm_adapter.py")
    V = importlib.util.module_from_spec(spec); spec.loader.exec_module(V)
    torch.manual_seed(0)
    pre = "base_model.model.language_model.model.layers.7.self_attn."
    t = {pre + "q_a_proj.lora_A.weight": torch.randn(32, 64), pre + "q_a_proj.lora_B.weight": torch.randn(20, 32),
         pre + "kv_a_proj_with_mqa.lora_A.weight": torch.randn(32, 64),
         pre + "kv_a_proj_with_mqa.lora_B.weight": torch.randn(9, 32),
         pre + "q_b_proj.lora_A.weight": torch.randn(32, 20), pre + "q_b_proj.lora_B.weight": torch.randn(40, 32)}
    packed, max_rank = V.pack(t)
    x = torch.randn(3, 64)
    want = torch.cat([x @ t[pre + "q_a_proj.lora_A.weight"].T @ t[pre + "q_a_proj.lora_B.weight"].T,
                      x @ t[pre + "kv_a_proj_with_mqa.lora_A.weight"].T
                      @ t[pre + "kv_a_proj_with_mqa.lora_B.weight"].T], 1)
    got = x @ packed[pre + "fused_qkv_a_proj.lora_A.weight"].T @ packed[pre + "fused_qkv_a_proj.lora_B.weight"].T
    check("the fused LoRA delta equals the two trained deltas, row for row",
          torch.allclose(got, want, atol=1e-5))
    check("no half-module LoRA survives the repack",
          not any(".q_a_proj." in k or ".kv_a_proj_with_mqa." in k for k in packed))
    check("other modules are copied unchanged",
          torch.equal(packed[pre + "q_b_proj.lora_B.weight"], t[pre + "q_b_proj.lora_B.weight"]))
    check("the fused rank (r_q + r_kv) is what --max-lora-rank must admit", max_rank == 64)
    serve = (HERE.parent / "cluster" / "serve_policy_clustera.slurm").read_text()
    check("a tekken-only checkpoint is served with Mistral's own tokenizer",
          "--tokenizer-mode mistral" in serve and "tekken.json" in serve
          and "--chat-template" not in serve.split("# THE TOKENIZER, EXPLICITLY.")[1].split("\nfi\n")[0].replace("# ", "#").split("\n", 9)[-1])
    check("the serve script repacks and serves the _vllm variant",
          "vllm_adapter.py" in serve and 'ADAPTER="$VADAPTER"' in serve and "max_lora_rank" in serve)


def test_no_call_to_an_undefined_helper() -> None:
    """A private helper called but defined nowhere is a NameError that only fires on the path
    that reaches it. 8abf6861a deleted `serving._check_adapter`; nothing noticed until the first
    epoch that served an adapter died at the very end of a 20-minute model load."""
    print("\n=== every called private helper exists ===")
    import ast
    import builtins
    missing = []
    for f in sorted((HERE.parent / "rlhevo").glob("*.py")) + [HERE.parent / "interleave.py"]:
        tree = ast.parse(f.read_text())
        defined = {n.name for n in ast.walk(tree)
                   if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
        for n in ast.walk(tree):
            if isinstance(n, (ast.Import, ast.ImportFrom)):
                defined.update((a.asname or a.name).split(".")[0] for a in n.names)
            elif isinstance(n, ast.Assign):
                for t in n.targets:             # `a = ...` and `a, b = ...` alike
                    defined.update(x.id for x in ast.walk(t) if isinstance(x, ast.Name))
            elif isinstance(n, (ast.arg,)):
                defined.add(n.arg)
        for n in ast.walk(tree):
            if (isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                    and n.func.id.startswith("_") and n.func.id not in defined
                    and not hasattr(builtins, n.func.id)):
                missing.append(f"{f.name}:{n.lineno} {n.func.id}")
    check("no module calls a private helper it does not define or import", not missing,
          ", ".join(missing))


def test_evolve_is_invoked_with_an_argument_order_it_accepts() -> None:
    """Run evolve.py's real parser on the exact argv `evolution._evolve` builds."""
    print("\n=== evolve.py accepts the argv the loop builds ===")
    import subprocess as _sp
    from types import SimpleNamespace as _NS
    from rlhevo import evolution as _ev
    seen = []
    orig = _sp.call
    _sp.call = lambda cmd, cwd=None: seen.append(cmd) or 0
    try:
        he = HERE.parent.parent / "harness_evolution"
        _ev._evolve(_NS(paths=_NS(harness_evolution=he)), Path("/nonexistent/config.yaml"), "init")
    finally:
        _sp.call = orig
    cmd = seen[0] if seen else []
    check("the loop built an evolve.py command", bool(cmd))
    if cmd:
        probe = cmd + ["--help"]            # parse only: --help exits 0 iff the order is accepted
        r = _sp.run(probe, cwd=str(he), capture_output=True, text=True, timeout=120)
        check("evolve.py's own parser accepts that argv", r.returncode == 0,
              (r.stderr or "")[-200:])


def test_chat_canary_catches_a_server_that_cannot_chat() -> None:
    """A server that lists models but 400s every chat request must fail readiness at once."""
    print("\n=== chat canary ===")
    import http.server, threading
    from rlhevo import serving as _s
    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_GET(self):
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
            self.wfile.write(b'{"data":[{"id":"m"}]}')
        def do_POST(self):
            self.send_response(400); self.end_headers()
            self.wfile.write(b'{"error":{"message":"default chat template is no longer allowed"}}')
    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}/v1"
    try:
        _s.wait_until_ready(base, timeout=30, interval=1)
        check("a models-only server is refused", False)
    except _s.ServingError as e:
        check("a models-only server is refused, naming the chat failure", "REFUSES chat" in str(e), str(e)[:90])
    finally:
        srv.shutdown()


def test_gate_gold_replaces_a_read_only_hevo_gold() -> None:
    """hevo's gold is 0400; the gate must still swap its own in, and restore hevo's after."""
    print("\n=== gate gold over a read-only hevo gold ===")
    from types import SimpleNamespace as _NS
    from rlhevo import rollout as _r
    with tempfile.TemporaryDirectory() as td:
        g = Path(td) / "gold.jsonl"; g.write_text("HEVO\n"); g.chmod(0o400)
        task = _NS(gold_row=lambda: {"uuid": "u", "reference_lean": "x"})
        try:
            with _r.gold_visible(_NS(paths=_NS(gold_root=td)), [task]) as dest:
                inside = dest.read_text()
            check("the gate's gold is visible during the gate", '"u"' in inside)
        except PermissionError as e:
            check("the gate's gold is visible during the gate", False, str(e))
        check("hevo's own gold is restored afterwards", g.read_text() == "HEVO\n")
    # materialise() must be re-entrant too: the same 0400 file, rewritten by a resumed phase.
    with tempfile.TemporaryDirectory() as td:
        probs, gold = Path(td) / "problems.jsonl", Path(td) / "gold.jsonl"
        task = _NS(problem_row=lambda: {"uuid": "u", "input_nl-thm-proof-pair": "nl"},
                   gold_row=lambda: {"uuid": "u", "reference_lean": "x"},
                   gold="x", uuid="u")
        _r.materialise([task], probs, gold)
        try:
            _r.materialise([task], probs, gold)
            check("materialise rewrites its own 0400 gold on a resume", True)
        except PermissionError as e:
            check("materialise rewrites its own 0400 gold on a resume", False, str(e))


def main() -> int:
    test_trace()
    test_parser()
    test_shim()
    test_shim_reasoning_effort_agreement()
    test_shim_tool_list_change()
    test_shim_context_exhausted()
    test_shim_subagent_session()
    test_rollout_slots()
    test_fix_leanstral_config()
    test_shim_streaming()
    test_parity()
    test_combine()
    test_state()
    test_readonly_reentrancy()
    test_gate_baseline()
    test_splits()
    test_config()
    test_reservation_chain()
    test_equal_domain_sampling()
    test_lora_targets()
    test_logprob_provenance()
    test_trainer_sampling_adopted()
    test_step_dirs_are_per_step()
    test_adoption_is_cluster_aware()
    test_rollout_disables_images()
    test_actor_saves_lora_only()
    test_rl_phase_script_exports_an_adapter()
    test_exported_adapter_round_trips_into_the_next_epoch()
    test_serve_script_survives_the_sbatch_spool_copy()
    test_serving_queue_time_is_not_a_failure()
    test_adapter_path_is_translated_to_the_cluster()
    test_certificate_reaches_the_step_record_but_not_the_batch()
    test_dead_sync_warning_reads_the_graded_outcome()
    test_task_index_found_from_step_dir()
    test_reward_barrier()
    test_reward_manager_loads_by_path()
    test_workspace_root_prefers_the_environment()
    test_reanchor_hevo_config()
    test_failed_rollout_is_representable()
    test_extra_fields_from_both_layouts()
    test_weights_version_tags()
    test_shim_route_signature()
    test_prompt_budget_is_attributable()
    test_length_budget_is_derived()
    test_steps_jsonl_is_idempotent()
    test_progress_jsonl_written_per_step()
    test_malformed_tool_name_is_content()
    test_vllm_parser_name_is_validated_too()
    test_rollout_budget_matches_the_harness_clock()
    test_workspace_path_matches_the_runner()
    test_shortwork_gives_the_agent_a_typable_path()
    test_assistant_turn_is_always_encodable()
    test_idle_flush_follows_the_rollout_cap()
    test_assistant_prefill_is_continued()
    test_quantization_override()
    test_sse_tool_calls_carry_index()
    test_probe_stub_shapes()
    test_probe_reward_is_usable_by_grpo()
    test_probe_routes_to_a_different_agent()
    test_jsonl_survives_exotic_line_separators()
    test_vllm_parser_arguments_are_validated_too()
    test_unprefixed_lean_tool_names_are_repaired()
    test_rl_only_skips_evolution_without_a_server()
    test_adapter_is_repacked_for_vllm_exactly()
    test_no_call_to_an_undefined_helper()
    test_evolve_is_invoked_with_an_argument_order_it_accepts()
    test_chat_canary_catches_a_server_that_cannot_chat()
    test_gate_gold_replaces_a_read_only_hevo_gold()
    print(f"\n{len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        for f in FAIL:
            print(f"  FAILED: {f}")
        return 1
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
