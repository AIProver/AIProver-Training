#!/usr/bin/env python3
"""Turn the harness's raw event list into a readable, turn-by-turn conversation.

WHAT THE RAW EVENTS ARE
    `lean_harness._summarise()` reduces mistral-vibe's SETTLED session history. vibe's history
    is a union discriminated by `type`, not a flat message list:

        message    role, text, block_types
        reasoning  text, summary            -- the model's thinking is its OWN entry
        effect     title, state, detail     -- a tool call and its outcome
        callback   callback_id, title, state, detail
        notice, checkpoint

    So a "turn" is not an entry: one assistant turn is typically a `reasoning` entry, then a
    `message`, then one `effect` per tool call. This module regroups them into turns, because
    "what did the agent do on turn 12" is the question a harness designer actually asks, and
    it is unanswerable from a flat list of 47 heterogeneous entries.

WHY THE TOOL-ARGUMENT EXTRACTION IS DEFENSIVE
    `effect.detail` carries the tool name under `toolName` (camelCase -- verified against a
    real run; an earlier guess of `tool_name` collapsed six distinct MCP calls into one bucket
    labelled "tool"). Its ARGUMENT and OUTPUT keys are not pinned by any contract we own, and
    vibe is an external dependency at a pinned version we may bump. So this module probes a
    list of plausible key names, and -- crucially -- ALWAYS keeps the whole `detail` dict under
    `detail_raw`. Losing a tool's arguments makes a trajectory undiagnosable, and reporting
    `input: null` for every call has already cost a debugging cycle on this project.
"""
from __future__ import annotations

import re
from typing import Any

# Probed in order. First hit wins; `detail_raw` always carries the truth.
_ARG_KEYS = ("toolInput", "tool_input", "arguments", "args", "input", "params",
             "parameters", "request")
_OUT_KEYS = ("outputText", "output_text", "output", "result", "content", "text",
             "response", "stdout")
_ERR_KEYS = ("error", "errorMessage", "error_message", "stderr", "exception")
_NAME_KEYS = ("toolName", "tool_name", "tool", "name", "kind")

_STOP_RE = re.compile(r"<vibe_stop_event>(.*?)</vibe_stop_event>", re.S)

# Long tool outputs are the bulk of a record's bytes. Bounded here rather than at write time
# so `eval.jsonl` stays in the tens of MB for 300 problems; the untruncated text is still in
# `raw_rollouts.jsonl`, which is kept verbatim beside it.
MAX_TEXT = 6000
MAX_ARG = 4000
MAX_OUT = 4000


def _clip(v: Any, n: int) -> Any:
    if isinstance(v, str):
        return v if len(v) <= n else v[:n] + f"\n... [+{len(v) - n} chars truncated]"
    if isinstance(v, dict):
        return {k: _clip(x, n) for k, x in v.items()}
    if isinstance(v, list):
        return [_clip(x, n) for x in v[:40]]
    return v


def _first(d: dict, keys: tuple[str, ...]) -> Any:
    for k in keys:
        if k in d and d[k] not in (None, "", [], {}):
            return d[k]
    return None


def tool_name(event: dict) -> str:
    det = event.get("detail") if isinstance(event.get("detail"), dict) else {}
    name = _first(det, _NAME_KEYS) or event.get("title") or "unknown"
    return str(name)


def _tool_call(event: dict) -> dict:
    det = event.get("detail") if isinstance(event.get("detail"), dict) else {}
    known = set(_ARG_KEYS) | set(_OUT_KEYS) | set(_ERR_KEYS) | set(_NAME_KEYS)
    return {
        "name": tool_name(event),
        "state": event.get("state"),
        "input": _clip(_first(det, _ARG_KEYS), MAX_ARG),
        "output": _clip(_first(det, _OUT_KEYS), MAX_OUT),
        "error": _clip(_first(det, _ERR_KEYS), MAX_OUT),
        # Everything `detail` carried that the probes above did not claim. This is the escape
        # hatch that makes a vibe upgrade a formatting regression rather than data loss.
        "detail_other": _clip({k: v for k, v in det.items() if k not in known}, 800) or None,
    }


def build(events: list[dict] | None) -> list[dict]:
    """Regroup a flat event list into turns.

    A new turn starts at each assistant `message`, and any `reasoning` entries seen before it
    are attached to it -- that is the order vibe emits them in. Tool `effect`s that follow a
    message belong to the turn that issued them. A leading run of tool calls with no message
    (which happens: a turn that emits only tool calls creates no message entry) becomes a turn
    with `text: null`, so those calls are never silently dropped.
    """
    events = events or []
    turns: list[dict] = []
    pending_reasoning: list[str] = []

    def new_turn(role: str = "assistant", text: str | None = None) -> dict:
        t = {"turn": len(turns) + 1, "role": role, "text": text,
             "reasoning": "\n\n".join(pending_reasoning)[:MAX_TEXT] or None,
             "tool_calls": [], "notices": []}
        pending_reasoning.clear()
        turns.append(t)
        return t

    cur: dict | None = None
    for e in events:
        kind = e.get("type")
        if kind == "reasoning":
            if e.get("text"):
                pending_reasoning.append(str(e["text"]))
        elif kind == "message":
            cur = new_turn(role=str(e.get("role") or "assistant"),
                           text=_clip(e.get("text") or "", MAX_TEXT) or None)
            if e.get("block_types"):
                cur["block_types"] = e["block_types"]
        elif kind in ("effect", "callback"):
            if cur is None:
                cur = new_turn(text=None)
            cur["tool_calls"].append(_tool_call(e))
        elif kind in ("notice", "checkpoint"):
            if cur is None:
                cur = new_turn(text=None)
            cur["notices"].append({"type": kind,
                                   "text": _clip(e.get("text") or e.get("raw"), 600)})
        else:
            if cur is None:
                cur = new_turn(text=None)
            cur["notices"].append({"type": str(kind), "text": _clip(e.get("raw"), 600)})

    # Trailing reasoning with no message after it is real: a run cut off by the turn cap ends
    # mid-thought, and that thought is often the most informative part of the trajectory.
    if pending_reasoning:
        new_turn(text=None)
    return turns


# ===========================================================================
# TRAJECTORY STATISTICS
# ===========================================================================
def stop_reason(events: list[dict] | None) -> str | None:
    """vibe signals a forced stop ONLY by appending `<vibe_stop_event>REASON</...>` to history
    text -- no status field, no error. 90% of an earlier 220-run batch were cut off by the turn
    cap and every summary read as though they had finished."""
    for e in reversed(events or []):
        m = _STOP_RE.search(str(e.get("text") or ""))
        if m:
            return m.group(1).strip()
    return None


def tool_histogram(events: list[dict] | None) -> dict[str, int]:
    out: dict[str, int] = {}
    for e in events or []:
        if e.get("type") in ("effect", "callback"):
            n = tool_name(e)
            out[n] = out.get(n, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: (-kv[1], kv[0])))


def entry_types(events: list[dict] | None) -> dict[str, int]:
    out: dict[str, int] = {}
    for e in events or []:
        t = str(e.get("type") or "unknown")
        out[t] = out.get(t, 0) + 1
    return dict(sorted(out.items()))


def stats(events: list[dict] | None, *, elapsed_sec: float | None = None) -> dict:
    events = events or []
    tools = tool_histogram(events)
    return {
        "n_entries": len(events),
        "n_assistant_messages": sum(1 for e in events
                                    if e.get("type") == "message" and e.get("role") != "user"),
        "n_tool_calls": sum(tools.values()),
        "tool_calls": tools,
        "entry_types": entry_types(events),
        "stop_reason": stop_reason(events),
        "elapsed_sec": elapsed_sec,
        # Did the agent ever try to put an answer on disk? "Wrote nothing" was 21% of an
        # earlier batch and 31 of 35 of those never called a write tool at all, so this is a
        # first-class field rather than something to re-derive from the histogram each time.
        "wrote_a_file": any(k for k in tools
                            if any(w in k.lower() for w in ("write", "edit", "create"))),
    }


def to_markdown(turns: list[dict], *, max_turns: int = 0) -> str:
    """Render a conversation for a human (or a mutator) to read. Used by `evolve.py show`."""
    out: list[str] = []
    shown = turns if not max_turns else turns[:max_turns]
    for t in shown:
        out.append(f"### turn {t['turn']}  ({t['role']})")
        if t.get("reasoning"):
            out.append("<thinking>")
            out.append(str(t["reasoning"]))
            out.append("</thinking>")
        if t.get("text"):
            out.append(str(t["text"]))
        for c in t.get("tool_calls") or []:
            out.append(f"\n**tool call** `{c['name']}`  (state: {c.get('state')})")
            if c.get("input") is not None:
                out.append("```\ninput: " + str(c["input"])[:MAX_ARG] + "\n```")
            if c.get("error"):
                out.append("```\nERROR: " + str(c["error"])[:MAX_OUT] + "\n```")
            elif c.get("output") is not None:
                out.append("```\noutput: " + str(c["output"])[:MAX_OUT] + "\n```")
        for n in t.get("notices") or []:
            out.append(f"_[{n['type']}] {str(n.get('text'))[:400]}_")
        out.append("")
    if max_turns and len(turns) > max_turns:
        out.append(f"_... {len(turns) - max_turns} further turn(s) omitted_")
    return "\n".join(out)
