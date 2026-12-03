#!/usr/bin/env python3
"""Turn generated TEXT back into an OpenAI-shaped assistant message, for any served model.

This is the ONE place text is produced in the RL path, and it is produced for the agent's
benefit only. Nothing downstream reads it back: the tokens the update trains on are the ones
`tokens.Trace` recorded, straight from the engine. See DESIGN.md §4.

WHY THIS FILE EXISTS AT ALL
    The policy server runs with `--tool-call-parser <policy.tool_parser>`, so it turns raw
    generations into tool calls and the harness depends on the result. During an RL phase the
    harness talks to our shim instead of to that server, so the shim owes it the same message
    shape -- an unparsed tool-call blob presented to `vibe` reads as a model that has stopped
    calling tools.

PREFER vLLM'S OWN PARSER, ALWAYS
    `load_vllm_parser(tokenizer, name)` loads the parser registered in vLLM under the same name
    the server uses, so the message the agent sees during RL is byte-identical to the one it
    sees during evaluation and deployment. That matters because the harness was EVOLVED
    against that shape.

    The text fallback below reads only Mistral's `[TOOL_CALLS]` format. It exists so the module
    is testable on a host with no vLLM, and `parse` uses it only when `policy.tool_parser` is
    `mistral`; for any other model a missing vLLM parser is an error, never a silent change to
    the harness's input.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any

# Mistral's wire markers. Literals rather than token ids because the parser works on decoded
# text -- the token ids differ across tokenizer versions, and a hardcoded id is how a parser
# starts silently returning nothing.
TOOL_CALLS = "[TOOL_CALLS]"

# The ARGUMENTS separator. This model's own chat_template.jinja renders an assistant tool call
# as, per call:
#     [TOOL_CALLS] + name + [ARGS] + arguments
# (verbatim: `{{- '[TOOL_CALLS]' }}` inside `for tool in message['tool_calls']`, then
# `{{- name + '[ARGS]' + arguments }}`). So a two-call turn is
#     [TOOL_CALLS]a[ARGS]{..}[TOOL_CALLS]b[ARGS]{..}
# and the `[TOOL_CALLS][{"name": ...}]` JSON-array shape is the PRE-v11 dialect, which this
# tokenizer does not use. vLLM 0.27.1 switches on `"[ARGS]" in tokenizer.get_vocab()`.
ARGS = "[ARGS]"

# mistral_common's own rule for a function name (protocol/instruct/validator.py): letters,
# digits, underscore or hyphen, at most 64 characters. Applied at PARSE time so a malformed
# generation cannot make an entire trajectory unencodable -- see the check in `parse`.
_VALID_TOOL_NAME = re.compile(r"[a-zA-Z0-9_-]{1,64}")

# mistral_common's rule for a tool-call ID, which is NOT the same as the one for a name:
# `re.match(r"^[a-zA-Z0-9]{9}$", tool_call.id)` -- EXACTLY nine, and no underscore or hyphen.
# The same rule is applied to `tool_call_id` on the tool RESULT message the agent echoes back,
# so an id we invent has to satisfy it or the reply is unencodable too. vLLM's own parser
# generates 9 alphanumerics for exactly this reason; ours used to emit `c1_0`, which is 4
# characters with an underscore, and would have raised InvalidFunctionCallException on the
# turn after it was recorded -- the same episode-killer as a malformed name, one field over.
_VALID_TOOL_ID = re.compile(r"[a-zA-Z0-9]{9}")


def _tool_call_id(seed: str) -> str:
    """A tool-call id mistral_common accepts: exactly nine alphanumerics.

    Derived from `seed` rather than random so that re-parsing the same generation yields the
    same id -- a recorded trace stays comparable, and a resumed episode does not disagree with
    itself about which call a tool result answers.
    """
    return hashlib.sha1(seed.encode("utf-8", "replace")).hexdigest()[:9]
THINK_OPEN, THINK_CLOSE = "[THINK]", "[/THINK]"
# Reasoning spans in either common convention: Mistral's `[THINK]` and the `<think>` tags of
# Qwen, DeepSeek, and Nemotron chat templates.
_ANY_THINK_RE = re.compile(r"(?:\[THINK\]|<think>)(.*?)(?:\[/THINK\]|</think>)", re.S)


@dataclass
class ParsedMessage:
    """One assistant turn, as OpenAI describes it.

    `raw` is kept so a parse failure is debuggable from the record. It is never trained on and
    never re-encoded -- see the module docstring.
    """

    content: str = ""
    reasoning: str | None = None
    tool_calls: list[dict] = field(default_factory=list)
    raw: str = ""
    parse_error: str | None = None

    def to_openai(self) -> dict:
        content = self.content or None
        if not content and not self.tool_calls:
            # AN ASSISTANT TURN WITH NEITHER CONTENT NOR TOOL CALLS CANNOT BE ENCODED.
            #     `encode_assistant_message` raises
            #         TokenizerException: Invalid assistant message: role='assistant' content=''
            #     and, because the turn is already in the trace, it raises again on EVERY later
            #     turn -- the episode cannot be rendered at all. Measured, job 958394: after 5
            #     hours and 256 rollouts (118 of which wrote Lean, 2 compiling), this killed the
            #     agent-loop worker and took the actor with it.
            #
            #     The raw generation is kept rather than a placeholder, because the model DID
            #     emit something -- a bare `[TOOL_CALLS]` with no payload, or whitespace -- and
            #     showing the agent what came back is more useful than hiding it. Only when raw
            #     is itself empty is a marker used, and never the empty string.
            content = self.raw.strip() or "(the model returned nothing)"
        msg: dict[str, Any] = {"role": "assistant", "content": content}
        if self.reasoning:
            # The key vLLM's reasoning parser uses, and therefore the one vibe reads.
            msg["reasoning_content"] = self.reasoning
        if self.tool_calls:
            msg["tool_calls"] = self.tool_calls
        return msg

    @property
    def finish_reason(self) -> str:
        return "tool_calls" if self.tool_calls else "stop"


# ===========================================================================
# THE FALLBACK PARSER
# ===========================================================================
_THINK_RE = re.compile(re.escape(THINK_OPEN) + r"(.*?)" + re.escape(THINK_CLOSE), re.S)


def parse_fallback(text: str, *, id_prefix: str = "call") -> ParsedMessage:
    """A dependency-free reading of Mistral's assistant format.

    Handles the two shapes the served model can produce:

        [THINK]...[/THINK] free text          reasoning, then prose
        [TOOL_CALLS][{"name": ..., "arguments": {...}}, ...]

    A `[TOOL_CALLS]` marker whose payload does not parse is reported through `parse_error` and
    the text is returned as CONTENT rather than dropped. Dropping it would present the agent
    with an empty turn, which reads as "the model said nothing" and is the single most
    misleading way this can fail -- the model spoke, we failed to listen.
    """
    out = ParsedMessage(raw=text)

    think = _THINK_RE.search(text)
    if think:
        out.reasoning = think.group(1).strip()
        text = (text[:think.start()] + text[think.end():])
    elif THINK_OPEN in text and THINK_CLOSE not in text:
        # An unterminated block: the generation was cut off inside its own reasoning. All of it
        # is reasoning, and none of it is an answer.
        out.reasoning = text.split(THINK_OPEN, 1)[1].strip()
        text = text.split(THINK_OPEN, 1)[0]

    i = text.find(TOOL_CALLS)
    if i < 0:
        out.content = text.strip()
        return out

    out.content = text[:i].strip()
    try:
        # Trailing prose after the last call is DISCARDED, not appended to content, because
        # that is what vLLM's parser does and this module's contract is to be byte-identical
        # to it. Preserving it would read as generosity and land as a train/eval divergence.
        calls, _tail = _split_calls(text[i:])
        for n, c in enumerate(calls):
            if not isinstance(c, dict) or "name" not in c:
                raise ValueError(f"call {n} has no `name`: {c!r}")
            # VALIDATE THE NAME HERE, because mistral_common will validate it LATER and by
            # then it is too late.
            #     A malformed generation can yield JSON that parses with a nonsense name --
            #     measured, job 956490: `Function name was file_contains.md
            #     "/tmp/tmp9lujz6yq/problem.txt"}`, where the name absorbed part of the
            #     arguments. Recorded verbatim, that name is re-encoded on EVERY later turn of
            #     the episode, and mistral_common's validator refuses it:
            #         InvalidFunctionCallException: ... must be a-z, A-Z, 0-9, _ or -
            #     So one bad generation stops the whole trajectory from being encodable.
            #
            #     Applying the same rule at parse time makes the damage local: the `except`
            #     below turns it into plain content with a `parse_error`, the harness sees no
            #     tool call and retries, and the trace stays encodable. That is what a
            #     malformed tool call IS -- text the model produced that is not a call.
            if not _VALID_TOOL_NAME.fullmatch(str(c["name"])):
                raise ValueError(
                    f"call {n} has a name mistral_common will reject "
                    f"({str(c['name'])[:60]!r}); treating the block as content")
            args = c.get("arguments", {})
            out.tool_calls.append({
                "id": _tool_call_id(f"{id_prefix}:{n}:{c['name']}"),
                "type": "function",
                "function": {"name": str(c["name"]),
                             # OpenAI carries arguments as a JSON STRING, not an object.
                             "arguments": args if isinstance(args, str)
                             else json.dumps(args, ensure_ascii=False)},
            })
    except Exception as e:                                    # noqa: BLE001
        out.parse_error = f"{type(e).__name__}: {e}"
        out.content = (text[:i] + "\n" + text[i:]).strip()
        out.tool_calls = []
    return out


def _split_calls(blob: str) -> tuple[list[dict], str]:
    """Every call in `blob`, which starts at a `[TOOL_CALLS]` marker, plus any trailing prose.

    Reads BOTH dialects, because which one arrives is decided by the tokenizer and not by us:

      v11+ (this model)   [TOOL_CALLS]name[ARGS]{...}   repeated, one marker per call
      pre-v11 (legacy)    [TOOL_CALLS][{"name": ..., "arguments": {...}}, ...]

    They are told apart the way vLLM tells them apart: a JSON array cannot be a function name,
    so a payload whose first non-space character is `[` is the legacy shape. A v11+ name is
    matched against mistral_common's rule by the caller, so a misread cannot be recorded.
    """
    segments = blob.split(TOOL_CALLS)[1:]
    if not segments:
        raise ValueError("no payload after the tool-call marker")

    if len(segments) == 1 and segments[0].lstrip().startswith("["):
        arr = _first_json_array(segments[0])
        calls = json.loads(arr)
        if not isinstance(calls, list):
            raise ValueError(f"expected a JSON array of calls, got {type(calls).__name__}")
        tail = segments[0][segments[0].find(arr) + len(arr):]
        return calls, tail.strip()

    out: list[dict] = []
    tail = ""
    for seg in segments:
        j = seg.find(ARGS)
        if j >= 0:
            name, rest = seg[:j], seg[j + len(ARGS):]
        else:
            # `[ARGS]`-less is legal: vLLM accepts a `{` as the separator, and the template
            # writes `{}` for empty arguments, so a bare name with no object is a no-arg call.
            k = seg.find("{")
            name, rest = (seg[:k], seg[k:]) if k >= 0 else (seg, "")
        if not rest.strip():
            out.append({"name": name.strip(), "arguments": {}})
            continue
        obj = _first_json_object(rest)
        json.loads(obj)          # a call whose arguments are not JSON is not a call
        out.append({"name": name.strip(), "arguments": obj})
        tail = rest[rest.find(obj) + len(obj):]
    return out, tail.strip()


def _first_json_object(s: str) -> str:
    """The first balanced `{...}`, so prose after the arguments does not break the parse."""
    start = s.find("{")
    if start < 0:
        raise ValueError("no JSON object after the tool name")
    depth, in_str, esc = 0, False, False
    for i in range(start, len(s)):
        ch = s[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return s[start:i + 1]
    raise ValueError("unbalanced JSON object after the tool name")


def _first_json_array(s: str) -> str:
    """The first balanced `[...]`, so trailing prose after the call list does not break it."""
    start = s.find("[")
    if start < 0:
        raise ValueError("no JSON array after the tool-call marker")
    depth, in_str, esc = 0, False, False
    for i in range(start, len(s)):
        ch = s[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                return s[start:i + 1]
    raise ValueError("unbalanced JSON array after the tool-call marker")


# ===========================================================================
# vLLM'S PARSER, WHEN IT IS THERE
# ===========================================================================
# WHERE vLLM KEEPS ITS TOOL PARSERS, newest location first. Each module is asked for
# `ToolParserManager`, the registry behind the server's `--tool-call-parser` flag; the
# Mistral submodule is kept because 0.27.x was verified to import it on a CPU-only node.
_VLLM_PARSER_PATHS = (
    "vllm.tool_parsers",                        # 0.27.x and later
    "vllm.tool_parsers.mistral_tool_parser",    # 0.27.x, Mistral only
    "vllm.entrypoints.openai.tool_parsers",     # <= 0.2x
)


def load_vllm_parser(tokenizer: Any, name: str = "mistral") -> Any:
    """vLLM's tool parser registered as `name` (the server's `--tool-call-parser`), or None.

    Never raises, because a vLLM upgrade that moves a class must not abort a rollout. Absence
    is not silent either: the reasons are recorded on the function so `parity_check` can report
    WHY the parser is missing rather than just that it is.
    """
    problems = []
    for path in _VLLM_PARSER_PATHS:
        try:
            mod = __import__(path, fromlist=["ToolParserManager"])
            manager = getattr(mod, "ToolParserManager", None)
            cls = (manager.get_tool_parser(name) if manager is not None
                   else getattr(mod, "MistralToolParser") if name == "mistral" else None)
            if cls is None:
                raise LookupError(f"no ToolParserManager and no class for {name!r}")
        except Exception as e:                                 # noqa: BLE001
            problems.append(f"{path}: {type(e).__name__}: {str(e)[:120]}")
            continue
        try:
            parser = cls(tokenizer)
            load_vllm_parser.source = f"{path}:{name}"         # type: ignore[attr-defined]
            return parser
        except Exception as e:                                 # noqa: BLE001
            problems.append(f"{path}: constructing the {name!r} parser raised "
                            f"{type(e).__name__}: {str(e)[:120]}")
    load_vllm_parser.source = None                             # type: ignore[attr-defined]
    load_vllm_parser.problems = problems                       # type: ignore[attr-defined]
    return None


def parse(text: str, *, vllm_parser: Any = None, id_prefix: str = "call",
          fallback: bool = True, tools: list | None = None) -> ParsedMessage:
    """Parse one generation. vLLM's parser when available; otherwise the Mistral text fallback
    when `fallback` is set, and plain content with a recorded parse error when it is not.

    `fallback=False` holds on EVERY path, including a vLLM parser that raises or returns
    something unusable: the fallback reads only Mistral's `[TOOL_CALLS]` dialect, so for any
    other model it would invent or mangle calls the server itself would never have produced.

    `tools` are the OpenAI-style tool schemas of the request, handed to vLLM's parser the way
    the server does; some parsers (e.g. `qwen3_coder`) type the arguments from them.
    """
    def _gave_up(why: str) -> ParsedMessage:
        if fallback:
            out = parse_fallback(text, id_prefix=id_prefix)
            out.parse_error = f"{why}; used the fallback"
            return out
        return ParsedMessage(content=text.strip(), raw=text,
                             parse_error=f"{why}; no fallback for this model, so tool calls "
                                         f"were not extracted")

    if vllm_parser is None:
        if fallback:
            return parse_fallback(text, id_prefix=id_prefix)
        return ParsedMessage(content=text.strip(), raw=text,
                             parse_error="no vLLM tool parser for this model; tool calls "
                                         "were not extracted")
    request = None
    if tools:
        from types import SimpleNamespace
        request = SimpleNamespace(tools=tools, tool_choice="auto")
    try:
        info = vllm_parser.extract_tool_calls(text, request=request)
    except Exception as e:                                     # noqa: BLE001
        return _gave_up(f"vllm parser raised {type(e).__name__}: {e}")

    calls = []
    for n, c in enumerate(getattr(info, "tool_calls", None) or []):
        fn = getattr(c, "function", None)
        name = str(getattr(fn, "name", "") or "")
        # THE SAME RULE THE FALLBACK APPLIES, because vLLM's parser does not apply it either.
        #     vLLM's mistral parser splits on `[TOOL_CALLS]` and does not require the payload
        #     to be a JSON array, so a generation in the WRONG tool-call dialect makes the
        #     whole remainder the name. Measured, job 956575: the model emitted
        #     `[TOOL_CALLS]read_file` followed by Anthropic-style XML
        #     (`<invoke name=...><parameter ...></tool_calls>`), and the name came back as
        #     `tool_calls>\n<invoke name="read_file">...`. Encoded into the history it then
        #     raised InvalidFunctionCallException on EVERY subsequent turn, killing the
        #     episode -- the exact failure the parse-time check was added to prevent, which
        #     until now only guarded the fallback path.
        if not _VALID_TOOL_NAME.fullmatch(name):
            return _gave_up(f"vllm parser returned a name mistral_common will reject "
                            f"({name[:60]!r})")
        cid = str(getattr(c, "id", "") or "")
        if not _VALID_TOOL_ID.fullmatch(cid):
            # vLLM's own parser generates nine alphanumerics, so this is belt and braces --
            # but an id is validated on every later turn exactly like a name, and REPAIRING it
            # keeps a well-formed call that dropping would throw away.
            cid = _tool_call_id(f"{id_prefix}:{n}:{name}")
        # ARGUMENTS MUST BE JSON, AND `or "{}"` IS NOT A FALLBACK -- IT IS DATA LOSS.
        #     The fallback parser validates (`_split_calls` does `json.loads(obj)`) and pulls
        #     the first BALANCED object, so trailing prose cannot break it. vLLM's parser does
        #     neither, and this line then turned anything unparseable into empty arguments.
        #     Measured over 1,023 sessions of job 960143: 588 calls arrived with argument
        #     strings that are not JSON (226 "Invalid control character", 232 "Expecting ','
        #     delimiter", 45 "Invalid \escape", 24 "Unterminated string"), several with prose
        #     glued on -- `...\end{document}\n\nNow, let me write the file properly:`. The
        #     harness then reported `write_file: Invalid arguments ... input_value={}` ~1,145
        #     times: the model had written a whole Lean file and the tool received nothing.
        #
        #     So: take the arguments as given if they parse; otherwise recover the first
        #     balanced object the way the fallback does; and if THAT fails, hand the whole
        #     message to the fallback parser rather than inventing empty arguments. Dropping
        #     to the fallback is what the two checks above already do for a bad name -- an
        #     unparseable argument blob is the same class of defect.
        args = getattr(fn, "arguments", "") or ""
        if isinstance(args, (dict, list)):
            args = json.dumps(args, ensure_ascii=False)
        args = str(args)
        if args.strip():
            try:
                json.loads(args)
            except Exception:                                   # noqa: BLE001
                try:
                    recovered = _first_json_object(args)
                    json.loads(recovered)
                    args = recovered
                except Exception:                               # noqa: BLE001
                    return _gave_up(f"vllm parser returned non-JSON arguments for {name!r} "
                                    f"({args[:60]!r})")
        else:
            args = "{}"
        calls.append({"id": cid,
                      "type": "function",
                      "function": {"name": name, "arguments": args}})
    out = ParsedMessage(content=(getattr(info, "content", None) or "").strip(),
                        tool_calls=calls, raw=text)
    # vLLM's tool parser does not split reasoning; the reasoning parser is a separate object.
    # Recovering it with the fallback's rule keeps the two halves in one place and cannot
    # affect tool calls, which have already been extracted above.
    think = _ANY_THINK_RE.search(text)
    if think:
        out.reasoning = think.group(1).strip()
    return out


def parity_check(samples: list[str], tokenizer: Any, name: str = "mistral") -> list[str]:
    """Assert vLLM's `name` parser loads and, for `mistral`, that our fallback agrees with it.

    Returns a list of problems, empty when there are none. Run by `interleave.py verify` on a
    host that has vLLM; a disagreement means the fallback must not be used, because the agent
    would receive a different message shape than the one the harness was evolved against.
    """
    vp = load_vllm_parser(tokenizer, name)
    if vp is None:
        why = "; ".join(getattr(load_vllm_parser, "problems", []) or ["no reason recorded"])
        return [f"vLLM's {name!r} tool parser could not be loaded, so tool calls could not be "
                f"extracted during RL. Tried {list(_VLLM_PARSER_PATHS)} -- {why}"]
    if name != "mistral":
        return []
    problems = []
    for i, text in enumerate(samples):
        a, b = parse_fallback(text), parse(text, vllm_parser=vp)
        names_a = [c["function"]["name"] for c in a.tool_calls]
        names_b = [c["function"]["name"] for c in b.tool_calls]
        if names_a != names_b:
            problems.append(f"sample {i}: tool names differ: {names_a} vs {names_b}")
            continue
        for j, (x, y) in enumerate(zip(a.tool_calls, b.tool_calls)):
            if _args(x) != _args(y):
                problems.append(f"sample {i} call {j} ({names_a[j]}): arguments differ")
    return problems


def _args(call: dict) -> Any:
    raw = call["function"]["arguments"]
    try:
        return json.loads(raw) if isinstance(raw, str) else raw
    except Exception:                                          # noqa: BLE001
        return raw
