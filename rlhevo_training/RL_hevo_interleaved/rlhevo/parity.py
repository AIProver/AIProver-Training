"""Does the incremental delta encoding equal the model's own one-shot rendering?

THE INVARIANT THIS GUARDS
    In production the shim never re-renders a conversation. It encodes only the NEW messages
    and appends the engine's sampled tokens verbatim, so that the tokens trained on are exactly
    the tokens sampled. That is only sound if incremental encoding agrees with the template's
    one-shot rendering of the same conversation. If it does not, every trajectory in the run
    carries the same handful-of-tokens-per-turn error, and nothing downstream can see it.

    Run it on the cluster, where the real tokenizer is: `interleave.py verify --parity`.

WHAT CHANGED, AND WHY THE OLD VERSION COULD NOT FAIL
    1. It reported only the FIRST divergence, and excused any divergence landing in an
       assistant span (templates legitimately re-render tool-call JSON). The first divergence
       almost always lands in the first assistant turn -- so an OBSERVATION-span divergence,
       which is the one that means "do not train", was never examined. Now every divergence is
       enumerated and classified, and the verdict depends on the observation spans only.
    2. It rendered an assistant turn with `apply_chat_template([message])` and subtracted
       `apply_chat_template([])`. Mistral's template indexes `messages[0]`, so the empty call
       RAISES -- the check would have died before reporting anything. Now each turn's tokens
       come from a PREFIX SUBTRACTION between two renderings of valid conversations.
    3. Its conversation had no system turn, despite the docstring claiming one, and the
       harness's real prompt is system-first -- the highest-risk boundary went untested.
    4. It never checked the MASK. The mask is the other half of the invariant: 1 exactly on
       sampled assistant tokens, 0 on everything else. Nothing anywhere verified it against a
       real builder.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .tokens import Trace

TOOLS = [{"type": "function", "function": {
    "name": "m_lean_goal", "description": "Proof goal at a line.",
    "parameters": {"type": "object", "properties": {"line": {"type": "integer"}},
                   "required": ["line"]}}}]


def conversation() -> list[dict]:
    """Every boundary the delta path has to get right, in one conversation.

    System turn (the harness's prompt is system-first), tools, an assistant turn carrying a
    tool call, a tool result, a second assistant turn of plain prose, and a user follow-up.
    """
    return [
        {"role": "system", "content": "You are an expert Lean 4 user. Use the tools."},
        {"role": "user", "content": "Formalize: for all n, n + 0 = n, with its proof."},
        {"role": "assistant", "content": "",
         "tool_calls": [{"id": "c0", "type": "function",
                         "function": {"name": "m_lean_goal", "arguments": '{"line": 3}'}}]},
        {"role": "tool", "name": "m_lean_goal", "tool_call_id": "c0", "content": "no goals"},
        {"role": "assistant", "content": "Writing the theorem now."},
        {"role": "user", "content": "It does not compile. Fix Work.lean."},
    ]


@dataclass
class Divergence:
    """One position where the two encodings disagree, and what kind of position it is."""

    index: int
    in_assistant_span: bool
    incremental: list[int]
    one_shot: list[int]
    incremental_text: str
    one_shot_text: str


@dataclass
class Report:
    agree: bool
    n_incremental: int
    n_one_shot: int
    trained_tokens: int
    response_tokens: int
    divergences: list[Divergence] = field(default_factory=list)
    mask_errors: list[str] = field(default_factory=list)
    note: str = ""

    @property
    def observation_divergences(self) -> list[Divergence]:
        """The ones that matter. A template may re-render an assistant turn's tool-call JSON;
        it may not disagree about an OBSERVATION, because those tokens are conditioning that
        the engine actually saw."""
        return [d for d in self.divergences if not d.in_assistant_span]

    @property
    def ok(self) -> bool:
        return not self.observation_divergences and not self.mask_errors


def check(tokenizer: Any, builder: Any, *, reasoning_effort: str | None = None) -> Report:
    """Compare the two encodings. Returns a report; never raises on a mere difference.

    `builder` is anything satisfying `tokens.TokenBuilder` -- in practice verl's
    `ContinuousTokenBuilder` for the model being trained.
    """
    msgs = conversation()
    kw = {"tools": TOOLS}
    if reasoning_effort:
        # A pinned control variable that lives in the CHAT TEMPLATE, not in sampling. Leanstral's
        # template defaults it to 'none', so omitting it here would compare a rendering the run
        # will never produce.
        kw["reasoning_effort"] = reasoning_effort

    def render(upto: int, generation_prompt: bool) -> list[int]:
        return _ids(tokenizer.apply_chat_template(
            msgs[:upto], tokenize=True, add_generation_prompt=generation_prompt, **kw))

    trace = Trace(builder=builder, tools=TOOLS)
    assistant_spans: list[tuple[int, int]] = []
    note = ""

    trace.open(msgs[:1])                       # the system turn opens the conversation
    for k in range(1, len(msgs)):
        m = msgs[k]
        if m["role"] != "assistant":
            # Observations are ENCODED, exactly as the shim does it.
            trace.observe(msgs[:k + 1])
            continue
        # An assistant turn stands in for a generation. Its tokens are the difference between
        # two renderings of VALID conversations -- never a bare assistant message, and never
        # the empty list, both of which Mistral's template rejects.
        #
        # `before` MUST include the generation prompt. The live stream already contains it (the
        # trace was opened, and every `observe` renders up to the point of generation), so a
        # generation is what follows it. Subtracting a render WITHOUT the generation prompt
        # counts those marker tokens twice and reports a divergence at every assistant turn --
        # which is exactly what the test caught.
        before, after = render(k, True), render(k + 1, False)
        if after[:len(before)] != before:
            # The template re-rendered earlier turns when this one was added. That is a property
            # of the template, not a bug here, and it makes an exact prefix delta impossible --
            # say so rather than reporting a meaningless divergence.
            note = (f"the template re-renders history when message {k} ({m['role']}) is "
                    f"added, so an exact delta for that turn does not exist")
            generated = after[len(before):] if len(after) > len(before) else []
        else:
            generated = after[len(before):]
        start = len(trace.runtime_ids)
        trace.emit(generated)
        assistant_spans.append((start, len(trace.runtime_ids)))

    incremental = list(trace.runtime_ids)
    one_shot = render(len(msgs), True)

    return Report(
        agree=incremental == one_shot,
        n_incremental=len(incremental),
        n_one_shot=len(one_shot),
        trained_tokens=trace.n_trained_tokens,
        response_tokens=trace.n_response_tokens,
        divergences=_divergences(incremental, one_shot, assistant_spans, tokenizer),
        mask_errors=_mask_errors(trace, assistant_spans),
        note=note,
    )


# ---------------------------------------------------------------------------
# internals
# ---------------------------------------------------------------------------
def _ids(out: Any) -> list[int]:
    """apply_chat_template's return, as a flat list of ids.

    transformers 5.x returns a BatchEncoding (return_dict defaults True), so `len(out)` is the
    number of KEYS, not tokens. That artifact is easy to mistake for a broken template.
    """
    if hasattr(out, "input_ids"):
        out = out.input_ids
    elif isinstance(out, dict):
        out = out["input_ids"]
    if hasattr(out, "tolist"):
        out = out.tolist()
    if out and isinstance(out[0], (list, tuple)):
        out = out[0]
    return list(out)


def _divergences(a: list[int], b: list[int], spans: list[tuple[int, int]],
                 tokenizer: Any, limit: int = 8) -> list[Divergence]:
    """EVERY position where the two disagree, up to `limit`, each classified by span.

    Stopping at the first one is what made the old check unable to fail: assistant-span
    divergence is expected, so the first (almost always assistant) divergence masked all the
    observation-span ones behind it.
    """
    out: list[Divergence] = []
    n = min(len(a), len(b))
    i = 0
    while i < n and len(out) < limit:
        if a[i] == b[i]:
            i += 1
            continue
        lo, hi = max(0, i - 4), i + 8
        out.append(Divergence(
            index=i,
            in_assistant_span=any(s <= i < e for s, e in spans),
            incremental=a[lo:hi], one_shot=b[lo:hi],
            incremental_text=_safe_decode(tokenizer, a[lo:hi]),
            one_shot_text=_safe_decode(tokenizer, b[lo:hi])))
        # Resync past this run of differences so the next report is a distinct site, not the
        # next token of the same one.
        while i < n and a[i] != b[i]:
            i += 1
    if len(a) != len(b) and len(out) < limit:
        i = min(len(a), len(b))
        out.append(Divergence(
            index=i,
            in_assistant_span=any(s <= i < e for s, e in spans),
            incremental=a[max(0, i - 4):i + 8], one_shot=b[max(0, i - 4):i + 8],
            incremental_text=f"<length {len(a)}>", one_shot_text=f"<length {len(b)}>"))
    return out


def _mask_errors(trace: Trace, spans: list[tuple[int, int]]) -> list[str]:
    """The mask must be 1 exactly on the sampled assistant spans and 0 everywhere else.

    This is the half of the invariant nothing checked. A mask that has slid by one position
    trains on a Lean compiler message and skips a token the model actually produced, and
    `to_output()` cannot see it -- it only knows the mask is not longer than the stream.
    """
    out = trace.to_output()
    split = len(out.prompt_ids)
    want = [any(s <= i < e for s, e in spans)
            for i in range(split, split + len(out.response_mask))]
    got = [bool(m) for m in out.response_mask]
    if len(want) != len(got):
        return [f"mask length {len(got)} but {len(want)} response positions"]
    bad = [i for i, (w, g) in enumerate(zip(want, got)) if w != g]
    if not bad:
        return []
    return [f"mask disagrees with the sampled spans at {len(bad)} position(s), first at "
            f"response index {bad[0]} (expected {int(want[bad[0]])}, got {int(got[bad[0]])})"]


def _safe_decode(tokenizer: Any, ids: list[int]) -> str:
    try:
        return tokenizer.decode(ids, skip_special_tokens=False)
    except Exception:                                          # noqa: BLE001
        return "<undecodable>"


def render(report: Report) -> str:
    """The report, for a human reading `verify --parity` output."""
    lines = [f"incremental {report.n_incremental} ids vs one-shot {report.n_one_shot} ids",
             f"trained {report.trained_tokens} of {report.response_tokens} response tokens"]
    if report.note:
        lines.append(f"note: {report.note}")
    if report.agree:
        lines.append("the two encodings are IDENTICAL")
    for d in report.divergences:
        where = "assistant span (expected: templates re-render tool-call JSON)" \
            if d.in_assistant_span else "OBSERVATION SPAN -- DO NOT TRAIN"
        lines += [f"divergence at {d.index}: {where}",
                  f"    incremental {d.incremental}  {d.incremental_text!r}",
                  f"    one-shot    {d.one_shot}  {d.one_shot_text!r}"]
    lines += [f"mask: {e}" for e in report.mask_errors]
    lines.append(f"VERDICT: {'PASS' if report.ok else 'FAIL'}")
    return "\n".join(lines)
