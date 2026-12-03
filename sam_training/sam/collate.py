"""Prompts, tokenization, and batches.

CE sequence:   [ prompt(NL) ] [PRED] [ gold Lean ][EOS]
               <---- masked ----><--- supervised --->

[PRED] sits between the views so causal masking gives z_NL from the CE forward for free;
its position is also the one that predicts the first Lean token. z_FL comes from a
separate pass over the Lean alone (see model.SAM.forward).

Truncation keeps the FRAME. The chat template wraps the prompt in a head (settings block,
[INST], the instruction) and a tail ([/INST]); cutting either changes the task. So when a
prompt is too long, NL tokens are dropped from the LEFT and head and tail survive.
"""

import os
import random

import torch

_MARK = "SAM_NL"      # private-use char: never produced by a tokenizer template


def render_prompt(tok, nl, instruction=""):
    """The prompt string: chat template (reasoning off) around instruction + NL.

    reasoning_effort="none" matches the RL setup: under "high"
    the template expects a [THINK] block, and training bare Lean into it teaches the
    model not to reason.
    """
    body = f"{instruction}\n\n{nl}" if instruction else nl
    if not getattr(tok, "chat_template", None):
        return body
    msg = [{"role": "user", "content": body}]
    try:
        return tok.apply_chat_template(msg, add_generation_prompt=True, tokenize=False,
                                       reasoning_effort=os.environ.get("SAM_REASONING", "none"))
    except TypeError:
        return tok.apply_chat_template(msg, add_generation_prompt=True, tokenize=False)


def _ids(tok, text):
    # add_special_tokens=False everywhere: the template emits BOS itself.
    return tok(text, add_special_tokens=False)["input_ids"]


def _frame(tok, instruction):
    """(head, tail) strings around the NL, or None if the template mangles the marker."""
    r = render_prompt(tok, _MARK, instruction)
    i = r.find(_MARK)
    return (r[:i], r[i + len(_MARK):]) if i >= 0 else None


def prompt_ids(tok, nl, instruction="", max_tokens=0):
    """-> (ids, truncated). Untruncated prompts are tokenized as ONE string, exactly as
    training sees them; only an over-long one is rebuilt as head + NL[-room:] + tail."""
    ids = _ids(tok, render_prompt(tok, nl, instruction))
    if not max_tokens or len(ids) <= max_tokens:
        return ids, False
    fr = _frame(tok, instruction)
    if fr is None:
        return ids[-max_tokens:], True
    head, tail = _ids(tok, fr[0]), _ids(tok, fr[1])
    room = max_tokens - len(head) - len(tail)
    if room <= 0:
        return ids[-max_tokens:], True
    return head + _ids(tok, nl)[-room:] + tail, True


def _budget(nl_ids, fl_ids, max_len):
    """Fit NL + [PRED] + FL + EOS into max_len. FL is the target and is kept whole while
    it fits; NL gives way first."""
    room = max(max_len - 2, 0)
    half = room // 2
    fl = fl_ids[:half] if (len(fl_ids) > half and nl_ids) else fl_ids[:room]
    nl = nl_ids[-(room - len(fl)):] if room - len(fl) > 0 else []
    return nl, fl


class Encoded:
    __slots__ = ("pair", "ids", "labels", "pred_at", "fl", "nl_truncated", "fl_truncated")

    def __init__(self, pair, ids, labels, pred_at, fl, nl_truncated, fl_truncated):
        self.pair, self.ids, self.labels, self.pred_at, self.fl = pair, ids, labels, pred_at, fl
        self.nl_truncated, self.fl_truncated = nl_truncated, fl_truncated

    @property
    def n_ce(self):
        return len(self.ids)


def encode(pairs, tok, max_len, pred_id, instruction=""):
    """Tokenize every pair once. Truncation is recorded per example, never silent."""
    eos = tok.eos_token_id
    out = []
    for p in pairs:
        nl_full = _ids(tok, render_prompt(tok, p.nl, instruction))
        fl_full = _ids(tok, p.fl)
        nl, fl = _budget(nl_full, fl_full, max_len)
        nl_tr, fl_tr = len(nl) < len(nl_full), len(fl) < len(fl_full)
        if nl_tr and nl:
            nl, _ = prompt_ids(tok, p.nl, instruction, len(nl))   # same length, frame kept
        ids = nl + [pred_id] + fl + [eos]
        labels = [-100] * (len(nl) + 1) + fl + [eos]              # supervise the answer only
        out.append(Encoded(p, ids, labels, len(nl), fl or [eos], nl_tr, fl_tr))
    return out


def stats(encoded):
    """What --max-len did to the corpus. Logged at step 0, so a truncating run says so."""
    n = [e.n_ce for e in encoded]
    n.sort()
    return {"n": len(encoded),
            "nl_truncated": sum(e.nl_truncated for e in encoded),
            "fl_truncated": sum(e.fl_truncated for e in encoded),
            "len_p50": n[len(n) // 2] if n else 0,
            "len_p99": n[int(0.99 * (len(n) - 1))] if n else 0,
            "len_max": n[-1] if n else 0}


def collate(items, tok, pad_id=None):
    """A list of Encoded -> tensors for one step."""
    eos = tok.eos_token_id
    if pad_id is None:       # not `pad or eos`: id 0 is a valid pad and is falsy
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos
    n = max(len(e.ids) for e in items)
    m = max(len(e.fl) for e in items)
    return {
        "input_ids": torch.tensor([e.ids + [pad_id] * (n - len(e.ids)) for e in items]),
        "attention_mask": torch.tensor([[1] * len(e.ids) + [0] * (n - len(e.ids)) for e in items]),
        "labels": torch.tensor([e.labels + [-100] * (n - len(e.labels)) for e in items]),
        "pred_idx": torch.tensor([e.pred_at for e in items]),
        "fl_ids": torch.tensor([e.fl + [pad_id] * (m - len(e.fl)) for e in items]),
        "fl_mask": torch.tensor([[1] * len(e.fl) + [0] * (m - len(e.fl)) for e in items]),
        "fl_last_idx": torch.tensor([len(e.fl) - 1 for e in items]),
    }


def make_batches(encoded, batch_size, seed=0, max_tokens=0, min_batch=2):
    """Group by length, then cap each batch by a padded-token budget.

    Length bucketing avoids padding waste but concentrates the longest sequences into one
    batch, and that batch sets peak memory. `min_batch` keeps InfoNCE defined.
    """
    order = sorted(encoded, key=lambda e: e.n_ce)
    batches, cur = [], []
    for e in order:
        trial = cur + [e]
        if cur and max_tokens and max(x.n_ce for x in trial) * len(trial) > max_tokens \
                and len(cur) >= min_batch:
            batches.append(cur)
            cur = [e]
        else:
            cur = trial
            if len(cur) >= batch_size:
                batches.append(cur)
                cur = []
    if cur:
        batches.append(cur)
    batches = _repair_short(batches, min_batch, max_tokens)
    random.Random(seed).shuffle(batches)     # mixed lengths over time, homogeneous within
    return batches


def epoch_order(n, seed, epoch):
    """The order in which epoch `epoch` visits the `n` batches: a permutation that is a pure
    function of (seed, epoch), so every rank and every resumed hop derive the same one and a
    resume position (epoch, batch index) stays meaningful. Composition is fixed by
    make_batches (length bucketing); only the ORDER changes between epochs."""
    order = list(range(n))
    random.Random(f"{seed}:epoch{epoch}").shuffle(order)
    return order


def order_digest(groups, seed, epochs):
    """{epoch: sha256 of the uuid sequence that epoch trains on}. Written to the manifest so two
    arms can prove post hoc that they saw the same data in the same order."""
    import hashlib
    out = {}
    for epoch in range(epochs):
        h = hashlib.sha256()
        for bi in epoch_order(len(groups), seed, epoch):
            for e in groups[bi]:
                h.update(e.pair.uuid.encode())
                h.update(b"\x00")
            h.update(b"\x01")
        out[str(epoch)] = h.hexdigest()
    return out


def _repair_short(batches, min_batch, max_tokens):
    """Fold away batches smaller than `min_batch`: merge into the previous one when the
    budget holds, otherwise drop it. Losing <=1 example per epoch beats an undefined
    InfoNCE at the end of an epoch, hours in."""
    out = []
    for b in batches:
        if len(b) >= min_batch or not out:
            out.append(b)
            continue
        merged = out[-1] + b
        if not max_tokens or max(x.n_ce for x in merged) * len(merged) <= max_tokens:
            out[-1] = merged
    return out


def build(pairs, tok, max_len, pred_id, batch_size, seed=0, max_tokens=0, instruction=""):
    """pairs -> (batches, truncation stats)."""
    enc = encode(pairs, tok, max_len, pred_id, instruction)
    return [collate(b, tok) for b in make_batches(enc, batch_size, seed, max_tokens)], stats(enc)
