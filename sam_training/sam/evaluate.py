"""Generate, then score with the repo's graders. Same code for train-subset, val, and
the zero-shot bar, so the curve you watch is the number you report.

Three predicates, reported separately and never as a bare pass@k:
    compile   elaborates
    ok        elaborates and is not vacuous
    faithful  statement BEq+-equivalent to the gold Lean (only where gold exists)
`ok` and `faithful` are independent: a `sorry` proof can still state the right theorem.
"""

import random
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from . import losses
from .collate import prompt_ids
from .graders import extract_lean


@dataclass
class Generation:
    text: str
    hit_max: bool = False            # no EOS before max_new: the output was cut off
    prompt_truncated: bool = False   # the NL was left-truncated to fit prompt_max
    n_new: int = 0                   # decode steps the batch ran (throughput accounting)


@torch.no_grad()
def generate(model, pairs, instruction="", max_new=2048, prompt_max=16384, temperature=0.0,
             batch_size=8, append_pred=True, top_p=1.0, num_return_sequences=1):
    """NL -> Generation. For a trained arm the prompt is prompt(NL) + [PRED], the exact
    prefix the CE loss was trained against, with the trained [PRED] row written into the
    table first. For the untrained base, `append_pred=False`: it never saw that token, and
    handing it an unused special token could only hurt it; everything else (template,
    instruction, wrapper, caps) is identical."""
    tok = model.tok
    model.materialize_pred()
    base = model.base
    base.eval()
    pad, eos = tok.pad_token_id, tok.eos_token_id
    out = []
    for i in range(0, len(pairs), batch_size):
        chunk = pairs[i:i + batch_size]
        built = [prompt_ids(tok, p.nl, instruction, prompt_max) for p in chunk]
        ids = [b[0] + ([model.pred_id] if append_pred else []) for b in built]
        n = max(len(x) for x in ids)
        # LEFT-pad: right padding would put pads between the prompt and the first new token.
        inp = torch.tensor([[pad] * (n - len(x)) + x for x in ids], device=base.device)
        att = torch.tensor([[0] * (n - len(x)) + [1] * len(x) for x in ids], device=base.device)
        nrs = max(int(num_return_sequences), 1)
        gen = base.generate(input_ids=inp, attention_mask=att, max_new_tokens=max_new,
                            do_sample=temperature > 0,
                            temperature=temperature if temperature > 0 else None,
                            top_p=top_p if temperature > 0 else None,      # baselines: vLLM default 1.0
                            num_return_sequences=nrs if temperature > 0 else 1,
                            eos_token_id=eos, pad_token_id=pad, use_cache=True)
        # HF returns the k draws of input i as rows i*k .. i*k+k-1.
        metas = [b for b in built for _ in range(nrs if temperature > 0 else 1)]
        steps = int(gen.shape[1] - n)
        for g, (_, truncated) in zip(gen, metas):
            new = g[n:].tolist()
            out.append(Generation(text=tok.decode(g[n:], skip_special_tokens=True),
                                  hit_max=eos not in new, prompt_truncated=truncated, n_new=steps))
    return out


@torch.no_grad()
def generate_k(model, pairs, k=1, temperature=1.0, **kw):
    """k samples per problem -> list[list[Generation]]. k=1 is greedy.

    k>1 draws all k in ONE generate call (num_return_sequences): a decode step costs about
    the same for k x the rows, so this is ~k x the throughput of k sequential passes."""
    if k == 1:
        return [[g] for g in generate(model, pairs, temperature=0.0, **kw)]
    flat = generate(model, pairs, temperature=temperature, num_return_sequences=k, **kw)
    return [flat[i * k:(i + 1) * k] for i in range(len(pairs))]


def pass_at_k(n, c, k):
    """Unbiased pass@k (Chen et al. 2021): 1 - C(n-c,k)/C(n,k), as a running product."""
    if k > n:
        return float("nan")
    if n - c < k:
        return 1.0
    p = 1.0
    for i in range(k):
        p *= (n - c - i) / (n - i)
    return 1.0 - p


CATEGORIES = ("empty", "truncated", "no_compile", "compile_only", "sorry+faithful", "ok",
              "ok+faithful")


def faithful(rec):
    """Gated on `compiles`, not `ok`: a `sorry` file elaborates and its statement can
    still be equivalent to gold. `beq` None means UNSCORED, which is not False."""
    return bool(rec.get("compiles")) and bool(rec.get("beq"))


def category(rec):
    if not (rec.get("lean") or "").strip():
        return "truncated" if rec.get("status") == "truncated" or rec.get("hit_max") else "empty"
    if not rec.get("compiles"):
        return "no_compile"
    f = faithful(rec)
    if rec.get("ok"):
        return "ok+faithful" if f else "ok"
    return "sorry+faithful" if f else "compile_only"


def score(gens, pairs, lean, beq=None, ks=(1,), beq_max=0, seed=0):
    """Generations -> (per-problem records, aggregates).

    Every sample of every problem is graded (compile, ok); BEq+ runs on every compiling
    sample whose pair has gold, capped at `beq_max` random samples if set -- a cap makes
    the faithful rate a lower bound and it is named as such.
    """
    flat = [(pi, si, g) for pi, gs in enumerate(gens) for si, g in enumerate(gs)]
    codes, statuses = zip(*(extract_lean(g.text) for _, _, g in flat)) if flat else ((), ())
    verdicts = lean.grade_many(list(codes))
    if any(v.canary_ok is False for v in verdicts):
        raise RuntimeError("the Lean environment failed its canary mid-eval; verdicts are "
                           "not trustworthy and were not recorded")
    samples = []
    for (pi, si, g), code, status, v in zip(flat, codes, statuses, verdicts):
        samples.append({"problem": pi, "sample": si, "raw": g.text, "lean": code,
                        "status": status, "hit_max": g.hit_max,
                        "prompt_truncated": g.prompt_truncated, **v.as_dict(), "beq": None})

    todo = [s for s in samples if s["compiles"] and pairs[s["problem"]].fl] if beq else []
    skipped = 0
    if beq_max and len(todo) > beq_max:
        skipped = len(todo) - beq_max
        todo = random.Random(seed).sample(todo, beq_max)
    for s in todo:
        s["beq"], s["beq_cert"] = beq.equivalent(s["lean"], pairs[s["problem"]].fl)
    for s in samples:
        s["category"] = category(s)

    recs = []
    for pi, (p, gs) in enumerate(zip(pairs, gens)):
        group = [s for s in samples if s["problem"] == pi]
        counts = {"compile": sum(s["compiles"] for s in group),
                  "ok": sum(s["ok"] for s in group),
                  "faithful": sum(faithful(s) for s in group)}
        best = max(group, key=lambda s: (faithful(s), s["ok"], s["compiles"]))
        recs.append({**{k: v for k, v in best.items() if k not in ("problem", "sample")},
                     "uuid": p.uuid, "domain": p.domain, "n": len(group), "counts": counts,
                     "samples": [{k: v for k, v in s.items() if k != "problem"} for s in group]})

    N = max(len(recs), 1)
    cats = [r["category"] for r in recs]
    agg = {
        "n_problems": len(recs), "samples_per_problem": len(gens[0]) if gens else 0,
        "produced_rate": sum(c not in ("empty", "truncated") for c in cats) / N,
        "compile_rate": sum(r["compiles"] for r in recs) / N,
        "ok_rate": sum(r["ok"] for r in recs) / N,
        "prompt_truncated_rate": sum(any(s["prompt_truncated"] for s in r["samples"]) for r in recs) / N,
        "output_truncated_rate": sum(any(s["hit_max"] for s in r["samples"]) for r in recs) / N,
    }
    if beq is not None:
        undetermined = sum(1 for s in samples if s["compiles"] and s["beq"] is None
                           and pairs[s["problem"]].fl)
        hits = sum(faithful(r) for r in recs)
        if undetermined:
            agg["faithful_rate_lower_bound"] = hits / N
            agg["faithful_undetermined"] = undetermined
            agg["beq_skipped_over_cap"] = skipped
        else:
            agg["faithful_rate"] = hits / N
    n = agg["samples_per_problem"]
    names = ["compile", "ok"] + (["faithful"] if beq is not None else [])
    for k in ks:
        if k > n:
            continue
        for name in names:
            agg[f"{name}@{k}"] = sum(pass_at_k(r["n"], r["counts"][name], k) for r in recs) / N
    agg |= {f"cat/{c}": sum(x == c for x in cats) for c in CATEGORIES}
    for d in sorted({r["domain"] for r in recs}):
        rs = [r for r in recs if r["domain"] == d]
        agg[f"compile_rate/{d}"] = sum(r["compiles"] for r in rs) / len(rs)
        agg[f"ok_rate/{d}"] = sum(r["ok"] for r in rs) / len(rs)
        if beq is not None:
            agg[f"faithful_rate/{d}"] = sum(faithful(r) for r in rs) / len(rs)
    return recs, agg


# ---------------------------------------------------------------------------
# Retrieval: does the aligned space rank the gold FL first?
# ---------------------------------------------------------------------------
def _ranks(s, optimistic=False):
    """rank[i] = 1 + #{j != i : s[i,j] >= s[i,i]} -- ties count AGAINST the gold (pessimistic).
    The optimistic variant (strict >) is kept for the audit rows only: under it a fully
    collapsed model, where every cosine is equal, scores R@1 = MRR = 1.0."""
    d = s.diagonal().unsqueeze(1)
    if optimistic:
        return 1 + (s > d).sum(1)
    eye = torch.eye(s.size(0), dtype=torch.bool, device=s.device)
    return 1 + ((s >= d) & ~eye).sum(1)


def alignment_uniformity(a, b, t=2.0):
    """Wang & Isola (2020). Reported together: a constant encoder has perfect alignment,
    a random one perfect uniformity."""
    align = float((a - b).pow(2).sum(1).mean())

    def uni(z):
        d = torch.cdist(z, z).pow(2)
        n = z.size(0)
        off = ~torch.eye(n, dtype=torch.bool, device=z.device)
        return float(torch.log(torch.exp(-t * d[off]).mean())) if n > 1 else float("nan")
    return align, uni(a), uni(b)


@torch.no_grad()
def retrieval(model, pairs, ks=(1, 5, 10), device="cuda", max_len=2048, instruction="", top=5,
              head=True, append_pred=True):
    """Rank NL against every FL in the pool and FL against every NL. Returns (metrics,
    per-pair rows with the neighbours behind each number).

    Runs in eval mode (LoRA dropout off). Per-view length caps are the
    ones training could impose (`collate._budget`: FL up to (max_len-2)//2, NL the rest), so
    the embedded texts are never longer than anything the model was trained to align.
    `head=False` pools the raw hidden state instead of g(.), so the untrained base, the λ=0
    arm (whose head receives no gradient) and the λ>0 arms are compared in one space.
    """
    was_training = bool(getattr(model, "training", False))
    if hasattr(model, "eval"):
        model.eval()
    fl_cap = max((max_len - 2) // 2, 1)
    nl_cap = max(max_len - 2 - fl_cap, 1)
    kw_nl = {} if (head and append_pred) else {"head": head, "append_pred": append_pred}
    kw_fl = {} if head else {"head": head}
    a = F.normalize(model.embed_nl([p.nl for p in pairs], nl_cap + 1, device, instruction, **kw_nl).float(), dim=-1)
    b = F.normalize(model.embed_fl([p.fl for p in pairs], fl_cap, device, **kw_fl).float(), dim=-1)
    if was_training and hasattr(model, "train"):
        model.train()
    s = a @ b.T
    n = s.size(0)
    gold = s.diagonal()
    rank, rank_t = _ranks(s), _ranks(s.T)
    rank_opt = _ranks(s, optimistic=True)
    off = s[~torch.eye(n, dtype=torch.bool, device=s.device)]

    out = {f"R@{k}": float((rank <= k).float().mean()) for k in ks}
    out |= {f"R@{k}_fl2nl": float((rank_t <= k).float().mean()) for k in ks}
    out["MRR"] = float((1.0 / rank.float()).mean())
    out["MRR_fl2nl"] = float((1.0 / rank_t.float()).mean())
    out["gap"] = float(gold.mean() - off.mean())
    out["cos_matched_mean"] = float(gold.mean())
    out["cos_mismatched_mean"] = float(off.mean())
    out["cos_mismatched_std"] = float(off.std()) if off.numel() > 1 else 0.0
    out["cohens_d"] = float((gold.mean() - off.mean()) / (off.std() + 1e-9)) if off.numel() > 1 else float("nan")
    out["rank_p50"] = float(rank.float().median())
    al, un_nl, un_fl = alignment_uniformity(a, b)
    out["wi_alignment"], out["wi_uniformity_nl"], out["wi_uniformity_fl"] = al, un_nl, un_fl
    out["erank_nl"], out["erank_fl"] = losses.effective_rank(a), losses.effective_rank(b)
    out["pool"], out["chance_R@1"] = n, 1.0 / n
    out["head"], out["append_pred"] = bool(head), bool(append_pred)
    for d in sorted({p.domain for p in pairs}):
        m = torch.tensor([p.domain == d for p in pairs], device=s.device)
        out[f"n/{d}"] = int(m.sum())
        for kk in ks:
            out[f"R@{kk}/{d}"] = float((rank[m] <= kk).float().mean())
            out[f"R@{kk}_fl2nl/{d}"] = float((rank_t[m] <= kk).float().mean())
        out[f"MRR/{d}"] = float((1.0 / rank[m].float()).mean())
        out[f"MRR_fl2nl/{d}"] = float((1.0 / rank_t[m].float()).mean())

    k = min(top, n)
    vals, idx = s.topk(k, dim=1)
    masked = s.clone()
    masked.fill_diagonal_(float("-inf"))
    hard_v, hard_i = masked.max(dim=1)
    rows = [{"uuid": p.uuid, "domain": p.domain, "cos_matched": float(gold[i]),
             "rank": int(rank[i]), "rank_fl2nl": int(rank_t[i]), "rank_opt": int(rank_opt[i]),
             "cos_hardest_negative": float(hard_v[i]), "margin": float(gold[i] - hard_v[i]),
             "hardest_uuid": pairs[int(hard_i[i])].uuid, "nl": p.nl, "fl": p.fl,
             "top": [{"rank": r + 1, "cos": float(vals[i, r]), "uuid": pairs[int(idx[i, r])].uuid,
                      "is_gold": int(idx[i, r]) == i, "fl": pairs[int(idx[i, r])].fl}
                     for r in range(k)]}
            for i, p in enumerate(pairs)]
    return out, rows


@torch.no_grad()
def val_loss(model, batches, lam=1.0, temperature=0.07, device="cuda"):
    """The training objective on held-out batches -- no decoding, no Lean. Shows
    overfitting within an arm; never compared across arms."""
    was_training = model.training
    model.eval()
    tot, n = {"loss": 0.0, "ce": 0.0, "align": 0.0}, 0
    for b in batches:
        b = {k: v.to(device) for k, v in b.items()}
        ce, z_nl, z_fl = model(b, need_fl=lam > 0)
        a = (losses.infonce(z_nl, z_fl, temperature)
             if lam > 0 and z_nl.size(0) >= 2 else torch.zeros((), device=ce.device))
        tot["ce"] += float(ce)
        tot["align"] += float(a)
        tot["loss"] += float(ce) + lam * float(a)
        n += 1
    if was_training:
        model.train()
    return {k: v / max(n, 1) for k, v in tot.items()}
