"""Symmetric InfoNCE, and the diagnostics that catch collapse.

A collapsed representation reports a LOW loss: if g maps everything to one point, matched
cosine -> 1 and the term is a no-op. Only effective_rank shows it, so it is logged every
step next to the loss.
"""

import torch
import torch.nn.functional as F

from . import dist as D


def infonce(z_nl, z_fl, temperature=0.07, gather=False):
    """Matched pair on the diagonal; every other in-batch pair is a negative.

    Bounded by ln(pool): chance is ln(pool), perfect separation is 0. The pool is the
    per-rank batch, widened by `gather=True` to every data-parallel rank's batch (the
    ranks hold DISTINCT batches, see dist.shard). Gradient accumulation does not add
    negatives. B=1 without a gather has one class and zero gradient, so it is refused.
    """
    if z_nl.shape != z_fl.shape or z_nl.ndim != 2:
        raise ValueError(f"expected matching (batch, dim); got {tuple(z_nl.shape)} "
                         f"and {tuple(z_fl.shape)}")
    wide = gather and D.world() > 1
    if z_nl.size(0) < 2 and not wide:
        raise ValueError("InfoNCE needs batch >= 2: gradient accumulation does not create "
                         "negatives, only the per-step batch (and a cross-rank gather) does")
    a = F.normalize(z_nl.float(), dim=-1)
    b = F.normalize(z_fl.float(), dim=-1)
    if wide:
        a_all, offset = D.gather_with_grad(a)
        b_all, _ = D.gather_with_grad(b)
        target = torch.arange(a.size(0), device=a.device) + offset
        return 0.5 * (F.cross_entropy(a @ b_all.T / temperature, target)
                      + F.cross_entropy(b @ a_all.T / temperature, target))
    logits = a @ b.T / temperature
    target = torch.arange(a.size(0), device=a.device)
    return 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target))


@torch.no_grad()
def effective_rank(z, eps=1e-12):
    """exp(entropy of the spectrum) of the L2-normalised, UNCENTRED embeddings.

    Centring inverts the metric: collapsed embeddings centre to ~0, the spectrum becomes
    floating-point noise, and erank reports HIGH exactly when it should report 1.
    """
    s = torch.linalg.svdvals(F.normalize(z.float(), dim=-1))
    p = s / (s.sum() + eps)
    p = p[p > eps]
    return float(torch.exp(-(p * p.log()).sum()))


@torch.no_grad()
def diagnostics(z_nl, z_fl):
    a = F.normalize(z_nl.float(), dim=-1)
    b = F.normalize(z_fl.float(), dim=-1)
    s = a @ b.T
    n = s.size(0)
    gap = float(s.diagonal().mean() - (s.sum() - s.diagonal().sum()) / max(n * n - n, 1))
    return {"erank_nl": effective_rank(z_nl), "erank_fl": effective_rank(z_fl), "gap": gap}
