"""Data parallelism WITHOUT sharding the base.

Every rank holds its own copy of the frozen base (on its GPU, spilling into host RAM on a
1-GPU node). The only things that cross the network are the LoRA / head / [PRED]
gradients (~200 MB per step) and the InfoNCE embeddings. No FSDP, no tensor parallelism:
the base is never gathered, and a rank never waits on another rank's forward.

Launch with torchrun (one process per GPU, on one node or many); with no launcher every
function here is a no-op and training is the single-process path.
"""

import os

import torch
import torch.distributed as dist


def env(name, default):
    return int(os.environ.get(name, default))


def init():
    """Join the process group if launched by torchrun / srun. Returns (rank, world).

    Two watchdog budgets. Everything before the first training step -- the probe below,
    the init broadcast, the barriers -- is seconds of collective work, so a rank or link
    that cannot finish it inside SAM_DIST_STARTUP_TIMEOUT_MIN (default 10, which covers
    load skew) is broken, and failing then costs minutes rather than the training budget.
    The trainer raises the timeout to SAM_DIST_TIMEOUT_MIN (set_timeout) once the startup
    collectives have completed.
    """
    world = env("WORLD_SIZE", 1)
    if world > 1 and not dist.is_initialized():
        if torch.cuda.is_available():
            torch.cuda.set_device(env("LOCAL_RANK", 0))
        dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo",
                                timeout=_minutes("SAM_DIST_STARTUP_TIMEOUT_MIN", 10))
        probe()
    return rank(), world


def _minutes(name, default):
    import datetime
    return datetime.timedelta(minutes=int(os.environ.get(name, default)))


def probe():
    """One tiny all-reduce before anything is loaded: every rank and every link answers,
    or the job fails here instead of after the model load."""
    if world() <= 1:
        return
    t = torch.ones(1, device="cuda" if torch.cuda.is_available() else "cpu")
    dist.all_reduce(t)
    if int(t.item()) != world():
        raise RuntimeError(f"collective probe: all-reduce of ones gave {t.item()}, expected {world()}")


def set_timeout(name="SAM_DIST_TIMEOUT_MIN", default=60):
    """The training-phase watchdog. Under tensor parallelism a micro-batch is thousands of
    collectives (36 layers x the routed experts) and the 600 s default kills a run that is
    merely slow, so this budget is generous -- and applied only after the startup
    collectives, where a broken rank shows, have passed under the short one. torchtitan
    raises its timeout the same way after the first step. The tensor-parallel mesh reuses
    the default group (DeviceMesh: a world-sized 1-D mesh), so one call covers it."""
    if dist.is_initialized():
        from torch.distributed.distributed_c10d import _set_pg_timeout
        _set_pg_timeout(_minutes(name, default))


def rank():
    return dist.get_rank() if dist.is_initialized() else 0


def world():
    return dist.get_world_size() if dist.is_initialized() else 1


def is_main():
    return rank() == 0


def barrier():
    if dist.is_initialized():
        dist.barrier()


def on_main(fn, *args, **kwargs):
    """Run `fn` on rank 0 only, then rendezvous. -> fn's result on rank 0, else None.

    Any work only one rank does must be followed by a barrier. Otherwise the other ranks
    block in a collective whose NCCL watchdog can expire while rank 0 is still busy.
    """
    out = fn(*args, **kwargs) if is_main() else None
    barrier()
    return out


def shard(batches, r=None, w=None):
    """This rank's slice of `batches`, padded so every rank holds the SAME count.

    Distinct batches per rank, or the gather would splice duplicates of each pair in as
    InfoNCE negatives. Equal counts, because the gradient all-reduce is a collective and a
    rank with fewer batches would leave the others waiting forever.
    """
    r, w = (rank() if r is None else r), (world() if w is None else w)
    if w <= 1:
        return list(batches)
    mine = batches[r::w]
    per = -(-len(batches) // w)
    i = r
    while len(mine) < per:
        mine.append(batches[i % len(batches)])
        i += w
    return mine


def gather_with_grad(z):
    """All-gather along dim 0 with autograd through every rank's own slice.
    -> (all_rows, my_offset). Ranks may hold DIFFERENT batch sizes at the same step (the
    token budget makes batches uneven), and all_gather needs equal shapes, so each rank
    pads to the largest size, gathers, and trims by the true sizes."""
    if world() <= 1:
        return z, 0
    from torch.distributed.nn.functional import all_gather
    n = torch.tensor([z.size(0)], device=z.device)
    sizes = [int(t) for t in all_gather(n)]
    m = max(sizes)
    padded = torch.cat([z, z.new_zeros(m - z.size(0), *z.shape[1:])], 0) if z.size(0) < m else z
    parts = all_gather(padded.contiguous())
    rows = torch.cat([part[:k] for part, k in zip(parts, sizes)], 0)
    return rows, sum(sizes[:rank()])


def allreduce_grads(params):
    """Average the trainable gradients across ranks (the whole DP synchronisation)."""
    w = world()
    if w <= 1:
        return
    for p in params:
        if p.grad is not None:
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
            p.grad.div_(w)


def broadcast_trainable(params, src=0):
    """Identical initial LoRA/head/[PRED] on every rank (they are random-initialised).
    One broadcast of the flattened trainables rather than one per tensor."""
    if world() <= 1:
        return
    flat = torch.cat([p.data.reshape(-1).float() for p in params])
    dist.broadcast(flat, src=src)
    off = 0
    for p in params:
        n = p.numel()
        p.data.copy_(flat[off:off + n].view_as(p))
        off += n
