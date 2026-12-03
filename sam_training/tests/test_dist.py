#!/usr/bin/env python3
"""Multi-process (gloo, CPU) checks for the data-parallel path. ~20 s, no GPU.

The failure modes are invisible in one process: gathering over ranks that hold IDENTICAL
batches feeds duplicates of every pair in as negatives; unequal batch counts hang the
gradient all-reduce; an un-broadcast random init makes the ranks train different heads.
"""

import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

WORLD = 2


def _run(rank, init_file, fn_name, out_dir):
    os.environ["WORLD_SIZE"] = str(WORLD)
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=WORLD)
    try:
        torch.save(globals()[fn_name](rank), Path(out_dir) / f"rank{rank}.pt")
    finally:
        dist.destroy_process_group()


def _spawn(fn_name):
    with tempfile.TemporaryDirectory() as d:
        mp.spawn(_run, args=(str(Path(d) / "init"), fn_name, d), nprocs=WORLD, join=True)
        return [torch.load(Path(d) / f"rank{r}.pt", weights_only=False) for r in range(WORLD)]


def _w_shard(rank):
    from sam import dist as D
    return {"count": len(D.shard(list(range(7)))), "items": D.shard(list(range(7)))}


def _w_gather_grad(rank):
    """Ranks hold DIFFERENT sizes (3 and 5 rows): the gather must pad, trim, and offset."""
    from sam import dist as D
    n = 3 + 2 * rank
    z = torch.full((n, 4), float(rank), requires_grad=True)
    g, off = D.gather_with_grad(z)
    (g[off:off + n] * 2).sum().backward()                       # grad only through my own slice
    return {"rows": g.size(0), "off": off, "unique": torch.unique(g[:, 0]).tolist(),
            "grad": z.grad.clone(), "n": n}


def _w_infonce(rank):
    from sam import losses
    torch.manual_seed(100 + rank)
    n = 3 + rank                                                # uneven batches across ranks
    a = torch.randn(n, 8, requires_grad=True)
    b = (a.detach() + 0.01 * torch.randn(n, 8)).requires_grad_(True)
    loss = losses.infonce(a, b, 0.5, gather=True)
    loss.backward()
    return {"loss": float(loss), "finite": bool(torch.isfinite(a.grad).all())}


def _w_allreduce_and_broadcast(rank):
    from sam import dist as D
    p = torch.nn.Parameter(torch.full((4,), float(rank + 1)))
    D.broadcast_trainable([p])
    after_bcast = p.detach().clone()
    p.grad = torch.full((4,), float(rank * 10))
    D.allreduce_grads([p])
    return {"bcast": after_bcast, "grad": p.grad.clone()}


def _w_probe_flat_broadcast(rank):
    """probe + the two-budget timeout switch run on gloo; the flat broadcast must restore
    every tensor's own shape and dtype from the one buffer."""
    from sam import dist as D
    D.probe()
    D.set_timeout()
    a = torch.nn.Parameter(torch.full((4,), float(rank + 1)))
    b = torch.nn.Parameter(torch.full((2, 3), float(10 * (rank + 1)), dtype=torch.float16))
    D.broadcast_trainable([a, b])
    return {"a": a.detach().clone(), "b": b.detach().clone(), "b_dtype": str(b.dtype)}


class TestDistributed(unittest.TestCase):
    def test_shard_equal_counts_cover_everything(self):
        res = _spawn("_w_shard")
        self.assertEqual({r["count"] for r in res}, {4})
        self.assertEqual({x for r in res for x in r["items"]}, set(range(7)))

    def test_gather_widens_uneven_sizes_and_grads_flow_to_own_slice(self):
        res = _spawn("_w_gather_grad")
        for r in res:
            self.assertEqual(r["rows"], 3 + 5)                                  # 3 from rank 0, 5 from rank 1
            self.assertEqual(r["off"], 0 if r["n"] == 3 else 3)
            self.assertEqual(sorted(r["unique"]), [0.0, 1.0])
            self.assertTrue(torch.equal(r["grad"], torch.full((r["n"], 4), 2.0)))

    def test_infonce_gather_backward(self):
        res = _spawn("_w_infonce")
        for r in res:
            self.assertTrue(r["finite"])
            self.assertGreater(r["loss"], 0.0)

    def test_broadcast_then_averaged_grads(self):
        res = _spawn("_w_allreduce_and_broadcast")
        for r in res:
            self.assertTrue(torch.equal(r["bcast"], torch.full((4,), 1.0)))      # rank 0's init everywhere
            self.assertTrue(torch.equal(r["grad"], torch.full((4,), 5.0)))       # (0 + 10) / 2

    def test_probe_and_flat_broadcast_restore_shapes_and_dtypes(self):
        res = _spawn("_w_probe_flat_broadcast")
        for r in res:
            self.assertTrue(torch.equal(r["a"], torch.full((4,), 1.0)))
            self.assertTrue(torch.equal(r["b"], torch.full((2, 3), 10.0, dtype=torch.float16)))
            self.assertEqual(r["b_dtype"], "torch.float16")


if __name__ == "__main__":
    unittest.main(verbosity=2)
