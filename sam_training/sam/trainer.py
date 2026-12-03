"""The training loop. L = CE + lambda * InfoNCE, one AdamW group.

The base is never sharded: within a process it is spread over the visible GPUs (and host
RAM) by `device_map`, and across processes each rank holds its own copy. Data parallelism
is therefore three lines: broadcast the trainable init, all-reduce the trainable
gradients at each step, and (optionally) gather the InfoNCE embeddings. Resume is exact:
trainable weights, optimizer moments, RNG and the position in the epoch are restored, and
a resume that would change the LR schedule is refused.
"""

import json
import math
import os
import time

import torch
from torch.optim import AdamW

from . import dist as D
from . import losses
from .collate import epoch_order
from .model import save_trainable, trainable


def flops_per_step(active_params, n_tokens):
    """fwd+bwd ~ 6 * active * tokens; both passes carry gradients."""
    return 6 * active_params * n_tokens


def cosine_lr(step, total, warmup, peak):
    if step < warmup:
        return peak * step / max(warmup, 1)
    t = (step - warmup) / max(total - warmup, 1)
    return peak * 0.5 * (1 + math.cos(math.pi * min(t, 1.0)))


def _save_state(ckpt, model, opt, step, epoch, batch, schedule):
    """The exact resume point. Written ATOMICALLY: state.pt.tmp -> os.replace, then progress.
    A walltime kill inside the ~1 s write would otherwise leave a truncated state.pt as the
    only resume point, and every later hop of a dependency chain would load it and die.
    Progress is written after state, so a kill between the two leaves a consistent older pair."""
    ckpt.mkdir(parents=True, exist_ok=True)
    tmp = ckpt / "state.pt.tmp"
    torch.save({"model": {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad},
                "optim": opt.state_dict(), "schedule": schedule,
                "cpu_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},
               tmp)
    os.replace(tmp, ckpt / "state.pt")
    ptmp = ckpt / "progress.json.tmp"
    ptmp.write_text(json.dumps({"step": step, "epoch": epoch, "batch": batch}))
    os.replace(ptmp, ckpt / "progress.json")


def _load_state(ckpt, model, opt, schedule):
    blob = torch.load(ckpt / "state.pt", map_location="cpu", weights_only=False)
    named = dict(model.named_parameters())
    unexpected = [k for k in blob["model"] if k not in named]
    if unexpected:
        raise ValueError(f"checkpoint keys absent from the model: {unexpected[:4]}")
    with torch.no_grad():
        for k, v in blob["model"].items():
            named[k].copy_(v.to(named[k].device))
    opt.load_state_dict(blob["optim"])
    if blob.get("schedule") != schedule:
        diff = {k: (blob["schedule"].get(k), schedule.get(k)) for k in schedule
                if blob["schedule"].get(k) != schedule.get(k)}
        raise SystemExit(f"resume would change the LR schedule (was, now): {diff}. Re-run "
                         "with the original values, or train a fresh --out.")
    torch.set_rng_state(blob["cpu_rng"])
    if blob["cuda_rng"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(blob["cuda_rng"])
    p = json.loads((ckpt / "progress.json").read_text())
    return p["step"], p["epoch"], p["batch"]


def _host_mem():
    """Host headroom, and how much of the GPU's NUMA node the kernel still holds free,
    logged to metrics.jsonl."""
    out = {}
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                out["sys/host_avail_gb"] = int(line.split()[1]) / 1e6
        for line in open("/sys/devices/system/node/node1/meminfo"):
            if "MemFree:" in line:
                out["sys/numa1_free_gb"] = int(line.split()[3]) / 1e6
    except OSError:
        pass
    return out


def train(model, batches, args, log, active_params, n_gpus, out, on_epoch_end=None):
    """`on_epoch_end(epoch, step)` runs after each epoch (val loss, retrieval, checkpoint).

    Loss alone cannot compare the arms: SFT and SAM losses are not commensurable and a
    collapsed alignment lowers the loss. Accuracy comes from the eval job on the epoch
    checkpoints this loop writes.
    """
    device = model.base.device
    params = trainable(model)
    D.broadcast_trainable(params)          # identical random init on every DP rank
    opt = AdamW(params, lr=args.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=args.weight_decay)
    total = max(len(batches) * args.epochs // args.grad_accum, 1)
    warmup = int(args.warmup_ratio * total)
    # The resume guard compares this dict. Beyond the LR schedule it pins the recipe: a
    # resume that silently changed lambda, the seed (= the data order), the batch or the
    # length budgets into the same run dir would corrupt the arm without any error.
    schedule = {"total": total, "warmup": warmup, "lr": args.lr, "epochs": args.epochs,
                "grad_accum": args.grad_accum, "n_batches": len(batches),
                "order": "per-epoch-v1"}
    for k in ("seed", "lam", "temperature", "batch_size", "max_len", "max_tokens", "clip",
              "lora_dropout", "weight_decay", "proj_depth"):
        schedule[k] = getattr(args, k, None)
    # Data source, pinned only when it is not the default, so older state.pt files still resume.
    if getattr(args, "train_source", "mathlib") != "mathlib":
        schedule["train_source"] = args.train_source
        schedule["mizar_judged_only"] = bool(getattr(args, "mizar_judged_only", False))

    ckpt = out / "state"
    step, start_epoch, start_batch = 0, 0, 0
    if args.resume and (ckpt / "progress.json").is_file():
        step, start_epoch, start_batch = _load_state(ckpt, model, opt, schedule)
        print(f"[sam] resumed at epoch {start_epoch} batch {start_batch} (step {step})", flush=True)
        # The interruption may have landed between the resume point and the epoch-end
        # export; the epoch checkpoint the eval job needs is then missing, so redo it.
        if (start_batch == 0 and start_epoch > 0 and on_epoch_end is not None
                and (D.is_main() or getattr(args, "tp", False))
                and not (out / "ckpt" / f"epoch{start_epoch}" / "heads.pt").is_file()):
            print(f"[sam] epoch {start_epoch} artifacts missing; re-running its epoch-end step", flush=True)
            on_epoch_end(start_epoch, step)
        D.barrier()

    model.train()
    # Quiesce before the first step. Model setup under tensor parallelism issues collectives
    # (sharding, the TP wrappers' first rendezvous); a rank that reaches the loop while
    # another is still finishing them queues its H2D copy behind an unfinished NCCL op on
    # its own stream, and `batch.to(device)` blocks forever with the GPU spinning at 100%.
    # One barrier + one sync makes the start ordered instead of racing.
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    D.barrier()
    D.set_timeout()                    # startup collectives passed the short budget; training gets the long one
    if D.is_main():
        print(f"[sam] startup collectives complete; watchdog now {os.environ.get('SAM_DIST_TIMEOUT_MIN', '60')} min", flush=True)
    t0, tok_acc, flop_acc, micro = time.time(), 0, 0.0, 0
    for epoch in range(start_epoch, args.epochs):
        # Each epoch visits the (fixed-composition) batches in its own seed-derived order; a
        # resume re-derives the same permutation, so `start_batch` indexes the same sequence.
        order = epoch_order(len(batches), getattr(args, "seed", 0), epoch)
        for i, bi in enumerate(order):
            if epoch == start_epoch and i < start_batch:
                continue
            batch = batches[bi]
            _trace = getattr(args, "trace_steps", 0) and micro < args.trace_steps and D.is_main()
            if _trace:
                print(f"[trace] micro {micro} ENTER shape={tuple(batch['input_ids'].shape)} "
                      f"device={device}", flush=True)
            batch = {k: v.to(device) for k, v in batch.items()}
            if _trace:
                torch.cuda.synchronize()
                print(f"[trace] micro {micro} ON-DEVICE, entering forward", flush=True)
                _t = time.time()
            ce, z_nl, z_fl = model(batch, need_fl=args.lam > 0)
            if _trace:
                torch.cuda.synchronize()
                print(f"[trace] micro {micro} shape={tuple(batch['input_ids'].shape)} "
                      f"fwd={time.time()-_t:.1f}s", flush=True); _t = time.time()
            if args.lam > 0:
                align = losses.infonce(z_nl, z_fl, args.temperature, gather=getattr(args, "gather", False))
                loss = ce + args.lam * align
            else:
                align = torch.zeros((), device=ce.device)
                loss = ce
            (loss / args.grad_accum).backward()
            if _trace:
                torch.cuda.synchronize()
                print(f"[trace] micro {micro} bwd={time.time()-_t:.1f}s "
                      f"peak={torch.cuda.max_memory_allocated()/2**30:.1f}GiB", flush=True)
            micro += 1
            n_tok = int(batch["attention_mask"].sum()) + (int(batch["fl_mask"].sum()) if args.lam > 0 else 0)
            tok_acc += n_tok
            flop_acc += flops_per_step(active_params, n_tok)

            if micro % args.grad_accum != 0 and i != len(batches) - 1:
                continue
            if _trace:
                torch.cuda.synchronize(); _t = time.time()
            D.allreduce_grads(params)      # the whole data-parallel synchronisation
            if _trace:
                torch.cuda.synchronize()
                print(f"[trace] allreduce={time.time()-_t:.1f}s", flush=True)
            gnorm = torch.nn.utils.clip_grad_norm_(params, args.clip)
            step += 1
            lr = cosine_lr(step, total, warmup, args.lr)
            for g in opt.param_groups:
                g["lr"] = lr
            opt.step()
            opt.zero_grad(set_to_none=True)

            if step % args.log_every == 0:
                dt = time.time() - t0
                # Under DATA parallelism each rank consumed a DIFFERENT batch, so the work
                # done is world_size x what this rank counted. Under TENSOR parallelism the
                # ranks are one model chewing the SAME tokens, so multiplying would report
                # 8x the throughput that actually happened.
                span = 1 if getattr(args, "tp", False) else D.world()
                achieved = flop_acc * span / dt / 1e12
                # TP consistency check, a SYMMETRIC collective every rank reaches: under
                # tensor parallelism all ranks hold the same batch and must compute the same
                # CE. max(ce) - min(ce) across ranks should be ~0 (bf16 atomics: ~1e-6). Larger
                # means the ranks' hidden states diverged and the expert all-reduce is summing
                # partials of DIFFERENT inputs -- silent result corruption. Logged, not asserted.
                spread = None
                if D.world() > 1:
                    pair = torch.stack([ce.detach().float(), -ce.detach().float()])
                    torch.distributed.all_reduce(pair, op=torch.distributed.ReduceOp.MAX)
                    spread = float(pair[0] + pair[1])

                def _log():
                    m = {"train/loss": float(loss.detach()), "train/ce": float(ce.detach()),
                         "train/align": float(align.detach()), "train/grad_norm": float(gnorm),
                         "lr": lr, "epoch": epoch + (i + 1) / max(len(batches), 1),
                         "tokens_per_s": tok_acc * span / dt, "tflops": achieved,
                         "mfu": achieved / (args.peak_tflops * max(n_gpus, 1)),
                         "seq_len": int(batch["input_ids"].shape[1]), "batch": int(batch["input_ids"].shape[0])}
                    if torch.cuda.is_available():
                        m["sys/mem_alloc_gb"] = max(torch.cuda.max_memory_allocated(d) for d in range(torch.cuda.device_count())) / 1e9
                        m["sys/mem_reserved_gb"] = max(torch.cuda.max_memory_reserved(d) for d in range(torch.cuda.device_count())) / 1e9
                        m["sys/hbm_free_gb"] = torch.cuda.mem_get_info()[0] / 1e9
                    m |= _host_mem()
                    if args.lam > 0:
                        m.update({f"train/{k}": v for k, v in losses.diagnostics(z_nl, z_fl).items()})
                    if spread is not None:
                        m["train/rank_ce_spread"] = spread
                    if log is not None:
                        log.log(m, step)

                # Rank 0 logs, everyone rendezvous (see dist.on_main), so no rank runs ahead
                # into a collective that carries the NCCL watchdog.
                D.on_main(_log)
                t0, tok_acc, flop_acc = time.time(), 0, 0.0

            if args.save_every and step % args.save_every == 0:
                # Resume point and a loadable checkpoint (adapter/ + heads.pt). materialize_pred
                # runs on EVERY rank so the replicated embedding tables stay identical; rank 0 writes.
                model.materialize_pred()

                def _save():
                    _save_state(ckpt, model, opt, step, epoch, i + 1, schedule)
                    save_trainable(model, out)
                    print(f"[sam] step {step}: checkpoint -> {out}", flush=True)

                D.on_main(_save)

        # Resume point FIRST, then the epoch-end diagnostics and checkpoint export: a job
        # killed during val loss / retrieval must not lose the epoch it just finished.
        # Every rank materialises [PRED] (replicated tables stay identical); rank 0 writes.
        model.materialize_pred()
        D.on_main(_save_state, ckpt, model, opt, step, epoch + 1, 0, schedule)
        # on_epoch_end runs forwards (val loss, retrieval). Under tensor parallelism those
        # are COLLECTIVES, so every rank must reach them or rank 0 blocks in a collective
        # no one joins; it writes and logs internally under D.is_main(). Without TP the
        # ranks are independent replicas and rank 0 alone is enough.
        if on_epoch_end is not None and (D.is_main() or getattr(args, "tp", False)):
            on_epoch_end(epoch + 1, step)
            model.train()
        D.barrier()
        t0, tok_acc, flop_acc = time.time(), 0, 0.0
    return model
