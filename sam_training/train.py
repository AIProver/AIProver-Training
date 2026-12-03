#!/usr/bin/env python3
"""Train one SAM arm. Every hyperparameter is a flag; a run is its argv.

    python train.py --model <ckpt> --name l1 --lam 1.0     # SAM
    python train.py --model <ckpt> --name l0 --lam 0.0     # SFT control, identical code path

Writes to $SAM_RUN_ROOT/<name>/:
    config.json          the manifest (argv, resolved args, git commit, counts, params)
    metrics.jsonl        every logged number
    state/               exact resume point (trainable weights, Adam, RNG, position)
    ckpt/epochN/         adapter/ + heads.pt after each epoch (what the eval jobs read)
    adapter/, heads.pt   the final checkpoint (= last epoch), what RL merges
    eval/align_epochN_*  retrieval audit per epoch

Accuracy is NOT computed here: evaluation runs on the epoch checkpoints in separate jobs,
so training never waits on Lean.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

# `kill -USR1 <pid>` on any rank dumps every thread's Python stack to stderr. The only way
# to see where a rank actually is on a compute node: py-spy needs ptrace across job steps,
# which SLURM's security context refuses.
import faulthandler
import signal
faulthandler.register(signal.SIGUSR1, all_threads=True)

from sam import collate, data, evaluate, model as M, report, trainer, wb
from sam import dist as D
from sam.config import CONFIG


HERE = Path(__file__).resolve().parent

# Everything train.py executes: the manifest hashes these so a run's code is identified by
# content, not by the last commit (which may describe a tree that was dirty when the job ran).
CODE_FILES = ["train.py", "sam/__init__.py", "sam/collate.py", "sam/config.py", "sam/data.py",
              "sam/dist.py", "sam/evaluate.py", "sam/losses.py", "sam/model.py", "sam/report.py",
              "sam/trainer.py", "sam/wb.py", "scripts/train.sh", "scripts/train.sbatch",
              "scripts/env.sh"]


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_info():
    """Commit, whether the tree was dirty, which files, and a digest of the diff."""
    def git(*a):
        r = subprocess.run(["git", *a], capture_output=True, text=True, cwd=HERE)
        return r.stdout if r.returncode == 0 else ""
    status = [l.rstrip() for l in git("status", "--porcelain", "--", ".").splitlines() if l.strip()]
    diff = git("diff", "HEAD", "--", ".")
    return {"commit": git("rev-parse", "HEAD").strip() or None, "dirty": bool(status),
            "dirty_files": status[:60],
            "diff_sha256": hashlib.sha256(diff.encode()).hexdigest() if diff else None}


def parse():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--model", required=True, help="HF checkpoint dir (the fused Mistral3 Leanstral one by default)")
    p.add_argument("--name", default="sam", help="arm name; the run dir")
    p.add_argument("--out", default=None, help="run dir; default $SAM_RUN_ROOT/<name>")

    g = p.add_argument_group("objective")
    g.add_argument("--lam", type=float, default=1.0, help="alignment weight; 0 = the SFT control")
    g.add_argument("--temperature", type=float, default=0.07, help="InfoNCE temperature")
    g.add_argument("--proj-dim", type=int, default=512)
    g.add_argument("--proj-depth", type=int, choices=[1, 2], default=2,
                   help="projection head g: 2 = hidden->hidden->GELU->dim (the SAM recipe); 1 = a "
                        "single Linear. With 2 the ~19M-param head can solve in-batch InfoNCE by "
                        "itself and the alignment gradient barely reaches the LoRA; 1 forces it "
                        "into the backbone. Exploratory arm only; keep 2 for the pre-registered sweep.")
    g.add_argument("--instruction", default=CONFIG.instruction)
    g.add_argument("--pred-token", default=CONFIG.pred_token)

    g = p.add_argument_group("model")
    g.add_argument("--lora-r", type=int, default=32)
    g.add_argument("--lora-alpha", type=int, default=64)
    g.add_argument("--lora-dropout", type=float, default=0.0,
                   help="0 by default: under TP the dropout masks desync across ranks, so a "
                        "nonzero rate makes the ranks compute different LoRA outputs for the "
                        "same collective and the model diverges cross-rank.")
    g.add_argument("--grad-checkpoint", type=int, choices=[0, 1], default=0,
                   help="0 disables gradient checkpointing. Under --tp the backward's "
                        "recomputed forward re-runs every per-expert TP collective, and a "
                        "sharded base leaves memory to spare, so 0 is the right trade there.")
    g.add_argument("--tp", action="store_true",
                   help="tensor-parallel the frozen base across the ranks (transformers' own "
                        "tp_plan) instead of giving every rank its own copy. REQUIRED on ClusterA: "
                        "a GH200's HBM is carved out of the node's own 212 GiB (measured ratio "
                        "1.02), so a 222 GiB replica does not fit however it is split between "
                        "GPU and host. Every rank then holds the SAME batch, so batches are not "
                        "rank-sharded and --gather is forced off.")
    g.add_argument("--lora-target", nargs="*", default=[M.ATTN_PATTERN],
                   help="a regex (one string) or module suffixes; default keeps LoRA off the vision tower")
    g.add_argument("--device-map", default="auto",
                   help="'auto': shard the frozen base across the visible GPUs by layer, one process; 'none' = CPU/single device")
    g.add_argument("--gpu-mem", default=None,
                   help="per-GPU budget for the base, e.g. 60GiB; the rest overflows into host RAM (1-GPU nodes)")
    g.add_argument("--cpu-mem", default=None, help="host-RAM budget for the overflow, e.g. 170GiB")
    g.add_argument("--gather", action="store_true", default=True,
                   help="under torchrun: InfoNCE negatives from every rank's batch (ranks hold distinct batches)")
    g.add_argument("--no-gather", dest="gather", action="store_false")
    g.add_argument("--experts-impl", default=None, choices=[None, "eager", "grouped_mm"],
                   help="transformers MoE kernel; grouped_mm replaces the per-expert Python loop")

    g = p.add_argument_group("optim")
    g.add_argument("--lr", type=float, default=1e-4)
    g.add_argument("--weight-decay", type=float, default=0.0)
    g.add_argument("--warmup-ratio", type=float, default=0.03)
    g.add_argument("--clip", type=float, default=1.0)
    g.add_argument("--epochs", type=int, default=2)
    g.add_argument("--batch-size", type=int, default=8, help="sequences per micro-batch = the InfoNCE pool")
    g.add_argument("--grad-accum", type=int, default=2)
    g.add_argument("--max-len", type=int, default=8192, help="prompt + [PRED] + Lean + EOS cap")
    g.add_argument("--max-tokens", type=int, default=16384, help="padded tokens per micro-batch; 0 = off")
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--resume", action="store_true", help="continue from <out>/state")
    g.add_argument("--save-every", type=int, default=100, help="steps between resume points")
    g.add_argument("--trace-steps", type=int, default=0,
                   help="print per-micro-batch fwd/bwd/allreduce seconds for the first N")

    g = p.add_argument_group("data")
    g.add_argument("--domains", nargs="*", default=list(CONFIG.domains))
    g.add_argument("--train-source", choices=["mathlib", "mizar", "both"], default="mathlib",
                   help="mathlib = corpus A (the pre-registered arms); mizar = the distilled "
                        "Mizar set (corpus B, teacher Lean, bare targets); both = A + B")
    g.add_argument("--mizar-judged-only", action="store_true",
                   help="with mizar/both: keep only rows the FormalRx judge marked Aligned")
    g.add_argument("--limit", type=int, default=0, help="probe: cap the train set")
    g.add_argument("--limit-longest", action="store_true",
                   help="with --limit: keep the LONGEST examples, i.e. the memory worst case")
    g.add_argument("--no-strict", dest="strict", action="store_false", default=True)

    g = p.add_argument_group("logging + per-epoch diagnostics (no Lean)")
    g.add_argument("--log-every", type=int, default=10)
    g.add_argument("--peak-tflops", type=float, default=989.0, help="per-GPU bf16 dense peak")
    g.add_argument("--val-loss-n", type=int, default=128, help="held-out problems for val loss; 0 off")
    g.add_argument("--retrieval-pool", type=int, default=512, help="held-out pairs for retrieval; 0 off")
    g.add_argument("--retrieval-ks", type=int, nargs="*", default=[1, 5, 10])
    return p.parse_args()


def main():
    args = parse()


    args.device_map = None if args.device_map in ("", "none", "None") else args.device_map
    rank, world = D.init()
    torch.manual_seed(args.seed)
    out = Path(args.out) if args.out else CONFIG.run_root / args.name
    if (out / "state" / "progress.json").is_file() and not args.resume:
        raise SystemExit(f"{out} already holds a training state; pass --resume or a new --name")
    if D.is_main():
        out.mkdir(parents=True, exist_ok=True)
    D.barrier()
    say = print if D.is_main() else (lambda *a, **k: None)

    pairs = data.load_source(args.train_source, args.domains, args.mizar_judged_only,
                             strict=args.strict)
    sp = data.split(pairs)
    train_pairs, val_pairs = sp["train"], sp["val"]
    say(f"[sam] {len(pairs)} pairs -> {len(train_pairs)} train / {len(val_pairs)} val | "
        f"rank {rank}/{world}", flush=True)

    sam, n_lora = M.build(args.model, args.pred_token, args.lora_r, args.lora_alpha,
                          args.lora_dropout, args.lora_target, args.proj_dim,
                          device_map=None if args.tp else args.device_map,
                          experts_impl=None if args.tp else args.experts_impl,
                          max_memory=None if args.tp else M.max_memory_map(args.gpu_mem, args.cpu_mem),
                          tp_plan="auto" if args.tp else None,
                          grad_checkpoint=bool(args.grad_checkpoint), proj_depth=args.proj_depth)
    # Fuse the MoE experts at train time. The Mistral3 wrapper resolves the experts
    # implementation per sub-class and cannot dispatch grouped_mm, but the experts live in
    # the DeepseekV3 text sub-model, which resolves its own; switch it there through
    # transformers' public setter. Falls back to eager on any failure. SAM_EXPERTS overrides the target kernel.
    want = os.environ.get("SAM_EXPERTS", "grouped_mm")
    try:
        text_model = sam.decoder                          # text tower, past PEFT + the multimodal wrapper
        current = getattr(text_model.config, "_experts_implementation", None)
        if current != want:
            text_model.set_experts_implementation(want)
            say(f"[sam] text tower experts: {current} -> "
                f"{getattr(text_model.config, '_experts_implementation', None)}", flush=True)
        else:
            say(f"[sam] text tower experts already {current}", flush=True)
    except Exception as e:
        say(f"[sam] WARNING could not set experts implementation to {want} "
            f"({type(e).__name__}: {str(e)[:200]}); falling back to eager", flush=True)
        try:
            sam.decoder.set_experts_implementation("eager")
        except Exception:
            pass
    if args.tp:
        say(f"[sam] placement: tensor-parallel over {world} ranks, resident, no offload "
            f"({torch.cuda.memory_allocated()/2**30:.1f} GiB on this rank)", flush=True)
    else:
        say(f"[sam] placement: {M.placement(sam.base)} (modules on gpu / host RAM / disk)", flush=True)
    n_train_p = sum(p.numel() for p in sam.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in sam.parameters())
    n_active = M.active_params(sam)
    say(f"[sam] params: {n_total/1e9:.2f}B total | {n_active/1e9:.2f}B active/token | "
        f"{n_train_p/1e6:.2f}M trainable ({n_lora/1e6:.2f}M lora) | experts_impl="
        f"{getattr(sam.base.config, '_experts_implementation', None)}", flush=True)
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 1
    if torch.cuda.is_available():
        free = [torch.cuda.mem_get_info(i)[0] / 2**30 for i in range(n_gpus)]
        say("[sam] free after load: " + " ".join(f"gpu{i}={f:.0f}G" for i, f in enumerate(free))
            + f" | tightest {min(free):.0f}G", flush=True)
    tok = sam.tok
    say(f"[sam] special ids: bos={tok.bos_token_id} eos={tok.eos_token_id} pad={tok.pad_token_id} "
        f"pred={sam.pred_id}", flush=True)

    enc = collate.encode(train_pairs, tok, args.max_len, sam.pred_id, args.instruction)
    if args.limit:
        enc = sorted(enc, key=lambda e: -e.n_ce)[:args.limit] if args.limit_longest else enc[:args.limit]
    stats = collate.stats(enc)
    longest = stats["len_max"]
    if args.max_tokens and args.max_tokens < 2 * longest:
        raise SystemExit(f"--max-tokens {args.max_tokens} < 2 x the longest sequence ({longest}): "
                         "InfoNCE needs two sequences per batch, so the budget cannot be honoured")
    groups = collate.make_batches(enc, args.batch_size, args.seed, args.max_tokens)
    batches = [collate.collate(b, tok) for b in groups]
    n_built = len(batches)
    if args.tp:
        # Under tensor parallelism the ranks are ONE model, not N replicas: they must all
        # step on the same batch. Sharding them would make each rank compute a different
        # loss for the same collective, and gathering would contribute duplicates of every
        # pair as its own InfoNCE negatives.
        args.gather = False
    else:
        batches = D.shard(batches)                  # distinct batches per DP rank, equal counts
    sz = sorted(int(b["input_ids"].shape[0]) for b in batches)
    worst = max(int(b["input_ids"].shape[0] * b["input_ids"].shape[1]) for b in batches)
    say(f"[sam] {len(enc)} examples -> {n_built} batches ({len(batches)}/rank x {world}) | size min/med/max "
        f"{sz[0]}/{sz[len(sz)//2]}/{sz[-1]} | worst padded tokens {worst} | InfoNCE pool ~"
        f"{args.batch_size * (world if args.gather else 1) - 1} | {stats}", flush=True)

    val_batches, _ = (collate.build(data.subsample(val_pairs, args.val_loss_n, args.seed), tok,
                                    args.max_len, sam.pred_id, args.batch_size, args.seed,
                                    args.max_tokens, args.instruction)
                      if args.val_loss_n else ([], None))
    pool = data.subsample(val_pairs, args.retrieval_pool, args.seed) if args.retrieval_pool else []

    n_steps_total = max(len(batches) * args.epochs // max(args.grad_accum, 1), 1)
    git = _git_info()
    manifest = {"argv": sys.argv, "args": vars(args), "git_commit": git["commit"], "git": git,
                "started": datetime.now().isoformat(timespec="seconds"), "model": args.model,
                # the shared-storage path; args.model may be the node-local staged copy
                "model_src": os.environ.get("SAM_MODEL_SRC", args.model),
                "n_pairs": len(pairs), "n_train": len(enc), "n_val": len(val_pairs),
                "n_batches": len(batches), "n_steps_total": n_steps_total,
                "warmup_steps": int(args.warmup_ratio * n_steps_total), "train_stats": stats,
                # The data an arm saw, in the order it saw it: arms must agree on every one of
                # these or they are not comparable.
                "order_sha256": collate.order_digest(groups, args.seed, args.epochs),
                "params": {"total": n_total, "active": n_active, "trainable": n_train_p, "lora": n_lora},
                "special_ids": {"bos": tok.bos_token_id, "eos": tok.eos_token_id,
                                "pad": tok.pad_token_id, "pred": sam.pred_id},
                "slurm": {"job_id": os.environ.get("SLURM_JOB_ID"),
                          "nodelist": os.environ.get("SLURM_JOB_NODELIST")},
                "versions": {"torch": torch.__version__,
                             "transformers": __import__("transformers").__version__,
                             "peft": __import__("peft").__version__}}
    manifest["world_size"] = world
    log = None
    if D.is_main():
        manifest["code_sha256"] = {f: _sha256(HERE / f) for f in CODE_FILES if (HERE / f).is_file()}
        manifest["data_sha256"] = {}
        if args.train_source in ("mathlib", "both"):
            manifest["data_sha256"] |= {d: _sha256(CONFIG.train_file(d)) for d in args.domains}
        if args.train_source in ("mizar", "both"):
            # Hash the file actually read: judged mode loads the _judged files, not the curated ones.
            manifest["data_sha256"] |= {f"mizar/{d}": _sha256(CONFIG.mizar_file(d, judged=args.mizar_judged_only))
                                        for d in args.domains}
        # Never overwrite the manifest of the invocation that STARTED the run: a resumed hop
        # writes its own record next to it.
        cfg_path = out / "config.json"
        if cfg_path.exists():
            cfg_path = out / f"config.resume-{os.environ.get('SLURM_JOB_ID') or datetime.now().strftime('%H%M%S')}.json"
        cfg_path.write_text(json.dumps(manifest, indent=2, default=str))
        log = wb.Logger(out, job_type="train")
        log.log({f"data/{k}": v for k, v in stats.items()} | {"data/n_batches": n_built,
                                                             "data/world_size": world}, 0)

    dev = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else "cpu"

    def on_epoch_end(epoch, step):
        # The evaluable checkpoint first; the diagnostics below are the expensive part and a
        # job that times out in them must still leave adapter/ + heads.pt for the eval job.
        # Under --tp this runs on EVERY rank, because the forwards below are collectives.
        # Only rank 0 writes: the ranks hold identical trainables and see identical inputs,
        # so rank 0's numbers are the numbers.
        # Rank 0 writes, everyone waits (dist.on_main): the forwards below are collectives
        # under --tp, and a rank that reaches them while rank 0 is still writing parks in an
        # all-reduce that carries the NCCL watchdog.
        D.on_main(M.save_trainable, sam, out / "ckpt" / f"epoch{epoch}")
        m = {"epoch": epoch, "ckpt/step": step}
        if val_batches:
            m |= {f"val/{k}": v for k, v in
                  evaluate.val_loss(sam, val_batches, args.lam, args.temperature, dev).items()}
        ret = rows = None
        if pool:
            ret, rows = evaluate.retrieval(sam, pool, ks=args.retrieval_ks, device=dev,
                                           max_len=args.max_len, instruction=args.instruction)
            m |= {f"val/ret/{k}": v for k, v in ret.items()}
        if D.is_main():
            if ret is not None:
                report.write_alignment(rows, ret, out / "eval", f"align_epoch{epoch}")
            log.log(m, step)
            print(f"[sam] epoch {epoch}: checkpoint {out / 'ckpt' / f'epoch{epoch}'}", flush=True)

    trainer.train(sam, batches, args, log, active_params=n_active, n_gpus=n_gpus * world, out=out,
                  on_epoch_end=on_epoch_end)
    if D.is_main():
        M.save_trainable(sam, out)                   # final = last epoch; what RL merges
        (out / "DONE").write_text(datetime.now().isoformat(timespec="seconds"))
        log.finish()
        print(f"[sam] wrote {out}", flush=True)
    D.barrier()


if __name__ == "__main__":
    main()
