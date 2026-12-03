#!/usr/bin/env python3
"""Embed a text list (latent/build_texts.py output) with one arm's encoder under the training
launcher (torchrun --tp, model resident, one forward per text, no decoding).

  torchrun ... latent/embed_texts.py -- --arm both_l1 --run <run_dir> --model <base> --tp \
      --texts <dir>/texts.jsonl --out <dir>/emb_both_l1

Each text is encoded once with head=False (the pooled hidden state h); the arm's projection head
is then applied to h to give z, so the two spaces come from the same forward pass. NL-kind texts
go through embed_nl (training prompt, pooled at the appended [PRED] for trained arms and at the
last prompt token for the base), all other kinds through embed_fl (bare Lean, pooled at the last
token). --arm base loads the untrained base (identity adapter); its head is random and its z is
written only for completeness, analysis uses h for the base.

Outputs (rank 0): z.npy, h.npy (row order = texts.jsonl), meta.jsonl.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sam import model as M
from sam.config import CONFIG
from sam import dist as D

NL_KINDS = {"nl", "twin_nl", "nl_test"}


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", required=True, choices=["base", "both_l0", "both_l1", "rl"])
    p.add_argument("--run", default=None)
    # rl: the RLSF checkpoint (adapter/ + heads.pt, no config.json); it continues SAM both_l1,
    # so its instruction, [PRED] token and head settings are read from SAM's config via --config.
    p.add_argument("--config", default=None)
    p.add_argument("--ckpt", default="final")
    p.add_argument("--model", required=True)
    p.add_argument("--tp", action="store_true")
    p.add_argument("--texts", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-len", type=int, default=2048)
    return p.parse_args()


def main():
    a = parse()
    D.init()
    say = print if D.is_main() else (lambda *x, **k: None)
    rows = [json.loads(l) for l in open(a.texts) if l.strip()]
    t0 = time.time()
    if a.arm == "base":
        proj_dim, proj_depth, pred_token, instruction = 512, 2, CONFIG.pred_token, CONFIG.instruction
        sam = M.load_untrained(a.model, pred_token, proj_dim=proj_dim, proj_depth=proj_depth,
                               device_map=None, tp_plan="auto" if a.tp else None)
        append_pred = False
    else:
        ma = json.loads((Path(a.config) if a.config else Path(a.run) / "config.json").read_text()).get("args", {})
        proj_dim, proj_depth = ma.get("proj_dim", 512), ma.get("proj_depth", 2)
        pred_token, instruction = ma.get("pred_token", CONFIG.pred_token), ma.get("instruction", CONFIG.instruction)
        ckpt_dir = Path(a.run) if a.ckpt == "final" else Path(a.run) / "ckpt" / a.ckpt
        sam = M.load(ckpt_dir, a.model, pred_token, proj_dim=proj_dim, proj_depth=proj_depth,
                     device_map=None, tp_plan="auto" if a.tp else None)
        append_pred = True
    say(f"[embed] {a.arm} loaded in {time.time()-t0:.0f}s", flush=True)
    dev = torch.device("cuda", torch.cuda.current_device())
    # length-sorted within each kind so a batch pads to its longest member only; row order is restored on write
    nl_idx = sorted([i for i, r in enumerate(rows) if r["kind"] in NL_KINDS], key=lambda i: len(rows[i]["text"]))
    fl_idx = sorted([i for i, r in enumerate(rows) if r["kind"] not in NL_KINDS], key=lambda i: len(rows[i]["text"]))
    say(f"[embed] arm={a.arm} nl={len(nl_idx)} fl={len(fl_idx)}", flush=True)
    h = None
    with torch.no_grad():
        for label, idx, fn in (("nl", nl_idx, lambda t: sam.embed_nl(t, device=dev, instruction=instruction, batch_size=a.batch_size, max_len=a.max_len, append_pred=append_pred, head=False)),
                               ("fl", fl_idx, lambda t: sam.embed_fl(t, device=dev, batch_size=a.batch_size, max_len=a.max_len, head=False))):
            if not idx:
                continue
            t1 = time.time()
            hh = fn([rows[i]["text"] for i in idx])
            zz = sam.proj(hh.to(sam.head_device)).detach().float().cpu().numpy()
            hh = hh.detach().float().cpu().numpy()
            if h is None:
                h = np.zeros((len(rows), hh.shape[1]), np.float32)
                z = np.zeros((len(rows), zz.shape[1]), np.float32)
            h[idx] = hh
            z[idx] = zz
            say(f"[embed] {label}: {len(idx)} texts in {time.time()-t1:.0f}s", flush=True)
    if D.is_main():
        od = Path(a.out)
        od.mkdir(parents=True, exist_ok=True)
        np.save(od / "h.npy", h)
        np.save(od / "z.npy", z)
        (od / "meta.jsonl").write_text("\n".join(json.dumps({k: r[k] for k in ("id", "uuid", "domain", "kind", "split", "name", "family", "partner")}) for r in rows))
        say(f"[embed] wrote {od}: {len(rows)} rows h={h.shape[1]} z={z.shape[1]} total {time.time()-t0:.0f}s", flush=True)
    D.barrier()


if __name__ == "__main__":
    main()
