#!/usr/bin/env python3
"""Merge a trained SAM (or SFT) run into its base model, the starting policy of Agentic RLSF.

    python merge.py <run_dir> <out_dir> [--model <base>]

The result is a plain Hugging Face checkpoint: the LoRA deltas folded into the base weights,
the trained [PRED] row written into the embedding table, and the tokenizer saved beside them
(it carries [PRED] when the base vocabulary reserved no token for it). `policy.path` in
`rlhevo_training/RL_hevo_interleaved/config.yaml` names this directory, so RLSF continues
from SAM. The projection head in heads.pt serves only the contrastive loss and is dropped.
"""
import argparse
import json
from pathlib import Path

import torch

from sam import model as M


def merge(run_dir, out_dir, model=None, dtype=torch.bfloat16, require_trained=True):
    """Fold the run's adapter into its base and save the result to `out_dir`."""
    run_dir = Path(run_dir)
    args = json.loads((run_dir / "config.json").read_text())["args"]
    sam = M.load(run_dir, model or args["model"], args["pred_token"],
                 proj_dim=args["proj_dim"], proj_depth=args["proj_depth"], dtype=dtype,
                 require_trained=require_trained)
    merged = sam.base.merge_and_unload()
    merged.save_pretrained(out_dir)
    sam.tok.save_pretrained(out_dir)
    return Path(out_dir)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("run_dir", help="a finished run: adapter/, heads.pt, config.json")
    p.add_argument("out_dir")
    p.add_argument("--model", help="the base checkpoint, if it moved since training")
    a = p.parse_args()
    print(f"[merge] wrote {merge(a.run_dir, a.out_dir, a.model)}")
