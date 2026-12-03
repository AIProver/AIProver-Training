"""Extract a text-only `Mistral4ForCausalLM` checkpoint from the official multimodal conversion.

WHY
    transformers' converter emits `Mistral3ForConditionalGeneration` -- text tower plus a
    Pixtral vision tower -- because the checkpoint contains both. Two reasons to strip it:

      * verl loads the actor with `AutoModelForCausalLM.from_pretrained`, which cannot resolve
        an image-text-to-text model.
      * the task is text -> text (informal maths -> Lean 4). Carrying a vision tower means
        carrying image-token code paths, a processor, and a class whose forward signature is
        not the one the rest of the pipeline assumes.

WHAT IT DOES
    Renames `language_model.model.*` -> `model.*` and `language_model.lm_head.weight` ->
    `lm_head.weight`, drops `vision_tower.*` and `multi_modal_projector.*`, and writes the
    nested `text_config` out as a top-level mistral4 config. Nothing is recomputed: the tensors
    are copied through byte-identically, so this cannot reintroduce a conversion error.

    Streaming, one source shard at a time. The full model is 223 GB; the official converter
    needed a 370 GB node because it builds the whole state dict in memory, and there is no
    reason to repeat that for a rename.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

DROP_PREFIXES = ("vision_tower.", "multi_modal_projector.")
LM_PREFIX = "language_model."


def target_name(key: str) -> str | None:
    """Renamed key, or None if the tensor belongs to the vision half."""
    if key.startswith(DROP_PREFIXES):
        return None
    if key.startswith(LM_PREFIX):
        return key[len(LM_PREFIX):]
    # Anything else is unforeseen; refusing beats silently dropping a weight.
    raise KeyError(f"unexpected key {key!r} -- refusing to write a partial model")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path, help="the official multimodal conversion")
    ap.add_argument("dst", type=Path, help="output: a text-only mistral4 checkpoint")
    a = ap.parse_args()

    from safetensors import safe_open
    from safetensors.torch import save_file

    a.dst.mkdir(parents=True, exist_ok=True)
    index = json.loads((a.src / "model.safetensors.index.json").read_text())
    by_file: dict[str, list[str]] = {}
    for k, f in index["weight_map"].items():
        by_file.setdefault(f, []).append(k)

    written: dict[str, str] = {}
    dropped = 0
    for i, (fname, keys) in enumerate(sorted(by_file.items()), start=1):
        out_name = f"model-{i:05d}-of-{len(by_file):05d}.safetensors"
        out_path = a.dst / out_name
        if out_path.is_file():
            print(f"  [{i}/{len(by_file)}] {out_name} exists, skipping", flush=True)
            with safe_open(str(a.src / fname), framework="pt") as h:
                for k in keys:
                    t = target_name(k)
                    if t:
                        written[t] = out_name
            continue
        tensors = {}
        with safe_open(str(a.src / fname), framework="pt") as h:
            for k in keys:
                t = target_name(k)
                if t is None:
                    dropped += 1
                    continue
                tensors[t] = h.get_tensor(k)
        if not tensors:
            print(f"  [{i}/{len(by_file)}] {fname}: vision only, nothing to write", flush=True)
            continue
        tmp = out_path.with_suffix(".partial")
        save_file(tensors, str(tmp), metadata={"format": "pt"})
        tmp.replace(out_path)          # atomic; a torn shard fails to load confusingly
        gb = sum(v.numel() * v.element_size() for v in tensors.values()) / 2**30
        print(f"  [{i}/{len(by_file)}] {out_name}  {len(tensors)} tensors  {gb:.2f} GiB",
              flush=True)
        for t in tensors:
            written[t] = out_name
        del tensors

    # The text config, promoted to top level. Taken verbatim from the official conversion so
    # nothing is re-derived -- the only additions are the fields a standalone CausalLM needs.
    full_cfg = json.loads((a.src / "config.json").read_text())
    cfg = dict(full_cfg["text_config"])
    cfg["architectures"] = ["Mistral4ForCausalLM"]
    cfg["model_type"] = "mistral4"
    cfg["dtype"] = full_cfg.get("dtype", "bfloat16")
    cfg["tie_word_embeddings"] = cfg.get("tie_word_embeddings", False)
    cfg["_leanstral_source"] = str(a.src)
    cfg["_leanstral_note"] = ("text-only extraction of the official multimodal conversion; "
                              "vision_tower and multi_modal_projector dropped, tensors copied "
                              "byte-identically")
    (a.dst / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    total = sum((a.dst / f).stat().st_size for f in set(written.values()))
    (a.dst / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": total}, "weight_map": written}, indent=2) + "\n")

    # The tokenizer travels with the model. generation_config too, if present.
    for f in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
              "generation_config.json", "special_tokens_map.json"):
        if (a.src / f).is_file():
            shutil.copy2(a.src / f, a.dst / f)

    print(f"\nwrote {len(written)} tensors ({total / 2**30:.1f} GiB), dropped {dropped} "
          f"vision tensors")
    print(f"config: model_type={cfg['model_type']} arch={cfg['architectures']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
