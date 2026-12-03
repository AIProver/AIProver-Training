#!/usr/bin/env python3
"""Rewrite a community `deepseek_v3` Leanstral config so it describes Leanstral, from params.json.

    python3 fix_leanstral_config.py <MODEL_DIR> [--check]

THE BUG (BRINGUP "LIKELY ROOT CAUSE"; `leanstral_hf/LEANSTRAL_HF.md` §6)
    `policy.path` and `serve_path` are the community BF16 conversion. Its `text_config` lacks
    `llama_4_scaling`, lacks `apply_yarn_scaling`/`mscale`/`mscale_all_dim` (so both vLLM and
    transformers put a 1.485 factor on cos/sin -- the rope part of attention x2.2), routes with
    sigmoid, and sets bos/eos to 0/1 instead of tekken's 1/2. The official params.json in the SAME
    directory says otherwise. vLLM 0.27.1's mistral remapper turns that params.json into exactly
    the keys written here, and its `deepseek_v2.py` honours them natively; the trainer needs
    `patch_transformers_deepseek_v3_leanstral.py` to honour them too.

WHAT IT WRITES (every value read from params.json, then asserted -- nothing silently defaulted)
    text_config.rope_parameters  += factor, original_max_position_embeddings, beta_fast, beta_slow,
                                    rope_theta (checked equal), apply_yarn_scaling (= yarn.apply_scale),
                                    mscale 1.0, mscale_all_dim 1.0  (as vLLM's remapper and
                                    transformers' Mistral4Config both derive)
    text_config.llama_4_scaling   = {original_max_position_embeddings, beta}
    text_config.scoring_func      = "softmax"   (vLLM remapper `_remap_moe_args`)
    text_config.topk_method       KEPT "noaux_tc": the checkpoint's e_score_correction_bias is all
                                  zeros (verified 36/36 layers) and n_group == topk_group == 1, so
                                  softmax + zero bias == plain softmax top-k, and keeping the
                                  parameter keeps vLLM's loader and the FSDP sync name-compatible.
    bos_token_id / eos_token_id   = 1 / 2 (tekken), text_config and top level

The original is kept as `config.json.pre-leanstral-fix`. IDEMPOTENT; `--check` changes nothing.
"""
import argparse
import json
import os
import pathlib
import shutil
import sys

BACKUP = "config.json.pre-leanstral-fix"


def desired(params: dict, text: dict) -> dict:
    y, l4 = params.get("yarn") or {}, params.get("llama_4_scaling") or {}
    for need, where in (("factor", y), ("original_max_position_embeddings", y), ("beta", y),
                        ("alpha", y), ("apply_scale", y)):
        if need not in where:
            raise SystemExit(f"FAIL params.json yarn has no `{need}`; refusing to guess")
    if not {"original_max_position_embeddings", "beta"} <= set(l4):
        raise SystemExit("FAIL params.json has no complete llama_4_scaling; refusing to guess")
    rp = dict(text.get("rope_parameters") or {})
    if float(rp.get("rope_theta", params["rope_theta"])) != float(params["rope_theta"]):
        raise SystemExit(f"FAIL rope_theta {rp.get('rope_theta')} != params.json {params['rope_theta']}")
    rp.update({
        "rope_type": "yarn",
        "rope_theta": float(params["rope_theta"]),
        "factor": float(y["factor"]),
        "original_max_position_embeddings": int(y["original_max_position_embeddings"]),
        "beta_fast": float(y["beta"]),
        "beta_slow": float(y["alpha"]),
        "apply_yarn_scaling": bool(y["apply_scale"]),
        "mscale": 1.0,
        "mscale_all_dim": 1.0,
    })
    return {
        "rope_parameters": rp,
        "llama_4_scaling": {"original_max_position_embeddings": int(l4["original_max_position_embeddings"]),
                            "beta": float(l4["beta"])},
        "scoring_func": "softmax",
        "topk_method": "noaux_tc",
        "bos_token_id": 1,
        "eos_token_id": 2,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    d = pathlib.Path(a.model_dir)
    cfg_p, params_p = d / "config.json", d / "params.json"
    if not cfg_p.is_file() or not params_p.is_file():
        print(f"FAIL {d} needs both config.json and params.json")
        return 2
    cfg, params = json.loads(cfg_p.read_text()), json.loads(params_p.read_text())
    text = cfg.get("text_config")
    if not isinstance(text, dict) or text.get("model_type") != "deepseek_v3":
        print(f"FAIL {d}: expected text_config.model_type deepseek_v3, got "
              f"{(text or {}).get('model_type')!r} -- this fix is for the community conversion only")
        return 2
    want = desired(params, text)
    diffs = {k: (text.get(k), v) for k, v in want.items() if text.get(k) != v}
    top = {k: (cfg.get(k), v) for k, v in (("bos_token_id", 1), ("eos_token_id", 2)) if cfg.get(k) != v}
    if not diffs and not top:
        print(f"OK   already fixed: {cfg_p}")
        return 0
    for k, (old, new) in {**diffs, **{f"<top>.{k}": v for k, v in top.items()}}.items():
        print(f"  {k}: {json.dumps(old)[:160]}  ->  {json.dumps(new)[:160]}")
    if a.check:
        print(f"FAIL NOT fixed: {cfg_p}")
        return 1
    backup = d / BACKUP
    if not backup.exists():
        shutil.copy2(cfg_p, backup)
    text.update(want)
    cfg["bos_token_id"], cfg["eos_token_id"] = 1, 2
    tmp = cfg_p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(cfg, indent=2) + "\n")
    os.chmod(tmp, os.stat(cfg_p).st_mode)
    os.replace(tmp, cfg_p)
    print(f"OK   fixed {cfg_p} (original kept as {BACKUP})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
