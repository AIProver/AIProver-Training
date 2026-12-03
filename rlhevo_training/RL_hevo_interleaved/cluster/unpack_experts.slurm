#!/bin/bash
#SBATCH -J rlhevo_unpack
#SBATCH -o /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -e /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -p gh
#SBATCH -A ALLOCATION_A
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -t 03:00:00
#
# PACKED 3-D MoE EXPERTS -> PER-EXPERT TENSORS, so vLLM's NATIVE loader can read them.
#
# WHY THIS IS THE ONLY ROUTE (both alternatives were measured, not reasoned about):
#
#   native `deepseek_v2.py`      has MLA (`FLASH_ATTN_MLA`), and therefore the 576-dim latent
#                                cache the 1M context depends on -- but its expert mapping is
#                                built by `make_expert_params_mapping()`, which only ever
#                                emits PER-EXPERT names. The packed name falls through to
#                                `params_dict[name]` -> KeyError. (job 952909)
#
#   `model_impl=transformers`    reads the packed format natively -- all 13 shards, 56.98
#                                GiB/GPU -- and then dies in `profile_run`, because vLLM
#                                sizes its Attention from the MLA latent (kv_lora_rank 256 +
#                                qk_rope_head_dim 64 = 320) while transformers' deepseek_v3
#                                code calls expand_kv() and hands it DECOMPRESSED q/k/v:
#                                `shape '[-1, 8, 320]' is invalid for input of size 67108864`.
#                                Its attention backend list has no MLA entry at all. (952944)
#
# Converting satisfies BOTH consumers, which is what makes it the right fix rather than a
# workaround: vLLM's native loader re-fuses per-expert weights into `w13_weight`/`w2_weight`
# itself, and transformers 5.x still loads per-expert checkpoints, packing them at load time
# -- so the FSDP actor is unaffected. This matters because `rollout.load_format: safetensors`
# is REQUIRED with LoRA, i.e. the rollout engine genuinely reads the base model off disk.
#
# THE LAYOUT IS TAKEN FROM THE MODELLING CODE, NOT INFERRED FROM SHAPES. Inference is
# impossible here: `2 * moe_intermediate_size == hidden_size == 4096`, so [E, 2I, H] and
# [E, H, 2I] are indistinguishable by shape, and guessing wrong transposes every expert while
# loading cleanly. `modeling_deepseek_v3.py` settles it:
#
#     self.gate_up_proj = nn.Parameter(torch.empty(num_experts, 2 * intermediate_dim, hidden_dim))
#     self.down_proj    = nn.Parameter(torch.empty(num_experts, hidden_dim, intermediate_dim))
#     gate, up = nn.functional.linear(x, self.gate_up_proj[e]).chunk(2, dim=-1)
#
# `F.linear(x, W)` wants W as [out, in], so each slice is already a standard linear weight,
# and `.chunk(2, dim=-1)` on the OUTPUT means rows [0:I] are gate and rows [I:2I] are up.
set -uo pipefail
set +u; module load hpc-apptainer; set -u
source /scratch/PROJECT/USER/rlhevo/cluster/clustera.env

# Overridable so the same job can write the throwaway copy on $SCRATCH and the REAL one on
# shared /work. The destination default is deliberately NOT under a per-cluster directory:
# safetensors are architecture-neutral, both clusters must name the same bytes, and
# `check_grading_env` flags a path containing another machine's name as foreign.
SRC=${SRC:-/scratch/PROJECT/USER/leanstral_hf_bf16}
DST=${DST:-/work/PROJECT/USER/leanstral_hf_unpacked}
BIND=(--bind /scratch --bind /work --bind /tmp)
RUN=("$APPTAINER" exec "${BIND[@]}" --env PYTHONPATH="$VERLENV" "$CONTAINER")

echo "[up] src=$SRC"
echo "[up] dst=$DST"
df -h /scratch | tail -1

"${RUN[@]}" python3 -u - "$SRC" "$DST" <<'PY'
import json, os, shutil, sys, time
from pathlib import Path
import torch
from safetensors import safe_open
from safetensors.torch import save_file

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
dst.mkdir(parents=True, exist_ok=True)

cfg = json.loads((src / "config.json").read_text())
tc = cfg.get("text_config", cfg)
E = int(tc["n_routed_experts"])
I = int(tc["moe_intermediate_size"])
H = int(tc["hidden_size"])
print(f"[up] experts={E} moe_intermediate={I} hidden={H}", flush=True)

index = json.loads((src / "model.safetensors.index.json").read_text())
weight_map = index["weight_map"]
shards = sorted(set(weight_map.values()))
print(f"[up] {len(weight_map)} tensors across {len(shards)} shards", flush=True)

# SHARDS MUST NOT SPLIT A LAYER'S EXPERT GROUP.
#     transformers RE-PACKS the per-expert tensors when it loads (`MergeModulelist` in
#     `core_model_loading.py`), and it does that SHARD BY SHARD. With fixed-size shards the
#     128 experts of a layer straddle a boundary, so the merge sees a handful instead of 128:
#
#         Error: MergeModulelist on tensors destined for
#                model.language_model.layers.35.mlp.experts.gate_up_proj. Ckpt contains: 2
#         model.language_model.layers.{2...35}.mlp.experts.gate_up_proj | MISSING
#
#     Every unmerged expert is then reported MISSING, transformers tries to materialise them
#     from meta, and the node runs out of memory. Measured on ClusterB, job 3450012: the
#     whole 4-GPU reservation died seven minutes in, and vLLM had loaded the SAME checkpoint
#     perfectly (job 953603) -- it does not care about shard boundaries, only transformers
#     does. One checkpoint has to satisfy both.
#
#     So the flush happens at LAYER boundaries rather than at a byte threshold. A layer is
#     128 experts x 3 tensors x 8.4M params ~ 6.4 GiB, so shards land around 6.5 GiB and each
#     one holds every expert of the layers it contains.
SHARD_BYTES = int(os.environ.get("SHARD_BYTES", 5 * 1024**3))
out_map, buf, buf_bytes, out_n, total_out = {}, {}, 0, 0, 0
t0 = time.time()

def flush():
    """Write the accumulated buffer as one shard. Named on the SAME scheme as the source."""
    global buf, buf_bytes, out_n, total_out
    if not buf:
        return
    out_n += 1
    name = f"model-{out_n:05d}-of-XXXXX.safetensors"
    save_file(buf, str(dst / name), metadata={"format": "pt"})
    for k in buf:
        out_map[k] = name
    total_out += len(buf)
    print(f"[up]   wrote {name}  {len(buf)} tensors  {buf_bytes/2**30:.1f} GiB  "
          f"({time.time()-t0:.0f}s)", flush=True)
    buf, buf_bytes = {}, 0

def _layer_of(key):
    """Which decoder layer a tensor belongs to, or None for the embeddings/head/vision."""
    import re
    m = re.search(r"\.layers\.(\d+)\.", key)
    return int(m.group(1)) if m else None


_current_layer = "start"


def put(key, tensor):
    """Buffer a tensor, flushing only BETWEEN layers.

    The size threshold alone would cut a layer in half and break the re-pack on load; see the
    comment on SHARD_BYTES. So a flush is allowed only when the layer changes, which keeps
    every expert of a layer in one shard whatever the byte count works out to.
    """
    global buf_bytes, _current_layer
    lay = _layer_of(key)
    if lay != _current_layer:
        if buf_bytes >= SHARD_BYTES:
            flush()
        _current_layer = lay
    buf[key] = tensor.contiguous()
    buf_bytes += tensor.numel() * tensor.element_size()

packed_seen = 0
for sh in shards:
    with safe_open(str(src / sh), framework="pt", device="cpu") as f:
        for key in f.keys():
            if key.endswith(".mlp.experts.gate_up_proj"):
                w = f.get_tensor(key)                      # [E, 2I, H]
                assert tuple(w.shape) == (E, 2 * I, H), (key, tuple(w.shape))
                base = key[: -len("gate_up_proj")]
                for e in range(E):
                    put(f"{base}{e}.gate_proj.weight", w[e, :I, :].clone())
                    put(f"{base}{e}.up_proj.weight",   w[e, I:, :].clone())
                del w
                packed_seen += 1
            elif key.endswith(".mlp.experts.down_proj"):
                w = f.get_tensor(key)                      # [E, H, I]
                assert tuple(w.shape) == (E, H, I), (key, tuple(w.shape))
                base = key[: -len("down_proj")]
                for e in range(E):
                    put(f"{base}{e}.down_proj.weight", w[e].clone())
                del w
                packed_seen += 1
            else:
                put(key, f.get_tensor(key))
    print(f"[up] {sh} done ({time.time()-t0:.0f}s)", flush=True)
flush()

# The shard COUNT is only known once every tensor has been written, so the placeholder in the
# filenames is resolved now -- renaming the files and the map together, in that order.
final = {}
for k, v in out_map.items():
    n = int(v.split("-")[1])
    final[k] = f"model-{n:05d}-of-{out_n:05d}.safetensors"
for n in range(1, out_n + 1):
    os.rename(dst / f"model-{n:05d}-of-XXXXX.safetensors",
              dst / f"model-{n:05d}-of-{out_n:05d}.safetensors")

(dst / "model.safetensors.index.json").write_text(json.dumps(
    {"metadata": index.get("metadata", {}), "weight_map": final}, indent=2) + "\n")

# Everything that is not weights: config, tokenizer, chat template, the mistral-native
# `params.json`/`tekken.json` that `tokenizer_mode='mistral'` reads.
for p in src.iterdir():
    if p.is_file() and not p.name.endswith(".safetensors") and p.name != "model.safetensors.index.json":
        shutil.copy2(p, dst / p.name)

# DECLARE THE ROUTING SCHEME, which this checkpoint's config.json does not.
#
# transformers 5.x HARDCODES DeepSeek-V3 routing in the class -- `modeling_deepseek_v3.py`
# does `router_logits.sigmoid()` and then `+ self.gate.e_score_correction_bias`, and registers
# that buffer unconditionally -- so its config has no need to say which scheme is in use, and
# the community conversion accordingly did not write one. vLLM's `deepseek_v2.py` reads the
# scheme FROM CONFIG: it only creates `e_score_correction_bias` when
# `topk_method == "noaux_tc"`. With the keys absent it builds a router without that
# parameter, the checkpoint's `[128]` bias tensor has nowhere to go, and the load dies with
#     KeyError: 'layers.0.mlp.gate.e_score_correction_bias'      (job 953051)
#
# These are not a choice; they are the scheme the modelling code implements, written down.
cfg_out = json.loads((dst / "config.json").read_text())
tc = cfg_out["text_config"] if "text_config" in cfg_out else cfg_out
tc["topk_method"] = "noaux_tc"      # bias-corrected, auxiliary-loss-free top-k
tc["scoring_func"] = "sigmoid"      # NOT softmax -- modeling_deepseek_v3.py:215

# A DUPLICATED TOP-LEVEL `hidden_size`, FOR THE SFT SIDE.
#     `train_sam/sam/model.py:37` sizes its projection head with `base.config.hidden_size`,
#     and a composite `Mistral3Config` keeps that under `text_config` -- so that line raises
#     on this checkpoint. That repo is not ours to edit, so the checkpoint carries the key
#     instead. The model reads `text_config.hidden_size` and `vision_config.hidden_size`;
#     the top-level copy is read by nothing in the model.
#
#     VERIFIED INERT rather than assumed (job 954000): with the key present vLLM still loads
#     natively, reports `use_mla=True`, resolves hidden_size from the text config, and
#     generates. This is what lets SFT and RL share ONE checkpoint.
cfg_out["hidden_size"] = tc["hidden_size"]
(dst / "config.json").write_text(json.dumps(cfg_out, indent=2) + "\n")
print("[up] declared topk_method=noaux_tc scoring_func=sigmoid", flush=True)

print(f"[up] packed tensors expanded : {packed_seen}  (expect 2 per layer)")
print(f"[up] tensors in  : {len(weight_map)}")
print(f"[up] tensors out : {total_out}")
print(f"[up] shards out  : {out_n}")
print(f"[up] elapsed     : {time.time()-t0:.0f}s")
PY
rc=$?
echo "[up] convert exit=$rc"
[ $rc -ne 0 ] && exit $rc

echo "[up] === sizes ==="
du -sh "$SRC" "$DST"
echo "[up] === per-expert names present? ==="
"${RUN[@]}" python3 -c "
import json
wm = json.load(open('$DST/model.safetensors.index.json'))['weight_map']
ex = [k for k in wm if '.mlp.experts.' in k]
print('  expert tensors:', len(ex), '(expect 36 x 128 x 3 = 13824)')
print('  sample:', sorted(ex)[0])
print('  any packed left:', [k for k in wm if k.endswith('experts.gate_up_proj') or k.endswith('experts.down_proj')][:3])
"
