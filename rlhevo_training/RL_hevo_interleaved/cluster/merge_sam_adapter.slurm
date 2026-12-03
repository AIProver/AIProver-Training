#!/bin/bash
#SBATCH -J rlhevo_sammerge
#SBATCH -o /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -e /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -p gh
#SBATCH -A ALLOCATION_A
#SBATCH -N 1
#SBATCH -t 02:00:00
#
# SEMANTIC-ALIGNMENT ADAPTER + CANONICAL BASE -> A NEW CANONICAL BASE, ready for RL.
#
#   sbatch --export=ALL,ADAPTER=<run>/adapter,DST=/work/PROJECT/USER/leanstral_sam \
#          cluster/merge_sam_adapter.slurm
#
# WHY MERGE RATHER THAN CONTINUE THE ADAPTER. verl can take an adapter directly through
# `model.lora_adapter_path`, and that is how this loop carries an adapter between epochs -- but
# PEFT reads `target_modules`, `r` and `lora_alpha` from the ADAPTER's own
# `adapter_config.json`, not from ours. SFT trains
#     q_a_proj, q_b_proj, kv_a_proj_with_mqa, kv_b_proj, o_proj
# while the RL adapter is a strict SUPERSET, adding shared_experts.{gate,up,down}_proj. Handing
# RL the SFT adapter would therefore silently drop the shared experts from the trainable set
# for the entire run, with no error and a config.yaml that says otherwise.
# `rl._assert_adapter_matches` now refuses that outright; this script is the supported path.
#
# Merging also makes the experiment honest: after this, "off-the-shelf" and "SAM-tuned" differ
# in `policy.path` and in NOTHING else, which is what makes their fitness numbers comparable.
#
# WHAT SFT TRAINS, AND WHAT OF IT SURVIVES. Three things: the LoRA matrices, a `[PRED]`
# embedding row, and a projection head `g`. Only the first two can matter here, and only the
# first is in the adapter -- `train.py:332` writes `pred_embed` and `proj` to a SEPARATE
# `heads.pt`, so merging the adapter alone silently discards the trained `[PRED]` row.
#
#   g            dropped, correctly. It exists only to compute InfoNCE and takes no part in
#                generation.
#   pred_embed   MERGED IN when `HEADS` is given, because dropping it is not obviously safe:
#                `evaluate.py:20` shows SAM generates from `render_prompt(nl) + [PRED]`, so
#                the token is the anchor every SFT generation was conditioned on, and its
#                embedding is a trained parameter of the model SAM produced.
#
# A MISMATCH THIS CANNOT FIX, stated so nobody has to rediscover it. The RL harness prompts
# with its own system prompt and tool schema and never emits `<SPECIAL_999>`, so the policy is
# asked to generate from a prefix it was not tuned to generate from. Appending `[PRED]` in the
# harness is NOT the answer: the harness is the artifact evolution mutates and is shared with
# the off-the-shelf arm, so changing it would make the two RL runs incomparable -- which is
# the one property this whole two-base design exists to preserve. The gate measures
# (harness, policy) pairs directly, so if the SFT gains do not survive the prompt change, that
# is what it will report.
set -uo pipefail
set +u; module load hpc-apptainer; set -u
source /scratch/PROJECT/USER/rlhevo/cluster/clustera.env

BASE=${BASE:-/work/PROJECT/USER/leanstral_hf_unpacked}
ADAPTER=${ADAPTER:?set ADAPTER=<sam run dir>/adapter}
# Optional; defaults to the `heads.pt` train.py writes beside the adapter.
HEADS=${HEADS:-$(dirname "$ADAPTER")/heads.pt}
DST=${DST:-/work/PROJECT/USER/leanstral_sam}
BIND=(--bind /scratch --bind /work --bind /tmp)
RUN=("$APPTAINER" exec "${BIND[@]}" --bind "$VERLENV":/verlenv --env PYTHONPATH=/verlenv
     --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 "$CONTAINER")

echo "[merge] base    = $BASE"
echo "[merge] adapter = $ADAPTER"
echo "[merge] dst     = $DST"

"${RUN[@]}" python3 -u - "$BASE" "$ADAPTER" "$DST" "$HEADS" <<'PY'
import json, shutil, sys
from pathlib import Path
import torch
from peft import PeftModel
from transformers import AutoConfig

base_p, adapter_p, dst = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
heads_p = Path(sys.argv[4]) if len(sys.argv) > 4 else None

# THE ADAPTER MUST HAVE BEEN TRAINED ON THIS BASE. A PEFT adapter records the FULL module
# path of every target, so one trained against a `mistral4` checkpoint
# (`model.layers.N.self_attn.q_a_proj`) simply does not apply to the canonical wrapper's names
# (`model.language_model.layers.N.self_attn.q_a_proj`). Checked here, loudly, because the
# alternative is a merge that appears to succeed and changes nothing.
meta = json.loads((adapter_p / "adapter_config.json").read_text())
print(f"[merge] adapter targets      : {meta.get('target_modules')}")
print(f"[merge] adapter r/alpha      : {meta.get('r')}/{meta.get('lora_alpha')}")
print(f"[merge] adapter base_model   : {meta.get('base_model_name_or_path')}")

cfg = AutoConfig.from_pretrained(base_p)
print(f"[merge] base architectures   : {cfg.architectures}")
assert "Mistral3ForConditionalGeneration" in (cfg.architectures or []), \
    "the base is not the canonical checkpoint; RL cannot serve anything else"

from transformers import AutoModelForCausalLM
try:
    base = AutoModelForCausalLM.from_pretrained(base_p, dtype=torch.bfloat16)
except (ValueError, KeyError):
    import transformers as tf
    base = getattr(tf, cfg.architectures[0]).from_pretrained(base_p, dtype=torch.bfloat16)

before = {n: p.detach().clone() for n, p in base.named_parameters()
          if n.endswith(("q_a_proj.weight", "o_proj.weight"))}

peft = PeftModel.from_pretrained(base, adapter_p)
merged = peft.merge_and_unload()

# DID IT ACTUALLY CHANGE ANYTHING? A name mismatch makes PEFT match nothing and merge nothing,
# and `merge_and_unload` returns happily either way. So the merge is verified by DIFFING the
# weights it was supposed to touch, not by the absence of an exception.
moved = sum(1 for n, old in before.items()
            if not torch.equal(old, dict(merged.named_parameters())[n]))
print(f"[merge] weights changed      : {moved} of {len(before)} sampled")
assert moved > 0, ("the merge changed NOTHING -- the adapter's module names do not match this "
                   "base. It was almost certainly trained on a different checkpoint.")

# The trained `[PRED]` row, written into the embedding table exactly as
# `SAM._sync_pred_embedding` does before its own evals. Without this the merged model carries
# the STOCK embedding for a token SFT spent its whole run conditioning on.
if heads_p is not None and heads_p.is_file():
    heads = torch.load(heads_p, map_location="cpu", weights_only=False)
    pe = heads.get("pred_embed")
    if pe is not None:
        from transformers import AutoTokenizer
        tk = AutoTokenizer.from_pretrained(base_p)
        pid = tk.convert_tokens_to_ids("<SPECIAL_999>")
        emb = merged.get_input_embeddings().weight
        old_row = emb[pid].detach().clone()
        with torch.no_grad():
            emb[pid] = pe.to(emb.dtype).to(emb.device)
        changed = not torch.equal(old_row, emb[pid])
        print(f"[merge] [PRED] row id={pid} written from heads.pt, changed={changed}")
        assert changed, "heads.pt carried a pred_embed identical to the stock row"
else:
    print(f"[merge] NOTE: no heads.pt at {heads_p} -- the trained [PRED] row is NOT merged. "
          f"That is only safe if SFT never conditioned generation on it.")

merged.save_pretrained(dst, safe_serialization=True)

# Everything that is not weights, including the mistral-native tokenizer files, plus the
# duplicated top-level `hidden_size` the SFT code reads.
for name in ("tekken.json", "params.json", "chat_template.jinja", "preprocessor_config.json"):
    if (base_p / name).is_file():
        shutil.copy2(base_p / name, dst / name)
out_cfg = json.loads((dst / "config.json").read_text())
tc = out_cfg.get("text_config", out_cfg)
tc.setdefault("topk_method", "noaux_tc")
tc.setdefault("scoring_func", "sigmoid")
out_cfg["hidden_size"] = tc["hidden_size"]
(dst / "config.json").write_text(json.dumps(out_cfg, indent=2) + "\n")
print(f"[merge] wrote {dst}")
PY
rc=$?; echo "[merge] exit=$rc"; [ $rc -ne 0 ] && exit $rc

echo "[merge] === the merged base must pass the SAME gate as the original ==="
du -sh "$DST"
"${RUN[@]}" python3 -c "
import json
wm = json.load(open('$DST/model.safetensors.index.json'))['weight_map']
ex = [k for k in wm if '.mlp.experts.' in k]
packed = [k for k in wm if k.endswith(('experts.gate_up_proj','experts.down_proj'))]
c = json.load(open('$DST/config.json')); t = c.get('text_config', c)
print('  arch          ', c.get('architectures'))
print('  topk/scoring  ', t.get('topk_method'), t.get('scoring_func'))
print('  expert tensors', len(ex), ' packed left:', len(packed))
print('  hidden_size   ', c.get('hidden_size'))
"
echo "[merge] now run: sbatch --export=ALL,DEST=$DST cluster/test_native_unpacked.slurm"
