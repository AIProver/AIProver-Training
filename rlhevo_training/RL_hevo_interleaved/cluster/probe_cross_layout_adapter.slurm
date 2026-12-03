#!/bin/bash
#SBATCH -J rlhevo_xlayout
#SBATCH -o /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -e /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -p gh
#SBATCH -A ALLOCATION_A
#SBATCH -N 1
#SBATCH -t 00:30:00
#
# IS A SAM ADAPTER INDEPENDENT OF THE MoE EXPERT LAYOUT?
#
# vLLM needs experts stored PER-EXPERT; transformers wants them FUSED and re-packs a
# per-expert checkpoint on load -- about 232 GB of copy for this model, since the MoE is
# ~116B of the 119B parameters. If an adapter trained on the FUSED copy merges cleanly into
# the PER-EXPERT one, the SFT side can be handed the cheap layout and the RL side keeps the
# one it requires, from the same weights.
#
# The claim is plausible -- SAM's LoRA targets are MLA attention projections, whose module
# names are identical either way, and the expert tensors are not targets at all. Plausible is
# not tested, so:
#
#     fuse the tiny checkpoint            -> a packed twin of the same weights
#     sam.model.build() on the PACKED one -> adapter, trained and saved
#     merge that adapter into PER-EXPERT  -> must change the weights, not silently no-op
#     vLLM serves the merged per-expert   -> the RL side still works
set -uo pipefail
set +u; module load hpc-apptainer; set -u
source /scratch/PROJECT/USER/rlhevo/cluster/clustera.env

TINY=${TINY:-/work/PROJECT/USER/leanstral_tiny}
PACKED=/tmp/tiny_packed
WORK=/tmp/xlayout
SAMDIR=/scratch/PROJECT/USER/AIProver_code/rlhevo_training/train_sam
BIND=(--bind /scratch --bind /work --bind /tmp)
RUN=("$APPTAINER" exec --nv "${BIND[@]}" --bind "$VERLENV":/verlenv
     --env PYTHONPATH=/verlenv:$SAMDIR:/scratch/PROJECT/USER/AIProver_code
     --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 "$CONTAINER")
rm -rf "$PACKED" "$WORK"; mkdir -p "$WORK"

"${RUN[@]}" python3 -u - "$TINY" "$PACKED" "$WORK" <<'PY'
import json, shutil, sys, traceback
from pathlib import Path
import torch
from safetensors import safe_open
from safetensors.torch import save_file

bad = 0
def check(ok, label, detail=""):
    global bad
    bad += 0 if ok else 1
    print(f"  {'OK  ' if ok else 'FAIL'} {label}" + (f"  {detail}" if detail else ""), flush=True)

tiny, packed, work = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
packed.mkdir(parents=True, exist_ok=True)

# ---- 1. fuse the per-expert tiny checkpoint into the transformers-native layout ----------
cfg = json.loads((tiny / "config.json").read_text())
t = cfg["text_config"]; E = t["n_routed_experts"]; L = t["num_hidden_layers"]
src = {}
with safe_open(str(tiny / "model.safetensors"), framework="pt", device="cpu") as f:
    for k in f.keys():
        src[k] = f.get_tensor(k)

out = {k: v for k, v in src.items() if ".mlp.experts." not in k}
P = "model.language_model"
for i in range(L):
    gate = torch.stack([src[f"{P}.layers.{i}.mlp.experts.{e}.gate_proj.weight"] for e in range(E)])
    up   = torch.stack([src[f"{P}.layers.{i}.mlp.experts.{e}.up_proj.weight"]   for e in range(E)])
    down = torch.stack([src[f"{P}.layers.{i}.mlp.experts.{e}.down_proj.weight"] for e in range(E)])
    out[f"{P}.layers.{i}.mlp.experts.gate_up_proj"] = torch.cat([gate, up], dim=1).contiguous()
    out[f"{P}.layers.{i}.mlp.experts.down_proj"]    = down.contiguous()
save_file(out, str(packed / "model.safetensors"), metadata={"format": "pt"})
(packed / "model.safetensors.index.json").write_text(json.dumps(
    {"metadata": {"total_size": sum(v.numel()*v.element_size() for v in out.values())},
     "weight_map": {k: "model.safetensors" for k in out}}, indent=2))
for f in ("config.json","tekken.json","params.json","chat_template.jinja","preprocessor_config.json"):
    if (tiny / f).is_file(): shutil.copy2(tiny / f, packed / f)
check(True, "fused a packed twin", f"{len(out)} tensors (was {len(src)})")

# ---- 2. train an adapter on the PACKED checkpoint, with train_sam's own code -------------
from sam import model as sam_model
try:
    sam, n_lora = sam_model.build(str(packed), pred_token="<SPECIAL_999>",
                                  lora_r=8, lora_alpha=16, proj_dim=64, dtype=torch.bfloat16)
    check(n_lora > 0, "sam.model.build() on the PACKED checkpoint", f"{n_lora:,} trainable")
except Exception as e:
    traceback.print_exc(); check(False, "build on packed", f"{type(e).__name__}: {e}")
    print(f"[xl] failures: {bad}"); sys.exit(1)

sam = sam.cuda()
ids = torch.randint(0, 2048, (2, 32), device="cuda")
lab = ids.clone(); lab[:, :8] = -100
sam.base(input_ids=ids, attention_mask=torch.ones_like(ids), labels=lab).loss.backward()
with torch.no_grad():
    for n, p in sam.named_parameters():
        if "lora_B" in n: p.add_(torch.randn_like(p) * 0.01)
sam.base.save_pretrained(str(work / "adapter"))
check((work / "adapter" / "adapter_config.json").is_file(), "adapter saved from the packed run")
del sam; torch.cuda.empty_cache()

# ---- 3. THE QUESTION: does it merge into the PER-EXPERT checkpoint? ----------------------
try:
    import transformers as tf
    from peft import PeftModel
    from transformers import AutoConfig
    c = AutoConfig.from_pretrained(tiny)
    base = getattr(tf, c.architectures[0]).from_pretrained(tiny, dtype=torch.bfloat16)
    before = {n: p.detach().clone() for n, p in base.named_parameters()
              if n.endswith(("q_a_proj.weight", "kv_b_proj.weight"))}
    merged = PeftModel.from_pretrained(base, str(work / "adapter")).merge_and_unload()
    after = dict(merged.named_parameters())
    moved = sum(1 for n, o in before.items() if not torch.equal(o, after[n]))
    check(moved == len(before),
          "adapter trained on PACKED merges into PER-EXPERT",
          f"{moved} of {len(before)} attention tensors changed")
    merged.save_pretrained(str(work / "merged"), safe_serialization=True)
    for f in ("tekken.json","params.json","chat_template.jinja","preprocessor_config.json"):
        if (tiny / f).is_file(): shutil.copy2(tiny / f, work / "merged" / f)
    mc = json.loads((work / "merged" / "config.json").read_text())
    tc = mc.get("text_config", mc)
    tc.setdefault("topk_method","noaux_tc"); tc.setdefault("scoring_func","sigmoid")
    mc["hidden_size"] = tc["hidden_size"]
    (work / "merged" / "config.json").write_text(json.dumps(mc, indent=2) + "\n")
except Exception as e:
    traceback.print_exc(); check(False, "cross-layout merge", f"{type(e).__name__}: {e}")

print(f"[xl] stage-1 failures: {bad}")
sys.exit(1 if bad else 0)
PY
rc=$?; echo "[xl] python exit=$rc"; [ $rc -ne 0 ] && exit $rc

echo "[xl] === does vLLM still serve the merged per-expert result? ==="
"$APPTAINER" exec --nv "${BIND[@]}" --bind "$VERLENV":/verlenv --env PYTHONPATH=/verlenv \
  --env VLLM_CACHE_ROOT=/tmp/vllmcache "$CONTAINER" python3 -u -c "
from vllm import LLM, SamplingParams
llm = LLM(model='$WORK/merged', tensor_parallel_size=1, max_model_len=2048,
          gpu_memory_utilization=0.60, tokenizer_mode='mistral', trust_remote_code=True,
          limit_mm_per_prompt={'image': 0}, enforce_eager=True)
print('[xl] use_mla =', getattr(llm.llm_engine.vllm_config.model_config, 'use_mla', None))
o = llm.generate(['theorem t : 1 = 1 := by'], SamplingParams(temperature=0.0, max_tokens=6))
print('[xl] generated:', repr(o[0].outputs[0].text))
print('[xl] RESULT: an adapter trained on the FUSED layout works on the PER-EXPERT one')
"
echo "[xl] exit=$?"
