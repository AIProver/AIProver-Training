#!/bin/bash
#SBATCH -J rlhevo_4bit
#SBATCH -o /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -p gh
#SBATCH -A ALLOCATION_A
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -t 01:00:00
#
# CAN THIS MODEL BE LOADED QUANTIZED, AND WOULD THAT PUT CLUSTERA BACK IN PLAY?
#
# ClusterA has 71 idle nodes to ClusterB's 1, so queue time differs by hours per reservation.
# What rules it out today is ONE number, measured in job 3451927: rank 0 needs 220.3 GB of
# host RAM to materialise the bf16 checkpoint, and a gh node has 212.75 GB. It misses by ~7.
#
# At 8 bits the same weights are ~119 GB, which fits with room -- and quantising is NOT a
# departure from this experiment, which was the objection worth checking. The harness servers
# every recorded fitness was measured against run the RELEASED checkpoint, and that is fp8:
#   `--config-format mistral ... FP8 MoE via FLASHINFER_CUTLASS; quantization=fp8`
# So the reference numbers are already quantised; bf16 training is the odd one out.
#
# WHAT THIS PROBE ANSWERS, in order of what would kill the idea:
#   1. does transformers load a 119B DeepSeek-V3-style MoE under bitsandbytes at all
#   2. what is the real peak RssAnon -- the number that decides whether a gh node holds it
#   3. are the parameters ordinary tensors or bnb SUBCLASSES (Int8Params / Params4bit)
#      -- FSDP2 shards parameters into DTensors, and a subclass is where that breaks
#   4. does the LoRA target regex still match, since PEFT sees different module classes
#
# It does NOT try to train. If (1)-(3) fail there is nothing to train.
set -uo pipefail
set +u; module load hpc-apptainer; set -u
source /scratch/PROJECT/USER/rlhevo/cluster/clustera.env

MODEL=${MODEL:-/work/PROJECT/USER/leanstral_hf_pe}
BIND=(--bind /scratch --bind /work --bind /tmp --bind /home1:/home1:ro)

echo "[8bit] node     $(hostname)"
echo "[8bit] MemTotal $(awk '/MemTotal/{printf "%.1f GB", $2/1048576}' /proc/meminfo)"
echo "[8bit] model    $MODEL"

"$APPTAINER" exec --nv "${BIND[@]}" --env PYTHONPATH="$VERLENV" --env MODEL="$MODEL" \
  "$CONTAINER" python3 - <<'PY'
import os, threading, time
from pathlib import Path

def rss_anon_gb():
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("RssAnon:"):
            return int(line.split()[1]) / 1048576
    return 0.0

peak = {"v": 0.0, "stop": False}
threading.Thread(target=lambda: [
    peak.__setitem__("v", max(peak["v"], rss_anon_gb())) or time.sleep(0.25)
    for _ in iter(lambda: not peak["stop"], False)], daemon=True).start()

try:
    import bitsandbytes as bnb
    print(f"[8bit] bitsandbytes {bnb.__version__}", flush=True)
except Exception as e:
    print(f"[8bit] FATAL bitsandbytes unavailable: {type(e).__name__}: {e}", flush=True)
    raise SystemExit(1)

import torch
from transformers import (AutoConfig, AutoModelForImageTextToText,
                          AutoModelForCausalLM, BitsAndBytesConfig)

model = os.environ["MODEL"]
cfg = AutoConfig.from_pretrained(model)
cfg.tie_word_embeddings = False
if hasattr(cfg, "text_config"):
    cfg.text_config.tie_word_embeddings = False

# 4-BIT NF4, NOT 8-BIT, and the first probe is why.
#     At 8 bits this model is 119B x 1 byte = 119 GB against a GH200's 96 GB, so `device_map`
#     had nowhere to put the remainder and bitsandbytes refuses CPU offload:
#         ValueError: Some modules are dispatched on the CPU or the disk.
#     (job 955345). There is also no CPU-only path to fall back to -- bnb int8 quantises ON
#     the GPU, so "measure the host-RAM peak instead" is not available either.
#
#     4-bit halves it to ~60 GB, which fits on one card, and it is what QLoRA actually is --
#     the method with the published evidence that a quantised FROZEN base costs little. That
#     matters here because LoRA means the base never receives a gradient: only the adapters
#     do, in bf16. `bnb_4bit_compute_dtype` is what those matmuls run in.
#
#     Experts are NOT skipped. They are 116B of the 119B parameters, so skipping them would
#     quantise almost nothing. The router (`mlp.gate`) IS skipped: it decides WHICH experts
#     fire, and quantisation noise there changes routing rather than precision.
qc = BitsAndBytesConfig(load_in_4bit=True,
                        bnb_4bit_quant_type="nf4",
                        bnb_4bit_use_double_quant=True,
                        bnb_4bit_compute_dtype=torch.bfloat16,
                        llm_int8_skip_modules=["lm_head", "vision_tower",
                                               "multi_modal_projector", "mlp.gate"])
# WHAT DOES THE PROBE ACTUALLY SEE? The 8-bit run failed with "dispatched on the CPU or the
# disk" and the message alone cannot distinguish "the GPU is too small" from "there is no GPU".
print(f"[8bit] cuda available={torch.cuda.is_available()} count={torch.cuda.device_count()}",
      flush=True)
for i in range(torch.cuda.device_count()):
    free, total = torch.cuda.mem_get_info(i)
    print(f"[8bit]   gpu{i} {torch.cuda.get_device_name(i)}  "
          f"free {free/2**30:.1f} / total {total/2**30:.1f} GiB", flush=True)

n_params = sum(p.numel() for p in [] ) or None   # counted after load; estimate from config:
try:
    tc = getattr(cfg, "text_config", cfg)
    est = (tc.num_hidden_layers * tc.n_routed_experts * 3 * tc.hidden_size
           * tc.moe_intermediate_size)
    print(f"[8bit] routed-expert params alone: {est/1e9:.1f} B  "
          f"-> {est*0.5/2**30:.1f} GiB at 4 bits", flush=True)
except Exception as e:
    print(f"[8bit] (could not estimate: {e})", flush=True)

# EXPLICIT device_map, not "auto". `auto` silently falls back to CPU/disk when its own
# accounting says the model will not fit, and then bnb rejects the result -- so the failure
# reports the SYMPTOM (something landed on CPU) rather than the cause. Pinning everything to
# GPU 0 makes an over-large model fail as a plain CUDA OOM, which is unambiguous.
t0 = time.time()
try:
    m = AutoModelForImageTextToText.from_pretrained(
        model, config=cfg, quantization_config=qc, dtype=torch.bfloat16, device_map={"": 0})
except Exception as e:
    print(f"[8bit] image-text-to-text failed ({type(e).__name__}: {e}); causal LM", flush=True)
    m = AutoModelForCausalLM.from_pretrained(
        model, config=cfg, quantization_config=qc, dtype=torch.bfloat16, device_map={"": 0})
load_s = time.time() - t0
time.sleep(1.0); peak["stop"] = True; time.sleep(0.4)

print(f"[8bit] LOADED in {load_s:.0f}s   peak RssAnon {peak['v']:.1f} GB", flush=True)

# (3) what ARE the parameters? FSDP2 has to shard these.
from collections import Counter
kinds = Counter(type(p).__name__ for p in m.parameters())
print(f"[8bit] parameter classes: {dict(kinds)}", flush=True)
subclassed = {k: v for k, v in kinds.items() if k not in ("Parameter",)}
print(f"[8bit] non-plain params: {subclassed or 'none'}  "
      f"<- FSDP2 shards these into DTensors; subclasses are the risk", flush=True)

# (4) does the LoRA regex still match anything?
import re
pat = re.compile(r'(?!.*vision_tower).*\.(q_a_proj|q_b_proj|kv_a_proj_with_mqa|kv_b_proj|o_proj'
                 r'|shared_experts\.(gate_proj|up_proj|down_proj))')
hits = [n for n, _ in m.named_modules() if pat.fullmatch(n)]
print(f"[8bit] LoRA regex matches {len(hits)} modules  e.g. {hits[:2]}", flush=True)

tot = 212.75
print("[8bit] ================ VERDICT ================")
print(f"[8bit]   peak {peak['v']:.1f} GB vs a gh node's {tot:.1f} GB -> "
      f"{'FITS' if peak['v'] < tot * 0.92 else 'DOES NOT FIT'}")
PY
echo "[8bit] exit=$?"
