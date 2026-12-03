#!/bin/bash
#SBATCH -J rlhevo_hostram_v
#SBATCH -o /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -e /scratch/PROJECT/USER/joblogs/%x_%j.out
#SBATCH -p gh
#SBATCH -A ALLOCATION_A
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -t 01:00:00
#
# WHAT DOES A NON-ZERO FSDP RANK COST IN HOST RAM?  The number that decides 8 GPUs or 16.
#
# All that job 3450012 proves is that 4 ranks exhausted 1007 GB, i.e. >252 GB/rank. It was
# written up as "~454 GB/rank" by assuming transformers holds the per-expert source AND the
# re-packed copy at once, and on that unmeasured assumption the run was cut from 4 GPUs per
# node to 2. The corroborating detail against it is in the failure itself: the allocation that
# died was 2147483648 bytes = EXACTLY 2.0 GiB = one [128, 2048, 4096] bf16 expert stack for a
# SINGLE layer. transformers merges per layer and releases sources as it goes, so the fusion
# costs about one layer, not a second model. 4 x ~249 GB = ~996 of 1007 explains that job.
#
# NO torchrun, NO NCCL, NO device mesh -- and that is the fix, not a shortcut.
#     The first version of this probe built a real 2-rank mesh so it could ask verl's own
#     `get_init_weight_context_manager` which branch each rank takes. Rank 1 never started
#     (the job holds GPUs but `torch.cuda.set_device(1)` never ran), so rank 0 sat in
#     `dist.barrier()` for 37 minutes at 1.4 GB while the node stayed 988 GB free. It measured
#     nothing.
#     The distributed machinery was never load-bearing. verl's gate reduces to ONE choice:
#         rank 0      -> `cpu_init_weights`      (a plain CPU load)
#         rank != 0   -> `init_empty_weights`    (accelerate's meta-device context)
#     Both are ordinary context managers. Entering each in a plain process and measuring is
#     exactly as faithful, needs no GPUs, and cannot deadlock.
#
# RssAnon, NOT VmHWM. VmHWM counts RssFile -- the mmap'd checkpoint pages the kernel can drop
# under pressure -- so it over-reports, in the SAME direction as the error this exists to
# correct. `torch.stack` allocates anonymous pages, which cannot be reclaimed; that is the
# real pressure. RssAnon has no kernel high-water mark, hence the sampler thread.
set -uo pipefail
set +u; module load hpc-apptainer; set -u
source /scratch/PROJECT/USER/rlhevo/cluster/clustera.env

MODEL=${MODEL:-/scratch/PROJECT/USER/leanstral_hf_fused}
BIND=(--bind /scratch --bind /work --bind /tmp --bind /home1:/home1:ro)

echo "[hostram] node      $(hostname)"
echo "[hostram] MemTotal  $(awk '/MemTotal/{printf "%.1f GB", $2/1048576}' /proc/meminfo)"
echo "[hostram] model     $MODEL"

cat > /tmp/hostram_one.py <<'PY'
import json, os, sys, threading, time
from pathlib import Path

MODE = sys.argv[1]          # "full" (rank 0) or "meta" (rank != 0)

def rss_anon_gb():
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("RssAnon:"):
            return int(line.split()[1]) / 1048576
    return 0.0

peak = {"v": 0.0, "stop": False}
def sample():
    while not peak["stop"]:
        peak["v"] = max(peak["v"], rss_anon_gb())
        time.sleep(0.25)
threading.Thread(target=sample, daemon=True).start()

import torch
from transformers import AutoConfig, AutoModelForImageTextToText, AutoModelForCausalLM
from accelerate import init_empty_weights
import contextlib

model = os.environ["MODEL"]
cfg = AutoConfig.from_pretrained(model)
# Exactly what `rl.render_config` puts in `model.override_config`.
cfg.tie_word_embeddings = False
if hasattr(cfg, "text_config"):
    cfg.text_config.tie_word_embeddings = False

# verl's gate, `fsdp_utils.py:64-75`, reduced to the one choice it actually makes.
ctx = init_empty_weights if MODE == "meta" else (lambda: contextlib.nullcontext())

t0 = time.time()
with ctx():
    try:
        m = AutoModelForImageTextToText.from_pretrained(model, torch_dtype=torch.bfloat16, config=cfg)
    except Exception as e:
        print(f"[hostram][{MODE}] image-text-to-text failed ({type(e).__name__}); causal LM", flush=True)
        m = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.bfloat16, config=cfg)
load_s = time.time() - t0
time.sleep(1.0); peak["stop"] = True; time.sleep(0.4)

n_meta = sum(1 for p in m.parameters() if p.is_meta)
n_real = sum(1 for p in m.parameters() if not p.is_meta)
print(f"[hostram][{MODE}] after from_pretrained: peak RssAnon {peak['v']:.1f} GB   "
      f"real={n_real} meta={n_meta}   ({load_s:.0f}s)", flush=True)

# NOW TOUCH EVERY PARAMETER, which is what FSDP does when it shards.
#     `from_pretrained` on a fused checkpoint MAPS the file rather than copying it, so it
#     returns in about a second with nothing resident -- which is what the first version of
#     this probe measured and mistook for the whole story. The bytes are read later, and the
#     production run then reached 203.06 of 212.75 GB and had its workers killed by Ray
#     (job 955931). What matters is not the total but the SPLIT: clean file-backed pages are
#     reclaimable and cannot cause a real OOM, anonymous ones can.
def _rss(key):
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(key):
            return int(line.split()[1]) / 1048576
    return 0.0

if MODE == "full":
    peak["stop"] = False
    peak["v"] = 0.0
    threading.Thread(target=sample, daemon=True).start()
    t1 = time.time()
    n = 0
    for _, prm in m.named_parameters():
        if prm.is_meta:
            continue
        # EVERY PAGE, not element [0]. The previous version read one element per tensor,
        # which faults ONE 4 KiB page out of a 4 GiB tensor -- about 3 MB in total -- and
        # duly reported 0.8 GB while the production run reached 203 GB. A strided read at
        # the page granularity touches the whole mapping without allocating a copy of it.
        flat = prm.data.view(-1)
        step = max(1, 4096 // prm.data.element_size())
        flat[::step].sum().item()
        n += 1
        if n % 100 == 0:
            print(f"[hostram][{MODE}]   {n} params  RssAnon {_rss('RssAnon:'):7.1f} GB  "
                  f"RssFile {_rss('RssFile:'):7.1f} GB  "
                  f"MemAvail {_meminfo('MemAvailable:'):7.1f} GB", flush=True)
    time.sleep(1.0); peak["stop"] = True; time.sleep(0.4)
    print(f"[hostram][{MODE}] after touching {n} params, every page ({time.time()-t1:.0f}s):",
          flush=True)
    print(f"[hostram][{MODE}]   RssAnon  {_rss('RssAnon:'):8.1f} GB  <- NOT reclaimable",
          flush=True)
    print(f"[hostram][{MODE}]   RssFile  {_rss('RssFile:'):8.1f} GB  <- clean page cache, "
          f"the kernel can drop this", flush=True)
    print(f"[hostram][{MODE}]   VmRSS    {_rss('VmRSS:'):8.1f} GB  <- what Ray's monitor "
          f"counts", flush=True)
Path(f"/tmp/hostram_{MODE}.json").write_text(json.dumps(
    {"mode": MODE, "peak_gb": peak["v"], "n_meta": n_meta, "n_real": n_real, "load_s": load_s}))
PY

for MODE in meta full; do
  echo "[hostram] ---- $MODE ----"
  "$APPTAINER" exec "${BIND[@]}" --env PYTHONPATH="$VERLENV" --env MODEL="$MODEL" \
    "$CONTAINER" python3 /tmp/hostram_one.py "$MODE"
done

python3 - <<'PY'
import json
from pathlib import Path
tot = 212.75
r = {}
for m in ("meta", "full"):
    p = Path(f"/tmp/hostram_{m}.json")
    if p.is_file():
        r[m] = json.loads(p.read_text())
if len(r) < 2:
    raise SystemExit("[hostram] incomplete")
full, meta = r["full"]["peak_gb"], r["meta"]["peak_gb"]
print("[hostram] ================ RESULT ================")
print(f"[hostram]   rank 0     (cpu_init_weights)   {full:7.1f} GB   "
      f"real={r['full']['n_real']} meta={r['full']['n_meta']}")
print(f"[hostram]   rank != 0  (init_empty_weights) {meta:7.1f} GB   "
      f"real={r['meta']['n_real']} meta={r['meta']['n_meta']}")
print(f"[hostram] ---- per node, {tot:.0f} GB ----")
for ranks in (2, 4):
    need = full + meta * (ranks - 1)
    print(f"[hostram]   {ranks} ranks/node  {need:7.1f} GB  "
          f"{'FITS' if need < tot * 0.92 else 'DOES NOT FIT'}  -> {ranks*4} GPUs over 4 nodes")
print(f"[hostram]   (all ranks loading fully: {full*4:7.1f} GB for 4 -- what job 3450012 did)")
PY
echo "[hostram] exit=$?"
