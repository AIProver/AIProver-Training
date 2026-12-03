#!/bin/bash
# DRIVE LEANSTRAL-1.5 TO PRODUCTION ON CLUSTERA, WITHOUT A HUMAN IN THE LOOP.
#
#   bash cluster/go_live_clustera.sh
#
# Every step here was previously done by hand, one turn at a time, which meant the run stalled
# whenever nobody was driving. The sequence is fixed and each step has a checkable outcome, so
# it belongs in a script:
#
#   1. wait for the fuse job to produce the FUSED checkpoint on ClusterA's scratch
#   2. verify it -- shard count, index total_size, and NO per-expert keys left
#   3. measure rank-0 host RAM against it. THE DECISIVE TEST: per-expert peaks at 220.3 GB of
#      anonymous memory on a 212.75 GB node (job 3451927), because transformers re-packs 128
#      experts per layer with `torch.stack`. Fused is its native layout, so the safetensors
#      should stay mmap'd and FILE-BACKED. If RssAnon does not come in under the node, ClusterA is
#      out and this script stops rather than burning a reservation to find out.
#   4. point the run at ClusterA and submit production
#
# It refuses at the first step that does not check out. A stall is recoverable; a reservation
# spent on an unverified checkpoint is not.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 2

PY=${PY:-/home/USER/lean_env/bin/python3}
VSOCK=$HOME/.ssh/clustera.sock
VHOST=clustera
FUSE_JOB=${FUSE_JOB:-955916}
FUSED=/scratch/PROJECT/USER/leanstral_hf_fused
log() { echo "[go-live $(date +%H:%M:%S)] $*"; }
vsh() { ssh -o ControlPath="$VSOCK" "$VHOST" "$@"; }

# ---------------------------------------------------------------- 1. the fuse
log "waiting for fuse job $FUSE_JOB"
for _ in $(seq 1 120); do
  st=$(vsh "sacct -j $FUSE_JOB --format=State -X -n 2>/dev/null" | tr -d ' ')
  case "$st" in
    COMPLETED*) log "fuse COMPLETED"; break ;;
    FAILED*|CANCELLED*|TIMEOUT*) log "FATAL fuse ended $st"; exit 3 ;;
  esac
  n=$(vsh "grep -c 'mlp.experts done' /scratch/PROJECT/USER/joblogs/rlhevo_fuse_${FUSE_JOB}.out 2>/dev/null" || echo 0)
  log "  fuse $st  ${n}/36 layers"
  sleep 60
done

# ------------------------------------------------------------- 2. verify it
log "verifying $FUSED"
# `python3`, not `$PY`: that variable names the VM's interpreter and this runs on the
# cluster, where the path does not exist. The first attempt died on exactly that.
vsh "python3 - <<'PY'
import json, sys
from pathlib import Path
d = Path('$FUSED')
idx = d / 'model.safetensors.index.json'
if not idx.is_file():
    print('FATAL no index'); sys.exit(1)
m = json.loads(idx.read_text())
wm = m['weight_map']
shards = sorted(set(wm.values()))
per_expert = [k for k in wm if '.experts.0.' in k or '.experts.1.' in k]
packed = [k for k in wm if k.endswith(('.mlp.experts.gate_up_proj', '.mlp.experts.down_proj'))]
size = m.get('metadata', {}).get('total_size', 0)
print(f'  tensors {len(wm)}  shards {len(shards)}  total_size {size/2**30:.1f} GiB')
print(f'  packed expert tensors {len(packed)} (expect 72)')
print(f'  per-expert keys left {len(per_expert)} (expect 0)')
ok = len(packed) == 72 and not per_expert and size > 200 * 2**30 and (d/'config.json').is_file()
print('  VERDICT', 'OK' if ok else 'BAD')
sys.exit(0 if ok else 1)
PY" || { log "FATAL fused checkpoint did not verify"; exit 4; }

# ------------------------------------------------- 3. the host-RAM question
log "measuring rank-0 host RAM against the FUSED checkpoint"
RAMJOB=$(vsh "cd /scratch/PROJECT/USER/rlhevo && MODEL=$FUSED sbatch --parsable --export=ALL,MODEL=$FUSED cluster/probe_host_ram_clustera.slurm 2>/dev/null" | tail -1)
if [ -z "$RAMJOB" ]; then log "FATAL could not submit the host-RAM probe"; exit 5; fi
log "  probe job $RAMJOB"
for _ in $(seq 1 90); do
  st=$(vsh "sacct -j $RAMJOB --format=State -X -n 2>/dev/null" | tr -d ' ')
  case "$st" in
    COMPLETED*|FAILED*|CANCELLED*|TIMEOUT*) log "  probe $st"; break ;;
  esac
  sleep 45
done
vsh "grep hostram /scratch/PROJECT/USER/joblogs/rlhevo_hostram_v_${RAMJOB}.out 2>/dev/null | tail -12"
PEAK=$(vsh "grep -oE 'peak RssAnon +[0-9.]+' /scratch/PROJECT/USER/joblogs/rlhevo_hostram_v_${RAMJOB}.out 2>/dev/null | grep -oE '[0-9.]+' | tail -1")
log "  measured peak RssAnon = ${PEAK:-unknown} GB against a 212.75 GB node"
awk -v p="${PEAK:-9999}" 'BEGIN{exit !(p+0 > 0 && p+0 < 190)}' || {
  log "FATAL fused does not fit a ClusterA node either (${PEAK:-unknown} GB). ClusterA is out;"
  log "      ClusterB keeps the run. NOT submitting."
  exit 6
}
log "  FITS -- fused removes the re-pack, so ClusterA can train this model"

# ------------------------------------------------------ 4. go live on ClusterA
log "pointing the run at ClusterA"
$PY - <<'PY'
import pathlib, re
p = pathlib.Path("config.yaml"); s = p.read_text()
s = re.sub(r"(\n    system: )clusterb", r"\1clustera", s, count=1)
p.write_text(s)
import sys; sys.path.insert(0, ".")
from rlhevo.config import Config
c = Config.load("config.yaml")
print("  system      ", (c.rl.cluster or {}).get("system"))
print("  policy.path ", c.policy.path)
print("  merge_on_sync", c.policy.lora.merge_on_sync if hasattr(c.policy,'lora') else '?')
PY
log "running verify"
$PY interleave.py --config config.yaml verify || { log "FATAL verify failed"; exit 7; }
log "SUBMITTING PRODUCTION TRAINING ON CLUSTERA"
nohup $PY -u interleave.py --config config.yaml run > /tmp/prod_clustera.log 2>&1 &
sleep 90
tail -20 /tmp/prod_clustera.log
log "production driver started (pid $!) -- log /tmp/prod_clustera.log"
