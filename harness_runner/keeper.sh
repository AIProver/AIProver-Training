#!/bin/bash
# Keep a multi-day, multi-instance harness rollout alive across server turnover, tunnel death
# and process death.
#
#   nohup bash keeper.sh > /home/USER/hevo_step0val/keeper.log 2>&1 &
#
# WHY THIS EXISTS
#     A full pass@4 over 771 problems is ~3-4 days of wall clock, and nothing in the path
#     survives that unattended:
#       * a SLURM server job is capped at 48 h, so the endpoint MOVES to a new node mid-run;
#       * the ssh forward then points at a dead node, and the harness still writes a
#         well-formed result.json with compiles=False -- which resume SKIPS FOREVER as a false
#         negative. A dead endpoint is therefore far worse than a stopped run;
#       * runner.py exits 3 while problems remain and 0 when a rollout index completes, so it
#         must be re-invoked to advance from rollout k to k+1 at all.
#
# IDENTITY IS THE --out-dir, NOT THE HARNESS FILE
#     Several INSTANCES can share one --tag: runner.py's claim() is an atomic mkdir, so two
#     processes partition the same problem set with no duplicated work, and MANIFEST.json
#     accepts them because the harness sha and dataset sha match. That is how `best` runs on
#     two GPU servers at once.
#
#     But it means `--harness .../best_harness.py` no longer identifies ONE process. Matching
#     on it made `runner_port` return whichever instance pgrep listed first; when that
#     disagreed with the instance's own endpoint the keeper would "correct" it by killing
#     EVERY process using that harness -- taking down the sibling instance too. So every
#     lookup below keys on the unique --out-dir instead.
set -uo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
W=${W:-/home/USER/hevo_step0val}
WS=${WS:-/home/USER/hevo_ws2}
INTERVAL=${INTERVAL:-180}
# Where each local port was last forwarded, so forward() can cancel the OLD target. Survives
# a keeper restart on purpose: the stale forward outlives the keeper, so the memory must too.
FWD_STATE=${FWD_STATE:-$W/.fwd}
STAMP_SOCK=$HOME/.ssh/clusterb.sock
STAMP_HOST=USER@clusterb.example.org
CLUSTERA_SOCK=$HOME/.ssh/clustera.sock
CLUSTERA_HOST=USER@clustera.example.org
VB_HANDOFF=/scratch/PROJECT/USER/servers/leanstral_clustera_b.txt
VA_HANDOFF=/scratch/PROJECT/USER/servers/leanstral_clustera.txt
ST_HANDOFF=/scratch/PROJECT/USER/servers/leanstral.txt

# instance -> the tag whose workspaces it fills, its harness, its worker count
#
# ADDING CAPACITY WITHOUT LOSING WORK
#     Raising --workers on a live instance means killing it, and its in-flight rollouts die
#     with it. Adding an INSTANCE does not: claim() is an atomic mkdir, so a new process just
#     partitions the remaining problems with the existing ones. So `best3`/`init2` exist as
#     extra arms on the same tags, off by default. Turn them on by restarting the keeper with
#     e.g. INSTANCES="init best best2 best3" -- the keeper sees them as down and starts them.
#     They must be keeper-managed rather than launched by hand: an unmanaged arm keeps
#     dispatching into a dead endpoint after the server job rolls over, and every one of those
#     runs lands as a well-formed compiles=False that resume skips forever.
declare -A TAG=(     [init]=step0val_init_k4 [best]=step0val_best_k4 [best2]=step0val_best_k4 [best3]=step0val_best_k4 [init2]=step0val_init_k4 [best_st]=step0val_best_k4 )
declare -A HARNESS=( [init]=../B_seed_harness_vibe_mcp/init_harness.py  [best]=best_harness.py  [best2]=best_harness.py  [best3]=best_harness.py  [init2]=../B_seed_harness_vibe_mcp/init_harness.py  [best_st]=best_harness.py )
# 2026-08-26: box went 64 GB -> 128 GB. Measured cost is 1.33 GB per concurrent agent, so
# (125 - 20 headroom) / 1.33 = ~78 agents fits with room for the Lean compile bursts. Override
# per-run with WORKERS_INIT / WORKERS_BEST / WORKERS_BEST2; restart.sh exports them.
declare -A WORKERS=( [init]=${WORKERS_INIT:-18} [best]=${WORKERS_BEST:-36} [best2]=${WORKERS_BEST2:-24} [best3]=${WORKERS_BEST3:-16} [init2]=${WORKERS_INIT2:-8} [best_st]=${WORKERS_BEST_ST:-18} )
declare -A TIMEOUT=( [init]=${TIMEOUT_INIT:-2700} [best]=${TIMEOUT_BEST:-7200} [best2]=${TIMEOUT_BEST:-7200} [best3]=${TIMEOUT_BEST:-7200} [init2]=${TIMEOUT_INIT:-2700} [best_st]=${TIMEOUT_BEST:-7200} )
# candidate servers in PREFERENCE order: localport|sock|host|handoff
declare -A CANDS=(
  [init]="18051|$STAMP_SOCK|$STAMP_HOST|$ST_HANDOFF
18054|$CLUSTERA_SOCK|$CLUSTERA_HOST|$VB_HANDOFF"
  [best]="18052|$CLUSTERA_SOCK|$CLUSTERA_HOST|$VA_HANDOFF"
  [best2]="18053|$CLUSTERA_SOCK|$CLUSTERA_HOST|$VB_HANDOFF"
  # On ClusterA-B, NOT ClusterA-A. Each ClusterA server saturates at ~36 concurrent requests, and
  # `best`'s 36 workers already fill ClusterA-A exactly: pointing best3 there pinned VA at
  # run=36 with wait=6-9 queued, which is pure added latency and no extra throughput.
  [best3]="18053|$CLUSTERA_SOCK|$CLUSTERA_HOST|$VB_HANDOFF"
  [init2]="18051|$STAMP_SOCK|$STAMP_HOST|$ST_HANDOFF
18054|$CLUSTERA_SOCK|$CLUSTERA_HOST|$VB_HANDOFF"
  # 2026-08-28: the best harness on CLUSTERB, added when init finished and freed that server.
  # ClusterB ONLY, with no ClusterA fallback on purpose -- best (36w) and best2 (16w) already
  # fill ClusterA-A and ClusterA-B, so a third arm failing over there would queue behind them and
  # add latency without throughput, exactly as measured for best3 in the note above.
  #
  # CONTEXT LENGTH: until job 3441353 walls at 14:13 this server is the 200k build; its
  # successor 3444531 carries --max-model-len 1048576. The user chose to use the 200k in the
  # meantime rather than leave the GPU idle. Watch for `conversation context exceeds` in
  # best's agent_error rows while this arm runs on the 200k server -- those persist as real
  # 0.00 rows (they are NOT classified as infra), and 16 of them hit init on this same server.
  [best_st]="18051|$STAMP_SOCK|$STAMP_HOST|$ST_HANDOFF"
)
read -r -a INSTANCES <<< "${INSTANCES:-init best best2}"

log() { echo "[$(date +%F' '%H:%M:%S)] $*"; }
# Three tries, not one. A single slow probe is NOT evidence the endpoint is down: this host
# runs ~78 agents and periodically sits at 3-4 GB free with load over 20, which is enough to
# stall one curl. Treating that as "down" sends pick_endpoint into forward(), whose
# `ssh -O cancel` tears the tunnel out from under every in-flight request on that port --
# a burst of client-side "Network error" across many agents at once, while vLLM logs zero
# failures. It restarts no instance and logs nothing, so the bounce is otherwise invisible.
# Those rollouts are retried, not persisted, so the cost is wasted compute, not bad data.
endpoint_ok() {
  local i
  for i in 1 2 3; do
    curl -s -m 20 "http://localhost:$1/v1/models" 2>/dev/null | grep -q '"object"' && return 0
    [ "$i" -lt 3 ] && sleep 3
  done
  return 1
}

# Re-point a local port at whatever node the server's handoff file currently names.
forward() {  # port sock host handoff
  local port=$1 sock=$2 host=$3 handoff=$4 line node rport prev
  # -n on EVERY ssh here. pick_endpoint drives its candidate list with
  # `while read ... <<< "${CANDS[$i]}"`, and ssh reads stdin -- so without -n the first
  # candidate's ssh SWALLOWS the remaining candidate lines and the loop exits having never
  # tried them. That is why init reported "no reachable server" while its failover port
  # answered in 0 s: the fallback was eaten, not tested.
  ssh -n -O check -S "$sock" "$host" >/dev/null 2>&1 || return 1
  line=$(ssh -n -S "$sock" "$host" "cat $handoff 2>/dev/null" 2>/dev/null) || return 1
  node=$(sed -n 's/.*node=\([^ ]*\).*/\1/p' <<<"$line")
  rport=$(sed -n 's/.*port=\([^ ]*\).*/\1/p' <<<"$line")
  # An empty node yields 'Invalid forwarding request', after which ssh drops to a fresh
  # connection and demands MFA -- which no unattended loop can answer.
  [ -n "$node" ] && [ -n "$rport" ] || return 1
  # CANCEL THE OLD TARGET, NOT THE NEW ONE
  #     `ssh -O cancel` matches a forward by its EXACT target, so cancelling with the node we
  #     are moving TO can never remove a forward still bound to the node we are moving FROM:
  #     the cancel returns "port not forwarded", the -O forward right after it returns "Port
  #     forwarding failed" because the port is still bound, and forward() fails every time it
  #     is called from then on. The instance is then stuck until someone clears it BY HAND.
  #     Re-pointing a port at a new node has therefore never worked; rollovers only ever
  #     survived because failover moved to a DIFFERENT port (init 18051 -> 18054). Instances
  #     with a single candidate -- best and best2 -- have no such escape.
  #
  #     Measured 2026-08-27: ClusterA-A timed out at 16:54, its replacement was serving by 17:06,
  #     and best still sat dead on 18052 at 18:30 with 36 workers idle. ClusterB's 18051 had
  #     been pinned to a node that died on 2026-08-26 for over a day, so init never once used
  #     its preferred server.
  #
  #     ssh will not tell us where a port currently points, so record it ourselves and cancel
  #     THAT. The cancel on the new target stays as a no-op safety net for a port this file
  #     has no memory of (first run, or a forward made by hand).
  prev=$(cat "$FWD_STATE/$port" 2>/dev/null)
  [ -n "$prev" ] && ssh -n -O cancel -S "$sock" -L "$port:$prev" "$host" >/dev/null 2>&1
  ssh -n -O cancel -S "$sock" -L "$port:$node:$rport" "$host" >/dev/null 2>&1
  ssh -n -O forward -S "$sock" -L "$port:$node:$rport" "$host" >/dev/null 2>&1 || return 1
  echo "$node:$rport" > "$FWD_STATE/$port"
  endpoint_ok "$port"
}

pick_endpoint() {  # instance -> echoes the first port that answers
  local port sock host handoff
  while IFS='|' read -r port sock host handoff; do
    [ -n "${port:-}" ] || continue
    endpoint_ok "$port" && { echo "$port"; return 0; }
    # RE-VERIFY AFTER FORWARDING. `forward` only proves a tunnel was created, not that anything
    # answers through it: re-pointing at the node named in a STALE handoff file succeeds
    # trivially. On 2026-08-29 ClusterA-A's job 940539 walled, the handoff still named its dead
    # node, and this returned 18052 as usable -- so the keeper restarted `best` into a dead
    # endpoint, then stopped it 180s later, orphaning ~20 result.json rows as false negatives
    # each cycle (see RUNBOOK_eval_refresh.md). Failing here instead yields "NO reachable
    # server. Not dispatching", which costs throughput and destroys nothing.
    forward "$port" "$sock" "$host" "$handoff" && endpoint_ok "$port" && { echo "$port"; return 0; }
  done <<< "${CANDS[$1]}"
  return 1
}

# --- all three keyed on the unique --out-dir, so siblings never match each other -----------
pids_of() {  # instance -> the run_step1.py pid(s) for THIS instance only
  pgrep -f "run_step1.py .*--out-dir $W/$1 " 2>/dev/null
}
runner_port() {  # instance -> the port THIS instance was launched against
  pgrep -af "run_step1.py .*--out-dir $W/$1 " 2>/dev/null \
    | sed -n 's#.*localhost:\([0-9]*\)/v1.*#\1#p' | head -1
}
stop_instance() {
  local i=$1 p
  for p in $(pids_of "$i"); do kill -TERM "$p" 2>/dev/null; done
  sleep 4
  for p in $(pgrep -f "runner.py dataset .*--results $W/$i/"); do kill -TERM "$p" 2>/dev/null; done
  sleep 3
  # Only this instance's staged harness path, so a sibling's agents are untouched.
  for p in $(pgrep -f "$W/$i/${TAG[$i]}_scripts/harness.py"); do kill -KILL "$p" 2>/dev/null; done
}
start_instance() {
  local i=$1 port=$2
  ( cd "$HERE" && nohup python3 run_step1.py \
      --harness "../C_harness_evolution_step0/${HARNESS[$i]}" \
      --api-base "http://localhost:$port/v1" \
      --dataset ../../ablations/common/dataset/devset771.jsonl \
      --tag "${TAG[$i]}" --out-dir "$W/$i" \
      --rollouts 4 --workers "${WORKERS[$i]}" --timeout "${TIMEOUT[$i]}" \
      --env-yaml ../harness_evolution/config.yaml \
      --apptainer-shim ../harness_evolution/tools/apptainer-local \
      >> "$W/${i}_step1.log" 2>&1 & )
  log "  $i: started on port $port (workers=${WORKERS[$i]}, tag ${TAG[$i]})"
}

tot=0; desc=""
for i in "${INSTANCES[@]}"; do tot=$((tot + ${WORKERS[$i]})); desc+="$i=${WORKERS[$i]}w "; done
TIGHT=0
mkdir -p "$FWD_STATE"
log "keeper up (interval ${INTERVAL}s): ${desc}total=${tot} agents"
while true; do
  for i in "${INSTANCES[@]}"; do
    if ! port=$(pick_endpoint "$i"); then
      # Refusing to START one was never enough: the instance ALREADY RUNNING keeps dispatching
      # into the dead endpoint. Measured on 2026-08-26 when ClusterB's job ended -- init went
      # from its true 79/h to 345/h, and 132 of 137 results landed in ~5 s (vs a 695 s median)
      # as compiles=False / "no answer written". Those are well-formed, so resume SKIPS THEM
      # FOREVER. A stopped instance costs throughput; a running one on a dead endpoint
      # silently destroys the measurement.
      if [ -n "$(pids_of "$i")" ]; then
        log "$i: NO reachable server and runner is UP -> STOPPING it (dead endpoint writes permanent false negatives)"
        stop_instance "$i"
      else
        log "$i: NO reachable server. Not dispatching."
      fi
      continue
    fi
    cur=$(runner_port "$i")
    if [ -z "$cur" ]; then
      log "$i: runner down -> starting on $port"
      start_instance "$i" "$port"
    elif [ "$cur" != "$port" ]; then
      log "$i: server moved ($cur -> $port); restarting this instance only"
      stop_instance "$i"; start_instance "$i" "$port"
    fi
  done
  # --- memory governor ------------------------------------------------------------------
  # There is no swap on this box, so running out of memory is not a slowdown, it is the OOM
  # killer picking a victim -- possibly the keeper. Shed the LAST instance (the extra arm,
  # by construction of INSTANCES) after three consecutive tight samples rather than one, so a
  # single Lean compile burst does not cost an arm.
  AVAIL=$(free -g | awk '/^Mem:/{print $7}')
  if [ "${AVAIL:-99}" -lt "${MEM_FLOOR_G:-6}" ]; then
    TIGHT=$((TIGHT + 1))
    log "MEMORY TIGHT: ${AVAIL}G available (floor ${MEM_FLOOR_G:-6}G), $TIGHT/3"
    if [ "$TIGHT" -ge 3 ] && [ "${#INSTANCES[@]}" -gt 3 ]; then
      SHED=${INSTANCES[-1]}
      log "  shedding $SHED (${WORKERS[$SHED]} workers) to stay off the OOM killer"
      stop_instance "$SHED"
      INSTANCES=("${INSTANCES[@]:0:$((${#INSTANCES[@]} - 1))}")
      TIGHT=0
    fi
  else
    TIGHT=0
  fi
  log "ok init=$(find $WS/step0val_init_k4 -name result.json 2>/dev/null|wc -l)/3084 best=$(find $WS/step0val_best_k4 -name result.json 2>/dev/null|wc -l)/3084 mem=${AVAIL}G load=$(awk '{print $1}' /proc/loadavg) agents=$(pgrep -fc 'step0val_.*_k4_scripts/harness.py agent' 2>/dev/null)"
  sleep "$INTERVAL"
done
