#!/bin/bash
# Stream the SIGNIFICANT lines of a running RL job, so a failure is seen in minutes.
#
# WHY THIS EXISTS
#     The failure that costs the most is not the one that crashes -- it is the one that looks
#     like progress. Job 958394 ran five hours and died in an FSDP all-gather; the real cause
#     was a `TokenizerException` 160 lines earlier that fired six times. Job 961818 died with
#     NO error at all because a second `prepare_smoke` had overwritten its run dir. Reading the
#     TAIL of a log gets both diagnoses backwards.
#
#     So this greps for CAUSES as well as symptoms, and for PROGRESS as well as errors --
#     because silence is indistinguishable from a hang, and a filter that matches only the
#     happy path stays quiet through a crashloop.
#
# USAGE
#     cluster/watch_job.sh <jobid> [logfile]
#     Waits for the log to appear, then follows it. Exits when the job leaves the queue.
set -uo pipefail
JOB=${1:?usage: watch_job.sh <jobid> [logfile]}
SOCK=${CLUSTERA_SOCK:-$HOME/.ssh/clustera.sock}
RSH=(ssh -o BatchMode=yes -S "$SOCK" clustera)

LOG=${2:-}
if [ -z "$LOG" ]; then
  LOG=$("${RSH[@]}" "scontrol show job $JOB 2>/dev/null | tr ' ' '\n' | sed -n 's/^StdOut=//p'")
fi
[ -n "$LOG" ] || { echo "WATCH-FATAL: cannot resolve a log path for job $JOB"; exit 2; }
echo "WATCH: job $JOB -> $LOG"

# PENDING is not silence-worthy, but a job that never starts is. Report the state every poll
# until it runs, so "still queued" is visibly different from "the watcher died".
while :; do
  ST=$("${RSH[@]}" "squeue -h -j $JOB -o '%T|%R|%S'" 2>/dev/null)
  case "$ST" in
    RUNNING*) echo "WATCH: job $JOB RUNNING"; break ;;
    "")       echo "WATCH: job $JOB left the queue before starting"; exit 1 ;;
    *)        echo "WATCH: job $JOB $ST"; sleep 120 ;;
  esac
done

# THE FILTER. Three classes, and dropping any one of them has cost a run:
#   CAUSES    the quiet exceptions that poison a trace long before anything crashes
#   SYMPTOMS  the loud ends -- OOM, NCCL, Ray actor death -- which are where a log STOPS
#   PROGRESS  so a hang is distinguishable from work, and so the reward is visible as it lands
PAT='Traceback|FATAL|CRITICAL|Error:|ERROR|assert|AssertionError|OutOfMemory|CUDA out of memory'
PAT="$PAT|NCCL|Watchdog|ActorDied|RayTaskError|Killed|SIGABRT|core dumped|exceeded .* and was killed"
PAT="$PAT|TokenizerException|NotAppendOnly|suffix diff|Continuous Token|Unknown tool|shim_errors"
PAT="$PAT|ModuleNotFoundError|ImportError|No such file|Permission denied|Read-only file system"
PAT="$PAT|STARTUP-ONLY|global_step|mean_reward|rlhevo reward|grading [0-9]+ rollouts"
PAT="$PAT|GPU KV cache size|Prefix cache hit|reasoning_effort|apply_chat_template_kwargs"
# `saved` ALONE IS TOO LOOSE: Ray prints "Process exit logs will be saved to" once per node,
# which on 8 nodes is 8 events of pure noise -- and a monitor that floods gets auto-stopped,
# i.e. the loose pattern costs the whole watch. Anchor it to what is actually being saved.
PAT="$PAT|saved checkpoint|Saved checkpoint|checkpoint saved|local_global_step|exit=[0-9]+"
PAT="$PAT|Trainer will do|val-core|step:[0-9]+"

# `tail -F` (not -f) because the file is created after the job starts and may be rotated.
# `--line-buffered` on every stage, or matches sit in a pipe buffer and arrive in bursts.
# BENIGN NOISE THAT WOULD DROWN THE SIGNAL -- AND COST THE WATCH.
#     verl probes five OPTIONAL engines at import and warns `ModuleNotFoundError` for each one
#     it does not have (torchtitan, veomni, nemo_automodel, megatron x2). That is normal and it
#     fires once per worker, so on 8 nodes it is 40+ events of pure noise. `ModuleNotFoundError`
#     is far too valuable a pattern to drop -- it is how a missing TransferQueue or lean_interact
#     shows up -- so the ENGINE lines are excluded by name instead, and everything else still
#     reports. A monitor that floods gets stopped automatically, i.e. loose filtering does not
#     merely add noise, it loses the watch.
DROP='torchtitan|veomni|nemo_automodel|mindspeed|megatron engine|Process exit logs'
DROP="$DROP|gocryptfs|will be saved to"

"${RSH[@]}" "tail -F -n +1 '$LOG' 2>/dev/null | grep -E --line-buffered '$PAT' \
     | grep -Ev --line-buffered '$DROP'" &
TAILPID=$!

# Stop when the job does, so the watch does not outlive what it watches.
while "${RSH[@]}" "squeue -h -j $JOB -o '%T'" 2>/dev/null | grep -qE 'RUNNING|COMPLETING'; do sleep 60; done
kill $TAILPID 2>/dev/null
echo "WATCH: job $JOB left the queue"
"${RSH[@]}" "sacct -j $JOB --format=JobID,State,ExitCode,Elapsed -n 2>/dev/null | head -3"
