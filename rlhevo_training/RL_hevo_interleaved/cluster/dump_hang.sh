#!/bin/bash
# DUMP THE PYTHON STACK OF A HUNG verl WORKER.
#
#   bash cluster/dump_hang.sh <cluster> <jobid>          # clustera | clusterb
#
# WHY THIS EXISTS. The FSDP -> vLLM weight sync hangs with no error, no timeout and the GPU
# at 0%: `WorkerDict.actor_rollout_update_weights` sits there burning 21 s of CPU over 7
# minutes of wall clock. Four configurations were tried by editing knobs and resubmitting,
# which is guessing. A stack trace says which line is blocked, on every rank, in one shot.
#
# py-spy attaches to a live process without stopping it and without any cooperation from the
# program -- no faulthandler, no signal handler, no restart. `--native` also unwinds the C
# stack, which is what distinguishes "blocked in a NCCL collective" from "blocked in Python".
# A collective that only SOME ranks entered is the classic deadlock here, and it is visible
# immediately as different ranks sitting on different lines.
set -uo pipefail
CLUSTER=${1:?usage: dump_hang.sh <clustera|clusterb> <jobid>}
JOB=${2:?usage: dump_hang.sh <clustera|clusterb> <jobid>}

case "$CLUSTER" in
  clustera)    SOCK=~/.ssh/clustera.sock;    HOST=clustera;    PYSPY=/work/PROJECT/USER/pyspy/bin/py-spy ;;
  clusterb) SOCK=~/.ssh/clusterb.sock; HOST=clusterb; PYSPY=/work/PROJECT/USER/pyspy_x86/bin/py-spy ;;
  *) echo "unknown cluster: $CLUSTER" >&2; exit 2 ;;
esac

ssh -o ControlPath="$SOCK" "$HOST" "
NODES=\$(squeue -j $JOB -h -o %N 2>/dev/null)
[ -z \"\$NODES\" ] && { echo 'job $JOB is not running'; exit 1; }
echo \"=== job $JOB on \$NODES\"
for n in \$(scontrol show hostnames \"\$NODES\"); do
  echo
  echo \"########## \$n ##########\"
  ssh -o StrictHostKeyChecking=no \$n '
    # Ray runs each verl worker as its own python process; the WorkerDict actor is the one
    # that owns both the FSDP actor and the vLLM engine, so it is where the sync blocks.
    pids=\$(pgrep -f \"ray::WorkerDict\" 2>/dev/null)
    [ -z \"\$pids\" ] && pids=\$(pgrep -f \"ray::\" 2>/dev/null | head -8)
    [ -z \"\$pids\" ] && { echo \"  no ray worker processes\"; exit 0; }
    for p in \$pids; do
      echo \"  --- pid \$p  cmd: \$(tr \"\\0\" \" \" < /proc/\$p/cmdline | cut -c1-90)\"
      echo \"      state=\$(awk \"/^State:/{print \\\$2\\\$3}\" /proc/\$p/status) wchan=\$(cat /proc/\$p/wchan 2>/dev/null)\"
      timeout 60 $PYSPY dump --pid \$p --locals 2>&1 | sed \"s/^/      /\"
    done
  ' 2>&1
done
"
