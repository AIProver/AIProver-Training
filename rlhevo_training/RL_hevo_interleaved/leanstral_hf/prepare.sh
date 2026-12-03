#!/bin/bash
# Turn Mistral's inference-only Leanstral checkpoint into a checkpoint you can TRAIN, and prove
# it is faithful before spending a GPU-hour on it.
#
#   bash prepare.sh all          # every stage, in order, skipping what is already done
#   bash prepare.sh convert      # one stage
#   bash prepare.sh status       # where it is
#
# RUN THIS FROM THE VM. It drives both HPC systems over the persistent ssh ControlMaster
# sockets, submits the jobs where they can actually fit, and polls them. Nothing here needs to
# be typed on a login node.
#
# ---------------------------------------------------------------------------------------------
# WHAT EACH STAGE IS FOR, and why it is a separate stage
#
#   fetch      Download transformers' OWN converter. It lives in the GitHub repo and is NOT in
#              the installed wheel, which is why it is easy to miss and why writing your own
#              feels necessary. It is not: mine scored 61-68% top-1 agreement, the official one
#              78.1% with a better NLL than the reference.
#
#   convert    Run it with --output_format bf16, on CLUSTERB rtx-small. It builds the whole
#              state dict in RAM (~222 GB) rather than streaming, so it needs a >=370 GB node;
#              on a ClusterA GH200 (212 GB) it dies with SIGKILL after five minutes. ~14 min.
#              Output is a MULTIMODAL wrapper -- Mistral3ForConditionalGeneration with
#              text_config.model_type = mistral4 -- because the checkpoint has a Pixtral tower.
#
#   text       Strip the vision half. `AutoModelForCausalLM.from_pretrained`, which is what verl
#              and TRL call, cannot load an image-text-to-text model. A pure rename, streamed
#              one shard at a time, so it runs anywhere. 765 tensors in, 543 out.
#
#   reference  Capture vLLM's own logprobs on fixed prompts, from the VM. The tunnel answers in
#              ~0.15 s; the same request from inside a container on a compute node hung
#              indefinitely. Capturing once also means the expensive GPU half can be re-run
#              without re-querying a PRODUCTION endpoint serving a live experiment.
#
#   verify     Compare the converted model against that reference on GPUs.
#              THE CRITERION IS THE SIGNED MEAN-NLL DELTA, not token agreement: vLLM serves this
#              model with `qscheme_act: TENSOR`, i.e. fp8 ACTIVATIONS, so a bf16 model is a
#              different numerical model and cannot agree token-for-token. Every way of getting
#              the conversion wrong makes the model WORSE, so a conversion error is a large
#              POSITIVE delta and cannot hide in symmetric noise.
# ---------------------------------------------------------------------------------------------
set -uo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

# --- where things live -----------------------------------------------------------------------
CLUSTERA_SOCK=${CLUSTERA_SOCK:-$HOME/.ssh/clustera.sock}
CLUSTERA_HOST=${CLUSTERA_HOST:-USER@clustera.example.org}
STAMP_SOCK=${STAMP_SOCK:-$HOME/.ssh/clusterb.sock}
STAMP_HOST=${STAMP_HOST:-USER@clusterb.example.org}

# /work (storage) is SHARED between ClusterB and ClusterA, so a checkpoint converted on one is
# visible from the other with no copy. /work has a 1 TB quota and each checkpoint is ~222 GB;
# /scratch has no quota but HPC purges it after inactivity.
SRC_MODEL=${SRC_MODEL:-/work/PROJECT/USER/clusterb/leanstral_training/model}
OFFICIAL=${OFFICIAL:-/work/PROJECT/USER/clustera/leanstral_hf_official}
TEXT_ONLY=${TEXT_ONLY:-/scratch/PROJECT/USER/leanstral_hf_text}
CODE_CLUSTERA=${CODE_CLUSTERA:-/scratch/PROJECT/USER/rlhevo/leanstral_hf}
CODE_STAMP=${CODE_STAMP:-/work/PROJECT/USER/clustera/rlhevo_code/leanstral_hf}
JOBS_CLUSTERA=${JOBS_CLUSTERA:-/scratch/PROJECT/USER/rlhevo/cluster}
JOBS_STAMP=${JOBS_STAMP:-/scratch/PROJECT/USER/rlhevo/cluster}
API=${API:-http://localhost:18052}
CONVERTER_URL=https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/models/mistral4/convert_mistral4_weight_to_hf.py

# --- helpers ---------------------------------------------------------------------------------
# `ssh -n` on EVERY call: ssh reads stdin, and an ssh inside a loop eats the loop's input. That
# cost harness_runner/keeper.sh a silently-skipped failover list once.
vsh() { ssh -n -S "$CLUSTERA_SOCK" -o ControlMaster=no -o BatchMode=yes "$CLUSTERA_HOST" "$@"; }
ssh_() { ssh -n -S "$STAMP_SOCK" -o ControlMaster=no -o BatchMode=yes "$STAMP_HOST" "$@"; }
push() { # push <sock> <host> <local/> <remote/>
  rsync -az --exclude __pycache__ --exclude '*.pyc' \
    -e "ssh -o ControlPath=$1 -o ControlMaster=no -o BatchMode=yes" "$3" "$2:$4"; }

log() { echo "[prepare $(date +%H:%M:%S)] $*"; }
die() { echo "[prepare] FATAL: $*" >&2; exit 1; }

check_sockets() {
  # The socket IS the credential: HPC needs MFA, which no script can answer, but connection
  # multiplexing authenticates once. When the socket dies ssh does not error -- it falls back to
  # a fresh connection and blocks on a prompt into a pipe nobody will answer.
  for pair in "$CLUSTERA_SOCK|$CLUSTERA_HOST" "$STAMP_SOCK|$STAMP_HOST"; do
    s=${pair%%|*}; h=${pair##*|}
    ssh -n -O check -S "$s" "$h" >/dev/null 2>&1 || die \
      "the ControlMaster for $h is dead. Re-authenticate BY HAND:
    ssh -fNM -S $s $h"
  done
}

# Wait for a SLURM job, printing the tail of its log as it goes.
wait_job() { # wait_job <clustera|clusterb> <jobid> <logglob>
  local sys=$1 job=$2 glob=$3 st n=0
  while :; do
    if [ "$sys" = clustera ]; then st=$(vsh "squeue -h -j $job -o %T 2>/dev/null" || true)
    else st=$(ssh_ "squeue -h -j $job -o %T 2>/dev/null" || true); fi
    [ -z "$st" ] && break
    n=$((n + 1))
    [ $((n % 6)) -eq 1 ] && log "  job $job: $st"
    sleep 20
  done
  if [ "$sys" = clustera ]; then st=$(vsh "sacct -n -X -j $job -o State | head -1" || true)
  else st=$(ssh_ "sacct -n -X -j $job -o State | head -1" || true); fi
  log "  job $job finished: $st"
  [[ "$st" == *COMPLETED* ]]
}

remote_exists() { # remote_exists <clustera|clusterb> <path>
  if [ "$1" = clustera ]; then vsh "test -e '$2'"; else ssh_ "test -e '$2'"; fi
}

# --- stages ----------------------------------------------------------------------------------
stage_fetch() {
  if [ -s "$HERE/convert_mistral4_weight_to_hf.py" ]; then
    log "fetch: already have transformers' converter ($(wc -l < "$HERE/convert_mistral4_weight_to_hf.py") lines)"
    return 0
  fi
  log "fetch: downloading transformers' official mistral4 converter"
  curl -sfL -o "$HERE/convert_mistral4_weight_to_hf.py" "$CONVERTER_URL" \
    || die "could not download the converter from $CONVERTER_URL"
  log "fetch: got $(wc -l < "$HERE/convert_mistral4_weight_to_hf.py") lines"
}

stage_convert() {
  if remote_exists clusterb "$OFFICIAL/model.safetensors.index.json"; then
    log "convert: $OFFICIAL already present, skipping"
    return 0
  fi
  log "convert: official converter -> $OFFICIAL (ClusterB rtx-small, needs >=370 GB RAM)"
  push "$STAMP_SOCK" "$STAMP_HOST" "$HERE/" "$CODE_STAMP/"
  push "$STAMP_SOCK" "$STAMP_HOST" "$HERE/../cluster/" "$JOBS_STAMP/"
  local job
  job=$(ssh_ "cd $JOBS_STAMP && sbatch --parsable convert_official_clusterb.sbatch") \
    || die "sbatch refused the conversion job"
  log "convert: job $job submitted"
  wait_job clusterb "$job" || die "conversion job $job did not complete; see joblogs"
}

stage_text() {
  if remote_exists clustera "$TEXT_ONLY/model.safetensors.index.json"; then
    log "text: $TEXT_ONLY already present, skipping"
    return 0
  fi
  log "text: stripping the vision tower -> $TEXT_ONLY"
  push "$CLUSTERA_SOCK" "$CLUSTERA_HOST" "$HERE/" "$CODE_CLUSTERA/"
  push "$CLUSTERA_SOCK" "$CLUSTERA_HOST" "$HERE/../cluster/" "$JOBS_CLUSTERA/"
  local job
  job=$(vsh "cd $JOBS_CLUSTERA && sbatch --parsable extract_text.slurm") \
    || die "sbatch refused the extraction job"
  log "text: job $job submitted"
  wait_job clustera "$job" || die "extraction job $job did not complete"
}

stage_reference() {
  if [ -s "$HERE/reference.json" ]; then
    log "reference: already captured ($(python3 -c "import json;print(len(json.load(open('$HERE/reference.json'))['fixtures']))") fixtures)"
    return 0
  fi
  log "reference: capturing vLLM ground truth from the VM via $API"
  curl -s -m 15 "$API/v1/models" >/dev/null \
    || die "no vLLM endpoint at $API. Bring up a server / tunnel first (see harness_runner/keeper.sh)."
  python3 "$HERE/parity_vllm.py" reference --api "$API" --out "$HERE/reference.json" \
    || die "reference capture failed"
}

stage_verify() {
  log "verify: token parity + logit parity against the captured reference"
  push "$CLUSTERA_SOCK" "$CLUSTERA_HOST" "$HERE/" "$CODE_CLUSTERA/"
  push "$CLUSTERA_SOCK" "$CLUSTERA_HOST" "$HERE/../cluster/" "$JOBS_CLUSTERA/"
  local job
  job=$(vsh "cd $JOBS_CLUSTERA && sbatch --parsable parity_logits_clustera.slurm") \
    || die "sbatch refused the parity job"
  log "verify: job $job submitted"
  wait_job clustera "$job"
  vsh "grep -E 'config:|loaded via|top-1|mean NLL|confident|VERDICT' \
       /scratch/PROJECT/USER/joblogs/rlhevo_paritygh_$job.out 2>/dev/null" || true
}

stage_status() {
  log "SOURCE   $SRC_MODEL"
  for spec in "clusterb|$OFFICIAL|official multimodal conversion" \
              "clustera|$TEXT_ONLY|text-only Mistral4ForCausalLM"; do
    IFS='|' read -r sys path desc <<< "$spec"
    if remote_exists "$sys" "$path/model.safetensors.index.json"; then
      local n
      if [ "$sys" = clustera ]; then n=$(vsh "du -sh $path 2>/dev/null | cut -f1")
      else n=$(ssh_ "du -sh $path 2>/dev/null | cut -f1"); fi
      log "READY    $path  ($n)  -- $desc"
    else
      log "MISSING  $path  -- $desc"
    fi
  done
  [ -s "$HERE/reference.json" ] && log "READY    reference.json" || log "MISSING  reference.json"
  log "quota:"; ssh_ "/usr/local/etc/hpcinfo 2>/dev/null | grep -E '/work|/scratch'" || true
}

# --- driver ----------------------------------------------------------------------------------
cmd=${1:-status}
case "$cmd" in
  status)    check_sockets; stage_status ;;
  fetch)     stage_fetch ;;
  convert)   check_sockets; stage_fetch; stage_convert ;;
  text)      check_sockets; stage_text ;;
  reference) stage_reference ;;
  verify)    check_sockets; stage_verify ;;
  all)       check_sockets
             stage_fetch && stage_convert && stage_text && stage_reference && stage_verify
             log "all stages done"; stage_status ;;
  *) echo "usage: bash prepare.sh {all|fetch|convert|text|reference|verify|status}"; exit 2 ;;
esac
