#!/bin/bash
#SBATCH -J rlhevo_serve
# Serve one epoch's policy for the evolution phase and the gate.
#
#   sbatch serve_policy.sbatch <BASE_MODEL_DIR> <ADAPTER_DIR|""> <HANDOFF_FILE> <SERVED_NAME>
#
# Submitted by `rlhevo.serving._launch` when `serving.backend: slurm`; the partition, account
# and time limit are passed on the command line so this file carries no cluster policy.
#
# THE HANDOFF IS WRITTEN BEFORE THE MODEL FINISHES LOADING, on purpose. Clients poll
# /v1/models rather than assuming readiness -- the same contract harness_runner/server.sbatch
# uses, and the reason keeper.sh can survive a server moving between nodes mid-run.
#
# WHY THE ADAPTER IS SERVED RATHER THAN MERGED
#     vLLM loads a LoRA adapter at runtime, so an epoch's policy is (base weights + a few
#     hundred MB) instead of a fresh 238 GB checkpoint per epoch. It also keeps the base
#     weights byte-identical across the whole run, which is what makes "the policy changed"
#     mean exactly one thing: the adapter changed.
set -uo pipefail

MODEL_DIR=${1:?usage: serve_policy.sbatch <BASE_MODEL_DIR> <ADAPTER_DIR|""> <HANDOFF> <NAME>}
ADAPTER=${2:-}
HANDOFF=${3:?missing handoff path}
SERVED_NAME=${4:-policy}
PORT=${PORT:-8061}

mkdir -p "$(dirname "$HANDOFF")"
source ~/lean_env/bin/activate 2>/dev/null || true

# The jobid and the adapter go into the handoff so a stale file cannot silently point a client
# at a dead node -- or, worse, at a live server running a DIFFERENT epoch's policy, which
# produces a completely plausible number for the wrong weights.
echo "node=$(hostname) port=$PORT job=${SLURM_JOB_ID:-none} model=$SERVED_NAME" \
     "adapter=${ADAPTER:-none} started=$(date -Is)" | tee "$HANDOFF"

command -v nvidia-smi >/dev/null && \
  nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

ARGS=(serve "$MODEL_DIR"
      --port "$PORT"
      # LEANSTRAL'S FULL CONTEXT, AND IT MUST HAVE HEADROOM OVER THE HARNESS'S THRESHOLD.
      #     This read 200000 -- exactly the harness's own `auto_compact_threshold`
      #     (`MODEL["max_context"] = 200_000`). Equal numbers are the trap, not a match:
      #     vibe compacts when the context REACHES the threshold, so a request can already be
      #     over it by the time it is sent, and a 200k server rejects that outright. Measured
      #     in the step0val eval -- both arms ran the same 200k threshold and only the arm on
      #     the 200k SERVER produced context-overflow deaths (16 rollouts); the arm on ClusterA's
      #     1M server could not hit that failure at all.
      #
      #     MLA is what makes this affordable: the KV cache holds a 576-dim latent per token,
      #     not full per-head K/V, so 4 GH200 at TP=4 measured a 1,170,032-token cache -- above
      #     the full context -- with weights at 55.99 GiB/GPU (job 953603).
      #
      #     This is the SERVING layer. The RL path deliberately does the opposite: its engine
      #     `max_model_len` is 147456, BELOW the harness threshold, precisely so compaction can
      #     never fire -- vibe's compaction rewrites history and would raise `NotAppendOnly` in
      #     `tokens.Trace`. Do not "unify" the two; they are solving different problems.
      --max-model-len 1048576
      --tensor-parallel-size "${TP:-4}"
      # The harness is a TOOL-CALLING agent and its prompt was evolved against exactly these
      # parsers. Dropping them would hand the agent raw `[TOOL_CALLS]` text, which reads as a
      # model that has stopped calling tools.
      --tool-call-parser mistral
      --enable-auto-tool-choice
      --reasoning-parser mistral)

if [ -n "$ADAPTER" ] && [ -d "$ADAPTER" ]; then
  # THE ADAPTER TAKES THE HARNESS'S MODEL NAME, and the base weights are renamed out of the
  # way. The harness asks for `MODEL["model_id"]` and that name is FROZEN -- harness
  # evolution's validator rejects a child that changes it, because every fitness in the
  # memory was measured against it. So the endpoint has to make that name mean "this epoch's
  # policy", not "the base model", or every epoch would evaluate the weights we started from
  # and report them as the new ones.
  #
  # `--max-lora-rank` must be >= the trained rank, or vLLM refuses the adapter at load time --
  # after the base weights are already resident, i.e. after the expensive part.
  ARGS+=(--served-model-name "${SERVED_NAME}-base"
         --enable-lora
         --max-lora-rank "${MAX_LORA_RANK:-32}"
         --lora-modules "${SERVED_NAME}=${ADAPTER}")
  echo "serving adapter $ADAPTER as '$SERVED_NAME' (base weights as '${SERVED_NAME}-base')"
else
  ARGS+=(--served-model-name "$SERVED_NAME")
  echo "serving the BASE model as '$SERVED_NAME': this should only happen in epoch 0"
fi

exec vllm "${ARGS[@]}"
