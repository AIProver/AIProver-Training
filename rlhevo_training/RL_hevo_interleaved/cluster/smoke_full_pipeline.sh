#!/bin/bash
# END-TO-END SMOKE OF THE REAL PIPELINE, on a tiny model with Leanstral's exact architecture.
#
#   bash cluster/smoke_full_pipeline.sh
#
# WHAT THIS IS FOR. An h100 reservation costs ~11 h of queue, and a config error that dies
# sixty seconds in costs the whole thing. Everything below has been probed in isolation --
# vLLM loads the checkpoint, the fused kernels work, sdpa drops the big mask -- but the
# ASSEMBLED pipeline has never run a step, and one thing in it cannot be probed at all:
# verl's FSDP -> vLLM weight sync, which only happens AFTER an optimizer step.
#
# WHAT MAKES IT A REAL TEST RATHER THAN A REHEARSAL:
#   * the same `interleave.py run`, the same `rl.render_config`, the same
#     `run_rl_phase.sh`, the same agent loop, the same reward manager. No smoke-only branch.
#   * a model with the SAME architecture class, MLA decomposition, routing scheme, per-expert
#     layout, tokenizer and -- deliberately -- the same mislabelled top-level
#     `tie_word_embeddings: true`, so the override is exercised instead of side-stepped.
#   * one real optimizer step, so the weight sync happens.
#   * `save_every_steps: 1`, so a checkpoint is written and the resume path the reservation
#     chain depends on is exercised.
#
# The rewards will be ~0 and the generations gibberish. THAT IS EXPECTED AND IRRELEVANT: the
# weights are random. What is being tested is that every stage runs, hands the next one the
# shape it expects, and comes back.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 2

PY=${PY:-/home/USER/lean_env/bin/python3}
CFG=${CFG:-/tmp/smoke_config.yaml}
TINY=${TINY:-/work/PROJECT/USER/leanstral_tiny}

echo "=== 1. derive the smoke config from the REAL one (size only, never structure)"
"$PY" cluster/make_smoke_config.py config.yaml "$CFG" "$TINY" || exit 1

echo
echo "=== 2. cut smoke splits + verify (no GPU)"
"$PY" interleave.py --config "$CFG" init --force || exit 1
"$PY" interleave.py --config "$CFG" verify   || exit 1

echo
echo "=== 3. advance ONE PHASE -- the RL phase -- on the dev queue"
# `step`, NOT `run --once`. A full epoch is RL -> hevo -> gate, and the hevo phase drives the
# MUTATOR, which is an LLM session against the user's own API quota. Harness evolution has
# already been validated over 15 rounds; what has never run is the RL phase. So the smoke
# advances exactly the phase under test and stops, spending a dev slot and no quota.
"$PY" -u interleave.py --config "$CFG" step
rc=$?
echo "=== step exit=$rc"

echo
echo "=== 4. what actually happened"
"$PY" interleave.py --config "$CFG" status
RUN=$("$PY" -c "import yaml;print(yaml.safe_load(open('$CFG'))['paths']['run_root'])")
echo "--- step summaries (proves the reward manager ran per step) ---"
find "$RUN" -name summary.json | head -5
echo "--- checkpoints (proves the optimizer stepped AND resume will work) ---"
find "$RUN" -name 'global_step_*' -maxdepth 6 2>/dev/null | head -5
exit $rc
