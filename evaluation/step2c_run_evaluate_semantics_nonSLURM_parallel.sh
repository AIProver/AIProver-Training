#!/bin/bash
# Step 2c (PARALLEL): dual-check semantic judge, sharded across processes.
#
# Same contract as step2c_run_evaluate_semantics_nonSLURM.sh -- reads the combined
# *_syntaxEval.jsonl from step2b, writes a separate *_semanticEval.jsonl -- but runs
# PARALLEL_SHARDS copies of evaluate.py at once instead of one sequential pass.
#
# WHY SPLIT THE INPUT INSTEAD OF PASSING --startRow/--endRow
#     evaluate.py derives the semantic output path from the INPUT filename
#     (get_semanticOutputFileName), with no shard suffix. Handing N processes the same
#     input with different row ranges would point all N at ONE output file, and they
#     would clobber each other's rows. Splitting the input gives each shard its own
#     derived output name, so no evaluate.py change is needed.
#
# JUDGE1 ONLY BY DEFAULT
#     JUDGE2_MODEL defaults to empty, which evaluate.py reads as "run Judge1 alone".
#     Judge2 (gpt-5.5) needs OPENAI_API_KEY plus the OpenAI SDK; Judge1 can
#     authenticate from cached `claude login` credentials. Set JUDGE2_MODEL to re-enable.
#
# AUTH
#     evaluate.py gates the subscription judge on CLAUDE_CODE_OAUTH_TOKEN being set, but
#     claude_sdk_utils.claude_subscription_env() actually prefers the cached credentials
#     that `claude login` writes. If the env var is unset we lift the token out of
#     ~/.claude/.credentials.json so the gate passes without editing evaluate.py.
#
# Usage:
#   ./step2c_run_evaluate_semantics_nonSLURM_parallel.sh
#   PARALLEL_SHARDS=16 ./step2c_run_evaluate_semantics_nonSLURM_parallel.sh
#   FORCE=1 ...   recompute from scratch instead of resuming
set -o pipefail

source ~/lean_env/bin/activate
source "$HOME/.elan/env" 2>/dev/null || true
source CONFIG.conf

PARALLEL_SHARDS=${PARALLEL_SHARDS:-12}
JUDGE_MODEL=${JUDGE_MODEL_ID:-claude-opus-4-8}
JUDGE_CLAUDE_MODEL_ARG=${JUDGE_CLAUDE_MODEL:-claude-opus-4-8}
# Empty => Judge1 only. Deliberately NOT defaulted to JUDGE2_MODEL_ID.
JUDGE2_MODEL=${JUDGE2_MODEL:-}

if [ -z "$DATASET_DIR" ] || [ ! -d "$DATASET_DIR" ]; then
    echo "DATASET_DIR is missing or not a directory: $DATASET_DIR" >&2; exit 1
fi

# The `claude` CLI ships via npm and is not always on a non-login PATH.
[ -d "$HOME/.npm-global/bin" ] && export PATH="$HOME/.npm-global/bin:$PATH"

if [ -z "${CLAUDE_CODE_OAUTH_TOKEN:-}" ] && [ -f "$HOME/.claude/.credentials.json" ]; then
    CLAUDE_CODE_OAUTH_TOKEN=$(python -c "
import json,pathlib
try:
    d=json.load(open(pathlib.Path.home()/'.claude/.credentials.json'))
    print(d.get('claudeAiOauth',{}).get('accessToken',''))
except Exception:
    print('')
" 2>/dev/null)
    export CLAUDE_CODE_OAUTH_TOKEN
fi
if [ -z "${CLAUDE_CODE_OAUTH_TOKEN:-}" ]; then
    echo "ERROR: no Claude subscription token. Run \`claude login\`, or export" >&2
    echo "       CLAUDE_CODE_OAUTH_TOKEN, or set ANTHROPIC_API_KEY for the API judge." >&2
    exit 1
fi

shopt -s nullglob
INPUT_JSONLS=("$DATASET_DIR"/*.jsonl)
shopt -u nullglob
[ ${#INPUT_JSONLS[@]} -gt 0 ] || { echo "No .jsonl in $DATASET_DIR" >&2; exit 1; }

overall_rc=0

for DATASET_PATH in "${INPUT_JSONLS[@]}"; do
    DATASET_STEM=$(basename "$DATASET_PATH" .jsonl)
    FILE_PREFIX="${SAFE_MODEL_NAME}-${METHOD_TAG}-${DATASET_STEM}"
    SYNTAX_EVAL="${EVAL_DIR}/${FILE_PREFIX}_syntaxEval.jsonl"
    SEMANTIC_EVAL="${EVAL_DIR}/${FILE_PREFIX}_semanticEval.jsonl"

    if [ ! -f "$SYNTAX_EVAL" ]; then
        echo "[skip] Syntax baseline missing for $DATASET_STEM (run step2a+step2b first)" >&2
        continue
    fi
    if [ "${FORCE:-0}" = "1" ]; then
        rm -f "$SEMANTIC_EVAL" "${EVAL_DIR}/${FILE_PREFIX}__p"*_semanticEval.jsonl
    fi
    if [ -f "$SEMANTIC_EVAL" ] && [ "$(wc -l < "$SEMANTIC_EVAL")" -eq "$(wc -l < "$SYNTAX_EVAL")" ]; then
        echo "[skip] $DATASET_STEM already complete ($(wc -l < "$SEMANTIC_EVAL") rows)"
        continue
    fi

    TOTAL_ROWS=$(wc -l < "$SYNTAX_EVAL")
    NSHARD=$PARALLEL_SHARDS
    [ "$NSHARD" -gt "$TOTAL_ROWS" ] && NSHARD=$TOTAL_ROWS
    PER=$(( (TOTAL_ROWS + NSHARD - 1) / NSHARD ))

    echo "================================================================"
    echo "Step2c semantic (parallel): $DATASET_STEM rows=$TOTAL_ROWS shards=$NSHARD rows/shard=$PER"
    echo "================================================================"

    # Split, preserving order. Chunk name carries the _syntaxEval suffix so
    # get_semanticOutputFileName derives <prefix>__pNN_semanticEval.jsonl.
    rm -f "${EVAL_DIR}/${FILE_PREFIX}__p"*_syntaxEval.jsonl
    awk -v pre="${EVAL_DIR}/${FILE_PREFIX}__p" -v per="$PER" '
        { n = int((NR-1)/per); print $0 > sprintf("%s%02d_syntaxEval.jsonl", pre, n) }
    ' "$SYNTAX_EVAL"

    pids=()
    for CHUNK in "${EVAL_DIR}/${FILE_PREFIX}__p"*_syntaxEval.jsonl; do
        CROWS=$(wc -l < "$CHUNK")
        (
            python ./evaluate.py \
                --input_jsonl "$CHUNK" \
                --startRow 1 --endRow "$CROWS" --offset 0 \
                --eval_dir "$EVAL_DIR" \
                --dataset_dir "$DATASET_DIR" \
                --eval_mode semantic \
                --judge_model "$JUDGE_MODEL" \
                --judge_claude_model "$JUDGE_CLAUDE_MODEL_ARG" \
                --judge2_model "$JUDGE2_MODEL" \
                > "${CHUNK%_syntaxEval.jsonl}_evalSemanticLOG.txt" 2>&1
        ) &
        pids+=($!)
    done

    fail=0
    for p in "${pids[@]}"; do wait "$p" || fail=$((fail+1)); done
    [ "$fail" -gt 0 ] && { echo "[WARN] $fail/$NSHARD shard(s) exited non-zero for $DATASET_STEM" >&2; overall_rc=1; }

    # Concat in shard order, verify against the syntax baseline, only then clean up.
    CAT_TMP="${SEMANTIC_EVAL}.tmp"; : > "$CAT_TMP"
    missing=0
    for CHUNK in "${EVAL_DIR}/${FILE_PREFIX}__p"*_syntaxEval.jsonl; do
        OUT="${CHUNK%_syntaxEval.jsonl}_semanticEval.jsonl"
        if [ -f "$OUT" ]; then cat "$OUT" >> "$CAT_TMP"; else
            echo "[ERROR] missing shard output: $OUT" >&2; missing=$((missing+1)); fi
    done
    GOT=$(wc -l < "$CAT_TMP")
    if [ "$missing" -eq 0 ] && [ "$GOT" -eq "$TOTAL_ROWS" ]; then
        mv "$CAT_TMP" "$SEMANTIC_EVAL"
        cat "${EVAL_DIR}/${FILE_PREFIX}__p"*_evalSemanticLOG.txt > "${EVAL_DIR}/${FILE_PREFIX}_evalSemanticLOG.txt" 2>/dev/null
        rm -f "${EVAL_DIR}/${FILE_PREFIX}__p"*_syntaxEval.jsonl \
              "${EVAL_DIR}/${FILE_PREFIX}__p"*_semanticEval.jsonl \
              "${EVAL_DIR}/${FILE_PREFIX}__p"*_evalSemanticLOG.txt
        echo "[verify] OK $DATASET_STEM: $GOT rows -> $SEMANTIC_EVAL"
    else
        echo "[verify] FAILED $DATASET_STEM: got $GOT of $TOTAL_ROWS rows, $missing shard(s) missing." >&2
        echo "[verify] Shard files kept for resume; re-run to continue." >&2
        rm -f "$CAT_TMP"; overall_rc=1
    fi
done

exit "$overall_rc"
