#!/usr/bin/env python3
"""BEq+ pipeline — STEP 2 of 3: RUN the metric on one shard.

    build_beq_inputs.py  ->  run_beq_plus.py  ->  merge_beq_plus.py
     (schema + shards)         (this file)        (rates + cross-tab)

  1. BUILD   `build_beq_inputs.py` froze the comparison set and wrote N shards.
  2. RUN     (here) One process per shard - `--shard i` - loads Mathlib once and
             scores every pair in that shard, writing `beqplus_shard{i}.jsonl`.
             Driven as a SLURM array by `hpc/beq_plus.slurm` (SHARD = array id).
  3. MERGE   `merge_beq_plus.py --out <dir>` folds the shard files into rates.

WHAT THIS STEP DOES
-------------------
Faithful runner for the *symbolic* BEq+ metric (Poiroux et al., EMNLP 2025).

BEq+ is the follow-up to BEq: a deterministic, CPU-only, LLM-free equivalence
metric. Two statements are declared equivalent iff each is provable *from* the
other by a fixed symbolic tactic cascade (`exact?` / `apply` / `have`+`apply_rules`
/ `convert`, each closed by `tauto ; simp_all_arith! ; noncomm_ring ; exact?`).

Two verdicts come out of the same pass, and both are recorded per record:
  BEqL   - both directions closed by `exact?` alone (the strict, BEq-style bar)
  BEq+   - both directions closed by *any* stage of the cascade (the headline
           metric; BEqL is a subset of it)
plus the two BEq+ half-verdicts (`fwd` = gold |- teacher, `bwd` = teacher |- gold),
which is what lets step 3 separate "we over-generalised" from "we under-specified".

Inputs are the SAME per-shard files the BEq basic run used, so BEq / BEq+ /
cascade are all measured on the identical 4,602 comparable pairs:
  <root>/dataset/mome_shard{i}/benchmark.jsonl   gold statement + header
  <root>/work_shard{i}/autoformalization.json    teacher statement (thm_Q)

Output (one per shard; NOTE `--out` is a FILE path, not a directory):
  <out>/beqplus_shard{i}.jsonl   one line per record with beql / beq_plus verdicts
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from lean_interact import AutoLeanServer, Command, LeanREPLConfig
from lean_interact.interface import (
    CommandResponse,
    LeanError,
    Pos,
    message_intersects_code,
)
from lean_interact.project import LocalProject
from lean_interact.utils import (
    clean_last_theorem_string,
    indent_code,
    split_conclusion,
)


# ─────────────────────────────────────────────────────────────────────────────
# Vendored verbatim from the authors' own BEq+ implementation:
#
#   repo    https://github.com/augustepoiroux/RLMEval
#   file    src/rlm_eval/metrics/beq_plus.py
#   exact   https://github.com/augustepoiroux/RLMEval/blob/400cbeb1ec864b8e5404708851ddf8ac5f1b5462/src/rlm_eval/metrics/beq_plus.py#L18-L157
#           commit 400cbeb "Optimize BEq+ and bump LeanInteract to v0.5.0"
#           (2025-04-28). The four definitions below were AST-identical to it, with ONE
#           deliberate local patch since: a missing newline in the stage-3 guard, marked
#           "LOCAL PATCH" inline below. Upstream that guard cannot fire at all -- the tactic
#           block is concatenated straight onto `:= by`, producing `:= byall_goals ...`, which
#           is a parse error, so the guard's condition is always False.
#
#           THE PATCH DOES NOT CLOSE THE FALSE-POSITIVE CLASS IT LOOKS LIKE IT CLOSES, and
#           saying otherwise here would be worse than saying nothing. Only stage 3 (`have`)
#           consults that guard. Stage 4 (`convert`) has no independence check at all, so a
#           weakened statement the solver tactics can discharge on their own simply moves one
#           stage down and is still scored equivalent. Measured on the checked-in pair "weakened
#           forall->instance": before the patch it closed bwd via `have`, after the patch it
#           closes bwd via `convert`, and `beq_plus` is True either way
#           (train_pipeline/harness_runner/testdata/beq_golden.json records this).
#
#           What the patch does buy is that the guard now RUNS, so its result is real rather
#           than vacuously False. Catching the residual class is the job of
#           grade_semantic_equivalence.independently_provable, which checks BOTH sides against
#           the solver tactics regardless of which stage closed them and marks the verdict
#           `beq_plus_trustworthy: false` -- it does not flip it to False, because vacuous
#           provability is not proof of inequivalence.
#
#           Anything else in this block that differs from upstream is a bug in this file, not a
#           decision.
#   HEAD    https://github.com/augustepoiroux/RLMEval/blob/main/src/rlm_eval/metrics/beq_plus.py
#   paper   Poiroux, Weiss, Kuncak, Bosselut, "Reliable Evaluation and Benchmarks
#           for Statement Autoformalization", EMNLP 2025
#           https://arxiv.org/abs/2406.07222
#           (BEq / BEqL / BEq+ defined in Sec. 3; the exact tactic list this
#            file implements is Appendix A.1, "Tactics used in BEq+")
#
# This is the published BEq+ metric. `check_theorem_equivalence` returns BOTH BEqL
# and BEq+ per direction in a single pass over the two directions.
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class BEqCPUResult:
    beql_unidirections: tuple[str | None, str | None] = (None, None)
    beq_plus_unidirections: tuple[str | None, str | None] = (None, None)

    def beql(self) -> bool:
        return all(proof is not None for proof in self.beql_unidirections)

    def beq_plus(self) -> bool:
        return all(proof is not None for proof in self.beq_plus_unidirections)


def update_tuple(t: tuple, idx: int, value) -> tuple:
    t_list = list(t)
    t_list[idx] = value
    return tuple(t_list)


def extract_exact_proof(lean_output: CommandResponse, proof_start_line: int | None = None) -> str | None:
    # check only the messages intersecting the proof
    start = Pos(line=proof_start_line, column=0) if proof_start_line else None
    for message in lean_output.messages:
        if message_intersects_code(message, start, None):
            if message.severity == "error":
                return None
            if message.severity == "info" and message.data.startswith("Try this:"):
                return message.data.split("Try this:")[1].strip()
    return None


def check_theorem_equivalence(
    theorem1: str, theorem2: str, lean_server: AutoLeanServer, context_env: int, timeout_per_proof: int
) -> BEqCPUResult:
    base_thm_name = "base_theorem"
    reformulated_thm_name = "reformulated_theorem"

    def prove_all(tactics: list[str]) -> str:
        prove_independent = " ; ".join([f"(all_goals try {t})" for t in tactics])
        prove_combined = "all_goals (" + " ; ".join([f"(try {t})" for t in tactics]) + ")"
        return "all_goals intros\nfirst | (" + prove_independent + ") | (" + prove_combined + ")"

    solver_tactics_apply = ["tauto", "simp_all_arith!", "noncomm_ring", "exact?"]
    solver_tactics_have = ["tauto", "simp_all_arith!", "exact? using this"]
    proof_all_apply = prove_all(solver_tactics_apply)
    proof_all_have = prove_all(solver_tactics_have)

    res = BEqCPUResult()
    for i, (base_thm, reform_thm) in enumerate([(theorem1, theorem2), (theorem2, theorem1)]):
        try:
            formal_1_code = clean_last_theorem_string(base_thm, base_thm_name, add_sorry=True) + "\n\n"
            formal_2_start_line = formal_1_code.count("\n") + 1
            formal_2_code = f"{clean_last_theorem_string(reform_thm, reformulated_thm_name, add_sorry=False)} := by"
        except ValueError:
            # we cannot change one of the theorems name, probably because it is invalid, so we skip this pair
            break

        def check_proof_sub(proof: str, formal_code: str = formal_1_code + formal_2_code) -> str | None:
            prepended_proof = "\nintros\nsymm_saturate\n"
            try:
                lean_output = lean_server.run(
                    Command(cmd=formal_code + indent_code(prepended_proof + proof, 2), env=context_env),
                    timeout=timeout_per_proof,
                )

                if isinstance(lean_output, LeanError):
                    return None

                if proof == "sorry":
                    # sorry is used on purpose to check if the formalization is well-typed
                    if lean_output.lean_code_is_valid(start_pos=Pos(line=formal_2_start_line, column=0)):
                        return proof
                    return None

                if lean_output.lean_code_is_valid(start_pos=Pos(line=formal_2_start_line, column=0), allow_sorry=False):
                    if proof == "exact?":
                        return extract_exact_proof(lean_output, proof_start_line=formal_2_start_line)
                    return proof
            except (TimeoutError, ConnectionAbortedError, json.JSONDecodeError):
                pass
            return None

        # to avoid losing time, we first check if the formalizations are well-typed
        if check_proof_sub("sorry") is None:
            break

        # 1. Use `exact?` tactic. We check if it is using the base theorem in the proof.
        proof_exact = check_proof_sub("exact?")
        if proof_exact and base_thm_name in proof_exact:
            res.beql_unidirections = update_tuple(res.beql_unidirections, i, proof_exact)
            res.beq_plus_unidirections = update_tuple(res.beq_plus_unidirections, i, proof_exact)
            continue

        # 2. try to apply the base theorem directly
        proof_apply = check_proof_sub(f"apply {base_thm_name}\n" + proof_all_apply)
        if proof_apply:
            res.beq_plus_unidirections = update_tuple(res.beq_plus_unidirections, i, proof_apply)
            continue

        # 3. try to add the conlusion of the base theorem as hypothesis
        # sanity check: if we can prove `reform_thm` using a tactic in `solver_tactics_have` without introducing the hypothesis,
        # then we should skip this `have` step as it may introduce a false positive
        # drawback of `have` strategy: variable names/types must match exactly
        provable_without_have = False
        try:
            # LOCAL PATCH (the one deviation from upstream in this block; see the provenance
            # note above). `formal_2_code` ends in ":= by" and `proof_all_have` begins with
            # "all_goals intros", so upstream's bare concatenation yields ":= byall_goals
            # intros ..." -- not valid Lean. Verified against v4.23.0: the concatenated form is
            # rejected, the same string with a newline elaborates. So `lean_code_is_valid` was
            # always False here, `provable_without_have` was always False, and this guard --
            # whose entire purpose is to suppress a `have`-stage false positive -- could never
            # fire. Measured consequence: gold `forall n, n + 0 = n` vs `0 + 0 = 0` (a strictly
            # weaker statement) scored BEq+ equivalent, closing bwd via exactly this stage.
            res_without_have = lean_server.run(
                Command(cmd=formal_2_code + "\n" + proof_all_have, env=context_env), timeout=timeout_per_proof
            )
            if isinstance(res_without_have, CommandResponse):
                provable_without_have = res_without_have.lean_code_is_valid(allow_sorry=False)
        except (TimeoutError, ConnectionAbortedError, json.JSONDecodeError):
            pass

        if not provable_without_have:
            idx_conclusion = split_conclusion(formal_1_code)
            if idx_conclusion:
                idx_end_conclusion = formal_1_code.rfind(":=")
                conclusion = formal_1_code[idx_conclusion:idx_end_conclusion].strip()
                have_stmt_proof = (
                    f"have {conclusion} := by\n"
                    + indent_code(f"apply_rules [{base_thm_name}]\n" + proof_all_apply, 2)
                    + "\n"
                )
                proof_have = check_proof_sub(have_stmt_proof + proof_all_have)
                if proof_have:
                    res.beq_plus_unidirections = update_tuple(res.beq_plus_unidirections, i, proof_have)
                    continue

        # 4. try to apply the base theorem with some tolerance on the differences in the conclusion
        for max_step in range(0, 5):
            proof_convert = check_proof_sub(
                f"convert (config := .unfoldSameFun) {base_thm_name} using {max_step}\n" + proof_all_apply
            )
            if proof_convert:
                res.beq_plus_unidirections = update_tuple(res.beq_plus_unidirections, i, proof_convert)
                break

        if not res.beq_plus_unidirections[i]:
            break

    return res


# ─────────────────────────── end vendored code ──────────────────────────────
# Everything below is our own harness: shard loading, Lean env management, and
# the per-record loop that calls `check_theorem_equivalence` above.


BASE_IMPORT = "import Mathlib\nset_option maxRecDepth 10000"


def header_context(header: str) -> str:
    """Return the per-record NON-import context (open / variable / namespace /
    notation / set_option) with all `import ...` lines stripped. Every listed
    import is a Mathlib submodule already covered by the base `import Mathlib`
    env, so we drop them and layer only the context on top of that env — this
    avoids a full (~1 min) Mathlib re-import for every record."""
    ctx: list[str] = []
    for line in header.splitlines():
        s = line.strip()
        if s.startswith("import "):
            continue
        if s.startswith("set_option maxRecDepth"):
            continue  # already in the base env
        ctx.append(line)
    return "\n".join(ctx).strip()


def load_shard(root: Path, shard: int) -> list[dict]:
    """Re-join the two files step 1 wrote for this shard into comparable pairs.

    benchmark.jsonl holds the gold side, autoformalization.json the teacher side,
    keyed by `full_name` (our uuid). A gold record whose key has no prediction is
    dropped, so a shard yields only pairs both metrics can actually be run on.
    """
    bench = (root / "dataset" / f"mome_shard{shard}" / "benchmark.jsonl")
    work = (root / "work_shard{}".format(shard) / "autoformalization.json")
    if not bench.exists() or not work.exists():
        return []
    preds = json.loads(work.read_text())
    recs = []
    with bench.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            g = json.loads(line)
            fn = g["full_name"]
            plist = preds.get(fn) or []
            if not plist:
                continue
            teacher = plist[0].get("formal_stmt_pred")
            if not teacher:
                continue
            recs.append({
                "full_name": fn,
                "context": header_context(g["header"]),
                "gold": g["formal_stmt"],
                "teacher": teacher,
            })
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mathlib-root", required=True, help="Local Mathlib v4.23.0 lake project")
    ap.add_argument("--cache-dir", required=True, help="LeanInteract REPL cache (put on /scratch)")
    ap.add_argument("--beq-root", required=True, help="dir with dataset/ + work_shard*/ (BEq inputs)")
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--timeout", type=int, default=60, help="per-proof timeout")
    ap.add_argument("--env-timeout", type=int, default=600,
                    help="timeout for the one-time `import Mathlib` and each context env")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: only first N records")
    ap.add_argument("--memory-mb", type=int, default=0, help="0 => no hard limit")
    args = ap.parse_args()

    # ── 1. load this shard's pairs (built by build_beq_inputs.py) ──────────────
    recs = load_shard(Path(args.beq_root), args.shard)
    if args.limit:
        recs = recs[: args.limit]
    print(f"shard {args.shard}: {len(recs)} records", flush=True)

    # ── 2. start one Lean REPL against our pinned Mathlib. `auto_build=False`:
    #       the project is prebuilt and staged node-local by hpc/beq_plus.slurm,
    #       and compute nodes have no network to fetch anything. ────────────────
    config = LeanREPLConfig(
        project=LocalProject(directory=args.mathlib_root, auto_build=False),
        cache_dir=args.cache_dir,
        memory_hard_limit_mb=(args.memory_mb or None),
        verbose=True,
    )

    server = AutoLeanServer(config=config, max_total_memory=1.5, max_process_memory=None)

    # Import Mathlib ONCE (slow, ~1 min) into a base env; every record's context
    # (open/variable/notation) is then layered on top of it cheaply.
    print("importing Mathlib base env ...", flush=True)
    base_out = server.run(Command(cmd=BASE_IMPORT), timeout=args.env_timeout,
                          add_to_session_cache=True)
    base_env = getattr(base_out, "env", None)
    if base_env is None:
        raise RuntimeError(f"failed to import Mathlib base env: {base_out}")
    print(f"base env = {base_env}", flush=True)

    env_cache: dict[str, int] = {"": base_env}

    def get_env(context: str) -> int | None:
        if context in env_cache:
            return env_cache[context]
        out = server.run(Command(cmd=context, env=base_env),
                         timeout=args.env_timeout, add_to_session_cache=True)
        env = getattr(out, "env", None)
        if env is not None:
            env_cache[context] = env
        return env

    # ── 3. score every record, streaming results so a killed job keeps partials.
    #       merge_beq_plus.py globs these files, so one line per record is the
    #       whole contract: full_name + the four booleans + an optional error. ──
    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    n_beql = n_beqp = n_fwd = n_bwd = 0
    with outp.open("w") as fout:
        for k, r in enumerate(recs):
            rec_out = {"full_name": r["full_name"], "error": None,
                       "beql": False, "beq_plus": False,
                       "beq_plus_fwd": False, "beq_plus_bwd": False}
            try:
                env = get_env(r["context"])
                if env is None:
                    rec_out["error"] = "header_env_failed"
                else:
                    res = check_theorem_equivalence(
                        r["gold"], r["teacher"], server, env, args.timeout)
                    rec_out["beql"] = res.beql()
                    rec_out["beq_plus"] = res.beq_plus()
                    rec_out["beq_plus_fwd"] = res.beq_plus_unidirections[0] is not None
                    rec_out["beq_plus_bwd"] = res.beq_plus_unidirections[1] is not None
            # A crash here is a harness/Lean failure, not evidence of inequivalence:
            # it is recorded as an error (and counted separately by step 3) rather
            # than silently scored as "not equivalent".
            except Exception as e:  # keep the shard alive on a single bad record
                rec_out["error"] = f"{type(e).__name__}: {e}"[:200]
            n_beql += rec_out["beql"]; n_beqp += rec_out["beq_plus"]
            n_fwd += rec_out["beq_plus_fwd"]; n_bwd += rec_out["beq_plus_bwd"]
            fout.write(json.dumps(rec_out) + "\n")
            if (k + 1) % 10 == 0:
                print(f"  [{k+1}/{len(recs)}] beql={n_beql} beq+={n_beqp}", flush=True)

    print(f"DONE shard {args.shard}: n={len(recs)} beql={n_beql} beq+={n_beqp} "
          f"fwd={n_fwd} bwd={n_bwd}", flush=True)


if __name__ == "__main__":
    main()