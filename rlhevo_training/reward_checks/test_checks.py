#!/usr/bin/env python3
"""Every check, adversarially, plus the whole ladder against 396 LABELLED attempts.

    /home/USER/lean_env/bin/python3 rlhevo_training/reward_checks/test_checks.py

The benchmark half is the part that matters. Unit tests prove a check does what its author
meant; `data/locobench/faithfulness_hard99` proves it agrees with a graded
population -- 99 hard LoCoLib instances x 4 attempts, each carrying a ground-truth TC label, the
compiler's error text, a dual-LLM SC verdict, and the gold Lean.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reward_checks import brevity as B, completeness as C, semantic as S, typecheck as T
from reward_checks.combine import consolidate
import reward as R

BENCH = (Path(__file__).resolve().parents[2] / "data" / "locobench" /
         "faithfulness_hard99" / "faithfulness_hard99_results.jsonl")

_passed = _failed = 0


def check(label: str, cond: bool, detail: str = "") -> None:
    global _passed, _failed
    if cond:
        _passed += 1
        print(f"  PASS  {label}" + (f"   [{detail}]" if detail else ""))
    else:
        _failed += 1
        print(f"  FAIL  {label}" + (f"   [{detail}]" if detail else ""))


def proof_body_len(src: str | None) -> int | None:
    """Chars after the theorem's first `:=` -- the proof, not the statement."""
    if not src:
        return None
    i = src.find(":=")
    return len(src[i + 2:].strip()) if i >= 0 else None


def test_typecheck() -> None:
    print("\n== CHECK 1 typecheck ==")
    check("elaborated -> 1.0", T.check(elaborated=True).scalar == 1.0)
    check("rejected -> 0.0", T.check(elaborated=False, errors="error: x").scalar == 0.0)
    # None is NOT failure: Lean not running must be distinguishable from Lean saying no.
    u = T.check(elaborated=None)
    check("unknown -> scalar None, not 0.0", u.scalar is None and not u.ran)
    # The compiler's own words survive; a paraphrase would be a second home for the truth.
    t = T.check(elaborated=False, errors="noise\nerror: unknown identifier 'foo'\nmore")
    check("the compiler's message is preserved verbatim", "unknown identifier 'foo'" in t.text)
    big = T.check(elaborated=False, errors="error: " + "x" * 9000)
    check("a huge error is truncated, not dropped", 0 < len(big.text) < 5000, f"{len(big.text)} chars")


def test_completeness() -> None:
    print("\n== CHECK 2 completeness ==")
    check("bare sorry -> 0.0", C.check(lean_src="theorem a : True := by sorry").scalar == 0.0)
    check("clean proof -> 1.0", C.check(lean_src="theorem a : True := trivial").scalar == 1.0)
    # The three cases a naive substring search gets wrong.
    check("`sorry` in a line comment is not a hole",
          C.check(lean_src="-- sorry about this\ntheorem a : True := trivial").scalar == 1.0)
    check("`sorry` in a block comment is not a hole",
          C.check(lean_src="/- sorry -/\ntheorem a : True := trivial").scalar == 1.0)
    check("`sorryAx` as an identifier is not a bare `sorry` token",
          C.check(lean_src="theorem a : True := myssorryfun").scalar == 1.0)
    # The axiom audit -- the idea taken from leanprover/comparator.
    check("sorryAx in the axiom list -> 0.0, even with clean source",
          C.check(lean_src="theorem a : True := trivial", axioms=["propext", "sorryAx"]).scalar == 0.0)
    check("standard Mathlib axioms -> 1.0",
          C.check(lean_src="theorem a : True := trivial",
                  axioms=["propext", "Classical.choice", "Quot.sound"]).scalar == 1.0)
    check("native_decide (ofReduceBool) -> 0.0",
          C.check(lean_src="x", axioms=["Lean.ofReduceBool"]).scalar == 0.0)
    check("a model-declared axiom -> 0.0",
          C.check(lean_src="x", axioms=["myConvenientAxiom"]).scalar == 0.0)
    check("no source and no axioms -> unknown, not pass",
          C.check(lean_src=None, axioms=None).scalar is None)


def test_semantic() -> None:
    print("\n== CHECK 3 semantic (BEq+) ==")
    check("both directions -> 1.0", S.check(forward=True, backward=True).scalar == 1.0)
    check("neither -> 0.0", S.check(forward=False, backward=False).scalar == 0.0)
    w = S.check(forward=True, backward=False)
    st = S.check(forward=False, backward=True)
    check("one direction -> partial credit", w.scalar == st.scalar == S.ONE_DIRECTION)
    # The two half-matches are NOT the same failure and the text must say which.
    check("gold=>cand names the candidate WEAKER", "WEAKER" in w.text)
    check("cand=>gold names the candidate STRONGER", "STRONGER" in st.text)
    check("unrun -> None, never a match", S.check(forward=None, backward=None).scalar is None)
    check("a partial match is not `ok`", w.ok is False and S.check(forward=True, backward=True).ok is True)


def test_brevity() -> None:
    print("\n== CHECK 4 brevity ==")
    check("gold-length proof -> b == 1.0",
          B.check(pred_proof_chars=67, gold_proof_chars=67).scalar == 1.0)
    check("unmeasurable -> None (and the caller must read it as 1.0)",
          B.check(pred_proof_chars=None, gold_proof_chars=67).scalar is None)
    # SYMMETRY, stated correctly. The term is exp(-lam*|ln r|) on the SOFTENED ratio, so it is
    # symmetric under r -> 1/r, i.e. under swapping the two lengths -- NOT under mirroring raw
    # lengths about the gold. Softening deliberately breaks the latter, which is its whole
    # purpose: (34+60)/(67+60) and (134+60)/(67+60) are 0.74 and 1.53, not reciprocals.
    check("symmetric under swapping the two lengths",
          abs(B.brevity_for(34, 67) - B.brevity_for(67, 34)) < 1e-12,
          f"{B.brevity_for(34, 67):.6f} == {B.brevity_for(67, 34):.6f}")
    check("softening makes the SHORT side cheaper than a raw ratio would",
          B.brevity_for(34, 67) > B.brevity_for(134, 67),
          f"half-length {B.brevity_for(34,67):.3f} > double-length {B.brevity_for(134,67):.3f}")
    # The softening is what stops a tiny gold from making any real proof look bloated.
    check("softening protects a tiny reference", (B.brevity_for(20, 5) or 0) > 0.7,
          f"b={B.brevity_for(20, 5):.3f} for 20 chars against a 5-char `rfl`")
    check("None deducts NOTHING from the top row", B.apply(1.0, None) == 1.0)
    check("b==0 costs exactly the band", abs(B.apply(1.0, 0.0) - (1.0 - B.BREVITY_BAND)) < 1e-9)
    check("the deduction never goes below the band", B.apply(1.0, 0.5) == 1.0 - B.BREVITY_BAND / 2)


def test_ladder() -> None:
    print("\n== the ladder, end to end ==")
    GOOD, SORRY = "theorem a : True := trivial", "theorem a : True := by sorry"

    def run(tc, src, ax, f, b, pl=67, gl=67, **kw):
        return consolidate([T.check(elaborated=tc), C.check(lean_src=src, axioms=ax),
                            S.check(forward=f, backward=b),
                            B.check(pred_proof_chars=pl, gold_proof_chars=gl)], **kw)

    check("nothing written -> no_answer",
          run(None, None, None, None, None, wrote_something=False).outcome == R.NOTHING_WRITTEN)
    check("Lean rejected -> no_elaborate",
          run(False, SORRY, None, None, None).outcome == R.DOES_NOT_COMPILE)
    check("sorry, no match -> incomplete",
          run(True, SORRY, ["sorryAx"], False, False).outcome == R.UNFINISHED)
    check("proved, no match -> compiles",
          run(True, GOOD, ["propext"], False, False).outcome == R.PROVED_NOT_MATCHED)
    check("sorry but statement matches -> incomplete_faithful",
          run(True, SORRY, ["sorryAx"], True, True).outcome == R.MATCHED_NOT_PROVED)
    solved = run(True, GOOD, ["propext"], True, True, 67, 67)
    check("proved and matched -> solved at exactly 1.00",
          solved.outcome == R.SOLVED and solved.reward == 1.0, f"{solved.reward}")
    check("an unmeasurable length does not dock a solved rollout",
          run(True, GOOD, ["propext"], True, True, None, None).reward == 1.0)
    # THE EXPLOIT: a degenerate 3-char "proof" would earn a large brevity charge, but the
    # brevity band is gated on SOLVED and this never reaches it.
    farm = run(True, "theorem t (n:Nat) : n = n := rfl", ["propext"], False, False, 3, 500,
               statement_is_trivial=True)
    check("a trivial 'proof' is demoted and never reaches the brevity band",
          farm.outcome == R.UNFINISHED, f"{farm.outcome} {farm.reward}")
    # The certificate must carry every check, delimited, with the verdict on top.
    cert = solved.certificate
    check("the certificate names every check",
          all(n in cert for n in ("TYPECHECK", "COMPLETENESS", "SEMANTIC", "BREVITY")))
    check("the certificate leads with the verdict and the number",
          "VERDICT: solved" in cert and "reward = 1.0000" in cert)
    check("the certificate is delimited", cert.count("---") >= 5)
    check("brevity is labelled a proxy, not faithfulness", "LENGTH proxy" in cert)


def test_wired_to_the_real_record_fields() -> None:
    """The evidence adapter must read the fields the GRADER ACTUALLY WRITES.

    Verified against a real graded rollout (job 1000674): `type_correctness` carries
    {compiles, exit_ok, rejected_because, has_sorry, diagnostics, canary_ok, toolchain,
    graded_sha256, graded_chars}. An earlier draft read `stderr`/`output`/`error` -- none of
    which exist -- so every TYPECHECK section came out EMPTY, which reads as "Lean had no
    complaint" rather than as "we looked in the wrong place".

    And `regrade.axiom_check` already appends `#print axioms` to every theorem after a clean
    compile, storing {status, axioms, offending}. Check 2 scanned only the source while that
    sat unread -- the weaker test, since a `sorry` introduced by a tactic is invisible in the
    source and unmissable in the axiom set.
    """
    # The extraction lives in `combine.checks_from_record`, NOT in fitness.py: deciding a
    # verdict and knowing which JSON key holds the compiler's output are different jobs, and
    # only one of them belongs in the harness-evolution package.
    src = (Path(__file__).resolve().parent / "combine.py").read_text()
    code = "\n".join(ln for ln in src.splitlines() if not ln.lstrip().startswith("#"))
    check("the compiler message is read from `diagnostics`", 'tc.get("diagnostics")' in code)
    check("the guessed field names are gone",
          not any(f'tc.get("{k}")' in code for k in ("stderr", "output", "error")))
    check("`rejected_because` is folded in too", 'tc.get("rejected_because")' in code)
    check("the axiom gate is read", 'tc.get("axiom_check")' in code)
    check("the gold is read under the same key order as rollout.GOLD_FIELDS",
          'GOLD_FIELDS = ("output_lean-thm-proof-pair", "formal_proof")' in code)
    # "(no output)" is the grader's placeholder for a clean compile; it must not be presented
    # as if Lean had said something.
    check("the grader's empty-output placeholder is not shown as a message",
          '"(no output)"' in code)
    # MODULARITY, asserted rather than hoped for: harness evolution calls ONE function and
    # holds no record-shape knowledge of its own.
    fit = (Path(__file__).resolve().parents[1] / "harness_evolution" / "hevo" /
           "fitness.py").read_text()
    fitcode = "\n".join(ln for ln in fit.splitlines() if not ln.lstrip().startswith("#"))
    check("fitness.py calls the reward module and does not re-read record fields",
          "checks_from_record(" in fitcode
          and 'tc.get("diagnostics")' not in fitcode
          and 'tc.get("axiom_check")' not in fitcode)


def test_certificate_is_portable_and_reproducible() -> None:
    """The words a mutator reads must not contain a host path or a random temp name.

    Lean prefixes every diagnostic with the file it compiled, which for us is a randomly-named
    scratch file inside the project. Left in, two identical rollouts produce DIFFERENT
    certificates -- so nothing downstream can cache, diff or deduplicate them -- and a host path
    leaks into text the harness mutator reads and could learn to imitate.
    """
    src = (Path(__file__).resolve().parent / "lean.py").read_text()
    code = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith("#"))
    check("the temp path is stripped from diagnostics", '"<answer>"' in code)
    check("...by both full path and basename",
          'replace(str(path), "<answer>")' in code and 'replace(path.name, "<answer>")' in code)


def test_against_benchmark() -> None:
    print("\n== against 396 LABELLED attempts (LoCoLib_faithfulness_small) ==")
    if not BENCH.is_file():
        check("benchmark present", False, str(BENCH))
        return
    rows = [json.loads(l) for l in BENCH.open()]
    tc_yes = sorry_and_tc_ok = sc_yes = solved = matched_not_proved = 0
    mismatches = 0
    for r in rows:
        for k in (1, 2, 3, 4):
            tc = r.get(f"attempt{k}_TC")
            src = r.get(f"attempt{k}_fl_thm_proof_pair") or ""
            sc = r.get(f"attempt{k}_SC")
            elaborated = {"yes": True, "no": False}.get(tc)
            t = T.check(elaborated=elaborated, errors=r.get(f"attempt{k}_TC_error") or "")
            c = C.check(lean_src=src)
            s = S.check(forward={"yes": True, "partial": True, "no": False}.get(sc),
                        backward={"yes": True, "partial": False, "no": False}.get(sc))
            b = B.check(pred_proof_chars=proof_body_len(src),
                        gold_proof_chars=proof_body_len(r.get("gold_fl_thm_proof_pair")))
            res = consolidate([t, c, s, b])
            if tc == "yes":
                tc_yes += 1
                if c.facts["n_sorry"]:
                    sorry_and_tc_ok += 1
            if sc == "yes":
                sc_yes += 1
            if res.outcome == R.SOLVED:
                solved += 1
            if res.outcome == R.MATCHED_NOT_PROVED:
                matched_not_proved += 1
            # A type-correct label must never produce a 0.0 typecheck scalar, and vice versa.
            if (tc == "yes") != (t.scalar == 1.0):
                mismatches += 1

    n = len(rows) * 4
    check("every attempt scored", n == 396, f"{n}")
    check("typecheck agrees with the TC label on all 396", mismatches == 0)
    check("per-attempt TC rate reproduces the published 62.6%",
          abs(100 * tc_yes / n - 62.6) < 0.2, f"{100*tc_yes/n:.1f}%")
    check("SC=yes count reproduces the published 98", sc_yes == 98, f"{sc_yes}")
    # THE FINDING: the LLM judges score the STATEMENT and do not look for holes, so TC+SC
    # alone would pay full credit for a `sorry`. completeness is what catches these.
    check("completeness catches sorries the TC label accepts", sorry_and_tc_ok > 0,
          f"{sorry_and_tc_ok} attempts are TC=yes WITH a sorry")
    check("those semantically-correct sorries land on incomplete_faithful, not solved",
          solved + matched_not_proved == sc_yes and matched_not_proved > 0,
          f"solved={solved} + matched_not_proved={matched_not_proved} == SC yes {sc_yes}")


def main() -> int:
    for t in (test_typecheck, test_completeness, test_semantic, test_brevity,
              test_ladder, test_wired_to_the_real_record_fields,
              test_certificate_is_portable_and_reproducible, test_against_benchmark):
        t()
    print(f"\n{_passed} passed, {_failed} failed")
    print("ALL PASS" if not _failed else "FAILURES")
    return 1 if _failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
