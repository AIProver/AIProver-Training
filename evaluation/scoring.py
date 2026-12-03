"""Per-sample semantic scorers shared by metrics.py and the pass@k scripts."""

# --- Semantic scoring from the dual-judge per-sample fields ----------------
# step2c writes, for judge index J (1-based) and sample num:
#   LLM_Judge{J}-FL-FL?#{num}          tier: full / partial / no / n/a
#   LLM_Judge{J}-NL-NL?#{num}          yes / no / n/a
# (plus -Reasoning fields, unused here). The FL-FL tier IS the score: full=1,
# partial=0.5, no=-1; n/a/missing -> no semantic judgement.

_FL_TIER_TO_SCORE = {"full": 1.0, "partial": 0.5, "no": -1.0}


def _judge_fl_score(instance, sample_num: int, j: int):
    """FL-FL numeric score for judge j: 1.0 / 0.5 / -1.0, or None if no gold."""
    tier = str(instance.get(f"LLM_Judge{j}-FL-FL?#{sample_num}", "")).lower()
    return _FL_TIER_TO_SCORE.get(tier)  # "n/a"/missing -> None (no judgement)


def _judge_nl_verdict(instance, sample_num: int, j: int):
    """NL-NL verdict for judge j: True / False, or None if n/a / missing."""
    v = str(instance.get(f"LLM_Judge{j}-NL-NL?#{sample_num}", "")).lower()
    if v == "yes":
        return True
    if v == "no":
        return False
    return None


def judge_semantic_score(instance, sample_num: int, j: int):
    """
    Combine judge j's FL-FL and NL-NL checks into 1.0 / 0.5 / -1.0, or None
    when there is no semantic judgement (no gold).

    Both checks must agree the statements are equivalent:
      - FL-FL not equivalent (-1)                 -> -1.0
      - FL-FL equivalent but NL-NL says "no"      -> -1.0 (checks disagree)
      - FL-FL == 0.5 (equiv stmt, placeholder)    ->  0.5
      - FL-FL == 1.0 and NL-NL not "no"           ->  1.0
    NL-NL is only a gate (no placeholder notion); when NL-NL is n/a it does not
    veto an FL-FL equivalence.
    """
    fl = _judge_fl_score(instance, sample_num, j)
    if fl is None:
        return None
    if fl == -1.0:
        return -1.0
    nl = _judge_nl_verdict(instance, sample_num, j)
    if nl is False:
        return -1.0
    return fl  # 1.0 or 0.5


def consensus_semantic_score(instance, sample_num: int, num_judges: int = 2):
    """
    Conservative consensus across judges: drop judges with no judgement (None);
    if none remain -> None. Any not-equiv vote -> -1.0; otherwise the weakest
    (lowest) equivalent tier among judges (so one "partial" pulls full down).
    """
    scores = [
        s for s in (judge_semantic_score(instance, sample_num, j)
                    for j in range(1, num_judges + 1))
        if s is not None
    ]
    if not scores:
        return None
    if any(s == -1.0 for s in scores):
        return -1.0
    if any(s == 0.5 for s in scores):
        return 0.5
    return 1.0


def or_fl_and_nl_score(instance, sample_num: int, num_judges: int = 2):
    """
    Reference scorer for the results table (OR-FL & AND-NL).

    Setting: the gold formal (Mizar) statement is the true target; the NL
    theorem/proof handed to the formalizer was *informalized from that gold*
    (a lossy step that typically drops the auxiliary Mizar lemmas). So:
      * FL-FL (candidate Lean vs gold formal) is the authoritative equivalence
        signal, but a single formal judge can be idiosyncratically strict
        (empirically GPT-5.5's FL-FL rejects ~36% of the time purely because the
        Mizar excerpt lists extra auxiliary theorems the model was never asked
        to formalize). We therefore accept the FORMAL claim if EITHER judge's
        FL-FL confirms equivalence (OR across judges), taking the best
        (highest) equivalent tier so a placeholder from one judge does not
        wrongly demote a real proof the other judge accepted.
      * NL-NL (informalized candidate vs the input NL) is a faithfulness
        cross-check against the exact request. We require BOTH judges' NL-NL to
        agree (AND) — a candidate that either judge reads as asserting a
        different claim than its input is not credited.

    Returns 1.0 / 0.5 / -1.0, or None when no judge produced a formal judgement
    (no gold).
    """
    fl_tiers = [
        _judge_fl_score(instance, sample_num, j)
        for j in range(1, num_judges + 1)
    ]
    fl_tiers = [t for t in fl_tiers if t is not None]
    if not fl_tiers:
        return None
    # OR across judges: equivalent if any FL judge accepts; -1 only if all reject.
    fl_best = max(fl_tiers)
    if fl_best == -1.0:
        return -1.0
    # AND across judges on the NL faithfulness gate: any explicit "no" vetoes.
    for j in range(1, num_judges + 1):
        if _judge_nl_verdict(instance, sample_num, j) is False:
            return -1.0
    return fl_best  # 1.0 or 0.5 (best equivalent tier among accepting FL judges)
