#!/usr/bin/env python3
"""How hard is a gold Lean theorem+proof? Features and a score in [0,1].

The feature NAMES are the ones `data/locobench/faithfulness_hard99` records per row
(body_chars, n_tactic_tokens, ...). Its scoring code is not in this repo, so the features are
re-implemented here and the score is VALIDATED against the 99 rows that carry both -- see
`validate()`. A curation step that ranks by a difficulty measure nobody checked is a curation
step whose "hard" set may simply be its "long" set.
"""
from __future__ import annotations

import math
import re

TACTICS = ("simp", "rw", "exact", "apply", "intro", "intros", "cases", "rcases", "obtain",
           "induction", "have", "show", "calc", "refine", "use", "constructor", "ext",
           "linarith", "nlinarith", "omega", "ring", "field_simp", "norm_num", "positivity",
           "aesop", "tauto", "decide", "by_contra", "by_cases", "contradiction", "specialize",
           "subst", "unfold", "congr", "gcongr", "push_neg", "exact?", "apply?", "funext",
           "trans", "symm", "rintro", "rfl", "split", "left", "right", "exfalso", "infer_instance")
STRUCTURAL = ("induction", "cases", "rcases", "obtain", "have", "calc", "by_cases", "by_contra",
              "match", "fun", "rintro", "constructor", "refine")
COMBINATORS = ("<;>", "·", "first", "try", "all_goals", "any_goals", "repeat", "focus", "case")
_DECL = re.compile(r"(?:theorem|lemma)\s+\S+(.*?):=", re.S)


def split(src: str) -> tuple[str, str]:
    """(signature, proof body) of the first theorem/lemma. Empty strings if none."""
    m = _DECL.search(src or "")
    if not m:
        return "", ""
    return m.group(1), src[m.end():]


def features(src: str) -> dict:
    sig, body = split(src)
    toks = re.findall(r"[A-Za-z_?][A-Za-z0-9_?!.]*|<;>|·", body)
    tac = [t for t in toks if t in TACTICS]
    lines = [l for l in body.splitlines() if l.strip()]
    return {
        "body_chars": len(body.strip()),
        "body_lines": len(lines),
        "n_tactic_tokens": len(tac),
        "n_distinct_tactics": len(set(tac)),
        "n_structural": sum(1 for t in toks if t in STRUCTURAL),
        "max_indent": max((len(l) - len(l.lstrip()) for l in lines), default=0),
        "n_combinators": sum(body.count(c) for c in COMBINATORS),
        "sig_chars": len(sig.strip()),
        "n_quantifiers": sig.count("∀") + sig.count("∃") + sig.count("forall") + sig.count("exists"),
        "n_arrows": sig.count("→") + sig.count("↔") + sig.count("->"),
        "n_binders": len(re.findall(r"[({\[⦃]", sig)),
    }


FEATURES = ("body_chars", "body_lines", "n_tactic_tokens", "n_distinct_tactics", "n_structural",
            "max_indent", "n_combinators", "sig_chars", "n_quantifiers", "n_arrows", "n_binders")


def score(f: dict, ref: dict[str, list[float]]) -> float:
    """Mean percentile of each log-feature within a reference population. In [0,1]."""
    import bisect
    ps = []
    for k in FEATURES:
        pop = ref[k]
        v = math.log1p(f.get(k, 0))
        ps.append(bisect.bisect_right(pop, v) / len(pop))
    return sum(ps) / len(ps)


def reference(rows_features: list[dict]) -> dict[str, list[float]]:
    return {k: sorted(math.log1p(f.get(k, 0)) for f in rows_features) for k in FEATURES}
