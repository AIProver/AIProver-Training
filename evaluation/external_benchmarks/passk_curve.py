"""Unbiased pass@k (Chen et al. 2021) from per-sample verdicts, k=1..n, with SC scored by
the OR-FL & AND-NL rule of the results tables.
Usage: python passk_curve.py <semanticEval.jsonl> [n]"""
import json, sys, math, random
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scoring import or_fl_and_nl_score
f = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 32
def passk(n, c, k):
    return 1.0 if n - c < k else 1.0 - math.comb(n - c, k) / math.comb(n, k)
rows = [json.loads(l) for l in open(f) if l.strip()]
tc, full = [], []
for r in rows:
    t = sum(str(r.get(f"LLM_Syntax?#{s}", "")).lower() == "yes" for s in range(1, N + 1))
    c = sum(str(r.get(f"LLM_Syntax?#{s}", "")).lower() == "yes" and or_fl_and_nl_score(r, s) == 1.0 for s in range(1, N + 1))
    tc.append(t); full.append(c)
print("rows", len(rows), f"| per-row full-correct counts c/{N}:", sorted(full, reverse=True))
print("per-row type-correct counts:", sorted(tc, reverse=True))
random.seed(0)
def boot(cs, k, B=2000):
    vals = sorted(sum(passk(N, cs[random.randrange(len(cs))], k) for _ in cs) / len(cs) for _ in range(B))
    return vals[int(.025 * B)], vals[int(.975 * B)]
print(" k   TC%    TC+SC%  (95% CI)")
for k in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32):
    if k > N: break
    a = 100 * sum(passk(N, t, k) for t in tc) / len(rows)
    b = 100 * sum(passk(N, c, k) for c in full) / len(rows)
    lo, hi = boot(full, k)
    print(f"{k:2d}  {a:5.1f}  {b:6.1f}  ({100*lo:.1f}-{100*hi:.1f})")
