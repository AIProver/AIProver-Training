"""Table 4 (ablation on lambda, high reasoning): pass@4 over all 771 problems, and over the problems each
model answers (at least one non-empty reply), plus the share of empty samples.
Inputs: 3_direct_high_reasoning/{sft,sam}."""
from common import load, pass4, table, fmt, answered
bn = load("3_direct_high_reasoning/sam", "*_semanticEval.jsonl")
sft = load("3_direct_high_reasoning/sft", "*_semanticEval.jsonl")
arms = {"SFT (lambda=0), high": (sft, {u: pass4(r) for u, r in sft.items()}),
        "SAM (lambda=1), high": (bn, {u: pass4(r) for u, r in bn.items()})}
for name, (rows, out) in arms.items():
    ans = {u for u, r in rows.items() if answered(r)}
    empty = sum(not (r.get(f"LLM_Output#{i}") or "").strip() for r in rows.values() for i in range(1, 5))
    print(name)
    print("  all 771     ", fmt(table(out, bn)))
    o = table(out, bn, only=ans)["overall"]
    print(f"  answered    n={o[0]} overall {o[1]:.1f}/{o[2]:.1f}/{o[3]:.1f}")
    print(f"  empty samples {empty}/{4*len(rows)} ({100*empty/(4*len(rows)):.1f}%)")
