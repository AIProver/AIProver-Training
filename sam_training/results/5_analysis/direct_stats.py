"""Table 3 (matched direct generation) and the direct-generation facts quoted in A.2.3.
Inputs: 2_direct_matched/{sam,leanstral_base_reference}, 3_direct_high_reasoning/sft."""
import re
from common import load, pass4, table, fmt
TRUE = re.compile(r":\s*True\s*:=")
runs = {"Leanstral (matched)": "2_direct_matched/leanstral_base_reference",
        "SAM (matched)": "2_direct_matched/sam"}
print("Table 3, pass@4 % (TC/TC+SC/full)")
for name, d in runs.items():
    rows = load(d, "*_semanticEval.jsonl")
    print(f"  {name:22s}", fmt(table({u: pass4(r) for u, r in rows.items()}, rows)))
print("\nSamples without a closing code fence (cut off at the budget), matched decoding")
for name, d in runs.items():
    rows = load(d, "*_semanticEval.jsonl"); n = u = 0
    for r in rows.values():
        for i in range(1, 5):
            n += 1; u += (r.get(f"LLM_Output#{i}") or "").count("```") < 2
    print(f"  {name:22s} {u}/{n} ({100*u/n:.1f}%)")
print("\nType-correct samples whose theorem states True")
for name, d, pat in [("Leanstral (matched)", runs["Leanstral (matched)"], "*_semanticEval.jsonl"),
                     ("SAM (matched)", runs["SAM (matched)"], "*_semanticEval.jsonl"),
                     ("SFT (high)", "3_direct_high_reasoning/sft", "*_semanticEval.jsonl")
                     ]:
    rows = load(d, pat); tc = t = 0
    for r in rows.values():
        for i in range(1, 5):
            if r.get(f"LLM_Syntax?#{i}") == "yes":
                tc += 1; t += bool(TRUE.search(r.get(f"LLM_Output#{i}") or ""))
    print(f"  {name:22s} {t}/{tc} ({100*t/tc:.1f}%)")
rows = load(runs["SAM (matched)"], "*_semanticEval.jsonl"); nt = rej = 0
for r in rows.values():
    for i in range(1, 5):
        if r.get(f"LLM_Syntax?#{i}") == "yes" and not TRUE.search(r.get(f"LLM_Output#{i}") or ""):
            nt += 1
            from common import verdict
            rej += not verdict(r, i)[0]
print(f"\nSAM matched, type-correct samples not stating True and judged not SC: {rej}/{nt} ({100*rej/nt:.0f}%)")
