"""Table 5 SAM rows (seed and evolved harness), pass@4 over 771. The base rows are the team's runs."""
from common import load, pass4, table, fmt
for name, d in [("SAM, seed harness", "1_harness/seed_sam"), ("SAM, evolved harness", "1_harness/evolved_sam")]:
    rows = load(d, "*_semanticEval.jsonl")
    print(f"{name:22s}", fmt(table({u: pass4(r) for u, r in rows.items()}, rows)))
