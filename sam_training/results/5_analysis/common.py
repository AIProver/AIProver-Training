"""Shared helpers: load graded rows and score pass@4 with the paper's SC rule (or_fl_and_nl)."""
import glob, gzip, json, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIELDS = ["algebraic_structures", "foundations_logic", "number_theory"]

def load(folder, pattern="*.jsonl"):
    rows = {}
    base = os.path.join(ROOT, folder, pattern)
    for f in sorted(glob.glob(base) + glob.glob(base + ".gz")):  # plain or gzipped
        for line in (gzip.open(f, "rt") if f.endswith(".gz") else open(f)):
            r = json.loads(line); rows[r["uuid"]] = r
    return rows

def verdict(r, i):
    """(SC, SC with a full proof) for sample i, judged: either judge's FL-FL accepts, neither NL-NL rejects."""
    nl = [r.get(f"LLM_Judge{j}-NL-NL?#{i}") for j in (1, 2)]
    fl = [r.get(f"LLM_Judge{j}-FL-FL?#{i}") for j in (1, 2)]
    ok = not any(x == "no" for x in nl)
    return ok and any(x in ("full", "partial") for x in fl), ok and any(x == "full" for x in fl)

def pass4(r):
    tc = sc = full = False
    for i in range(1, 5):
        if r.get(f"LLM_Syntax?#{i}") != "yes": continue
        tc = True; a, b = verdict(r, i); sc |= a; full |= b
    return tc, sc, full

def answered(r):
    return any((r.get(f"LLM_Output#{i}") or "").strip() for i in range(1, 5))

def table(outcomes, rows, only=None):
    """Per-field and overall pass@4 (%) as TC/TC+SC/full; `only` restricts to a set of uuids."""
    out = {}
    for d in FIELDS + [None]:
        us = [u for u in outcomes if (d is None or rows[u]["domain"] == d) and (only is None or u in only)]
        out[d or "overall"] = (len(us),) + tuple(100 * sum(outcomes[u][k] for u in us) / max(len(us), 1) for k in range(3))
    return out

def fmt(t):
    return "  ".join(f"{k[:4]} n={v[0]} {v[1]:.1f}/{v[2]:.1f}/{v[3]:.1f}" for k, v in t.items())
