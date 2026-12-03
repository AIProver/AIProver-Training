#!/usr/bin/env python3
"""Build the text list for the latent-space diagnostics (one row per text to embed).

Rows (texts.jsonl): {id, uuid, domain, kind, split, name, family, partner, text}
  kind = nl | fl_gold                              matched held-out Mathlib pairs (split=val)
       | fl_negate_hyp | fl_swap_quant | fl_replace_lemma | fl_delete_step
       | fl_trivial_stmt | fl_sorry_proof          controlled corruptions of the gold formal side
       | twin_nl | twin_fl                         both members of Mathlib "twin" lemma pairs
                                                   (multiplicative/additive, left/right, le/lt, ...),
                                                   family = the substitution, partner = the twin's uuid
Also writes manifest.json (counts) and twins.json (the verified twin pairs).

  build_texts.py --out <dir> [--n 150] [--twins mul_add=100,left_right=60,le_lt=40] [--seed 0]
"""
import argparse, json, random, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sam import data

THEOREM_RE = re.compile(r"^(theorem|lemma)\s+([^\s:({\[]+)", re.M)
IDENT_RE = re.compile(r"\b([A-Z][A-Za-z0-9]*(?:\.[A-Za-z_][A-Za-z0-9_']*)+)\b")


# ----------------------------------------------------------------------------- corruptions
def split_stmt_proof(fl):
    m = THEOREM_RE.search(fl)
    if not m:
        return None
    body = fl[m.start():]
    k = body.find(":=")
    if k < 0:
        return None
    return fl[:m.start()], body[:k], body[k:]


def negate_hyp(fl):
    p = split_stmt_proof(fl)
    if not p:
        return None
    pre, stmt, proof = p
    m = re.search(r"\((h[A-Za-z0-9_']*)\s*:\s*([^()]+?)\)", stmt)
    if not m:
        return None
    return pre + stmt[:m.start()] + f"({m.group(1)} : ¬ ({m.group(2).strip()}))" + stmt[m.end():] + proof


def swap_quant(fl):
    p = split_stmt_proof(fl)
    if not p:
        return None
    pre, stmt, proof = p
    if "∀" in stmt:
        return pre + stmt.replace("∀", "∃", 1) + proof
    if "∃" in stmt:
        return pre + stmt.replace("∃", "∀", 1) + proof
    return None


def replace_lemma(fl, pool, rng):
    p = split_stmt_proof(fl)
    if not p:
        return None
    pre, stmt, proof = p
    ids = [i for i in (m.group(1) for m in IDENT_RE.finditer(proof)) if not i.startswith("Mathlib.")]
    if not ids:
        return None
    target = rng.choice(ids)
    ns = target.split(".")[0]
    cands = [c for c in pool if c != target and c.split(".")[0] == ns] or [c for c in pool if c != target]
    if not cands:
        return None
    return pre + stmt + proof.replace(target, rng.choice(cands), 1)


def delete_step(fl):
    p = split_stmt_proof(fl)
    if not p:
        return None
    pre, stmt, proof = p
    lines = proof.split("\n")
    idx = [i for i, l in enumerate(lines) if re.match(r"\s+have\b", l)]
    if not idx:
        idx = [i for i, l in enumerate(lines[1:], 1) if l.strip() and not l.strip().startswith("--")]
        if len(idx) < 2:
            return None
        idx = idx[:-1]
    i = idx[len(idx) // 2]
    ind = len(lines[i]) - len(lines[i].lstrip())
    j = i + 1
    while j < len(lines) and lines[j].strip() and (len(lines[j]) - len(lines[j].lstrip())) > ind:
        j += 1
    return pre + stmt + "\n".join(lines[:i] + lines[j:])


def trivial_stmt(fl):
    p = split_stmt_proof(fl)
    if not p:
        return None
    pre, stmt, proof = p
    m = THEOREM_RE.match(stmt)
    return pre + f"{m.group(1)} {m.group(2)} : True := trivial\n"


def sorry_proof(fl):
    p = split_stmt_proof(fl)
    if not p:
        return None
    pre, stmt, proof = p
    return pre + stmt + ":= by\n  sorry\n"


# ----------------------------------------------------------------------------- twins
FAMILIES = {
    "mul_add": ([("mul", "add"), ("one", "zero"), ("inv", "neg"), ("div", "sub"), ("prod", "sum"), ("pow", "smul"),
                 ("Mul", "Add"), ("One", "Zero"), ("Inv", "Neg"), ("Div", "Sub"), ("Prod", "Sum"),
                 ("Group", "AddGroup"), ("Monoid", "AddMonoid"), ("Semigroup", "AddSemigroup"),
                 ("CommGroup", "AddCommGroup"), ("CommMonoid", "AddCommMonoid"), ("Subgroup", "AddSubgroup"),
                 ("Submonoid", "AddSubmonoid")],
                [("*", "+"), ("⁻¹", "-"), ("∏", "∑"), (" 1", " 0"), ("(1", "(0"), ("/", "-"), ("^", "•")]),
    "left_right": ([("left", "right"), ("Left", "Right")], []),
    "le_lt": ([("le", "lt"), ("Le", "Lt")], [("≤", "<"), ("≥", ">")]),
    "top_bot": ([("top", "bot"), ("Top", "Bot")], [("⊤", "⊥")]),
    "inf_sup": ([("inf", "sup"), ("Inf", "Sup")], [("⊓", "⊔"), ("⨅", "⨆")]),
}
TOK = re.compile(r"[\w'⁻¹∏∑≤<≥>⊤⊥⊓⊔•*+/^-]+")


def stmt_of(fl):
    m = THEOREM_RE.search(fl)
    if not m:
        return None, None
    body = fl[m.start():]
    k = body.find(":=")
    return m.group(2), re.sub(r"\s+", " ", body[len(m.group(0)):k if k > 0 else None]).strip()


def tname(n, subs):
    out = []
    for p in re.split(r"(_|\.)", n):
        q = p
        for a, b in subs:
            if q == a:
                q = b
        for a, b in subs:
            if a[0].isupper():
                q = re.sub(r"(?<![A-Za-z])" + a + r"(?=[A-Z]|$)", b, q)
        out.append(q)
    return "".join(out)


def tbody(s, subs, syms):
    for a, b in subs:
        s = re.sub(r"(?<![A-Za-z_])" + re.escape(a) + r"(?![A-Za-z_'])", b, s)
    for a, b in syms:
        s = s.replace(a, b)
    return s


def find_twins(pairs, families, jaccard=0.6):
    by = {}
    for p in pairs:
        n, s = stmt_of(p.fl)
        if n and s and n not in by:
            by[n] = (p, s)
    out = {}
    for fam, (subs, syms) in families.items():
        seen, tw = set(), []
        for n, (p, s) in by.items():
            m = tname(n, subs)
            if m == n or m not in by:
                continue
            q, s2 = by[m]
            A, B = set(TOK.findall(tbody(s, subs, syms))), set(TOK.findall(s2))
            if len(A & B) / max(1, len(A | B)) < jaccard:
                continue
            key = frozenset((p.uuid, q.uuid))
            if key in seen:
                continue
            seen.add(key)
            tw.append((p, q, n, m))
        out[fam] = tw
    return out


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=150, help="held-out pairs (0=all)")
    ap.add_argument("--twins", default="mul_add=100,left_right=60,le_lt=40,top_bot=25,inf_sup=12")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    sp = data.split(data.load_train())
    val_all, train = sp["val"], sp["train"]
    valset = {p.uuid for p in val_all}
    val = data.subsample(val_all, a.n, seed=a.seed) if a.n else val_all
    pool = sorted({m.group(1) for p in val for m in IDENT_RE.finditer(p.fl)})
    rows, counts = [], {}

    def add(**r):
        rows.append(r)
        counts[r["kind"]] = counts.get(r["kind"], 0) + 1

    kinds = {"fl_negate_hyp": negate_hyp, "fl_swap_quant": swap_quant,
             "fl_replace_lemma": lambda t: replace_lemma(t, pool, rng), "fl_delete_step": delete_step,
             "fl_trivial_stmt": trivial_stmt, "fl_sorry_proof": sorry_proof}
    for p in val:
        name = stmt_of(p.fl)[0]
        base = dict(uuid=p.uuid, domain=p.domain, split="val", name=name, family=None, partner=None)
        add(id=f"{p.uuid}|nl", kind="nl", text=p.nl, **base)
        add(id=f"{p.uuid}|fl_gold", kind="fl_gold", text=p.fl, **base)
        for k, fn in kinds.items():
            t = fn(p.fl)
            if t is None or t == p.fl:
                counts[k + "_skipped"] = counts.get(k + "_skipped", 0) + 1
                continue
            add(id=f"{p.uuid}|{k}", kind=k, text=t, **base)

    caps = {k: int(v) for k, v in (x.split("=") for x in a.twins.split(",") if x)}
    twins = find_twins(train + val_all, {f: FAMILIES[f] for f in caps if f in FAMILIES})
    used = {r["uuid"] for r in rows}
    twin_rec = {}
    for fam, tw in twins.items():
        rng.shuffle(tw)
        # held-out twins first, then training ones, up to the cap
        tw.sort(key=lambda t: not (t[0].uuid in valset or t[1].uuid in valset))
        chosen = tw[:caps[fam]]
        twin_rec[fam] = [(p.uuid, q.uuid, n, m) for p, q, n, m in chosen]
        for p, q, n, m in chosen:
            for x, y, nm in ((p, q, n), (q, p, m)):
                split = "val" if x.uuid in valset else "train"
                add(id=f"{x.uuid}|twin_nl", kind="twin_nl", text=x.nl, uuid=x.uuid, domain=x.domain, split=split, name=nm, family=fam, partner=y.uuid)
                add(id=f"{x.uuid}|twin_fl", kind="twin_fl", text=x.fl, uuid=x.uuid, domain=x.domain, split=split, name=nm, family=fam, partner=y.uuid)
        counts[f"twins_{fam}"] = len(chosen)
        counts[f"twins_{fam}_heldout"] = sum(1 for p, q, *_ in chosen if p.uuid in valset or q.uuid in valset)
    # a twin text may coincide with a val row; keep both ids (cheap) so downstream indexing stays simple
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "texts.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out / "manifest.json").write_text(json.dumps(counts, indent=1))
    (out / "twins.json").write_text(json.dumps(twin_rec, indent=1))
    counts["total_texts"] = len(rows)
    print(json.dumps(counts, indent=1))


if __name__ == "__main__":
    main()
