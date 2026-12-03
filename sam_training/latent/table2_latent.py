"""Table 2 and the A.1 text: tests on the decoder's raw hidden states (h.npy) of the 150 held-out pairs.
Usage: python table2_latent.py [LATENT_DIR]   (default: ./latent_small)
Reads emb_{base,both_l0,both_l1,rl}/{h.npy,meta.jsonl}. Needs numpy.
Centering subtracts the mean informal view and the mean formal view: over the 150 held-out pairs for retrieval,
cosine, and the vacuous test, and over the held-out pairs plus all twin texts for the minimal-pairs test."""
import json, sys
import numpy as np
D = sys.argv[1] if len(sys.argv) > 1 else "latent_small"
ARMS = [("Leanstral", "base"), ("SFT (lambda=0)", "both_l0"), ("SAM (lambda=1)", "both_l1"), ("SAM + RLSF", "rl")]
n2 = lambda X: X / np.linalg.norm(X, axis=-1, keepdims=True)
meta = [json.loads(l) for l in open(f"{D}/emb_both_l1/meta.jsonl")]
idx = {m["id"]: i for i, m in enumerate(meta)}
uu = sorted({m["uuid"] for m in meta if m["kind"] == "fl_gold"})
dom = np.array([next(m["domain"] for m in meta if m["uuid"] == u and m["kind"] == "fl_gold") for u in uu])
vac = [u for u in uu if f"{u}|fl_trivial_stmt" in idx]
twq = [(m["uuid"], m["partner"]) for m in meta if m["kind"] == "twin_nl" and m["split"] == "val" and f"{m['partner']}|twin_fl" in idx]
def retrieval(N, F):
    S = N @ F.T; d = np.diag(S)
    rank = (S > d[:, None]).sum(1) + 1
    same = dom[:, None] == dom[None, :]
    rank_f = (np.where(same, S, -np.inf) > d[:, None]).sum(1) + 1
    return (rank == 1).mean(), (rank <= 5).mean(), (rank_f == 1).mean()
for name, arm in ARMS:
    H = n2(np.load(f"{D}/emb_{arm}/h.npy").astype(np.float64))
    N = H[[idx[u + "|nl"] for u in uu]]; F = H[[idx[u + "|fl_gold"] for u in uu]]
    mN, mF = N.mean(0), F.mean(0)
    r1, r5, rf = retrieval(N, F); c1 = retrieval(n2(N - mN), n2(F - mF))[0]
    S = N @ F.T; off = S[~np.eye(len(uu), dtype=bool)]
    # minimal pairs: held-out query lemma, own formal view vs its twin's
    allN = H[[i for k, i in idx.items() if k.endswith("|twin_nl") or k.endswith("|nl")]].mean(0)
    allF = H[[i for k, i in idx.items() if k.endswith("|twin_fl") or k.endswith("|fl_gold")]].mean(0)
    def mp(center):
        ok = []
        for a, b in twq:
            q, fa, fb = H[idx[f"{a}|twin_nl"]], H[idx[f"{a}|twin_fl"]], H[idx[f"{b}|twin_fl"]]
            if center: q, fa, fb = n2(q - allN), n2(fa - allF), n2(fb - allF)
            ok.append(q @ fa > q @ fb)
        return np.mean(ok)
    # vacuous: each pair's gold vs its own vacuous version (paired)
    Nv = H[[idx[u + "|nl"] for u in vac]]; G = H[[idx[u + "|fl_gold"] for u in vac]]; V = H[[idx[u + "|fl_trivial_stmt"] for u in vac]]
    vr = np.mean(np.sum(Nv * G, 1) > np.sum(Nv * V, 1))
    Nc, Gc, Vc = n2(Nv - mN), n2(G - mF), n2(V - mF)
    vc = np.mean(np.sum(Nc * Gc, 1) > np.sum(Nc * Vc, 1))
    print(f"{name:16s} retrieval R@1 {r1:.2f} R@5 {r5:.2f} same-field {rf:.2f} | centered R@1 {c1:.2f} | "
          f"cosine matched {np.diag(S).mean():.2f} unmatched {off.mean():.2f} | minimal pairs {mp(False):.2f} "
          f"(centered {mp(True):.2f}, n={len(twq)}) | vacuous {vr:.2f} (centered {vc:.2f}, n={len(vac)})")
