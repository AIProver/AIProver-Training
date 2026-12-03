"""Clean pair map for the paper, with the RL checkpoint added: base vs SAM vs SAM+RL (the RLSF run from SAM), 150 held-out pairs, informal (circle) joined to its formal
(triangle) view, coloured by domain. PCA of the joint cloud per panel. No titles, no numbers; the caption
carries them."""
import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from matplotlib.lines import Line2D
from latent_viz import l2n, pca, DOM_COLOR, DOM_LABEL
D = "latent_small"; OUT = "figs"

def load(arm, space):
    meta = [json.loads(l) for l in open(f"{D}/emb_{arm}/meta.jsonl")]
    return l2n(np.load(f"{D}/emb_{arm}/{space}.npy").astype(np.float32)), meta

arms = {"base": load("base", "h"), "both_l0": load("both_l0", "h"), "both_l1": load("both_l1", "h"), "rl": load("rl", "h")}
meta = arms["both_l1"][1]; idx = {m["id"]: i for i, m in enumerate(meta)}
uuids = sorted({m["uuid"] for m in meta if m["kind"] == "fl_gold"}); dom = {m["uuid"]: m["domain"] for m in meta}
nl_i = np.array([idx[f"{u}|nl"] for u in uuids]); fl_i = np.array([idx[f"{u}|fl_gold"] for u in uuids])

fig = plt.figure(figsize=(20.0, 5.0))
for k, (arm, tag) in enumerate([("base", "Leanstral (base)"), ("both_l0", "SFT (λ=0)"), ("both_l1", "SAM (λ=1)"), ("rl", "SAM + RLSF")]):
    Z, _ = arms[arm]
    P, _ = pca(np.concatenate([Z[nl_i], Z[fl_i]]), 3)
    Pn, Pf = P[:len(uuids)], P[len(uuids):]
    ax = fig.add_subplot(1, 4, k + 1, projection="3d")
    ax.add_collection3d(Line3DCollection([[Pn[i], Pf[i]] for i in range(len(uuids))],
                        colors=[DOM_COLOR[dom[u]] for u in uuids], linewidths=0.7, alpha=0.5))
    for d in DOM_COLOR:
        sel = np.array([dom[u] == d for u in uuids])
        ax.scatter(Pn[sel, 0], Pn[sel, 1], Pn[sel, 2], s=16, c=DOM_COLOR[d], marker="o", depthshade=False, edgecolors="none")
        ax.scatter(Pf[sel, 0], Pf[sel, 1], Pf[sel, 2], s=24, c=DOM_COLOR[d], marker="^", depthshade=False, edgecolors="none")
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.pane.set_facecolor((1, 1, 1, 0)); a.pane.set_edgecolor("#dddddd")
        a._axinfo["grid"]["color"] = "#e9e9e9"; a._axinfo["grid"]["linewidth"] = 0.6
    ax.view_init(elev=22, azim=-55)
    ax.text2D(0.03, 0.95, tag, transform=ax.transAxes, fontsize=11, fontweight="bold")
handles = [Line2D([], [], color=DOM_COLOR[d], marker="o", lw=0, markersize=6, label=DOM_LABEL[d]) for d in DOM_COLOR]
handles += [Line2D([], [], color="#444", marker="o", lw=0, markersize=6, label="informal view"),
            Line2D([], [], color="#444", marker="^", lw=0, markersize=7, label="formal view"),
            Line2D([], [], color="#444", lw=1, label="matched pair")]
fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=10, frameon=False, bbox_to_anchor=(0.5, 0.0))
fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.08, wspace=0.0)
fig.savefig(f"{OUT}/latent_pairmap_raw4.pdf"); fig.savefig(f"{OUT}/latent_pairmap_raw4.png", dpi=170); print("saved")
