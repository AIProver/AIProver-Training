"""The word-analogy picture for theorems: four lemmas {mul_comm, add_comm, mul_assoc, add_assoc}, each in
English (NL view) and in Lean (FL view). Axes are the three relations, estimated from the data and
orthogonalised: x = multiplicative -> additive (mean of the four add-mul differences), y = commutative ->
associative (mean of the four assoc-comm differences), z = English -> Lean (mean of the four FL-NL
differences). Points are the raw unit vectors projected on those axes, centred on the mean of the eight."""
import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa
from latent_viz import l2n
D="latent_famous"; OUT="figs"
meta=[json.loads(l) for l in open(f"{D}/emb_both_l1/meta.jsonl")]; idx={m["id"]:i for i,m in enumerate(meta)}
Z=l2n(np.load(f"{D}/emb_both_l1/z.npy")); tw=json.load(open(f"{D}/twins.json"))["mul_add"]
byname={n:p for p,q,n,m in tw}; byname.update({m:q for p,q,n,m in tw})
def v(name,kind): return Z[idx[f"{byname[name]}|twin_{kind}"]]
L={"mul_comm":"mul_comm_equiv","add_comm":"add_comm_equiv","mul_assoc":"mul_assoc_equiv","add_assoc":"add_assoc_equiv"}
E={(k,kind):v(n,kind) for k,n in L.items() for kind in ("nl","fl")}
# relation directions from the data
d_op=np.mean([E[("add_comm",k)]-E[("mul_comm",k)] for k in ("nl","fl")]+[E[("add_assoc",k)]-E[("mul_assoc",k)] for k in ("nl","fl")],axis=0)
d_pr=np.mean([E[("mul_assoc",k)]-E[("mul_comm",k)] for k in ("nl","fl")]+[E[("add_assoc",k)]-E[("add_comm",k)] for k in ("nl","fl")],axis=0)
d_md=np.mean([E[(t,"fl")]-E[(t,"nl")] for t in L],axis=0)
def cos(a,b): return float(l2n(a)@l2n(b))
print("parallelism (cosine of the two edges that should be parallel):")
for k in ("nl","fl"):
    print(f"  {k}: mul->add on comm vs on assoc {cos(E[('add_comm',k)]-E[('mul_comm',k)], E[('add_assoc',k)]-E[('mul_assoc',k)]):.2f}; "
          f"comm->assoc on mul vs on add {cos(E[('mul_assoc',k)]-E[('mul_comm',k)], E[('add_assoc',k)]-E[('add_comm',k)]):.2f}")
print(f"  mul->add in English vs in Lean {cos(E[('add_comm','nl')]-E[('mul_comm','nl')], E[('add_comm','fl')]-E[('mul_comm','fl')]):.2f}; "
      f"comm->assoc in English vs in Lean {cos(E[('mul_assoc','nl')]-E[('mul_comm','nl')], E[('mul_assoc','fl')]-E[('mul_comm','fl')]):.2f}")
print(f"  |English->Lean gap| relative to |mul->add|: {np.linalg.norm(d_md)/np.linalg.norm(d_op):.2f}; matched-pair cosines: " + ", ".join(f"{t} {cos(E[(t,'nl')],E[(t,'fl')]):.2f}" for t in L))
# orthonormal axes
u1=l2n(d_op); u2=d_pr-(d_pr@u1)*u1; u2=l2n(u2); u3=d_md-(d_md@u1)*u1-(d_md@u2)*u2; u3=l2n(u3)
B=np.stack([u1,u2,u3]); mu=np.mean(list(E.values()),axis=0)
P={k:B@(x-mu) for k,x in E.items()}
plt.rcParams.update({"font.family":"serif","font.serif":["DejaVu Serif"],"mathtext.fontset":"dejavuserif"})
fig=plt.figure(figsize=(3.3,2.9)); ax=fig.add_subplot(111,projection="3d",computed_zorder=False)
col={"nl":"#c96b00","fl":"#315A93"}
def seg(a,b,c,lw=1.6,ls="-",alpha=1.0):
    ax.plot([a[0],b[0]],[a[1],b[1]],[a[2],b[2]],color=c,lw=lw,linestyle=ls,alpha=alpha)
for t in L: seg(P[(t,"nl")],P[(t,"fl")],"#9a9a9a",0.8,":",1.0)
for k in ("nl","fl"):
    c=col[k]
    seg(P[("mul_comm",k)],P[("add_comm",k)],c); seg(P[("mul_assoc",k)],P[("add_assoc",k)],c)
    seg(P[("mul_comm",k)],P[("mul_assoc",k)],c,1.1,"--"); seg(P[("add_comm",k)],P[("add_assoc",k)],c,1.1,"--")
    for t in L: ax.scatter(*P[(t,k)],s=26,c=c,marker="s" if k=="nl" else "o",depthshade=False,edgecolors="white",linewidths=0.4)
# one label per theorem, at its Lean point, nudged away from the edges
rng=np.ptp(np.array(list(P.values())),axis=0)
off={"mul_comm":(0.0,0.0,0.10),"add_comm":(0.0,0.0,0.10),"mul_assoc":(0.0,0.0,0.10),"add_assoc":(0.0,0.0,0.10)}
off={k:tuple(np.array(v)*rng) for k,v in off.items()}
for t in L:
    p=P[(t,"fl")]+np.array(off[t]); ax.text(*p,t.replace("_","\\_") if False else t,fontsize=6.5,color="#222222",family="monospace",ha="center")
ax.set_xlabel("mul $\\to$ add",labelpad=-12,fontsize=7); ax.set_ylabel("comm $\\to$ assoc",labelpad=-12,fontsize=7); ax.set_zlabel("English $\\to$ Lean",labelpad=-12,fontsize=7)
ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
lo=np.array(list(P.values())).min(0); hi=np.array(list(P.values())).max(0); pad=(hi-lo)*0.12
ax.set_xlim(lo[0]-pad[0],hi[0]+pad[0]); ax.set_ylim(lo[1]-pad[1],hi[1]+pad[1]); ax.set_zlim(lo[2]-pad[2],hi[2]+pad[2]*2.5)
ax.view_init(elev=22,azim=-58); ax.set_box_aspect((1,1,0.8),zoom=1.12)
for a in (ax.xaxis,ax.yaxis,ax.zaxis):
    a.pane.set_facecolor((1,1,1,0)); a.pane.set_edgecolor("#e3e3e3"); a._axinfo["grid"]["color"]="#eeeeee"; a._axinfo["grid"]["linewidth"]=0.5
    a.line.set_color("#bbbbbb"); a.line.set_linewidth(0.6)
ax.tick_params(length=0)
fig.subplots_adjust(0,0,1,1)
fig.savefig(f"{OUT}/latent_analogy_plot.pdf",bbox_inches="tight",pad_inches=0.01); fig.savefig(f"{OUT}/latent_analogy_plot.png",dpi=250,bbox_inches="tight",pad_inches=0.01); print("saved")
