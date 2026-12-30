"""Elastic and viscoelastic discs in the four-cell Taylor-Green vortex (iim_tg_cases.py, N = 128):
interfaces at five times, stored elastic energy and Taylor deformation for tau = inf, 1 and 1/4.
Usage: python scripts/figures/sls_figures.py <outdir>     writes <outdir>/sharp_ve_snapshots.png
"""
import os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repository root
sys.path[:0] = [ROOT, os.path.join(ROOT, "benchmarks")]
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.gridspec as gs
from _plotstyle import apply
from iim_tg_cases import cached

apply()
neo, h1, h2 = cached("neo", 128), cached("sls", 128, 1.0, "gform"), cached("sls", 128, 0.25, "gform")
runs = [(r"elastic ($\tau\to\infty$)", neo, "k", "-", 1.8), (r"$\tau=1$", h1, "blue", "--", 1.6), (r"$\tau=0.25$", h2, "red", "-.", 1.6)]
ts=sorted(neo[1]); N=neo[1][ts[0]]["phi"].shape[0]; xc=(np.arange(N)+.5)/N; lv=np.linspace(.32,.68,10)
fig=plt.figure(figsize=(12,6.4)); G=gs.GridSpec(2,1,height_ratios=[1,1.15],hspace=.16)
top=G[0].subgridspec(1,len(ts),wspace=.06); bot=G[1].subgridspec(1,2,wspace=.2)
for c,t in enumerate(ts):
    ax=fig.add_subplot(top[c]); s0=h2[1][t]; ins=s0["phi"]<=0
    ax.contourf(xc,xc,s0["phi"],levels=[-10,0.],colors=["#f2c0c0"],alpha=.45)
    for q in ("X1","X2"): ax.contour(xc,xc,np.where(ins,s0[q],np.nan),levels=lv,colors="0.35",linewidths=.5,linestyles="--")
    for lab,(h_,sn),col,ls,lw in runs: ax.contour(xc,xc,sn[t]["phi"],levels=[0.],colors=col,linestyles=ls,linewidths=lw)
    ax.set_xlim(.12,.88); ax.set_ylim(.12,.88); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(rf"$t={t:g}$",fontsize=12)
for k,(col_,yl,tt) in enumerate(((2,"stored elastic energy","(a) stored elastic energy"),(4,r"Taylor deformation $D$","(b) Taylor deformation"))):
    ax=fig.add_subplot(bot[k])
    for lab,(h_,sn),col,ls,lw in runs: ax.plot(h_[:,0],h_[:,col_],ls,color=col,lw=lw,label=lab)
    for t in ts: ax.axvline(t,color="0.8",lw=.8,zorder=0)
    ax.set_xlabel("time $t$"); ax.set_ylabel(yl); ax.set_title(tt,fontsize=12); ax.set_xlim(0,2); ax.set_ylim(bottom=0)
    if k==0: ax.legend(fontsize=11)
fig.savefig(os.path.join(sys.argv[1], "sharp_ve_snapshots.png"), dpi=200, bbox_inches="tight")
