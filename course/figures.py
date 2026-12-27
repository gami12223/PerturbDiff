"""Rebuild data figures from unrounded results and local prediction arrays."""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from course.assets import ROOT
from course.metrics import NAMES

plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.spines.top":False,
                     "axes.spines.right":False,"axes.edgecolor":"#B3C1C8","axes.titleweight":"bold",
                     "text.color":"#123245","axes.labelcolor":"#123245","ytick.color":"#315264",
                     "xtick.color":"#315264","axes.titlepad":13})
colors = dict(zip(NAMES,["#7C8396","#375B97","#D58637","#007D70","#AE4E57"]))
labels = dict(zip(NAMES,["Default","Uniform","Unit scale","Control scale","Copy control"]))


def draw(root, output):
    output.mkdir(exist_ok=True,parents=True)
    meta = json.loads((root/"run.json").read_text())
    df = pd.read_csv(root/"scores.csv")
    wide = df.pivot(index="gene", columns="method", values="energy")
    fig, (l,r) = plt.subplots(1,2,figsize=(12,4.6),layout="constrained",gridspec_kw={"width_ratios":[1.25,1]})
    for name, val in meta["timesteps_descending"].items():
        l.plot(np.arange(1,101),val,label=labels[name],color=colors[name],lw=2.4)
    l.set(xlabel="DDIM evaluation number", ylabel="Original training index",title="A    Allocation of 100 reverse updates")
    l.legend(frameon=False,fontsize=10)
    for i,k in enumerate(NAMES):
        vals = wide[k].to_numpy()
        low,med,high = np.quantile(vals,[.25,.5,.75])
        r.plot([low, high],[i]*2,c=colors[k],lw=5,solid_capstyle="round")
        r.scatter(med,i,color="white",s=26,edgecolor=colors[k],lw=2,zorder=3)
        r.scatter(vals.mean(),i,marker="D",s=50,c=colors[k],zorder=4)
    r.set_yticks(np.arange(len(NAMES)),[labels[n] for n in NAMES])
    r.invert_yaxis()
    r.margins(y=.16)
    r.set(xlabel="Energy distance (lower is better)",title=f"B    HepG2, {len(wide)} perturbations")
    r.grid(axis="x",alpha=.24)
    fig.savefig(output/"schedules.png",dpi=185)
    plt.close(fig)

    diff = (wide.control-wide.uniform).sort_values()
    cases = diff.iloc[[0,len(diff)//2,-1]]
    print(cases)
    cases.rename("difference").to_csv(root/"cases.csv")
    truth = dict(np.load(ROOT/"test.npz"))
    ctl = np.load(ROOT/"ctrl.npz")["x"].mean(axis=0)
    folder = ROOT/"predictions"/("test-"+str(meta["seed"]))
    pred = {k:np.load(folder/(k+".npy"), mmap_mode="r") for k in ["uniform","control"]}
    fig, axs = plt.subplots(2,3,figsize=(12.2,6.1),layout="constrained")
    for j, (g,delta) in enumerate(cases.items()):
        take = truth["gene"]==g
        y = truth["x"][take]
        use = np.argsort(-np.abs(y.mean(0)-ctl))[:24]
        groups = {"Observed":y, **{labels[k]:v[take] for k,v in pred.items()}}
        for (tag,x),color in zip(groups.items(),["#0E2937",colors["uniform"],colors["control"]]):
            axs[0,j].plot(np.arange(1,25),10*(x.mean(0)-ctl)[use],lw=1.4,marker=".",label=tag,c=color)
            norm = np.sort(np.linalg.norm(10*(x-ctl),axis=1))
            axs[1,j].step(norm,np.arange(1,len(x)+1)/len(x),where="post",c=color,label=tag,lw=2)
        axs[0,j].axhline(0,color="#ABB9BF",lw=.8,ls="--")
        axs[0,j].set_title(f"{g}    n={len(y)}    ED gap {delta:+.4f}",fontsize=12)
        axs[0,j].set_xlabel("Observed absolute change rank")
        axs[1,j].set_xlabel("Distance to control centroid")
        axs[1,j].set_ylim(0,1.03)
    axs[0,0].set_ylabel("Change in log expression")
    axs[1,0].set_ylabel("Empirical CDF")
    axs[1,2].legend(frameon=False,fontsize=9,loc="lower right")
    fig.savefig(output/"examples.png",dpi=185)
    plt.close(fig)

    fig, (ax,bx) = plt.subplots(1,2,figsize=(11.5,4.4),layout="constrained")
    for name in ["upstream","uniform","unit","copy"]:
        x = (wide.control-wide[name]).sort_values().to_numpy()
        ax.step(x,np.arange(1,len(x)+1)/len(x),color=colors[name],label=labels[name],lw=2)
    ax.axvline(0,ls="--",lw=1,c="#4F5B69")
    ax.set(xlabel="Control scale minus comparator (ED)",ylabel="Cumulative fraction",title="A    Paired differences")
    ax.legend(frameon=False,fontsize=9)
    bx.scatter(wide.uniform,wide.control,s=14,alpha=.5,c=colors["control"],edgecolors="none")
    bounds = [min(wide.uniform.min(),wide.control.min()),max(wide.uniform.max(),wide.control.max())]
    bx.plot(bounds,bounds,c="#415265",ls="--",lw=1)
    bx.set(xlabel="Uniform ED",ylabel="Control scale ED",title="B    Equal compute, paired perturbations")
    fig.savefig(output/"paired.png",dpi=185)
    plt.close(fig)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path("runs/test"))
    p.add_argument("--out",type=Path,default=Path("runs/figures"))
    a=p.parse_args()
    draw(a.root,a.out)
