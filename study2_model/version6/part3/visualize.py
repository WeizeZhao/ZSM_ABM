"""Plot rank networks, income profiles and the origin of the near-demand mixing effect."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import matplotlib
if "IPython" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import t

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"Results"
RED, BLUE = "#bb484d", "#2b6e9e"


def interval(wide):
    y = wide.mean(axis=0)
    half = t.ppf(.975,len(wide)-1)*wide.sem(axis=0)
    return y,y-half,y+half


def main():
    cfg = json.loads((OUT/"settings.json").read_text())
    focal = cfg["FOCAL_ADVANTAGE"]
    curves = pd.read_csv(OUT/"income_by_seed.csv.gz").query("cohort == 'validation'")
    changes = pd.read_csv(OUT/"mixing_contrasts.csv").query(
        "cohort == 'validation' and group == 'near_below' and metric == 'zsm'")
    events = pd.read_csv(OUT/"encounter_evidence_by_seed.csv.gz").query(
        "cohort == 'validation' and group == 'near_below'").copy()
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                         "pdf.fonttype":42,"legend.frameon":False})
    fig, axes = plt.subplots(2,2,figsize=(11.8,8.1),layout="constrained")
    a,b,c,d = axes.flat
    a.set_title("A   Income-rank networks",loc="left",weight="bold")
    a.set_axis_off()
    n = cfg["N"]
    angle = np.linspace(0,2*np.pi,n,endpoint=False)
    radius = .65+.35*np.random.default_rng([cfg["validation_seeds"][0],72]).random(n)
    xy = radius[:,None]*np.c_[np.cos(angle),np.sin(angle)]
    with np.load(OUT/"network_examples.npz") as net:
        for j,(rho,title) in enumerate([(0.,"Local"),(1.,"Random")]):
            s = a.inset_axes([.01+.51*j,.10,.47,.79])
            neighbors = net["networks"][np.flatnonzero(net["rho"]==rho)[0]]
            pairs = sorted({tuple(sorted((i,int(k)))) for i,row in enumerate(neighbors) for k in row})
            s.add_collection(LineCollection(xy[np.array(pairs)],colors=".45",linewidths=.35,alpha=.055 if j else .25))
            dots=s.scatter(*xy.T,c=(np.arange(n)+.5)*100/n,cmap="viridis",s=8,ec="none",zorder=3)
            s.set(xlim=(-1.1,1.1),ylim=(-1.1,1.1),aspect="equal",title=title)
            s.axis("off")
    fig.colorbar(dots,ax=a,orientation="horizontal",shrink=.62,pad=.01,fraction=.06,label="Initial income percentile")
    for strength,color in [(0.,RED),(focal,BLUE)]:
        for rho,name,style in [(0.,"Local","o-"),(1.,"Random","s--")]:
            sub=curves.loc[curves.strength.eq(strength)&curves.rho.eq(rho)]
            wide=sub.pivot(index="seed",columns="income",values="zsm")
            mean,lo,hi=interval(wide)
            b.plot(wide.columns,mean,style,color=color,ms=3.5,label=rf"{name}, $\lambda={strength:g}$")
            b.fill_between(wide.columns,lo,hi,lw=0,color=color,alpha=.10)
    b.set(xlabel="WVS income category",ylabel="Mean ZSM",xticks=range(1,11))
    b.set_title("B   Income–ZSM profiles",loc="left",weight="bold")
    b.legend(ncol=2,fontsize=9)
    palette=LinearSegmentedColormap.from_list("strength",[RED,"#926998",BLUE])
    strengths=cfg["ADVANTAGE_VALUES"]
    for strength,color in zip(strengths,palette(np.linspace(0,1,len(strengths)))):
        sub=changes.loc[changes.strength.eq(strength)].sort_values("rho")
        c.plot(sub.rho,sub.change,"o-",color=color,ms=4,label=rf"$\lambda={strength:g}$")
        c.fill_between(sub.rho,sub.lo,sub.hi,lw=0,color=color,alpha=.12)
    c.axhline(0,ls=":",color=".45",lw=.9)
    c.set(xlabel=r"Fraction of partner slots randomized ($\rho$)",ylabel="ZSM change from local network",
          xticks=cfg["RHO_VALUES"])
    c.set_title("C   Agents just below demand",loc="left",weight="bold")
    c.legend(ncol=2,fontsize=9)
    events["mutual"] = events.both_higher_partner + events.both_lower_partner
    cols = ["higher_focal_only","higher_partner_only","lower_focal_only","lower_partner_only","mutual","zsm"]
    pos = np.array([5.,4.,3.,2.,1.,-.35])
    summaries=[]
    for strength,offset,color,marker in [(0.,.12,RED,"o"),(focal,-.12,BLUE,"s")]:
        x=events.loc[events.strength.eq(strength)].set_index(["rho","seed"])[cols]
        diff=x.xs(1.)-x.xs(0.)
        np.testing.assert_allclose(diff[cols[:-1]].sum(axis=1),diff.zsm,rtol=0.,atol=1.e-10)
        mean,lo,hi=interval(diff)
        d.errorbar(mean,pos+offset,xerr=[mean-lo,hi-mean],fmt=marker,color=color,capsize=3,
                   label=rf"$\lambda={strength:g}$")
        summaries.extend(dict(strength=strength,event=col,change=mean[col],lo=lo[col],hi=hi[col]) for col in cols)
    pd.DataFrame(summaries).to_csv(OUT/"encounter_contrasts.csv",index=False)
    d.set_yticks(pos,labels=["Richer focal alone","Richer partner alone","Poorer focal alone",
                             "Poorer partner alone","Both compete","Total ZSM change"],fontsize=9)
    d.set_xlabel("Contribution to ZSM change (random − local)")
    d.set_title("D   Who initiated the contest?",loc="left",weight="bold")
    d.axvline(0,color=".5",lw=.8)
    d.axhline(.35,color=".85",lw=.8)
    d.legend(loc="lower right",fontsize=8)
    for ax in (b,c,d):
        ax.grid(axis="y",color=".92",lw=.6)
        ax.set_axisbelow(True)
    dest=ROOT/"Figures"
    dest.mkdir(exist_ok=True)
    for ext in ("png","pdf"):
        fig.savefig(dest/f"study2_3_network_version6.{ext}",dpi=240,bbox_inches="tight")
    if "IPython" in sys.modules:
        plt.show()
    else:
        plt.close(fig)


if __name__=="__main__":
    main()

