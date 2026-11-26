"""Plot the individual decision margin and fixed-stake, country-calibrated predictions."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path(__file__).resolve().parent/"Results"/"threshold_identification")
    parser.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[2])
    args=parser.parse_args()
    cfg=json.loads((args.root/"part1/Results/settings.json").read_text())
    a,b,k,eta=(cfg[x] for x in ["A","B","COST","ETA"])
    smooth=pd.read_csv(args.out/"country_curves.csv")
    hard=pd.read_csv(args.out/"discrete_need/country_curves.csv")
    absolute=pd.read_csv(args.out/"absolute_demand/country_curves.csv")
    fig,axs=plt.subplots(1,3,figsize=(12,3.7),layout="constrained")
    g=np.linspace(-.3,1.3,601)
    f=.5*(expit(eta*(a-g))+expit(eta*(-a-g)))-expit(eta*(b-g))-k
    axs[0].plot(g,f,color="#875326",lw=2)
    axs[0].fill_between(g,0,f,where=f>0,color="#cda87f",alpha=.5)
    axs[0].axhline(0,color=".5",lw=.8)
    axs[0].axvline(a,color=".5",lw=.8,ls=":")
    axs[0].set(title="A   Fair, full-stake contest",xlabel="Shortfall (demand minus resources)",ylabel="Gain from initiating competition")
    for ax,h,title in zip(axs[1:],["lower","higher"],["B   Lower redistribution","C   Higher redistribution"]):
        tbl=smooth[smooth.redistribution==h]
        base=tbl[tbl.condition=="original"]
        ax.axhline(0,color=".6",lw=.8)
        ax.plot(base.income,base.survey,"o-",color="#282828",label="Survey",ms=3)
        for df,label,color,style in [(base,"Smooth, capped","#387b85","--"),(tbl[tbl.condition=="full"],"Smooth, full stake","#975321","-"),(hard[(hard.redistribution==h)&(hard.condition=="full")],"Strict threshold, full stake","#675593","-."),(absolute[(absolute.redistribution==h)&(absolute.condition=="full")],"Absolute needs, smooth, full stake","#24734b",":")]:
            ax.plot(df.income,df.prediction,style,color=color,label=label)
            ax.fill_between(df.income.to_numpy(),df.lo.to_numpy(),df.hi.to_numpy(),color=color,alpha=.10)
        ax.set(title=title,xlabel="Income category",xticks=[1,2,4,6,8,10],ylabel="ZSM relative to category 1 (WVS points)")
    endpoints=np.array([ax.get_ylim() for ax in axs[1:]])
    for ax in axs[1:]:
        ax.set_ylim(endpoints[:,0].min(),endpoints[:,1].max())
    axs[1].legend(fontsize=8,frameon=False)
    for ax in axs:
        ax.spines[["top","right"]].set_visible(False)
    for ext in ["pdf","png"]:
        fig.savefig(args.out/f"threshold_identification.{ext}",dpi=200)
    plt.close(fig)


if __name__=="__main__":
    main()
