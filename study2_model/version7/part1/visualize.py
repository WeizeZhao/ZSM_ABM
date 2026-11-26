"""Reference utility and income profiles for the reference parameter checks."""
from pathlib import Path
import json
import matplotlib
import sys
if "IPython" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from scipy.special import expit

HERE = Path(__file__).resolve().parent
COLORS = ["#bf494c","#d4867c","#646b76","#74a7c8","#266b9e"]


def main():
    cfg = json.loads((HERE/"Results/settings.json").read_text())
    profiles = pd.read_csv(HERE/"Results/validation_curves.csv")
    resources = np.linspace(0.,3.,600)
    fig,ax = plt.subplots(2,2,figsize=(10.2,7.1),sharey="row",layout="constrained")
    for j,(name,other,base) in enumerate([("nu","eta",cfg["ETA"]),("eta","nu",cfg["NU"])]):
        symbol,other_symbol = ("ν","η") if name=="nu" else ("η","ν")
        levels=cfg[name.upper()+"_VALUES"]
        palette=LinearSegmentedColormap.from_list("levels",COLORS)(np.linspace(0,1,len(levels)))
        for val,color in zip(levels,palette):
            eta,nu = (base,val) if name=="nu" else (val,base)
            demand = nu ** (1. + 11. / (1. + (1. / .2)**6))
            ax[0,j].plot(resources,expit(eta*(resources-demand)),lw=2,color=color,
                         label=f"{symbol} = {val:g}")
            sub = profiles[profiles[name].eq(val)&profiles[other].eq(base)].sort_values("income")
            ax[1,j].plot(sub.income,sub.zsm,"o-",color=color,ms=3.5,lw=1.8)
            ax[1,j].fill_between(sub.income,sub.zsm_lo,sub.zsm_hi,color=color,lw=0,alpha=.11)
        ax[0,j].legend(frameon=False,ncol=2,fontsize=8,title=f"{other_symbol} = {base:g}")
        ax[0,j].set_xlabel("Resources available after the encounter")
        ax[1,j].set(xlabel="Initial WVS income category",xticks=range(1,11))
    for a,title in zip(ax.flat,["A   Demand and resource utility","B   Curvature and resource utility",
                                "C   Demand and the income–ZSM profile","D   Curvature and the income–ZSM profile"]):
        a.set_title(title,loc="left",fontweight="bold",fontsize=12)
        a.spines[["top","right"]].set_visible(False)
        a.grid(axis="y",color=".93")
        a.set_axisbelow(True)
    ax[0,0].set(ylabel="Subjective utility",ylim=(-.025,1.025))
    ax[1,0].set_ylabel(f"Mean ZSM ({int(profiles.seeds.iloc[0])} replications)")
    ax[1,0].set_ylim(bottom=-.025)
    dest = HERE/"Figures"
    dest.mkdir(exist_ok=True)
    for ext in ("png","pdf"):
        fig.savefig(dest/f"parameter_checks.{ext}",dpi=240)
    if "IPython" in sys.modules:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()
