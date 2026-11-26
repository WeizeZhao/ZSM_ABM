"""Figures for EVS income-gradient moderation by inequality and redistribution."""

# %% Parameters
from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parent
DPI = 260
LABEL_LARGEST_COUNTRIES = 10
COLORS = {"Income 1-10":"#353535", "Income 1-5":"#C54B4B", "Income 6-10":"#527CAD"}

sys.dont_write_bytecode = True
if hasattr(sys.stdout,"reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import Bbox

RESULTS = ROOT / "Results"
FIGURES = ROOT / "Figures"
LABELS = {"E039":"Competition viewed as harmful", "C002_01":"Native-worker job priority",
          "A165":"Interpersonal distrust"}
VARIABLES = {"gini_disp":"Disposable-income Gini", "abs_red":"Redistribution (Gini points)"}
BANDS = list(COLORS)


def style():
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":9.5,
                         "axes.spines.top":False, "axes.spines.right":False,
                         "pdf.fonttype":42, "svg.fonttype":"none"})


def save(fig,name):
    for suffix in ["png","pdf"]:
        fig.savefig(FIGURES/f"{name}.{suffix}",dpi=DPI,facecolor="white",bbox_inches="tight")
    plt.close(fig)


def label_countries(ax,data):
    """Place labels near large samples while limiting text collisions."""
    ax.figure.canvas.draw()
    renderer=ax.figure.canvas.get_renderer()
    area=ax.get_window_extent(renderer)
    xy=ax.transData.transform(data[["x","y"]].to_numpy(float))
    points=[Bbox.from_bounds(x-4,y-4,8,8) for x,y in xy]
    occupied=[]
    offsets=[(4,5),(4,-5),(-4,5),(-4,-5),(5,13),(5,-13),(-5,13),(-5,-13),
             (15,4),(15,-4),(-15,4),(-15,-4),(5,23),(-5,23),(5,-23),(-5,-23)]
    for r in data.nlargest(LABEL_LARGEST_COUNTRIES,"n").itertuples():
        candidates=[]
        for dx,dy in offsets:
            text=ax.annotate(r.country,(r.x,r.y),xytext=(dx,dy),textcoords="offset points",
                             fontsize=6.4,ha="left" if dx>0 else "right",
                             va="bottom" if dy>0 else "top")
            box=text.get_window_extent(renderer).expanded(1.1,1.1)
            outside=box.x0<area.x0 or box.x1>area.x1 or box.y0<area.y0 or box.y1>area.y1
            cost=10000*outside+1000*sum(box.overlaps(b) for b in occupied)
            cost+=10*sum(box.overlaps(b) for b in points)+.01*(dx*dx+dy*dy)
            candidates.append((cost,dx,dy,box))
            text.remove()
        _,dx,dy,box=min(candidates,key=lambda x:x[0])
        ax.annotate(r.country,(r.x,r.y),xytext=(dx,dy),textcoords="offset points",
                    fontsize=6.4,ha="left" if dx>0 else "right",va="bottom" if dy>0 else "top",
                    arrowprops={"arrowstyle":"-","color":"#8A9096","lw":.4} if max(abs(dx),abs(dy))>10 else None)
        occupied.append(box)


def coefficient_overview(summary):
    fig,axes=plt.subplots(3,2,figsize=(10.2,8.5),layout="constrained")
    for row,(outcome,label) in enumerate(LABELS.items()):
        for col,(variable,title) in enumerate(VARIABLES.items()):
            ax=axes[row,col]
            q=summary.loc[summary.outcome.eq(outcome)&summary.variable.eq(variable)].set_index("band").loc[BANDS]
            for index,(band,r) in enumerate(q.iterrows()):
                y=2-index
                ax.errorbar(r.estimate,y,xerr=[[r.estimate-r.lo],[r.hi-r.estimate]],
                            fmt="o",color=COLORS[band],capsize=3,markersize=5)
                ax.annotate(f"p={r.p:.3f}",(r.estimate,y),xytext=(0,9),textcoords="offset points",
                            ha="center",fontsize=8,color=COLORS[band])
            extent=max(abs(q.lo).max(),abs(q.hi).max())*1.18
            ax.set_xlim(-extent,extent)
            ax.axvline(0,color="#92989E",lw=.8,ls="--")
            ax.set_yticks([2,1,0],BANDS)
            ax.set_ylim(-.5,2.65)
            ax.set_title(f"{'ABCDEF'[2*row+col]}  {label}\n{title}",loc="left",weight="bold",fontsize=9.4)
            ax.set_xlabel("Income-gradient change per 5 Gini points")
            ax.text(.98,.02,f"K = {int(q.countries.iloc[0])}",transform=ax.transAxes,
                    ha="right",fontsize=8,color="#555B61")
            ax.xaxis.set_major_locator(MaxNLocator(5))
    save(fig,"evs_distributional_moderation")


def country_panels(points,curves,outcome):
    fig,axes=plt.subplots(2,3,figsize=(12,7),layout="constrained")
    label_sets=[]
    for row,(variable,title) in enumerate(VARIABLES.items()):
        for col,band in enumerate(BANDS):
            ax=axes[row,col]
            q=points.loc[points.outcome.eq(outcome)&points.variable.eq(variable)&points.band.eq(band)]
            p=curves.loc[curves.outcome.eq(outcome)&curves.variable.eq(variable)&curves.band.eq(band)]
            size=18+50*np.sqrt(q.n/q.n.max())
            ax.scatter(q.x,q.y,s=size,color="#527CAD",edgecolor="white",lw=.5,alpha=.8)
            ax.plot(p.x,p.estimate,color="#C54B4B",lw=1.7)
            ax.fill_between(p.x,p.lo,p.hi,color="#C54B4B",alpha=.15)
            ax.axhline(0,color="#92989E",lw=.7,ls="--")
            label_sets.append((ax,q))
            ax.set_title(f"{'ABCDEF'[3*row+col]}  {band} (K={len(q)})",loc="left",weight="bold")
            ax.set_xlabel(title)
            ax.set_ylabel("GDP-adjusted income gradient")
            ax.margins(x=.11,y=.13)
            ax.xaxis.set_major_locator(MaxNLocator(5))
    fig.suptitle(LABELS[outcome],fontsize=12,weight="bold")
    for ax,data in label_sets:
        label_countries(ax,data)
    save(fig,f"evs_country_gradients_{outcome}")


def conditional_curves():
    path=RESULTS/"pooled_conditional_curves.csv"
    if not path.exists():
        return
    a=pd.read_csv(path)
    fig,axes=plt.subplots(3,2,figsize=(10.2,9),layout="constrained")
    for row,(outcome,label) in enumerate(LABELS.items()):
        for col,(variable,title) in enumerate(VARIABLES.items()):
            ax=axes[row,col]
            for condition,color,ls in [("-1 SD","#C54B4B","-"),("+1 SD","#527CAD","--")]:
                q=a.loc[a.outcome.eq(outcome)&a.variable.eq(variable)&a.condition.eq(condition)]
                ax.plot(q.income,q.estimate,color=color,ls=ls,lw=1.8,label=condition)
                ax.fill_between(q.income,q.lo,q.hi,color=color,alpha=.13)
            ax.set_title(f"{'ABCDEF'[2*row+col]}  {label}\n{title}",loc="left",weight="bold",fontsize=9.4)
            ax.axhline(0,color="#92989E",lw=.7)
            ax.set_xlabel("Household income decile")
            ax.set_ylabel("Predicted change relative to decile 1")
            ax.set_xticks(range(1,11))
            ax.legend(frameon=False,fontsize=8)
    save(fig,"evs_pooled_conditional_curves")


def main():
    FIGURES.mkdir(exist_ok=True)
    style()
    summary=pd.read_csv(RESULTS/"country_meta_regressions.csv")
    points=pd.read_csv(RESULTS/"country_meta_points.csv")
    curves=pd.read_csv(RESULTS/"country_meta_curves.csv")
    coefficient_overview(summary)
    for outcome in LABELS:
        country_panels(points,curves,outcome)
    conditional_curves()
    print("Saved five figures in PNG and PDF:",FIGURES)


if __name__=="__main__":
    main()
