"""Plot all six WVS7 outcome checks using the main Study 1 country method."""

# %% Parameters
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "Results"
FIGURES = ROOT / "Figures"
DPI = 280
LABEL_LARGEST_COUNTRIES = 8

sys.dont_write_bytecode = True
import json
from textwrap import fill
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

BLUE = "#527CAD"
RED = "#C54B4B"
BANDS = ["Income 1-10", "Income 1-5", "Income 6-10"]
OUTCOMES = {
    "Q128": ("Immigration increases unemployment", 100.),
    "Q34": ("Native-worker job priority", 1.),
    "Q33": ("Male-worker job priority", 1.),
    "Q122": ("Rejecting immigrants' job contribution", 100.),
    "Q109": ("Competition viewed as harmful", 1.),
    "Q57": ("Interpersonal caution", 100.),
}


def save(fig, stem):
    for extension in ["png", "pdf"]:
        fig.savefig(FIGURES / f"{stem}.{extension}", dpi=DPI, facecolor="white")
    plt.close(fig)


def label_countries(ax, data):
    """Use short labels for the largest country samples, with simple collision avoidance."""
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    area = ax.get_window_extent(renderer)
    placed = [text.get_window_extent(renderer).expanded(1.1, 1.15) for text in ax.texts]
    for row in data.nlargest(LABEL_LARGEST_COUNTRIES, "n").itertuples():
        best = None
        for dx, dy in [(4,4),(4,-4),(-4,4),(-4,-4),(5,13),(-5,13),(5,-13),(-5,-13),(14,4),(-14,4),(5,23),(-5,-23)]:
            text = ax.annotate(row.country, (row.x,row.y), xytext=(dx,dy), textcoords="offset points",
                               ha="left" if dx>0 else "right", va="bottom" if dy>0 else "top", fontsize=7)
            box = text.get_window_extent(renderer).expanded(1.1,1.15)
            outside = box.x0<area.x0 or box.x1>area.x1 or box.y0<area.y0 or box.y1>area.y1
            score = 1000*outside + 100*sum(box.overlaps(old) for old in placed) + dx*dx/100 + dy*dy/100
            text.remove()
            if best is None or score<best[0]:
                best=(score,dx,dy,box)
        _,dx,dy,box=best
        ax.annotate(row.country,(row.x,row.y),xytext=(dx,dy),textcoords="offset points",
                    ha="left" if dx>0 else "right",va="bottom" if dy>0 else "top",fontsize=7,
                    arrowprops=dict(arrowstyle="-",color=".55",lw=.4,shrinkA=1,shrinkB=4)
                    if max(abs(dx),abs(dy))>=13 else None)
        placed.append(box)


def country_scatter(points, curves):
    for outcome,(title,scale) in OUTCOMES.items():
        fig,axes=plt.subplots(2,3,figsize=(12.7,7.1))
        labels=[]
        for row,variable in enumerate(["gini_disp","abs_red"]):
            for column,band in enumerate(BANDS):
                ax=axes[row,column]
                q=points.loc[points.outcome.eq(outcome)&points.variable.eq(variable)&points.band.eq(band)].copy()
                q["y"]*=scale
                line=curves.loc[curves.outcome.eq(outcome)&curves.variable.eq(variable)&curves.band.eq(band)]
                ax.scatter(q.x,q.y,s=18+50*np.sqrt(q.n/q.n.max()),color=BLUE,edgecolor="white",linewidth=.5,alpha=.8)
                ax.plot(line.x,line.estimate*scale,color=RED,lw=1.6)
                ax.fill_between(line.x,line.lo*scale,line.hi*scale,color=RED,alpha=.15)
                ax.axhline(0,color=".55",ls="--",lw=.7)
                ax.set_title(f"{'ABCDEF'[row*3+column]}  {band}",loc="left",weight="bold")
                ax.set_xlabel("Disposable-income Gini" if variable=="gini_disp" else "Absolute redistribution (Gini points)")
                ax.set_ylabel("Adjusted income slope" + (" (pp)" if scale==100 else " (scale points)"))
                ax.text(.98,.97,f"K = {len(q)}",transform=ax.transAxes,ha="right",va="top",fontsize=8)
                ax.margins(x=.09,y=.12)
                labels.append((ax,q))
        fig.suptitle(f"{outcome}: {title}",y=.99,fontsize=13,weight="bold")
        fig.tight_layout(rect=(0,0,1,.96),h_pad=1.8)
        for ax,q in labels:label_countries(ax,q)
        save(fig,f"{outcome}_country_gradients")


def effect_summary(meta):
    fig,axes=plt.subplots(2,3,figsize=(12.6,6.8))
    for index,(outcome,(title,scale)) in enumerate(OUTCOMES.items()):
        ax=axes.flat[index]
        sample=meta.loc[meta.outcome.eq(outcome)]
        for variable,color,marker,offset in [("gini_disp",BLUE,"o",-.11),("abs_red",RED,"s",.11)]:
            q=sample.loc[sample.variable.eq(variable)].set_index("band").loc[BANDS]
            b=q.estimate.to_numpy()*scale
            errors=np.stack([b-q.lo.to_numpy()*scale,q.hi.to_numpy()*scale-b])
            ax.errorbar(b,np.arange(3)+offset,xerr=errors,fmt=marker,color=color,ms=4.5,capsize=2.5,elinewidth=1)
        bound=max(abs(sample.lo.min()),abs(sample.hi.max()))*scale*1.1
        ax.set_xlim(-bound,bound)
        ax.set(yticks=range(3),yticklabels=["Income 1–10","Income 1–5","Income 6–10"],ylim=(2.5,-.5))
        ax.axvline(0,color=".5",ls=":",lw=.8)
        ax.set_title(f"{'ABCDEF'[index]}  {outcome}",loc="left",weight="bold")
        ax.text(.03,.96,fill(title,32),transform=ax.transAxes,va="top",fontsize=8)
        ax.set_xlabel("Slope change per 5 Gini points\n"+("(percentage points)" if scale==100 else "(scale points)"))
    handles=[Line2D([],[],marker="o",color=BLUE,ls="none",label="Disposable-income Gini"),
             Line2D([],[],marker="s",color=RED,ls="none",label="Absolute redistribution")]
    fig.legend(handles=handles,loc="lower center",ncol=2,frameon=False,fontsize=9)
    fig.tight_layout(rect=(0,.06,1,1),h_pad=2,w_pad=1.6)
    save(fig,"moderation_summary")


def main():
    FIGURES.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"pdf.fonttype":42,
                         "axes.spines.top":False,"axes.spines.right":False})
    meta=pd.read_csv(RESULTS/"country_meta_regressions.csv")
    points=pd.read_csv(RESULTS/"country_meta_points.csv")
    curves=pd.read_csv(RESULTS/"country_meta_curves.csv")
    country_scatter(points,curves)
    effect_summary(meta)
    (RESULTS/"figure_design.json").write_text(json.dumps(dict(
        outcomes=list(OUTCOMES),bands=BANDS,primary_estimator="Country-gradient REML",
        confidence_intervals="95% modified Knapp-Hartung for fitted mean",
        points="Country gradients adjusted for all fitted macro covariates at their centering values",
        marker_size="Respondent sample size; not regression weight",
        binary_outcome_display="Multiply slope and moderation coefficients by 100 to show percentage points"),indent=2),encoding="utf-8")
    print('Saved all six country-gradient plots and moderation summary:',FIGURES,flush=True)


if __name__=="__main__":
    main()
