"""Display income-category density and country-specific sparse-cell coverage."""

# %% Parameters
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
DPI=260
sys.dont_write_bytecode=True
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def main():
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,
                         "axes.spines.right":False,"pdf.fonttype":42})
    r=ROOT/"Results"
    output=ROOT/"Figures";output.mkdir(exist_ok=True)
    reference=pd.read_csv(r/"income_reference_distribution.csv")
    coverage=pd.read_csv(r/"support_summary.csv")
    fig,axes=plt.subplots(1,2,figsize=(10,3.6),layout="constrained")
    ax=axes[0]
    ax.bar(reference.income,reference.reference_weight,color="#527CAD",width=.72)
    ax.set_title("A  Income-category distribution",loc="left",weight="bold")
    ax.set_ylabel("Mean country survey-weighted share")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax=axes[1]
    for cohort,label,color,marker in [("All eligible","All eligible (58)","#555B61","o"),
                                      ("gini_disp","Gini sample (52)","#527CAD","s"),
                                      ("abs_red","Redistribution sample (33)","#C54B4B","^")]:
        q=coverage.loc[coverage.cohort.eq(cohort)]
        ax.plot(q.income,q.countries_n_below_10/q.countries,color=color,marker=marker,lw=1.4,ms=4,label=label)
    ax.set_title("B  Countries with fewer than 10 respondents",loc="left",weight="bold")
    ax.set_ylabel("Share of countries")
    ax.yaxis.set_major_formatter(PercentFormatter(1));ax.set_ylim(-.015,.71)
    ax.legend(frameon=False,fontsize=8)
    for ax in axes:
        ax.set_xticks(range(1,11));ax.set_xlabel("Reported income category")
    for suffix in ["png","pdf"]:
        fig.savefig(output/f"income_support.{suffix}",dpi=DPI,bbox_inches="tight",facecolor="white")
    plt.close(fig)
    print("Saved income-support diagnostic:",output)


if __name__=="__main__":
    main()
