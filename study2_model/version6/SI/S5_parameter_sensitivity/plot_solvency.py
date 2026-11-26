"""Render the S5.3 solvency table and income profiles from the paired runs."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import t

d = Path(__file__).resolve().parent/"Results"/"solvency_and_curvature"
raw = pd.read_csv(d/"profiles_by_seed.csv.gz")
gaps = pd.read_csv(d/"contrasts.csv").query(
    "utility=='threshold' and odds=='fair' and metric=='middle_minus_1'"
).set_index(["cohort","cap"])
parts = [r"\begin{tabular}{@{}lrr@{}}", r"\toprule",
         r"Stake ceiling & Reference populations & Replication populations \\",
         r"\midrule"]
for cap, label in [("pair","Original balances"), ("half_shift","Half shift"),
                   ("full","Full affordability")]:
    vals = [gaps.loc[(stage,cap)] for stage in ("reference","validation")]
    parts.append(label+" & "+" & ".join(
        f"{v.estimate:.3f} [{v.lo:.3f}, {v.hi:.3f}]" for v in vals)+r" \\")
(d/"solvency_rows.tex").write_text("\n".join(parts+[r"\bottomrule",r"\end{tabular}"])+"\n")

def draw(ax, cohort, shape, cap, odds, fee, label, colour):
    s = raw.query("cohort==@cohort and utility==@shape and cap==@cap and odds==@odds and earnings_fraction==@fee")
    g = s.groupby("income").zsm.agg(["mean","sem","count"])
    half = t.ppf(.975, g["count"]-1)*g["sem"]
    ax.fill_between(g.index, g["mean"]-half, g["mean"]+half, color=colour, alpha=.13)
    ax.plot(g.index, g["mean"], "o-", ms=3, color=colour, label=label)

fig, axes = plt.subplots(1,3, figsize=(11.4,3.6), sharey=True, constrained_layout=True)
for cap, label, colour in [("pair","Original ceiling","#315981"),("half_shift","Half shift","#008675"),("full","Full affordability","#b45726")]:
    draw(axes[0],"validation","threshold",cap,"fair",0.,label,colour)
for ax, fee in zip(axes[1:],[0.,.05]):
    for s, col in [("concave","#315981"),("linear","#b45726")]:
        draw(ax,"validation",s,"full","varying",fee,s.capitalize(),col)
for ax,title in zip(axes,["A   Fair threshold game","B   Competitive advantage","C   Plus foregone earnings"]):
    ax.set(title=title,xlabel="Income category",xticks=np.arange(1,11),ylim=(-.03,1.03))
    ax.legend(frameon=False,fontsize=8)
    ax.spines[["top","right"]].set_visible(False)
axes[0].set_ylabel("Late mean ZSM")
for ext in ("png","pdf"):
    fig.savefig(d/("income_profiles."+ext),dpi=300)
