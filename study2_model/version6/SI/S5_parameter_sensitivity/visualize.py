"""Income profiles for the supplementary one-parameter experiments."""
from pathlib import Path
import json
import sys

import matplotlib
if "IPython" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
COLORS = LinearSegmentedColormap.from_list(
    "parameter_levels", ["#CA4C4C", "#D88882", "#50545D", "#79AED1", "#2878B5"], N=257)
PANELS = [
    ("SIGMA", r"Demand dispersion ($\sigma$)"),
    ("OMEGA", r"Income dispersion ($\omega$)"),
    ("ELASTICITY", r"Income elasticity of demand ($\delta$)"),
    ("COST", r"Cost of competing ($\kappa$)"),
    ("PAYOFF_CV", "Payoff heterogeneity (CV)"),
    ("STAKE_GAIN_RATIO", r"Contest / cooperation ($a/b$)"),
]


def main():
    settings = json.loads((ROOT / "Results/settings.json").read_text(encoding="utf-8"))
    df = pd.read_csv(ROOT / "Results/income_profiles.csv")
    out = ROOT / "Figures"
    out.mkdir(exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "font.size": 10, "pdf.fonttype": 42, "axes.axisbelow": True})
    fig, axes = plt.subplots(2, 3, sharex=True, sharey=True, figsize=(9.3, 5.1),
                             layout="constrained")
    for letter, ax, (parameter, title) in zip("ABCDEF", axes.flat, PANELS):
        values = settings["scans"][parameter]
        default = settings["baseline"][parameter]
        alternatives = [v for v in values if not np.isclose(v, default)]
        palette = dict(zip(alternatives, COLORS(np.linspace(0, 1, len(alternatives)))))
        for value in values:
            d = df.loc[(df.parameter == parameter) & np.isclose(df.value, value)].sort_values("income")
            is_reference = np.isclose(value, default)
            color = "#42464a" if is_reference else palette[value]
            ax.fill_between(d.income, d.lower, d.upper, color=color, alpha=.13, lw=0)
            ax.plot(d.income, d["mean"], "o-", color=color, markersize=3.1,
                    lw=2.1 if is_reference else 1.5, zorder=4 if is_reference else 3,
                    label=f"{value:g}")
        ax.legend(frameon=False, ncol=len(values), fontsize=8.5, loc="lower left",
                  bbox_to_anchor=(0, 1.005), borderaxespad=0, borderpad=0,
                  columnspacing=.65, handlelength=1, handletextpad=.3)
        ax.set_title(f"{letter}  {title}", loc="left", y=1.15, pad=0,
                     fontsize=10.2, fontweight="bold")
        ax.grid(axis="y", color=".92")
        ax.set(xlim=(.8, 10.2), xticks=range(1, 11), ylim=(-.025, 1.025))
        ax.tick_params(labelsize=9)
    for ax in axes[-1]:
        ax.set_xlabel("WVS income category")
    for ax in axes[:, 0]:
        ax.set_ylabel("Mean ZSM")
    for ext in ("png", "pdf"):
        fig.savefig(out / f"income_profile_sensitivity.{ext}", dpi=300)
    if "IPython" in sys.modules:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()
