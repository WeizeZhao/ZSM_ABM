"""Mean ZSM over simulation rounds for the ten WVS income categories."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import matplotlib
if "IPython" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

# %% Plot settings
ROUND_SCALE = "log1p"  # Use "linear" for equal horizontal distances per round.
DPI = 300
ROOT = Path(__file__).resolve().parent
# Categories 2--4 have nearly coincident late means. Use distinct hues and dashes.
COLORS = ("#aa343f", "#cc5a22", "#77508f", "#23745e", "#bc8621",
          "#886049", "#419297", "#5982b1", "#5c65a6", "#163e6c")


def main():
    data = pd.read_csv(ROOT / "Results/trajectories.csv").pivot(
        index="round", columns="income", values="zsm").sort_index()
    rounds = data.index.to_numpy()
    categories = data.columns.to_numpy()
    if list(categories) != list(range(1, 11)):
        raise ValueError("Expected the ten WVS income categories, numbered 1 through 10.")
    settings = json.loads((ROOT / "Results/settings.json").read_text(encoding="utf-8"))
    reference_round = settings["reference_settings"]["ROUNDS"]
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42, "axes.linewidth": .8,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(7.5, 4.05), layout="constrained")
    ax.set_xlim(0, rounds[-1])
    if ROUND_SCALE == "log1p":
        ax.set_xscale("function", functions=(np.log1p, np.expm1))
        ticks = sorted({v for v in (0, 5, 25, 100, 500, reference_round, rounds[-1])
                        if v <= rounds[-1]})
    elif ROUND_SCALE == "linear":
        ticks = sorted(set(np.linspace(0, rounds[-1], 6, dtype=int)) | {reference_round})
    else:
        raise ValueError("ROUND_SCALE must be 'log1p' or 'linear'.")
    ax.axvline(reference_round, color=".55", lw=1, ls=(0, (3, 3)), zorder=1)
    for category, color in zip(categories, COLORS):
        line_style = {3: (0, (5, 3)), 4: (0, (1, 2.2))}.get(category, "-")
        ax.plot(rounds, data[category], color=color, ls=line_style, lw=1.8, label=str(category))
    ax.set_xticks(ticks, [f"{tick:,}" for tick in ticks])
    ax.set_ylim(0, np.ceil(data.max().max() * 10) / 10)
    ax.yaxis.set_major_locator(MultipleLocator(.1))
    ax.set_xlabel("Simulation round (log[1 + round] spacing)" if ROUND_SCALE == "log1p"
                  else "Simulation round")
    ax.set_ylabel("Mean ZSM")
    ax.grid(axis="y", color=".91", lw=.65)
    ax.set_axisbelow(True)
    ax.legend(title="WVS income\ncategory", frameon=False, loc="center left",
              bbox_to_anchor=(1.025, .5), fontsize=9, title_fontsize=9.5, handlelength=2.5)
    out = ROOT / "Figures"
    out.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"income_zsm_convergence.{ext}", dpi=DPI, facecolor="white")
    if "IPython" in sys.modules:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()
