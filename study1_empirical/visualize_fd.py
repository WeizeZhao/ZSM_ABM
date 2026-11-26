"""Financial-satisfaction moderation of the income--ZSM relationship."""

import os
import sys
from pathlib import Path

for thread in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[thread] = "1"
sys.dont_write_bytecode = True
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# %% Figure parameters
ROOT = Path(__file__).resolve().parent
SHARED = Path(os.environ.get("ZSM_EMPIRICAL_SHARED", str(ROOT)))
FIGURES = Path(os.environ.get("ZSM_EMPIRICAL_FIGURES", str(ROOT / "Figures")))
DPI = 260
FIGURE_SIZE = (6.6, 4.2)
COLORS = {-1.0: "#2878B5", 0.0: "#686D76", 1.0: "#CA4C4C"}
MARKERS = ["o", "s", "^"]
LABELS = {-1.0: "FD mean -1 SD", 0.0: "FD mean", 1.0: "FD mean +1 SD"}

sys.path.insert(0, str(SHARED))
import analyze_nonlinearity as u
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    u.style()
    curves = pd.read_csv(SHARED / "Results" / "Satisfaction" / "curves.csv")
    curves = curves.loc[curves.panel.eq("D")]
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    for condition, marker in zip([-1.0, 0.0, 1.0], MARKERS):
        q = curves.loc[curves.condition.eq(condition)].sort_values("x")
        if q.empty:
            raise ValueError(f"Missing financial-dissatisfaction condition {condition}.")
        color = COLORS[condition]
        ax.fill_between(q.x, q.lo, q.hi, color=color, alpha=0.12)
        ax.plot(q.x, q.estimate, color=color, linewidth=1.7, label=LABELS[condition])
        integer = q.iloc[np.linspace(0, len(q) - 1, 10).astype(int)]
        ax.plot(integer.x, integer.estimate, marker, color=color, markersize=3.6)
    ax.set_title("Income–ZSM by financial dissatisfaction", loc="left",
                 fontweight="bold", fontsize=10.5)
    ax.set_xlim(0.8, 10.2)
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("Reported household income category")
    ax.set_ylabel("Adjusted ZSM")
    ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    FIGURES.mkdir(exist_ok=True, parents=True)
    for extension in ("png", "pdf"):
        fig.savefig(FIGURES / f"financial_satisfaction.{extension}", dpi=DPI,
                    facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print("Saved financial_satisfaction.png and .pdf in", FIGURES)


if __name__ == "__main__":
    main()
