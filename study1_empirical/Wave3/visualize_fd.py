WAVE = 3

import os, sys

for _thread in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[_thread] = "1"
sys.dont_write_bytecode = True
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path

SHARED = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SHARED))
import analyze_nonlinearity as u


"""Four-panel financial-satisfaction visualization from exported results."""
DPI = 260
COLORS = {-1.0: "#2878B5", 0.0: "#686D76", 1.0: "#CA4C4C"}
MARKERS = ["o", "s", "^"]
import json

sys.path.insert(0, os.environ.get("ZSM_EMPIRICAL_SHARED", str(Path(__file__).resolve().parent)))
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    u.style()
    out = Path(__file__).resolve().parent / "Results" / "Satisfaction"
    curves = pd.read_csv(out / "curves.csv")
    points = pd.read_csv(out / "category_points.csv")
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.2))
    titles = [
        "A  Income and financial dissatisfaction",
        "B  Income and ZSM",
        "C  Financial dissatisfaction and ZSM",
        "D  Income--ZSM at different FD levels",
    ]
    for ax, panel, title in zip(axes.flat, "ABCD", titles):
        sub = curves[curves.panel.eq(panel)]
        if panel != "D":
            ax.fill_between(sub.x, sub.lo, sub.hi, color="#2878B5", alpha=0.16)
            ax.plot(sub.x, sub.estimate, color="#2878B5", linewidth=1.7)
            dots = points[points.panel.eq(panel)]
            ax.errorbar(
                dots.x,
                dots.estimate,
                yerr=np.stack([dots.estimate - dots.lo, dots.hi - dots.estimate]),
                fmt="o",
                color="black",
                markerfacecolor="black",
                markeredgecolor="black",
                capsize=2,
                markersize=4,
                linewidth=1.0,
            )
        else:
            for condition, marker in zip([-1.0, 0.0, 1.0], MARKERS):
                q = sub[sub.condition.eq(condition)]
                color = COLORS[condition]
                ax.fill_between(q.x, q.lo, q.hi, color=color, alpha=0.12)
                ax.plot(
                    q.x,
                    q.estimate,
                    color=color,
                    linewidth=1.7,
                    label={-1.0: "FD mean -1 SD", 0.0: "FD mean", 1.0: "FD mean +1 SD"}[condition],
                )
                integer = q.iloc[np.linspace(0, len(q) - 1, 10).astype(int)]
                ax.plot(integer.x, integer.estimate, marker, color=color, markersize=3.6)
            ax.legend(frameon=False, fontsize=8.5)
        ax.set_title(title, loc="left", fontweight="bold", fontsize=10.5)
        ax.set_xlim(0.8, 10.2)
        ax.set_xticks(range(1, 11))
        ax.set_xlabel(
            "Financial dissatisfaction" if panel == "C" else "Reported household income category"
        )
        ax.set_ylabel("Financial dissatisfaction" if panel == "A" else "Adjusted ZSM")
    fig.tight_layout(rect=(0, 0, 1, 1), h_pad=2.0)
    folder = Path(__file__).resolve().parent / "Figures"
    folder.mkdir(exist_ok=True)
    for extension in ["png", "pdf"]:
        fig.savefig(
            folder / f"financial_satisfaction.{extension}",
            dpi=DPI,
            facecolor="white",
            bbox_inches="tight",
        )
    plt.close(fig)
    print("Saved Figures/financial_satisfaction.png and .pdf")


if __name__ == "__main__":
    main()
