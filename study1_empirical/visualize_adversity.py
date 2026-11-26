import os, sys

for _thread in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[_thread] = "1"
sys.dont_write_bytecode = True
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path
ROOT = Path(os.environ.get("ZSM_EMPIRICAL_SHARED", str(Path(__file__).resolve().parent)))
sys.path.insert(0, str(ROOT))
import analyze_nonlinearity as u


"""Plot adjusted deprivation/savings coefficients from analyze_adversity.py."""
DPI = 260
COLOR = "#C54B4B"
Y_MIN = -0.1
import json

sys.path.insert(0, os.environ.get("ZSM_EMPIRICAL_SHARED", str(Path(__file__).resolve().parent)))
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from textwrap import fill


def main():
    u.style()
    out = ROOT / "Results" / "Adversity"
    data = pd.read_csv(out / "category_effects.csv")
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.4))
    for ax, (variable, sub), letter in zip(axes.flat, data.groupby("variable", sort=False), "ABCD"):
        sub = sub.sort_values("level")
        ax.axhline(0, color="#8A9199", linewidth=0.8, linestyle="--")
        ax.bar(
            sub.level,
            sub.estimate,
            width=0.62,
            color=COLOR,
            yerr=np.stack([sub.estimate - sub.lo, sub.hi - sub.estimate]),
            error_kw={"ecolor": "#252525", "capsize": 3, "elinewidth": 1.1},
        )
        ax.set_xticks(sub.level, [fill(s, 12) for s in sub.level_label])
        ax.set_ylabel("Adjusted ZSM difference from reference")
        ax.set_title(f"{letter}  {sub.label.iloc[0]}", loc="left", weight="bold")
        ax.margins(x=0.1, y=0.25)
        ax.set_ylim(bottom=Y_MIN)
    fig.tight_layout(rect=(0, 0, 1, 1), h_pad=2.0)
    folder = Path(os.environ.get("ZSM_EMPIRICAL_FIGURES", str(ROOT / "Figures")))
    folder.mkdir(exist_ok=True)
    for extension in ["png", "pdf"]:
        fig.savefig(
            folder / f"adversity_savings.{extension}",
            dpi=DPI,
            facecolor="white",
            bbox_inches="tight",
        )
    plt.close(fig)
    print("Saved Figures/adversity_savings.png and .pdf")


if __name__ == "__main__":
    main()
