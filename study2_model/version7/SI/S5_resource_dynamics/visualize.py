"""Plot the resource extension and summarize the variation across matched populations."""
from pathlib import Path
import json

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t

ROOT = Path(__file__).resolve().parent
RESULTS, FIGURES = ROOT / "Results", ROOT / "Figures"
COLORS = {"fixed": "#24282D", "permanent": "#AA6D1C", "normalized": "#158075",
          "h1": "#457BB3", "h5": "#B63843"}
LABELS = {"fixed": "Fixed resources", "permanent": "Full accumulation",
          "normalized": "Mean normalized", "h1": "Personal baseline (1 round)",
          "h5": "Personal baseline (5 rounds)"}
STYLES = {"fixed": "-", "permanent": ":", "normalized": (0, (4, 1, 1, 1)),
          "h1": "--", "h5": "-."}


def across_seeds(frame, index, variables):
    group = frame.groupby(index, sort=False)
    mean, sd = group[variables].mean(), group[variables].std()
    count = group.size()
    half = sd.mul(t.ppf(.975, count - 1) / np.sqrt(count), axis=0)
    return mean.join((mean - half).add_suffix("_lo")).join((mean + half).add_suffix("_hi")).reset_index()


def interval_line(ax, frame, x, y, mode, **style):
    ax.fill_between(frame[x], frame[y + "_lo"], frame[y + "_hi"], color=COLORS[mode],
                    alpha=.13, linewidth=0)
    return ax.plot(frame[x], frame[y], color=COLORS[mode], linestyle=STYLES[mode],
                   lw=1.8, label=LABELS[mode], **style)[0]


def write_diagnostic_table(summary):
    end = r" \\"
    lines = [r"\begin{tabular}{@{}lrrrrrrr@{}}", r"\toprule",
             r"Balance rule & Mean & Gini & Near (\%) & Below (\%) & Switched (\%) & Rank $r_s$ & ZSM" + end,
             r"\midrule"]
    final = summary[summary.window.eq("final")]
    for carry, title in (("all", "All payoffs retained"), ("transfers", "Only competitive transfers retained")):
        lines.append(r"\addlinespace[2pt]\multicolumn{8}{@{}l}{\textit{" + title + "}}" + end)
        for mode, label in (("fixed", "Fixed budgets"), ("permanent", "Full accumulation"),
                            ("normalized", "Mean normalized"), ("h1", "Personal baseline, 1 round"),
                            ("h5", "Personal baseline, 5 rounds")):
            selected = final[final.carry.eq(carry) & final.persistence.eq(mode)]
            if selected.empty:
                continue
            m = selected.iloc[0]
            numbers = [f"{m.mean_resource:.2f}", f"{m.gini:.3f}", f"{100*m.near:.1f}",
                       f"{100*m.below:.1f}", f"{100*m.opposite_side:.1f}", f"{m.mean_rank_correlation:.3f}",
                       f"{m.zsm:.3f}"]
            lines.append(" & ".join([label, *numbers]) + end)
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (RESULTS / "resource_diagnostics.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    FIGURES.mkdir(exist_ok=True)
    config = json.loads((RESULTS / "design.json").read_text())
    eta, nu = config["cases"][0]
    profiles = pd.read_csv(RESULTS / "income_profiles.csv")
    income = across_seeds(profiles, ["eta", "nu", "carry", "persistence", "income"], ["initial", "current"])
    income.to_csv(RESULTS / "income_summary.csv", index=False)
    windows = pd.read_csv(RESULTS / "window_diagnostics.csv")
    keys = ["eta", "nu", "carry", "persistence", "window"]
    metrics = [c for c in windows if c not in keys + ["seed"]]
    summary = across_seeds(windows, keys, metrics)
    summary.to_csv(RESULTS / "diagnostic_summary.csv", index=False)
    curves = income.loc[income.eta.eq(eta) & income.nu.eq(nu)]
    density = pd.read_csv(RESULTS / "resource_distribution.csv")
    mass = density.groupby(["carry", "persistence", "lower_edge"], as_index=False).share.mean()
    reference = summary[summary.eta.eq(eta) & summary.nu.eq(nu)]
    write_diagnostic_table(reference)
    mpl.rcParams.update({"font.family":"DejaVu Sans", "font.size":9, "pdf.fonttype":42,
                         "axes.spines.top":False, "axes.spines.right":False})
    fig, axes = plt.subplots(2, 3, figsize=(10.2, 6.3), sharey="col")
    handles = []
    for row, carry in enumerate(("all", "transfers")):
        a, b, d = axes[row]
        for mode in LABELS:
            # A zero-sum transfer leaves the normalizing factor equal to one.
            if mode == "normalized" and carry == "transfers":
                continue
            source = "all" if mode == "fixed" else carry
            band = curves[curves.persistence.eq(mode) & curves.carry.eq(source)].sort_values("income")
            line = interval_line(a, band, "income", "initial", mode, marker="o", markersize=2.4)
            if row == 0:
                handles.append(line)
            interval_line(b, band, "income", "current", mode, marker="o", markersize=2.4)
            hist = mass[mass.persistence.eq(mode) & mass.carry.eq(source)].sort_values("lower_edge")
            d.stairs(100 * hist.share.to_numpy(), np.r_[hist.lower_edge.to_numpy(), 4.1],
                     baseline=None, lw=1.5, color=COLORS[mode], linestyle=STYLES[mode])
        for ax in (a, b):
            ax.set_xticks(range(1, 11))
        a.set_ylabel("Mean ZSM")
        d.set_xlim(-.15, 4.14)
        d.set_xticks([-.05, 1, 2, 3, 4], ["<0", "1", "2", "3", "≥4"])
        d.set_ylabel("Agent-rounds per bin (%)")
    labels = ["Initial income category", "Current balance category", "Resources / population mean"]
    for col, label in enumerate(labels):
        axes[1, col].set_xlabel(label)
    common = (min(axes[0,0].get_ylim()[0], axes[0,1].get_ylim()[0]),
              max(axes[0,0].get_ylim()[1], axes[0,1].get_ylim()[1]))
    for ax in axes[:, :2].flat:
        ax.set_ylim(common)
    for letter, ax in zip("ABCDEF", axes.flat):
        ax.text(-.14, 1.045, letter, transform=ax.transAxes, fontsize=12, weight="bold")
        ax.tick_params(length=3)
    for ax, title in zip(axes[0], ["ZSM by initial income", "ZSM by current balance", "Resource distribution"]):
        ax.set_title(title, loc="left", pad=9, fontsize=10.5)
    fig.text(.065, .985, "All interaction payoffs enter subsequent balances", va="top", weight="bold", fontsize=11)
    fig.text(.065, .525, "Only competitive transfers enter subsequent balances", va="top", weight="bold", fontsize=11)
    fig.legend(handles, list(LABELS.values()), loc="lower center", ncol=3,
               frameon=False, fontsize=8.5, handlelength=2.7)
    fig.subplots_adjust(left=.08, right=.985, top=.88, bottom=.17, wspace=.32, hspace=.72)
    for suffix in ("pdf", "png"):
        fig.savefig(FIGURES / ("resource_persistence." + suffix), dpi=300, bbox_inches="tight", pad_inches=.12)
    plt.close(fig)


if __name__ == "__main__":
    main()

