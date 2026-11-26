"""Paper-style forest plots of income associations and moderator contrasts."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from textwrap import fill

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "Results"
FIG = ROOT / "Figures"
FIG.mkdir(exist_ok=True)
LOW, HIGH = "#CA4C4C", "#2878B5"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "svg.fonttype": "none"})


def point(ax, x, lo, hi, y, color, marker="o"):
    ax.errorbar(x, y, xerr=np.array([[max(0, x-lo)], [max(0, hi-x)]]),
                fmt=marker, color=color, ecolor=color, markersize=4,
                capsize=2, elinewidth=1.05, markeredgewidth=.7, zorder=3)


def decorate(axes, ticks, labels, height, title, categorical=False):
    for j, ax in enumerate(axes):
        ax.axvline(0, color="#727D89", ls="--", lw=.85)
        ax.grid(axis="x", color="#E2E7EC", lw=.65, zorder=0)
        ax.set_ylim(height+.7, -.9)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_color("#AFB7BE")
        ax.tick_params(axis="y", length=0)
        ax.set_yticks(ticks)
        ax.set_yticklabels(labels if j == 0 else [])
        ax.set_title(["A  Income 1–5", "B  Income 1–5", "C  Income 6–10", "D  Income 6–10"][j],
                     loc="left", fontweight="bold", pad=14)
        ax.set_xlabel("ZSM change per income-category step" if j % 2 == 0 else
                      ("Difference from reference" if categorical else "Higher − lower condition"), fontsize=9)
    fig = axes[0].figure
    fig.suptitle(title, x=.04, ha="left", y=.984, fontsize=15, fontweight="bold")


def continuous(effects, diffs, models, family, filename, title):
    m = models[models.family.eq(family) & models.variable.isin(effects.variable)].copy()
    if family == "Personal":
        order = {"Economic circumstances": 0, "Economic beliefs": 1, "Social / psychological": 2, "Values": 3}
        m = m.assign(order=m.section.map(order)).sort_values("order", kind="stable")
    rows, headers, labels, ticks = [], [], [], []
    y, previous = 0., None
    for _, r in m.iterrows():
        if r.section != previous:
            if previous is not None:
                y += .8
            headers.append((y-.43, r.section))
            y += .5
        rows.append((y, r))
        truncated = r.get("target_truncated_countries", 0) > 0
        label = r.label
        if r.variable.startswith("findex_"):
            signed = lambda value: f"{int(value):+d}" if value else "0"
            gap = f"{signed(r.year_gap_min)} to {signed(r.year_gap_max)} y"
            label = fill(label, width=43)+f"\n[{int(r.source_year)}; gap {gap}]"
            if r.countries_large_gap > 0:
                label += " ‡"
        else:
            label = fill(label, width=43)
        label += " †" if truncated else ""
        labels.append(label)
        ticks.append(y)
        previous = r.section
        y += 1
    fig, axes = plt.subplots(1, 4, figsize=(19, max(10, y*.43)),
                             gridspec_kw={"width_ratios": [1.12, 1, 1.12, 1]})
    for yy, r in rows:
        if r.get("countries_large_gap", 0) > 0:
            for ax in axes:
                ax.axhspan(yy-.47, yy+.47, color="#FFF2D8", alpha=.8, zorder=0)
        for j, band in enumerate(["Income 1-5", "Income 6-10"]):
            for name, offset, color in [("-1 SD", -.13, LOW), ("+1 SD", .13, HIGH)]:
                s = effects[(effects.variable.eq(r.variable)) & effects.family.eq(family) &
                            effects.band.eq(band) & effects.condition.eq(name)].iloc[0]
                point(axes[2*j], s.estimate, s.lo, s.hi, yy+offset, color)
            s = diffs[diffs.variable.eq(r.variable) & diffs.family.eq(family) & diffs.band.eq(band)].iloc[0]
            point(axes[2*j+1], s.estimate, s.lo, s.hi, yy, "#354454", "D")
    decorate(axes, ticks, labels, y, title)
    for yy, header in headers:
        axes[0].text(-.03, yy, header.upper(), transform=axes[0].get_yaxis_transform(),
                     ha="right", va="center", color="#354454", fontweight="bold", fontsize=9)
        for ax in axes:
            ax.axhline(yy+.15, color="#CED5DD", lw=.65)
    fig.legend(handles=[Line2D([0], [0], color=LOW, marker="o", label="Mean −1 SD"),
                        Line2D([0], [0], color=HIGH, marker="o", label="Mean +1 SD")],
               loc="upper center", bbox_to_anchor=(.64, .96), ncol=2, frameon=False)
    foot = ("Points and bars: adjusted estimates and 95% country-clustered intervals. Each row uses a separate moderator model.\n"
            "† Mean ±1 SD targets outside observed support are bounded to that range. Differences are tested directly; p and FDR q values are in Results.")
    if m.variable.str.startswith("findex_").any():
        late = m[m.countries_large_gap.gt(0)]
        ranges = f"{int(late.year_gap_min.min())}–{int(late.year_gap_max.max())}" if len(late) else ""
        foot += (f"\n‡ Shaded rows: 2024 Findex measurements, {ranges} years AFTER WVS6. "
                 "No historical backcast. Brackets identify the source year; all country-specific year gaps are recorded in Results.")
    else:
        foot += " Personal SDs are calculated within country."
    fig.text(.04, .014, foot, fontsize=8.6)
    bottom = max(.085, 1.3/fig.get_figheight()) if m.variable.str.startswith("findex_").any() else .085
    fig.subplots_adjust(left=.27, right=.985, bottom=bottom, top=.90, wspace=.32)
    for ext in ["png", "svg"]:
        fig.savefig(FIG / f"{filename}.{ext}", dpi=240, facecolor="white")
    plt.close(fig)


def categorical(effects, diffs, models):
    e = effects[effects.family.eq("Personal") & ~effects.condition.isin(["-1 SD", "+1 SD"])]
    rows, headers, ticks, labels = [], [], [], []
    y = 0.
    for variable, q in e.groupby("variable", sort=False):
        m = models[models.variable.eq(variable)].iloc[0]
        headers.append((y, m.label)); y += .7
        for condition in q[q.band.eq("Income 1-5")].sort_values("condition_order").condition:
            rows.append((y, variable, condition))
            ticks.append(y); labels.append(condition+(" (ref.)" if condition == m.reference else ""))
            y += 1
        y += .7
    fig, axes = plt.subplots(1, 4, figsize=(19, y*.39),
                             gridspec_kw={"width_ratios": [1.12, 1, 1.12, 1]})
    for yy, v, condition in rows:
        for j, band in enumerate(["Income 1-5", "Income 6-10"]):
            s = e[e.variable.eq(v) & e.condition.eq(condition) & e.band.eq(band)].iloc[0]
            point(axes[2*j], s.estimate, s.lo, s.hi, yy, HIGH)
            t = diffs[diffs.variable.eq(v) & diffs.condition.eq(condition) & diffs.band.eq(band)]
            if len(t):
                s = t.iloc[0]
                point(axes[2*j+1], s.estimate, s.lo, s.hi, yy, "#354454", "D")
            else:
                axes[2*j+1].plot(0, yy, "o", color="#B7C0C8", markersize=3)
    decorate(axes, ticks, labels, y, "Individual demographic and social characteristics", categorical=True)
    for yy, header in headers:
        axes[0].text(-.03, yy, header.upper(), transform=axes[0].get_yaxis_transform(),
                     ha="right", va="center", color="#354454", fontweight="bold", fontsize=9)
        for ax in axes:
            ax.axhline(yy+.22, color="#CED5DD", lw=.65)
    fig.text(.04, .018, "Survey-weighted RCS models with country fixed effects and demographic/political controls. "
             "Points and bars are estimates and 95% country-clustered intervals.\n"
             "Each characteristic is entered separately. Category comparisons use the first level as reference; "
             "confidence intervals on separate slopes do not test between-group differences.", fontsize=9)
    fig.subplots_adjust(left=.27, right=.985, bottom=.07, top=.935, wspace=.32)
    for ext in ["png", "svg"]:
        fig.savefig(FIG / f"personal_demographic_moderators.{ext}", dpi=240, facecolor="white")
    plt.close(fig)


def main():
    e = pd.read_csv(OUT / "marginal_associations.csv")
    d = pd.read_csv(OUT / "moderator_contrasts.csv")
    m = pd.read_csv(OUT / "model_summary.csv")
    continuous(e[e.family.eq("Country")], d, m, "Country", "country_moderators",
               "Country environments and the income–ZSM association")
    continuous(e[e.family.eq("Country") & e.variable.str.startswith("findex_")], d, m, "Country", "findex_moderators",
               "Financial buffers and the income–ZSM association")
    continuous(e[e.family.eq("Personal") & e.condition.isin(["-1 SD", "+1 SD"])], d, m, "Personal", "personal_continuous_moderators",
               "Individual economic circumstances, beliefs and values")
    categorical(e, d, m)
    print("Saved four PNG and four SVG forest plots.")


if __name__ == "__main__":
    main()
