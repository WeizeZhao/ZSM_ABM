"""Summarize paired populations and draw the belief feedback figure."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t

ROOT = Path(__file__).resolve().parent
RESULTS, FIGURES = ROOT / "Results", ROOT / "Figures"
STYLE = {"private": ("#366C9F", "-", "Private payoffs"),
         "replay": ("#646970", "--", "Replayed beliefs"),
         "feedback": ("#B53743", "-", "Feedback")}
METRICS = ["zsm", "competition", "partner_competition", "competitive_context", "induced_competition"]
ZONE_ORDER = ["below", "near", "above"]


def summarize(frame, keys, metrics):
    groups = frame.groupby(keys, observed=True)[metrics]
    means, counts = groups.mean(), groups.size()
    half = groups.sem().mul(t.ppf(.975, counts - 1), axis=0)
    return means.join((means-half).add_suffix("_lo")).join((means+half).add_suffix("_hi")).reset_index()


def grouped_contrasts(agents, widths):
    cells, effects = [], []
    for width in widths:
        zone = np.select([agents.distance < -width, agents.distance > width],
                         ["below", "above"], default="near")
        means = agents.assign(zone=zone).groupby(["cohort","eta","seed","mode","zone"])[METRICS].mean()
        cells.append(means.reset_index().assign(width=width))
        for control in ("private", "replay"):
            difference = means.xs("feedback", level="mode") - means.xs(control, level="mode")
            # Private choices use the expectations learned in each respective arm.
            difference["private_choice_at_updated_expectations"] = (
                difference.competition - difference.induced_competition)
            output = difference.reset_index()
            near = difference.xs("near", level="zone")
            for other in ("below", "above"):
                contrast = near - difference.xs(other, level="zone")
                output = pd.concat([output, contrast.reset_index().assign(zone="near_minus_" + other)])
            effects.append(output.assign(width=width, control=control))
    cells = summarize(pd.concat(cells), ["cohort","eta","width","mode","zone"], METRICS)
    effects = summarize(pd.concat(effects), ["cohort","eta","width","control","zone"],
                        METRICS + ["private_choice_at_updated_expectations"])
    return cells, effects


def plot_modes(ax, data, x, markers=False):
    for mode, (color, style, label) in STYLE.items():
        f = data[data["mode"].eq(mode)].sort_values(x)
        ax.fill_between(f[x], f.zsm_lo, f.zsm_hi, color=color, alpha=.12, linewidth=0)
        ax.plot(f[x], f.zsm, color=color, ls=style, lw=1.55,
                marker="o" if markers else None, ms=3, label=label)


def main():
    cfg = json.loads((RESULTS / "design.json").read_text())
    eta, width = cfg["eta"][0], cfg["primary_width"]
    agents = pd.read_csv(RESULTS / "agent_outcomes.csv.gz")
    gap = agents.threshold - agents.resources
    near_below = (gap > 0) & (gap <= cfg["reference"]["A"])
    focal = agents.loc[near_below].groupby(["cohort","eta","seed","mode"])[METRICS].mean()
    matched = [(focal.xs("feedback",level="mode")-focal.xs(m,level="mode")).reset_index().assign(control=m)
               for m in ("private","replay")]
    summarize(pd.concat(matched),["cohort","eta","control"],METRICS).to_csv(
        RESULTS/"just_below_contrasts.csv",index=False)
    cells, effects = grouped_contrasts(agents, cfg["widths"])
    cells.to_csv(RESULTS / "group_levels.csv", index=False)
    effects.to_csv(RESULTS / "paired_effects.csv", index=False)
    series = summarize(pd.read_csv(RESULTS / "trajectories.csv"), ["cohort","eta","mode","zone","round"], ["zsm"])
    series.to_csv(RESULTS / "trajectory_summary.csv", index=False)
    # Equally spaced central bins, with both open tails retained.
    edges = np.array([-np.inf,-.5,-.3,-.1,.1,.3,.5,np.inf])
    centers = np.array([-.6,-.4,-.2,0.,.2,.4,.6])
    binned = agents.assign(bin=centers[np.searchsorted(edges[1:-1], agents.distance, side="right")])
    by_seed = binned.groupby(["cohort","eta","seed","mode","bin"], as_index=False)[METRICS].mean()
    profile = summarize(by_seed, ["cohort","eta","mode","bin"], METRICS)
    profile.to_csv(RESULTS / "distance_profiles.csv", index=False)

    # The figure follows the 20 reference populations; validation estimates are tabulated separately.
    series = series.loc[series.cohort.eq("reference")]
    profile = profile.loc[profile.cohort.eq("reference")]
    effects = effects.loc[effects.cohort.eq("reference")]
    FIGURES.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8.6,"pdf.fonttype":42,
                         "axes.spines.right":False,"axes.spines.top":False})
    fig, axes = plt.subplots(1, 3, figsize=(9.7,3.2))
    a, b, c = axes
    plot_modes(a, series[series.eta.eq(eta) & series.zone.eq("near")], "round")
    a.set_xscale("function", functions=(np.log1p,np.expm1))
    a.set_xlim(0, cfg["reference"]["ROUNDS"])
    a.set_xticks([0, 1, 10, 100, 1500], ["0","1","10","100","1500"])
    a.set(xlabel="Round", ylabel="Mean ZSM", ylim=(0,1.02))
    b.axvspan(-width, width, color="#ECE8E1", alpha=.65, zorder=0)
    plot_modes(b, profile[profile.eta.eq(eta)], "bin", markers=True)
    b.set_xticks([-.6,-.2,0,.2,.6],["<−.5","−.2","0",".2","≥.5"])
    b.set(xlabel="Log(resources / threshold)", ylim=(0,1.02), ylabel="Mean ZSM")
    show = effects[effects.eta.eq(eta) & effects.width.eq(width) &
                   effects.control.eq("private")].set_index("zone").loc[ZONE_ORDER]
    for metric, name, marker, offset, color in (("zsm","ZSM","o",-.18,"#B53743"),
                                    ("competition","Own competition","s",0.,"#366C9F"),
                                    ("partner_competition","Partner competition","^",.18,"#537D64")):
        c.errorbar(np.arange(3)+offset, show[metric],
                   yerr=[show[metric]-show[metric+"_lo"],show[metric+"_hi"]-show[metric]],
                   fmt=marker, ms=4.4, capsize=3, color=color, label=name)
    c.set_xticks(range(3),["Below","Near","Above"])
    c.set(xlim=(-.35,2.35),xlabel="Position relative to threshold",
          ylabel="Feedback minus private payoffs")
    c.axhline(0, color=".5", lw=.7)
    c.legend(frameon=False, loc="best", fontsize=7.7)
    for ax, title in zip(axes, ["A   Beliefs near the threshold","B   Beliefs by resource position",
                                "C   Change with feedback"]):
        ax.set_title(title, loc="left", fontweight="bold", fontsize=9.2)
        ax.tick_params(length=3)
    fig.legend(*a.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.34,.005),
               ncol=3, frameon=False, fontsize=8.1)
    fig.subplots_adjust(left=.065, right=.99, bottom=.27, top=.89, wspace=.39)
    for extension in ("pdf","png"):
        fig.savefig(FIGURES / ("belief_feedback."+extension), dpi=300, bbox_inches="tight", pad_inches=.09)
    plt.close(fig)


if __name__ == "__main__":
    main()
