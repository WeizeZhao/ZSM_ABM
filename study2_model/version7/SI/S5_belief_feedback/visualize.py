"""Summarize paired populations and draw the belief feedback figure."""
import importlib.util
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


def income_profiles(agents, cfg):
    part1 = ROOT.parents[1] / "part1"
    spec = importlib.util.spec_from_file_location("reference_model", part1 / "model.py")
    game = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(game)
    n = cfg["reference"]["N"]
    weights = game.reference_weights(n)
    assert weights.shape == (n, 10)
    np.testing.assert_allclose(weights.sum(axis=0), 1.)
    keys = ["cohort", "eta", "seed", "mode"]
    profiles = []
    for key, group in agents.groupby(keys, sort=True):
        group = group.sort_values("agent")
        np.testing.assert_array_equal(group.agent, np.arange(n))
        if not (np.diff(group.resources) > 0).all():
            raise ValueError("Income weights require agents in increasing resource order.")
        values = weights.T @ group[METRICS].to_numpy()
        profiles.append(pd.DataFrame(values, columns=METRICS).assign(
            income=np.arange(1, 11), **dict(zip(keys, key))))
    by_seed = pd.concat(profiles, ignore_index=True)[keys + ["income"] + METRICS]
    reference = pd.read_csv(part1 / "Results/profiles_by_seed.csv.gz")
    idx = ["cohort", "eta", "seed", "income"]
    quantities = ["zsm", "competition", "competitive_context"]
    expected = reference.loc[reference.nu.eq(cfg["nu"])].set_index(idx)
    private = by_seed.loc[by_seed["mode"].eq("private")].set_index(idx)
    np.testing.assert_allclose(private[quantities], expected.loc[private.index, quantities],
                               rtol=0, atol=1.e-10)
    by_seed.to_csv(RESULTS / "income_profiles_by_seed.csv", index=False)
    return summarize(by_seed, ["cohort", "eta", "mode", "income"], METRICS)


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
    profile = income_profiles(agents, cfg)
    profile.to_csv(RESULTS / "income_profiles.csv", index=False)

    # The figure follows the 20 reference populations; validation estimates are tabulated separately.
    series = series.loc[series.cohort.eq("reference")]
    profile = profile.loc[profile.cohort.eq("reference")]
    effects = effects.loc[effects.cohort.eq("reference")]
    FIGURES.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8.6,"pdf.fonttype":42,
                         "axes.spines.right":False,"axes.spines.top":False})
    fig = plt.figure(figsize=(10.1, 3.55), layout="constrained")
    grid = fig.add_gridspec(2, 3, height_ratios=[1, .29])
    axes = [fig.add_subplot(grid[0, j]) for j in range(3)]
    a, b, c = axes
    plot_modes(a, series[series.eta.eq(eta) & series.zone.eq("near")], "round")
    a.set_xscale("function", functions=(np.log1p,np.expm1))
    a.set_xlim(0, cfg["reference"]["ROUNDS"])
    a.set_xticks([0, 1, 10, 100, 1500], ["0","1","10","100","1500"])
    a.set(xlabel="Round", ylabel="Mean ZSM", ylim=(0,1.02))
    plot_modes(b, profile[profile.eta.eq(eta)], "income", markers=True)
    b.set(xticks=range(1, 11), xlim=(.7, 10.3), xlabel="WVS income category",
          ylim=(0, 1.02), ylabel="Mean ZSM")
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
    for ax, title in zip(axes, ["A   Beliefs near the threshold","B   Beliefs by income category",
                                "C   Change with feedback"]):
        ax.set_title(title, loc="left", fontweight="bold", fontsize=9.2)
        ax.tick_params(length=3)
    for legend_cell, panel, columns in [(grid[1, :2], a, 3), (grid[1, 2], c, 2)]:
        legend_ax = fig.add_subplot(legend_cell)
        legend_ax.set_axis_off()
        legend_ax.legend(*panel.get_legend_handles_labels(), loc="center", ncol=columns,
                         frameon=False, fontsize=8.1, columnspacing=1.0, handletextpad=.4)
    for extension in ("pdf","png"):
        fig.savefig(FIGURES / ("belief_feedback."+extension), dpi=300, bbox_inches="tight", pad_inches=.09)
    plt.close(fig)


if __name__ == "__main__":
    main()
