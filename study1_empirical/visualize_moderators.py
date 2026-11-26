"""Paper-style forest plots of income associations and moderator contrasts."""

# %% Plot parameters
# Country moderator figures.
COUNTRY_X_LIMITS = (-0.40, 0.40)
# Individual moderator figures.
INDIVIDUAL_X_LIMITS = (-0.40, 0.40)
# Set either range to None for automatic symmetric limits containing every interval.
# Arrowheads mark confidence intervals continuing beyond a fixed display range.

import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
from textwrap import fill
import json

ROOT = Path(os.environ.get("ZSM_EMPIRICAL_SHARED", str(Path(__file__).resolve().parent)))
OUT = ROOT / "Results" / "Moderators"
FIG = Path(os.environ.get("ZSM_EMPIRICAL_FIGURES", str(ROOT / "Figures")))
FIG.mkdir(exist_ok=True)
LOW, HIGH = "#CA4C4C", "#2878B5"
BANDS = ["Income 1-10", "Income 1-5", "Income 6-10"]
FIGURE_WIDTH = 10.0
LABEL_MARGIN = 2.60 / FIGURE_WIDTH
COUNTRY_FIGURE_WIDTH = 12.0
PERSONAL_MIN_HEIGHT = 13.0
PERSONAL_ROW_HEIGHT = 0.40
COUNTRY_ROW_HEIGHT = 0.36
COUNTRY_LABEL_WIDTH = 34
COUNTRY_GROUPS = [
    (
        "Economic conditions",
        ["log_gdp", "gini_disp", "abs_red", "urbanization", "unemployment", "ilo_union_density"],
    ),
    (
        "Financial conditions and buffers",
        ["findex_account_2014", "findex_emergency_2014", "findex_saving_2014"],
    ),
    ("Politics", ["v2xcl_disc", "polity2", "dpi_left_executive"]),
    (
        "Social climate",
        [
            "national_trust",
            "national_gov_confidence",
            "gps_positive_reciprocity",
            "gps_negative_reciprocity",
            "gps_altruism",
        ],
    ),
    (
        "Culture and preferences",
        [
            "national_religion",
            "national_rich_importance",
            "national_work_leisure",
            "national_materialism",
            "gps_risk_taking",
        ],
    ),
    (
        "Health and social services",
        [
            "who_public_health_gdp",
            "who_uhc",
            "aspire_sp_coverage",
            "vdem_education_equality",
            "vdem_health_equality",
            "vdem_public_universalism",
            "gdim_education_mobility",
        ],
    ),
]
COUNTRY_SECTION_MAP = {
    "Economy": "Economic conditions",
    "Labour markets": "Economic conditions",
    "Financial access and buffers": "Financial conditions and buffers",
    "Politics": "Politics",
    "Social climate": "Social climate",
    "Culture and preferences": "Culture and preferences",
    "Health and social protection": "Health and social services",
    "Opportunity and public services": "Health and social services",
}
COUNTRY_GROUP_OVERRIDES = {
    "national_competition": "Social climate",
    "national_ideology": "Politics",
    "national_pei": "Social climate",
    "national_fd": "Financial conditions and buffers",
}
COUNTRY_LABELS = {
    "findex_account_2014": "Financial-account ownership",
    "findex_emergency_2014": "Emergency-fund capacity",
    "findex_saving_2014": "Saving in the past year",
    "aspire_sp_coverage": "Population covered by social protection",
    "who_public_health_gdp": "Public health spending / GDP",
}
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    }
)


def point(ax, x, lo, hi, y, color, marker="o"):
    ax.errorbar(
        x,
        y,
        xerr=np.array([[max(0, x - lo)], [max(0, hi - x)]]),
        fmt=marker,
        color=color,
        ecolor=color,
        markersize=4,
        capsize=2,
        elinewidth=1.05,
        markeredgewidth=0.7,
        zorder=3,
    )
    left, right = ax.get_xlim()
    inset = 0.015 * (right - left)
    for beyond, position, arrow, side in [
        (lo < left, left + inset, "<", "left"),
        (hi > right, right - inset, ">", "right"),
    ]:
        if beyond:
            ax.plot(position, y, marker=arrow, color=color, markersize=3.5,
                    linestyle="none", clip_on=False, zorder=4,
                    gid=f"interval-{side}-truncation")


def personal_axes(rows, headers, height_units, title, categorical=False, x_limits=None):
    """Use the same narrow paired-column grid as the country figures."""
    height = max(PERSONAL_MIN_HEIGHT, height_units * PERSONAL_ROW_HEIGHT + 1.60)
    fig = plt.figure(figsize=(FIGURE_WIDTH, height))
    grid = fig.add_gridspec(
        1,
        8,
        left=2.60 / FIGURE_WIDTH,
        right=1.0 - 0.10 / FIGURE_WIDTH,
        bottom=0.65 / height,
        top=1.0 - 0.95 / height,
        wspace=0.065,
        width_ratios=[1.08, 1.0, 0.085, 1.08, 1.0, 0.085, 1.08, 1.0],
    )
    axes = [fig.add_subplot(grid[0, j]) for j in [0, 1, 3, 4, 6, 7]]
    for j, ax in enumerate(axes):
        ax.set_ylim(height_units + 0.15, -0.55)
        if x_limits is not None:
            ax.set_xlim(x_limits)
        ax.set_yticks([row["y"] for row in rows])
        ax.set_yticklabels([row["label"] for row in rows] if j == 0 else [], fontsize=8.7)
        ax.tick_params(axis="y", length=0, pad=4)
        ax.tick_params(axis="x", labelsize=8, pad=2)
        ax.axvline(0, color="#727D89", ls="--", lw=0.75)
        ax.grid(axis="x", color="#E2E7EC", lw=0.55, zorder=0)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_color("#AFB7BE")
        ax.set_title(
            f"{chr(65+j)}  " + ("Slope" if j % 2 == 0 else "Contrast"),
            loc="left",
            fontsize=8.7,
            fontweight="bold",
            pad=5,
        )
        ax.set_xlabel(
            (
                "Income slope"
                if j % 2 == 0
                else ("Difference from ref." if categorical else "Higher − lower")
            ),
            fontsize=8.1,
            labelpad=4,
        )
    for y, label in headers:
        axes[0].text(
            -0.025,
            y,
            label.upper(),
            transform=axes[0].get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=8.4,
            fontweight="bold",
            color="#354454",
        )
        for ax in axes:
            ax.axhline(y + 0.27, color="#CED5DD", lw=0.6)
    for j, band in enumerate(BANDS):
        a, b = axes[2 * j].get_position(), axes[2 * j + 1].get_position()
        fig.text(
            (a.x0 + b.x1) / 2,
            1.0 - 0.53 / height,
            band.replace("-", "–"),
            fontsize=10,
            fontweight="bold",
            ha="center",
            va="center",
        )
    fig.text(0.015, 1.0 - 0.18 / height, title, fontsize=12, fontweight="bold", va="top")
    return fig, axes


def save_personal(fig, axes, filename, rows, x_limits):
    for ax in axes:
        ax.set_xlim(x_limits)
        ticks = MaxNLocator(nbins=4, symmetric=True).tick_values(*x_limits)
        ticks = ticks[(ticks > x_limits[0] + 1e-10) & (ticks < x_limits[1] - 1e-10)]
        ax.set_xticks(ticks)
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for label in axes[0].get_yticklabels():
        if label.get_window_extent(renderer).x0 < 0:
            raise ValueError("An individual moderator label is clipped.")
    for ext in ["png", "pdf"]:
        fig.savefig(
            FIG / f"{filename}.{ext}",
            dpi=260,
            facecolor="white",
            bbox_inches="tight",
            pad_inches=0.045,
        )
    geometry = dict(
        filename=filename,
        figure_width_inches=fig.get_figwidth(),
        figure_height_inches=fig.get_figheight(),
        rows=len(rows),
        x_limits=[list(ax.get_xlim()) for ax in axes],
        truncated_interval_ends=sum(
            line.get_gid() in ("interval-left-truncation", "interval-right-truncation")
            for ax in axes for line in ax.lines
        ),
    )
    plt.close(fig)
    return geometry


def continuous(effects, diffs, models, x_limits=None):
    if x_limits is None:
        x_limits = shared_personal_limits(effects, diffs)
    m = models.loc[models.family.eq("Personal") & models.variable.isin(effects.variable)].copy()
    order = {
        "Economic circumstances": 0,
        "Economic beliefs": 1,
        "Social / psychological": 2,
        "Values": 3,
    }
    m = m.assign(order=m.section.map(order)).sort_values("order", kind="stable")
    rows, headers = [], []
    y = 0.0
    previous = None
    for row in m.itertuples():
        if row.section != previous:
            if previous is not None:
                y += 0.42
            headers.append((y - 0.08, row.section))
            y += 0.62
        label = fill(row.label, width=COUNTRY_LABEL_WIDTH)
        if row.target_truncated_countries > 0:
            label += " †"
        rows.append(dict(y=y, label=label, variable=row.variable, metadata=row))
        y += 1.0
        previous = row.section
    fig, axes = personal_axes(
        rows, headers, y, "Individual economic circumstances, beliefs and values",
        x_limits=x_limits,
    )
    for row in rows:
        for j, band in enumerate(BANDS):
            q = effects.loc[effects.variable.eq(row["variable"]) & effects.band.eq(band)]
            for name, offset, color in [("-1 SD", -0.13, LOW), ("+1 SD", 0.13, HIGH)]:
                value = q.loc[q.condition.eq(name)].iloc[0]
                point(axes[2 * j], value.estimate, value.lo, value.hi, row["y"] + offset, color)
            value = diffs.loc[
                diffs.family.eq("Personal")
                & diffs.variable.eq(row["variable"])
                & diffs.band.eq(band)
            ].iloc[0]
            point(axes[2 * j + 1], value.estimate, value.lo, value.hi, row["y"], "#354454", "D")
    fig.legend(
        handles=[
            Line2D([0], [0], color=LOW, marker="o", markersize=4, label="Mean −1 SD"),
            Line2D([0], [0], color=HIGH, marker="o", markersize=4, label="Mean +1 SD"),
        ],
        loc="upper right",
        bbox_to_anchor=(0.995, 1.0 - 0.05 / fig.get_figheight()),
        ncol=2,
        frameon=False,
        fontsize=8.2,
        handlelength=1.4,
        columnspacing=1.3,
    )
    return save_personal(fig, axes, "personal_continuous_moderators", rows, x_limits)


def categorical(effects, diffs, models, x_limits=None):
    if x_limits is None:
        x_limits = shared_personal_limits(effects, diffs)
    e = effects.loc[effects.family.eq("Personal") & ~effects.condition.isin(["-1 SD", "+1 SD"])]
    rows, headers = [], []
    y = 0.0
    for variable, q in e.groupby("variable", sort=False):
        metadata = models.loc[models.family.eq("Personal") & models.variable.eq(variable)].iloc[0]
        if rows:
            y += 0.42
        headers.append((y - 0.08, metadata.label))
        y += 0.62
        conditions = q.loc[q.band.eq(BANDS[0])].sort_values("condition_order").condition
        for condition in conditions:
            label = condition + (" (ref.)" if condition == metadata.reference else "")
            rows.append(
                dict(
                    y=y,
                    label=fill(label, width=COUNTRY_LABEL_WIDTH),
                    variable=variable,
                    condition=condition,
                )
            )
            y += 1.0
    fig, axes = personal_axes(
        rows, headers, y, "Individual demographic and social characteristics", categorical=True,
        x_limits=x_limits,
    )
    for row in rows:
        for j, band in enumerate(BANDS):
            value = e.loc[
                e.variable.eq(row["variable"]) & e.condition.eq(row["condition"]) & e.band.eq(band)
            ].iloc[0]
            point(axes[2 * j], value.estimate, value.lo, value.hi, row["y"], HIGH)
            contrast = diffs.loc[
                diffs.family.eq("Personal")
                & diffs.variable.eq(row["variable"])
                & diffs.condition.eq(row["condition"])
                & diffs.band.eq(band)
            ]
            if len(contrast):
                value = contrast.iloc[0]
                point(axes[2 * j + 1], value.estimate, value.lo, value.hi, row["y"], "#354454", "D")
            else:
                axes[2 * j + 1].plot(0, row["y"], "o", color="#B7C0C8", markersize=3)
    return save_personal(fig, axes, "personal_demographic_moderators", rows, x_limits)


def shared_personal_limits(effects, diffs):
    """Use a common individual scale, allowing explicitly marked interval truncation."""
    values = np.r_[
        effects.loc[effects.family.eq("Personal"), ["lo", "hi"]].to_numpy().ravel(),
        diffs.loc[diffs.family.eq("Personal"), ["lo", "hi"]].to_numpy().ravel(),
    ]
    values = values[np.isfinite(values)]
    if not len(values):
        raise ValueError("No finite personal-moderator intervals are available.")
    maximum = float(np.max(np.abs(values)))
    if INDIVIDUAL_X_LIMITS is not None:
        low, high = map(float, INDIVIDUAL_X_LIMITS)
        if not np.isfinite([low, high]).all() or not np.isclose(low, -high) or high <= 0:
            raise ValueError("Individual limits must be finite and symmetric about zero.")
    else:
        step = 10.0 ** np.floor(np.log10(maximum)) / 2.0
        high = float(np.ceil(maximum * 1.05 / step) * step)
        low = -high
    return (low, high)


def shared_country_limits(effects, diffs):
    values = np.r_[
        effects.loc[effects.family.eq("Country"), ["lo", "hi"]].to_numpy().ravel(),
        diffs.loc[diffs.family.eq("Country"), ["lo", "hi"]].to_numpy().ravel(),
    ]
    maximum = float(np.max(np.abs(values)))
    if COUNTRY_X_LIMITS is not None:
        low, high = map(float, COUNTRY_X_LIMITS)
        if not np.isfinite([low, high]).all() or not np.isclose(low, -high) or high <= 0:
            raise ValueError("Country limits must be finite and symmetric about zero.")
    else:
        step = 10.0 ** np.floor(np.log10(maximum)) / 2.0
        high = float(np.ceil(maximum * 1.05 / step) * step)
        low = -high
    return (low, high)


def country_manifest(models):
    """Assign every national indicator once using a fixed content-based selection."""
    national = models.loc[models.family.eq("Country")].copy()
    if national.variable.duplicated().any():
        raise ValueError("Duplicate national model metadata.")
    selected = [v for _, variables in COUNTRY_GROUPS for v in variables]
    if len(selected) != len(set(selected)):
        raise ValueError("The main-figure selection contains repeated indicators.")
    missing = set(selected) - set(national.variable)
    if missing:
        raise ValueError(f"Missing selected national indicators: {sorted(missing)}")
    main_order = {v: j for j, v in enumerate(selected)}
    group_order = {name: j for j, (name, _) in enumerate(COUNTRY_GROUPS)}
    national["display_group"] = national.variable.map(COUNTRY_GROUP_OVERRIDES)
    national["display_group"] = national.display_group.fillna(
        national.section.map(COUNTRY_SECTION_MAP)
    )
    if national.display_group.isna().any():
        raise ValueError("A national indicator has no display category.")
    national["figure"] = np.where(national.variable.isin(selected), "Main", "Additional")
    national["display_order"] = [
        main_order.get(v, len(selected) + j) for j, v in enumerate(national.variable)
    ]
    national["group_order"] = national.display_group.map(group_order)
    national["display_label"] = [
        COUNTRY_LABELS.get(v, label) for v, label in zip(national.variable, national.label)
    ]
    national = national.sort_values(["figure", "group_order", "display_order"], kind="stable")
    return national


def compact_country_figure(effects, diffs, metadata, filename, title, x_limits):
    """Six-column national forest plot with compact paired columns and a tall layout."""
    m = metadata.sort_values(["group_order", "display_order"], kind="stable")
    if not m.control_slopes.eq("Country-specific").all():
        raise ValueError("Country-specific control coefficients are required.")
    if not m.gradient.eq("OLS slope through integer-position predictions").all():
        raise ValueError("OLS income-profile slopes are required.")
    if not m.estimator.eq("Two-stage REML").all():
        raise ValueError("Country figures require two-stage REML meta-regression.")
    rows, headers, ticks, labels = [], [], [], []
    y, previous = 0.0, None
    for _, row in m.iterrows():
        if row.display_group != previous:
            if previous is not None:
                y += 0.42
            headers.append((y - 0.08, row.display_group))
            y += 0.62
        ticks.append(y)
        label = fill(row.display_label, width=COUNTRY_LABEL_WIDTH)
        if row.target_truncated_countries > 0:
            label += " †"
        labels.append(label)
        rows.append((y, row))
        y += 1.0
        previous = row.display_group
    top_inches, bottom_inches = 0.95, 0.90
    height = y * COUNTRY_ROW_HEIGHT + top_inches + bottom_inches
    fig = plt.figure(figsize=(COUNTRY_FIGURE_WIDTH, height))
    grid = fig.add_gridspec(
        1,
        8,
        left=2.60 / COUNTRY_FIGURE_WIDTH,
        right=1.0 - 0.10 / COUNTRY_FIGURE_WIDTH,
        bottom=bottom_inches / height,
        top=1.0 - top_inches / height,
        wspace=0.065,
        width_ratios=[1.08, 1.0, 0.085, 1.08, 1.0, 0.085, 1.08, 1.0],
    )
    axes = [fig.add_subplot(grid[0, j]) for j in [0, 1, 3, 4, 6, 7]]
    for ax in axes:
        ax.set_xlim(x_limits)
    for yy, row in rows:
        for k, band in enumerate(BANDS):
            q = effects.loc[
                effects.family.eq("Country")
                & effects.variable.eq(row.variable)
                & effects.band.eq(band)
            ]
            for condition, offset, color in [
                (row.lower_condition, -0.13, LOW),
                (row.upper_condition, 0.13, HIGH),
            ]:
                s = q.loc[q.condition.eq(condition)]
                if len(s) != 1:
                    raise ValueError(
                        f"Expected one conditional slope: {row.variable}, {band}, {condition}"
                    )
                s = s.iloc[0]
                point(axes[2 * k], s.estimate, s.lo, s.hi, yy + offset, color)
            s = diffs.loc[
                diffs.family.eq("Country") & diffs.variable.eq(row.variable) & diffs.band.eq(band)
            ]
            if len(s) != 1:
                raise ValueError(f"Expected one direct contrast: {row.variable}, {band}")
            s = s.iloc[0]
            point(axes[2 * k + 1], s.estimate, s.lo, s.hi, yy, "#354454", "D")
    for j, ax in enumerate(axes):
        ax.axvline(0, color="#727D89", ls="--", lw=0.75)
        ax.grid(axis="x", color="#E2E7EC", lw=0.55, zorder=0)
        ax.set_ylim(y + 0.15, -0.55)
        ax.set_yticks(ticks)
        ax.set_yticklabels(labels if j == 0 else [], fontsize=8.7)
        ax.tick_params(axis="y", length=0, pad=4)
        ax.tick_params(axis="x", labelsize=8, pad=2)
        ax.set_xlim(x_limits)
        ax.set_xticks([x_limits[0] / 2, 0.0, x_limits[1] / 2])
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_color("#AFB7BE")
        ax.set_title(
            f"{chr(65+j)}  " + ("Slope" if j % 2 == 0 else "Contrast"),
            loc="left",
            fontsize=8.7,
            fontweight="bold",
            pad=5,
        )
        ax.set_xlabel("Income slope" if j % 2 == 0 else "Higher − lower", fontsize=8.1, labelpad=4)
    for yy, header in headers:
        axes[0].text(
            -0.025,
            yy,
            header.upper(),
            transform=axes[0].get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=8.4,
            fontweight="bold",
            color="#354454",
        )
        for ax in axes:
            ax.axhline(yy + 0.27, color="#CED5DD", lw=0.6)
    for j, band in enumerate(BANDS):
        a, b = axes[2 * j].get_position(), axes[2 * j + 1].get_position()
        fig.text(
            (a.x0 + b.x1) / 2,
            1.0 - 0.53 / height,
            band.replace("-", "–"),
            fontsize=10,
            fontweight="bold",
            ha="center",
            va="center",
        )
    fig.text(0.015, 1.0 - 0.18 / height, title, fontsize=12, fontweight="bold", va="top")
    fig.legend(
        handles=[
            Line2D([0], [0], color=LOW, marker="o", markersize=4, label="Mean −1 SD"),
            Line2D([0], [0], color=HIGH, marker="o", markersize=4, label="Mean +1 SD"),
        ],
        loc="upper right",
        bbox_to_anchor=(0.995, 1.0 - 0.05 / height),
        ncol=2,
        frameon=False,
        fontsize=8.2,
        handlelength=1.4,
        columnspacing=1.3,
    )
    notes = []
    findex = m.loc[m.variable.str.startswith("findex_")]
    if len(findex):
        dates = []
        for year, sub in findex.groupby("source_year", sort=True):
            dates.append(
                f"{int(year)} (source−WVS gap {int(sub.year_gap_min.min()):+d} to {int(sub.year_gap_max.max()):+d} years)"
            )
        notes.append("Findex observations: " + "; ".join(dates) + ".")
    details = []
    if m.variable.eq("dpi_left_executive").any():
        details.append("Executive party: red = right/center; blue = left")
    if m.variable.str.startswith("gps_").any():
        details.append("GPS preferences: 2012")
    if m.variable.eq("gdim_education_mobility").any():
        details.append("educational mobility: 1970–1979 birth cohort")
    if details:
        notes.append("; ".join(details) + ".")
    footer = fig.text(
        0.015,
        0.055 / height,
        "\n".join(fill(line, width=186) for line in notes),
        fontsize=7.1,
        va="bottom",
        linespacing=1.22,
    )
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    if (
        footer.get_window_extent(renderer).y1
        > axes[0].get_window_extent(renderer).y0 - 0.39 * fig.dpi
    ):
        raise ValueError("Country figure notes overlap the data axes.")
    for text in axes[0].get_yticklabels():
        if text.get_window_extent(renderer).x0 < 0:
            raise ValueError("A national indicator label is clipped.")
    for ext in ["png", "pdf"]:
        fig.savefig(
            FIG / f"{filename}.{ext}",
            dpi=260,
            facecolor="white",
            bbox_inches="tight",
            pad_inches=0.045,
        )
    plt.close(fig)
    return dict(
        filename=filename,
        indicators=len(m),
        figure_width_inches=COUNTRY_FIGURE_WIDTH,
        figure_height_inches=height,
        x_limits=list(x_limits),
        variables=m.variable.tolist(),
    )


def main():
    effects = pd.read_csv(OUT / "marginal_associations.csv")
    contrasts = pd.read_csv(OUT / "moderator_contrasts.csv")
    models = pd.read_csv(OUT / "model_summary.csv")
    manifest = country_manifest(models)
    limits = shared_country_limits(effects, contrasts)
    personal_limits = shared_personal_limits(effects, contrasts)
    layouts = []
    plotted = []
    for category, filename, title in [
        ("Main", "country_moderators", "Selected country moderators"),
        ("Additional", "country_moderators_additional", "Additional country moderators"),
    ]:
        selected = manifest.loc[manifest.figure.eq(category)]
        layouts.append(
            compact_country_figure(effects, contrasts, selected, filename, title, limits)
        )
        plotted.extend(selected.variable)
    if len(plotted) != 56 or len(set(plotted)) != 56:
        raise ValueError("Every country indicator must appear exactly once.")
    layouts.append(
        continuous(
            effects.loc[effects.family.eq("Personal") & effects.condition.isin(["-1 SD", "+1 SD"])],
            contrasts,
            models,
            personal_limits,
        )
    )
    layouts.append(categorical(effects, contrasts, models, personal_limits))
    (FIG / "moderator_layout.json").write_text(json.dumps(layouts, indent=2), encoding="utf-8")
    print(f"Saved four portrait moderator figures; country limits: {limits}; "
          f"personal limits: {personal_limits}.")


if __name__ == "__main__":
    main()
