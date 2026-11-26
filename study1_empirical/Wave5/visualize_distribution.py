WAVE = 5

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

import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox
from textwrap import fill
import json
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, FormatStrFormatter


def save_figure(fig, name, dpi=240):
    folder = Path(__file__).resolve().parent / "Figures"
    folder.mkdir(exist_ok=True)
    for extension in ["png", "pdf"]:
        fig.savefig(folder / f"{name}.{extension}", dpi=dpi,
                    facecolor="white", bbox_inches="tight")


class DistributionFigures:
    """Distributional-context curves and adjusted country-gradient plots."""

    @staticmethod
    def label_countries(ax, data):
        """Place country labels near the largest samples, avoiding text collisions."""
        fig = ax.figure
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        area = ax.get_window_extent(renderer)
        points = ax.transData.transform(data[["x", "y"]].to_numpy(float))
        obstacles = [Bbox.from_bounds(x - 4, y - 4, 8, 8) for x, y in points]
        placed = []
        offsets = [
            (4, 4),
            (4, -4),
            (-4, 4),
            (-4, -4),
            (5, 11),
            (5, -11),
            (-5, 11),
            (-5, -11),
            (13, 3),
            (13, -3),
            (-13, 3),
            (-13, -3),
            (4, 19),
            (4, -19),
            (-4, 19),
            (-4, -19),
            (20, 9),
            (20, -9),
            (-20, 9),
            (-20, -9),
            (5, 27),
            (5, -27),
            (-5, 27),
            (-5, -27),
        ]
        for _, row in data.nlargest(DistributionFigures.LABEL_LARGEST_COUNTRIES, "n").iterrows():
            best = None
            for dx, dy in offsets:
                text = ax.annotate(
                    row.country,
                    (row.x, row.y),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    fontsize=6.7,
                    ha="left" if dx > 0 else "right",
                    va="bottom" if dy > 0 else "top",
                )
                box = text.get_window_extent(renderer).expanded(1.12, 1.16)
                outside = (
                    box.x0 < area.x0 + 1
                    or box.x1 > area.x1 - 1
                    or box.y0 < area.y0 + 1
                    or (box.y1 > area.y1 - 1)
                )
                score = (
                    1000 * sum((box.overlaps(other) for other in placed))
                    + 10000 * outside
                    + 10 * sum((box.overlaps(p) for p in obstacles))
                    + 0.01 * (dx * dx + dy * dy)
                )
                text.remove()
                if best is None or score < best[0]:
                    best = (score, dx, dy, box)
            _, dx, dy, box = best
            ax.annotate(
                row.country,
                (row.x, row.y),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=6.7,
                ha="left" if dx > 0 else "right",
                va="bottom" if dy > 0 else "top",
                arrowprops=(
                    {"arrowstyle": "-", "color": "#7D8790", "lw": 0.4, "shrinkA": 1, "shrinkB": 4}
                    if max(abs(dx), abs(dy)) >= 10
                    else None
                ),
                zorder=5,
            )
            placed.append(box)

    @staticmethod
    def main():
        u.style()
        out = Path(__file__).resolve().parent / "Results" / "Fairness"
        curves = pd.read_csv(out / "conditional_curves.csv")
        gradients = pd.read_csv(out / "conditional_gradients.csv")
        fig, axes = plt.subplots(2, 2, figsize=(10.3, 7.3))
        for column, variable in enumerate(["gini_disp", "abs_red"]):
            ax = axes[0, column]
            for condition in ["-1 SD", "+1 SD"]:
                q = curves[curves.variable.eq(variable) & curves.condition.eq(condition)]
                color = DistributionFigures.COLORS[variable][condition]
                label = ("Lower" if condition == "-1 SD" else "Higher") + (
                    " disposable Gini" if variable == "gini_disp" else " redistribution"
                )
                ax.plot(q.income, q.relative_estimate, color=color, label=label, linewidth=1.8)
                ax.fill_between(q.income, q.relative_lo, q.relative_hi, color=color, alpha=0.16)
            ax.set_title(
                ["A  Disposable-income inequality", "B  Redistribution"][column],
                loc="left",
                fontweight="bold",
            )
            ax.axhline(0, color="#A1A5AA", linewidth=0.65)
            ax.set_xlabel("Reported household income category")
            ax.set_ylabel("Predicted ZSM relative to category 1")
            ax.set_xticks(range(1, 11))
            ax.legend(frameon=False, fontsize=8.5)
            ax = axes[1, column]
            for condition, offset in [("-1 SD", -0.08), ("+1 SD", 0.08)]:
                q = gradients[
                    gradients.variable.eq(variable)
                    & gradients.method.eq("adjacent")
                    & gradients.condition.eq(condition)
                ]
                q = q.set_index("band").loc[list(u.BANDS)]
                ax.errorbar(
                    np.arange(2) + offset,
                    q.estimate,
                    yerr=np.stack([q.estimate - q.lo, q.hi - q.estimate]),
                    fmt="o",
                    color=DistributionFigures.COLORS[variable][condition],
                    capsize=3,
                    markersize=5,
                )
            ax.axhline(0, color="#8B9199", linestyle="--", linewidth=0.8)
            ax.set_xticks([0, 1], ["Income 1-5", "Income 6-10"])
            ax.set_xlim(-0.4, 1.4)
            ax.set_ylabel("ZSM change per income-category step")
            ax.set_title(
                [
                    "C  Conditional gradients: inequality",
                    "D  Conditional gradients: redistribution",
                ][column],
                loc="left",
                fontweight="bold",
                fontsize=10.2,
            )
        fig.tight_layout(rect=(0, 0, 1, 1), h_pad=2.0)
        save_figure(fig, "distributional_environments", DistributionFigures.DPI)
        plt.close(fig)
        path = out / "country_meta_curves.csv"
        if path.exists():
            lines = pd.read_csv(path)
            dots = pd.read_csv(out / "country_meta_points.csv")
            fig, axes = plt.subplots(2, 3, figsize=(13, 7.1))
            label_sets = []
            for row, variable in enumerate(["gini_disp", "abs_red"]):
                for col, band in enumerate(["Income 1-10", "Income 1-5", "Income 6-10"]):
                    ax = axes[row, col]
                    q = dots[dots.variable.eq(variable) & dots.band.eq(band)]
                    line = lines[lines.variable.eq(variable) & lines.band.eq(band)]
                    size = 18 + 50 * np.sqrt(q.n / q.n.max())
                    ax.scatter(
                        q.x,
                        q.y,
                        s=size,
                        color="#527CAD",
                        edgecolor="white",
                        linewidth=0.5,
                        alpha=0.8,
                    )
                    label_sets.append((ax, q))
                    ax.plot(line.x, line.estimate, color="#C54B4B", linewidth=1.6)
                    ax.fill_between(line.x, line.lo, line.hi, color="#C54B4B", alpha=0.15)
                    ax.axhline(0, color="#8B9199", linestyle="--", linewidth=0.7)
                    ax.set_xlabel(
                        "Disposable-income Gini"
                        if variable == "gini_disp"
                        else "Absolute redistribution (Gini points)"
                    )
                    ax.set_ylabel("GDP-adjusted income--ZSM slope")
                    ax.set_title(f"{'ABCDEF'[row * 3 + col]}  {band}", loc="left", weight="bold")
                    ax.margins(x=0.09, y=0.1)
            fig.tight_layout(rect=(0, 0, 1, 1), h_pad=1.7)
            for ax, data in label_sets:
                DistributionFigures.label_countries(ax, data)
            save_figure(fig, "distributional_country_gradients", DistributionFigures.DPI)
            plt.close(fig)
        print("Saved distributional-context figures as PNG and PDF.")


DistributionFigures.DPI = 260
DistributionFigures.LABEL_LARGEST_COUNTRIES = 15
DistributionFigures.COLORS = {
    "gini_disp": {"-1 SD": "#2878B5", "+1 SD": "#CA4C4C"},
    "abs_red": {"-1 SD": "#CA4C4C", "+1 SD": "#2878B5"},
}
sys.path.insert(0, str(Path(__file__).resolve().parent))
matplotlib.use("Agg")


class ForestFigure:
    """Country forest with separate group and country scales."""

    @staticmethod
    def limits_for(results, requested):
        """Include zero and every 99% interval without clipping estimates."""
        lo = min(float(results.lo99.min()), 0.0)
        hi = max(float(results.hi99.max()), 0.0)
        if requested is None:
            padding = 0.065 * (hi - lo)
            return (lo - padding, hi + padding)
        limits = tuple(requested)
        if len(limits) != 2 or limits[0] >= limits[1] or limits[0] > lo or (limits[1] < hi):
            raise ValueError(
                "Axis limits must include zero and every 99% interval in their section."
            )
        return limits

    @staticmethod
    def draw_estimate(ax, result, y, summary=False):
        colors = ForestFigure.GRAY if summary else ForestFigure.BLUE
        for level, width in [(99, 1.25), (95, 2.4), (90, 3.8)]:
            ax.hlines(
                y,
                result["lo" + str(level)],
                result["hi" + str(level)],
                color=colors[level],
                linewidth=width,
                zorder=3,
            )
        ax.plot(
            result.estimate,
            y,
            marker="D" if summary else "s",
            markersize=4.8 if summary else 3.7,
            linestyle="none",
            markerfacecolor=colors[90] if summary else "white",
            markeredgecolor=colors[90],
            markeredgewidth=0.85,
            zorder=4,
        )

    @staticmethod
    def style_axis(ax, limits, count, summary=False):
        ax.set_xlim(limits)
        ax.set_ylim(count - 0.35, -0.8)
        ax.axvline(0, color="#C64C4C", linestyle="--", linewidth=0.85, zorder=2.5)
        ax.grid(axis="x", color="#E8EDF2", linewidth=0.6, zorder=0)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f" if summary else "%.1f"))
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_color("#A8B4BF")
        ax.tick_params(axis="y", length=0)
        ax.set_yticks([])
        ax.set_xlabel(
            ("Mean ZSM change" if summary else "ZSM change") + " per income-category step",
            fontsize=8.5,
            labelpad=9,
        )

    @staticmethod
    def main():
        countries = pd.read_csv(ForestFigure.OUT / "country_samples.csv").sort_values("sort_rank")
        gradients = pd.read_csv(ForestFigure.OUT / "country_gradients.csv")
        summaries = pd.read_csv(ForestFigure.OUT / "summary_gradients.csv")
        design = json.loads((ForestFigure.OUT / "design.json").read_text(encoding="utf-8"))
        summary_rows = [
            dict(kind="estimate", row_id="all", y=0.0, label=f"All countries (K={len(countries)})")
        ]
        y = 1.45
        groupings = [
            ("GDP PER CAPITA", "gdp", ["low", "middle", "high"]),
            ("DISPOSABLE-INCOME GINI", "gini", ["low", "middle", "high"]),
            ("ABSOLUTE REDISTRIBUTION", "redistribution", ["low", "high"]),
        ]
        for grouping, prefix, levels in groupings:
            summary_rows.append(dict(kind="header", y=y, label=grouping))
            y += 0.8
            for level in levels:
                row_id = prefix + "_" + level
                k = int(summaries.loc[summaries.row_id.eq(row_id), "countries"].iloc[0])
                label = (
                    f"{level.title()} tercile"
                    if len(levels) == 3
                    else f"{level.title()} redistribution"
                )
                summary_rows.append(
                    dict(kind="estimate", row_id=row_id, y=y, label=f"{label} (K={k})")
                )
                y += 1.0
            y += 0.35
        summary_count = max((r["y"] for r in summary_rows)) + 0.8
        summary_height = ForestFigure.ROW_HEIGHT * (summary_count + 0.45)
        country_height = ForestFigure.ROW_HEIGHT * (len(countries) + 0.45)
        top_margin, section_gap, bottom_margin = (0.95, 1.12, 1.15)
        height = top_margin + summary_height + section_gap + country_height + bottom_margin
        fig = plt.figure(figsize=(ForestFigure.FIGURE_WIDTH, height))
        left, right, horizontal_gap = (0.285, 0.985, 0.026)
        width = (right - left - 2 * horizontal_gap) / 3
        country_bottom = bottom_margin / height
        summary_bottom = (bottom_margin + country_height + section_gap) / height
        summary_axes, country_axes = ([], [])
        for col in range(3):
            x = left + col * (width + horizontal_gap)
            summary_axes.append(
                fig.add_axes(
                    [x, summary_bottom, width, summary_height / height],
                    sharex=summary_axes[0] if col else None,
                )
            )
            country_axes.append(
                fig.add_axes(
                    [x, country_bottom, width, country_height / height],
                    sharex=country_axes[0] if col else None,
                )
            )
        summary_limits = ForestFigure.limits_for(summaries, ForestFigure.SUMMARY_X_LIMITS)
        country_limits = ForestFigure.limits_for(gradients, ForestFigure.COUNTRY_X_LIMITS)
        for col, band in enumerate(ForestFigure.BANDS):
            top, bottom = (summary_axes[col], country_axes[col])
            ForestFigure.style_axis(top, summary_limits, summary_count, summary=True)
            ForestFigure.style_axis(bottom, country_limits, len(countries))
            top.set_title(
                f"{'ABC'[col]}  {band}", loc="left", fontweight="bold", fontsize=12, pad=13
            )
            bottom.set_title(band, loc="left", fontsize=10.5, fontweight="bold", pad=14)
            group_estimates = summaries[summaries.band.eq(band)].set_index("row_id")
            for row in summary_rows:
                if row["kind"] == "header":
                    top.axhline(row["y"] + 0.27, color="#B9C5CF", linewidth=0.7, zorder=0)
                else:
                    top.axhline(row["y"], color="#EBEFF3", linewidth=0.45, zorder=0)
                    if row["row_id"] == "all":
                        top.axhspan(-0.43, 0.43, color="#F0F4F7", zorder=0)
                    ForestFigure.draw_estimate(
                        top, group_estimates.loc[row["row_id"]], row["y"], summary=True
                    )
                if col == 0:
                    bold = row["kind"] == "header" or row.get("row_id") == "all"
                    top.text(
                        -0.035,
                        row["y"],
                        row["label"],
                        ha="right",
                        va="center",
                        transform=top.get_yaxis_transform(),
                        clip_on=False,
                        fontsize=8.5 if row["kind"] == "header" else ForestFigure.FONT_SIZE,
                        color="#334557" if row["kind"] == "header" else "#17212B",
                        fontweight="bold" if bold else "normal",
                    )
            estimates = gradients[gradients.band.eq(band)].set_index("country")
            for i, (_, country) in enumerate(countries.iterrows()):
                bottom.axhline(i, color="#EBEFF3", linewidth=0.45, zorder=0)
                ForestFigure.draw_estimate(bottom, estimates.loc[country.country], i)
                if col == 0:
                    label = country.country_name + (
                        f" ({country.country})" if ForestFigure.SHOW_COUNTRY_CODES else ""
                    )
                    extrapolated = gradients.loc[
                        gradients.country.eq(country.country), "extrapolated"
                    ].any()
                    if ForestFigure.SHOW_EXTRAPOLATION_MARK and extrapolated:
                        label += " *"
                    bottom.text(
                        -0.035,
                        i,
                        label,
                        ha="right",
                        va="center",
                        transform=bottom.get_yaxis_transform(),
                        clip_on=False,
                        fontsize=ForestFigure.FONT_SIZE,
                    )
        fig.suptitle(
            "Income-ZSM gradients", x=0.035, y=0.99, ha="left", fontsize=16, fontweight="bold"
        )
        fig.text(
            0.035,
            summary_bottom + summary_height / height + 0.018,
            "COUNTRY-GROUP MEANS",
            fontsize=9,
            fontweight="bold",
            color="#334557",
        )
        fig.text(
            0.035,
            country_bottom + country_height / height + 0.014,
            "INDIVIDUAL COUNTRIES",
            fontsize=9,
            fontweight="bold",
            color="#334557",
        )
        handles = [
            Line2D([0], [0], color=ForestFigure.BLUE[level], linewidth=width, label=f"{level}% CI")
            for level, width in [(99, 1.25), (95, 2.4), (90, 3.8)]
        ]
        handles += [
            Line2D(
                [0],
                [0],
                color=ForestFigure.GRAY[90],
                marker="D",
                linestyle="none",
                markersize=4.8,
                label="REML pooled slope",
            ),
            Line2D(
                [0],
                [0],
                color=ForestFigure.BLUE[90],
                marker="s",
                markerfacecolor="white",
                linestyle="none",
                markersize=4,
                label="Country estimate",
            ),
        ]
        legend = fig.legend(
            handles=handles,
            loc="lower center",
            bbox_to_anchor=(0.64, 0.18 / height),
            frameon=False,
            ncol=5,
            fontsize=8.3,
            columnspacing=1.3,
        )
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for ax in country_axes:
            if (
                ax.xaxis.label.get_window_extent(renderer).y0
                < legend.get_window_extent(renderer).y1 + 5
            ):
                raise ValueError("Country x-axis labels overlap the legend.")
        layout = dict(
            summary_x_limits=list(summary_limits),
            country_x_limits=list(country_limits),
            separate_summary_country_x_axes=True,
            summary_rows=sum((r["kind"] == "estimate" for r in summary_rows)),
            country_rows=len(countries),
        )
        (ForestFigure.OUT / "figure_layout.json").write_text(
            json.dumps(layout, indent=2), encoding="utf-8"
        )
        for ext in ["png", "pdf"]:
            fig.savefig(
                ForestFigure.FIG / f"country_income_zsm_forest.{ext}",
                dpi=ForestFigure.DPI,
                facecolor="white",
            )
        plt.close(fig)
        print("Saved country_income_zsm_forest.png and .pdf", flush=True)
        print(json.dumps(layout), flush=True)


ForestFigure.DPI = 260
ForestFigure.FIGURE_WIDTH = 15.0
ForestFigure.ROW_HEIGHT = 0.235
ForestFigure.FONT_SIZE = 9.0
ForestFigure.SUMMARY_X_LIMITS = None
ForestFigure.COUNTRY_X_LIMITS = None
ForestFigure.SHOW_COUNTRY_CODES = True
ForestFigure.SHOW_EXTRAPOLATION_MARK = True
matplotlib.use("Agg")
ForestFigure.ROOT = Path(__file__).resolve().parent
ForestFigure.OUT = ForestFigure.ROOT / "Results/CountryForest"
ForestFigure.FIG = ForestFigure.ROOT / "Figures"
ForestFigure.FIG.mkdir(exist_ok=True)
ForestFigure.BANDS = ["Income 1-10", "Income 1-5", "Income 6-10"]
ForestFigure.BLUE = {99: "#C9E3F1", 95: "#79B5D8", 90: "#2878B5"}
ForestFigure.GRAY = {99: "#CBD5DF", 95: "#8493A2", 90: "#273F55"}
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": ForestFigure.FONT_SIZE,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "axes.unicode_minus": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def main():
    with plt.rc_context({"axes.unicode_minus": True}):
        DistributionFigures.main()
    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.0,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "axes.unicode_minus": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    ):
        ForestFigure.main()


if __name__ == "__main__":
    main()
