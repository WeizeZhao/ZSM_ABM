import os, sys

for _thread in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[_thread] = "1"
sys.dont_write_bytecode = True
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path
import analyze_nonlinearity as u
from analyze_nonlinearity import ShapeComparison as shape


"""Five-panel income/outcome and shape comparison with paired country-bootstrap CIs."""
PROJECT = "D:\\zerosumABM_paper"
BOOTSTRAP_REPETITIONS = 5000
RANDOM_SEED = 20261114
FIGURE_SIZE = (12.0, 8.2)
DPI = 300
REBUILD_CONFIDENCE_INTERVALS = False
SOURCE_ROOT = None
RED = "#C44E52"
BLUE = "#377EB8"
YELLOW = "#D9A126"
BLACK = "#202020"
BAND_ALPHA = 0.13

for key in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[key] = "1"
import hashlib, json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent / "Crosswave"
SOURCE = Path(SOURCE_ROOT) if SOURCE_ROOT else ROOT
RESULTS = ROOT / "Results/Income_combined"
FIGURES = ROOT / "Figures"
RESULTS.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(exist_ok=True)
sys.path.insert(0, str(SOURCE))
COHORTS = ["3", "5", "6", "Pooled"]
WAVE_LABELS = ["Wave 3", "Wave 5", "Wave 6", "Pooled"]
WAVE_COLORS = [RED, BLUE, YELLOW, BLACK]
OUTCOMES = ["zsm", "financial_satisfaction", "life_satisfaction"]
OUTCOME_COLORS = [RED, BLUE, YELLOW]
OUTCOME_LABELS = ["ZSM", "Financial dissatisfaction", "Life dissatisfaction"]
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 14,
        "svg.fonttype": "none",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
    }
)


def weighted_country_moments(q, pooled_equal):
    unit = q.wave.astype(str) + "_" + q.country
    c, levels = pd.factorize(q.country, sort=True)
    cell, _ = pd.factorize(unit, sort=True)
    w = q.weight.to_numpy(float, copy=True)
    if pooled_equal:
        w /= np.bincount(cell, weights=w)[cell]
        count = q[["country", "wave"]].drop_duplicates().groupby("country").size()
        w /= q.country.map(count).to_numpy()
    w /= w.mean()
    x = q[shape.TERMS[:3]].to_numpy(float)
    y = q[OUTCOMES].to_numpy(float)
    sx = np.stack(
        [np.bincount(c, weights=w * x[:, j], minlength=len(levels)) for j in range(3)], axis=1
    )
    sy = np.stack(
        [np.bincount(c, weights=w * y[:, j], minlength=len(levels)) for j in range(3)], axis=1
    )
    sw = np.bincount(c, weights=w, minlength=len(levels))
    return (sx, sy, sw, list(levels))


def build_confidence_data():
    files = [
        SOURCE / "Results/Data/prepared_crosswave.csv.gz",
        SOURCE / "Results/Income_outcomes/Data/life_satisfaction_items.csv.gz",
        SOURCE / "Results/Income_outcomes/curves.csv",
        SOURCE / "Results/Income_shape/Main_Pooled_joint_system.npz",
    ]
    signature = dict(
        bootstrap=BOOTSTRAP_REPETITIONS,
        seed=RANDOM_SEED,
        code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        inputs=[
            dict(path=str(f), bytes=f.stat().st_size, mtime_ns=f.stat().st_mtime_ns) for f in files
        ],
    )
    manifest = RESULTS / "confidence_manifest.json"
    curves_path = RESULTS / "relationship_curves.csv"
    normalized_path = RESULTS / "normalized_pooled_curves.csv"
    if (
        not REBUILD_CONFIDENCE_INTERVALS
        and manifest.exists()
        and curves_path.exists()
        and normalized_path.exists()
    ):
        if json.loads(manifest.read_text(encoding="utf-8")) == signature:
            return (pd.read_csv(curves_path, dtype={"cohort": str}), pd.read_csv(normalized_path))
    d = shape.prepare()
    rng = np.random.default_rng(RANDOM_SEED)
    rows = []
    source_curves = pd.read_csv(
        SOURCE / "Results/Income_outcomes/curves.csv", dtype={"cohort": str}
    )
    source_curves = source_curves[source_curves.scope.eq("Common outcomes")]
    grid = np.linspace(1.0, 10.0, shape.GRID_POINTS)
    basis = u.spline(grid, knots=shape.KNOTS)
    for cohort in COHORTS:
        q = d if cohort == "Pooled" else d[d.wave.eq(int(cohort))]
        s = shape.sufficient_statistics(q, pooled_equal=False)
        sx, sy, sw, levels = weighted_country_moments(q, False)
        if levels != s["countries"]:
            raise ValueError("Country order mismatch.")
        means_x = sx.sum(axis=0) / sw.sum()
        means_y = sy.sum(axis=0) / sw.sum()
        point = (basis - means_x) @ s["beta"][:, :3].T + means_y
        draws = np.empty((BOOTSTRAP_REPETITIONS, len(grid), 3))
        for b in range(BOOTSTRAP_REPETITIONS):
            counts = rng.multinomial(s["g"], np.full(s["g"], 1.0 / s["g"]))
            standardized, _, sd = shape.evaluate(s, counts)
            raw = standardized * sd[:, None]
            total = counts @ sw
            mx = counts @ sx / total
            my = counts @ sy / total
            draws[b] = (basis - mx) @ raw[:, :3].T + my
        lo, hi = np.quantile(draws, [0.025, 0.975], axis=0)
        for k, outcome in enumerate(OUTCOMES):
            old = source_curves[
                source_curves.cohort.eq(cohort) & source_curves.outcome.eq(outcome)
            ].sort_values("income")
            if not np.allclose(point[:, k], old.estimate, rtol=1e-08, atol=1e-09):
                raise ValueError(f"Original fitted curve was not reproduced: {cohort}, {outcome}.")
            for j, income in enumerate(grid):
                rows.append(
                    dict(
                        cohort=cohort,
                        outcome=outcome,
                        income=income,
                        estimate=point[j, k],
                        lo=lo[j, k],
                        hi=hi[j, k],
                        n=s["n"],
                        countries=s["g"],
                    )
                )
        print(f"Country-bootstrap intervals: {cohort}; N={s['n']}; countries={s['g']}", flush=True)
    model = np.load(SOURCE / "Results/Income_shape/Main_Pooled_joint_system.npz")
    beta = model["beta"][:, :3]
    bootstrap = model["bootstrap_beta"][:, :, :3]
    if BOOTSTRAP_REPETITIONS > len(bootstrap):
        raise ValueError(
            "Requested more normalized bootstrap draws than the stored model contains."
        )
    bootstrap = bootstrap[:BOOTSTRAP_REPETITIONS]
    signs = np.array([1.0, -1.0, -1.0])
    rank_basis = u.spline(np.arange(1.0, 11.0), knots=shape.KNOTS)
    point_sd = (rank_basis @ beta.T).std(axis=0, ddof=0)
    bootstrap_sd = np.einsum("rp,bkp->brk", rank_basis, bootstrap).std(axis=1, ddof=0)
    if np.any(bootstrap_sd <= 1e-12):
        raise ValueError("A normalized income profile has zero variance.")
    delta = basis - u.spline(1.0, knots=shape.KNOTS)
    point = delta @ beta.T / point_sd * signs
    samples = np.einsum("rp,bkp->brk", delta, bootstrap) / bootstrap_sd[:, None, :] * signs
    lo, hi = np.quantile(samples, [0.025, 0.975], axis=0)
    normalized = []
    for k, outcome in enumerate(OUTCOMES):
        for j, income in enumerate(grid):
            normalized.append(
                dict(outcome=outcome, income=income, estimate=point[j, k], lo=lo[j, k], hi=hi[j, k])
            )
    curves = pd.DataFrame(rows)
    normalized = pd.DataFrame(normalized)
    curves.to_csv(curves_path, index=False)
    normalized.to_csv(normalized_path, index=False)
    manifest.write_text(json.dumps(signature, indent=2), encoding="utf-8")
    return (curves, normalized)


def main():
    curves, normalized = build_confidence_data()
    metrics = pd.read_csv(SOURCE / "Results/Income_shape/shape_metrics.csv", dtype={"cohort": str})
    metrics = metrics[
        metrics.scope.eq("Main")
        & metrics.cohort.eq("Pooled")
        & metrics.metric.eq("nonlinear_share")
    ].set_index("outcome")
    fig = plt.figure(figsize=FIGURE_SIZE)
    outer = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.03], hspace=0.5)
    top = outer[0].subgridspec(1, 3, wspace=0.32)
    bottom = outer[1].subgridspec(1, 2, wspace=0.32)
    axes = [fig.add_subplot(top[0, j]) for j in range(3)]
    axes += [fig.add_subplot(bottom[0, j]) for j in range(2)]
    titles = ["Zero-sum mindset", "Financial satisfaction", "Life satisfaction"]
    for j, (ax, outcome, title) in enumerate(zip(axes[:3], OUTCOMES, titles)):
        for cohort, color, label in zip(COHORTS, WAVE_COLORS, WAVE_LABELS):
            q = curves[curves.cohort.eq(cohort) & curves.outcome.eq(outcome)].sort_values("income")
            ax.fill_between(
                q.income.to_numpy(),
                q.lo.to_numpy(),
                q.hi.to_numpy(),
                color=color,
                alpha=BAND_ALPHA,
                lw=0,
            )
            ax.plot(
                q.income,
                q.estimate,
                color=color,
                lw=2.25 if cohort == "Pooled" else 1.7,
                label=label,
                zorder=4 if cohort == "Pooled" else 3,
            )
        ax.set_title(f"{chr(65 + j)}  {title}", loc="left", fontweight="bold", fontsize=14, pad=10)
        ax.set(
            xlabel="Income category",
            ylabel="Adjusted score (1-10)",
            xticks=range(1, 11),
            xlim=(0.8, 10.2),
        )
        if outcome in ["financial_satisfaction", "life_satisfaction"]:
            ax.invert_xaxis()
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.grid(alpha=0.14, lw=0.6)
        ax.margins(y=0.05)
    ax = axes[3]
    for outcome, color, label in zip(OUTCOMES, OUTCOME_COLORS, OUTCOME_LABELS):
        q = normalized[normalized.outcome.eq(outcome)].sort_values("income")
        ax.fill_between(
            q.income.to_numpy(),
            q.lo.to_numpy(),
            q.hi.to_numpy(),
            color=color,
            alpha=BAND_ALPHA,
            lw=0,
        )
        ax.plot(q.income, q.estimate, color=color, lw=2.0, label=label)
    ax.axhline(0, color="#a5a5a5", lw=0.8)
    ax.set_title(
        "D  Comparing shape at equal amplitude", loc="left", fontweight="bold", fontsize=14, pad=10
    )
    ax.set(
        xlabel="Income category",
        ylabel="Change from category 1\n(profile SD units)",
        xticks=range(1, 11),
        xlim=(0.8, 10.2),
    )
    ax.legend(frameon=False, loc="lower left", fontsize=12)
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.grid(alpha=0.14, lw=0.6)
    ax = axes[4]
    for j, (outcome, color) in enumerate(zip(OUTCOMES, OUTCOME_COLORS)):
        row = metrics.loc[outcome]
        ax.bar(j, row.estimate, color=color, width=0.56, alpha=0.95, zorder=3)
        ax.errorbar(
            j,
            row.estimate,
            yerr=[[row.estimate - row.lo], [row.hi - row.estimate]],
            fmt="none",
            c=BLACK,
            capsize=4,
            lw=1.2,
            zorder=4,
        )
        ax.text(j, row.hi + 0.023, f"{row.estimate:.1%}", ha="center", fontsize=12)
    ax.set_title(
        "E  Relative contribution of nonlinearity",
        loc="left",
        fontweight="bold",
        fontsize=14,
        pad=10,
    )
    ax.set(
        xticks=range(3),
        xticklabels=["ZSM", "Financial\nsatisfaction", "Life\nsatisfaction"],
        ylabel="Nonlinear share of income fit",
        ylim=(0, max(0.4, float(metrics.hi.max()) + 0.09)),
    )
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.grid(axis="y", alpha=0.14, lw=0.6, zorder=0)
    handles = [
        Line2D([], [], color=color, lw=2.0, label=label)
        for color, label in zip(WAVE_COLORS, WAVE_LABELS)
    ]
    fig.legend(
        handles=handles,
        ncol=4,
        frameon=False,
        loc="center",
        bbox_to_anchor=(0.5, 0.535),
        handlelength=3.0,
        columnspacing=2.2,
    )
    fig.subplots_adjust(left=0.07, right=0.985, top=0.955, bottom=0.1)
    for extension in ["png", "svg", "pdf"]:
        fig.savefig(
            FIGURES / f"income_relationships_shape_combined.{extension}",
            dpi=DPI,
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(fig)
    (RESULTS / "figure_notes.md").write_text(
        "# Five-panel income relationships and shape comparison\n\nA-C use original survey weights and available controls within each country-wave. At most two wholly unavailable control domains are omitted within that survey; all measured required items use complete cases. Confidence intervals are pointwise 95% percentile intervals from 5,000 paired country bootstrap draws. For A-C, country-level raw means and the full regression are recomputed in each draw, so intervals include uncertainty in sample-standardized levels. Country-wave fixed effects and original survey-weight ratios are preserved.\n\nB and C display income categories from 10 to 1, left to right.\n\nD shows equal-amplitude normalized point curves. Each stored country-bootstrap income profile is normalized by its own profile SD before constructing pointwise intervals; satisfaction is reverse-scored. The common category-1 anchor is zero in both estimates and draws.\n\nE shows nonlinear-share estimates and their percentile intervals. All three outcomes are fitted on the identical eligible sample; controls are age, age squared, sex, education, marital/employment status and ideology wherever measured.\n\nPalette: red #C44E52, blue #377EB8, yellow #D9A126, black #202020. A-C color identifies waves; D-E color identifies outcomes, with separate legends.\n",
        encoding="utf-8",
    )
    print(FIGURES / "income_relationships_shape_combined.png")


if __name__ == "__main__":
    main()
