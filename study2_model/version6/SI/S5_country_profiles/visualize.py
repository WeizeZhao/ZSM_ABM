"""Plot all national curves underlying the Version 6 full-range gradient comparison."""
from pathlib import Path
import json
import sys

import matplotlib
if "IPython" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.stats import t

ROOT = Path(__file__).resolve().parent
import os
CODES = Path(os.environ.get("ZSM_CODES", ROOT.parents[3]))
STUDY1 = CODES / "study1_empirical"
FOREST = STUDY1 / "Results/CountryForest"
MODEL = ROOT.parents[1] / "part2/Results"
sys.dont_write_bytecode = True
sys.path.insert(0, str(STUDY1))
from analyze_nonlinearity import RB, spline

OBS_COLOR = "#25597b"
MODEL_COLOR = "#bc503e"
GRID = np.linspace(1, 10, 181)
INTEGERS = np.arange(1, 11)
PANEL_ROWS, PANEL_COLUMNS = 5, 5


def build_curves():
    cfg = json.loads((MODEL / "settings.json").read_text(encoding="utf-8"))
    checks = pd.read_csv(MODEL / "country_predictions.csv").set_index("country", verify_integrity=True)
    countries = pd.read_csv(MODEL / "country_calibration.csv").set_index("country", verify_integrity=True)
    empirical = pd.read_csv(FOREST / "country_predictions.csv").pivot(
        index="country", columns="income", values="estimate")
    with np.load(MODEL / "Inputs/survey_projections.npz") as design:
        country_map, mass = design["country_map"], design["mass"]
    with np.load(ROOT / "Results/projected_profiles.npz") as archive:
        isos, profiles, archived_slopes = archive["countries"], archive["profiles"], archive["gradients"]
    np.testing.assert_array_equal(isos, countries.index.to_numpy())
    nseeds = profiles.shape[0]
    pred_beta = cfg["OBSERVATION_SCALE"] * np.einsum("cik,sck->sci", country_map, profiles)

    # The country intercept and all fixed respondent controls cancel in this contrast.
    basis = spline(GRID) - spline(1)
    knots_at_integers = np.flatnonzero(np.isin(GRID, INTEGERS))
    np.testing.assert_array_equal(GRID[knots_at_integers], INTEGERS)
    slope_weights = (INTEGERS - INTEGERS.mean()) / np.sum((INTEGERS - INTEGERS.mean())**2)
    slope_basis = slope_weights @ basis[knots_at_integers]
    np.testing.assert_allclose(pred_beta @ slope_basis, archived_slopes, rtol=0, atol=1e-10)
    panels, tabular = {}, []
    selected = checks.loc[checks.included].sort_values(["observed", "country"])
    for rank, (iso, row) in enumerate(selected.iterrows(), 1):
        c = countries.index.get_loc(iso)
        with np.load(FOREST / "models" / f"{iso}.npz") as fit:
            terms = fit["terms"].tolist()
            indices = [terms.index(term) for term in RB]
            beta = fit["beta"][indices]
            cov = fit["covariance"][np.ix_(indices, indices)]
            survey_critical = t.ppf(.975, fit["df"].item())
        observed = basis @ beta
        observed_se = np.sqrt(np.maximum(0, np.einsum("xi,ij,xj->x", basis, cov, basis)))
        pred_curves = pred_beta[:, c] @ basis.T
        predicted = pred_curves.mean(axis=0)
        mc_half = t.ppf(.975, nseeds-1) * pred_curves.std(axis=0, ddof=1) / np.sqrt(nseeds)
        obs10, pred10 = observed[knots_at_integers], predicted[knots_at_integers]
        actual = empirical.loc[iso, INTEGERS].to_numpy()
        np.testing.assert_allclose(obs10, actual - actual[0], rtol=0, atol=1e-10)
        np.testing.assert_allclose([slope_weights @ obs10, slope_weights @ pred10],
                                   [row.observed, row.predicted], rtol=0, atol=1e-9)
        np.testing.assert_allclose(np.sqrt(slope_basis @ cov @ slope_basis),
                                   row.observed_se, rtol=0, atol=1e-9)
        unsupported = INTEGERS[mass[c] == 0]
        name = countries.loc[iso, "country_name"]
        panels[iso] = (name, observed, predicted, row.observed, row.predicted, unsupported)
        tabular.append(pd.DataFrame({
            "sort_rank": rank, "country": iso, "country_name": name, "respondents": int(row.n),
            "income": INTEGERS, "survey_weight_share": mass[c],
            "wvs_relative_to_1": obs10,
            "wvs_lower95": (observed - survey_critical * observed_se)[knots_at_integers],
            "wvs_upper95": (observed + survey_critical * observed_se)[knots_at_integers],
            "model_relative_to_1": pred10,
            "model_mc_lower95": (predicted - mc_half)[knots_at_integers],
            "model_mc_upper95": (predicted + mc_half)[knots_at_integers],
            "wvs_full_range_slope": row.observed, "model_full_range_slope": row.predicted}))
    if len(panels) != int(checks.included.sum()) or "MAR" in panels:
        raise ValueError("The fitted curves must cover the eligible countries of the main gradient check.")
    return panels, pd.concat(tabular, ignore_index=True)


def draw_page(codes, panels, number, limits):
    fig, axes = plt.subplots(PANEL_ROWS, PANEL_COLUMNS, figsize=(12.8, 7.4), sharex=True, sharey=True)
    fig.subplots_adjust(left=.063, right=.994, bottom=.082, top=.921, wspace=.15, hspace=.79)
    handles = [Line2D([], [], color=OBS_COLOR, lw=1.9, label="WVS fit"),
               Line2D([], [], color=MODEL_COLOR, lw=1.9, ls="--", label="Model prediction")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, 1.005), ncol=2,
               frameon=False, handlelength=2.8, fontsize=10)
    for ax, iso in zip(axes.flat, codes):
        name, observed, predicted, obs_slope, pred_slope, unsupported = panels[iso]
        ax.axhline(0, color=".84", lw=.65, zorder=0)
        ax.plot(GRID, observed, color=OBS_COLOR, lw=1.65)
        ax.plot(GRID, predicted, color=MODEL_COLOR, lw=1.65, ls="--")
        if len(unsupported):
            ax.plot(unsupported, observed[np.isin(GRID, unsupported)], "o", ms=4, mfc="white",
                    mec=OBS_COLOR, mew=1, clip_on=False, linestyle="none")
        ax.text(0, 1.245, name, transform=ax.transAxes, ha="left", va="bottom",
                fontsize=10.3, fontweight="semibold")
        slopes = f"{obs_slope:+.3f}  /  {pred_slope:+.3f}".replace("-", "\N{MINUS SIGN}")
        ax.text(0, 1.035, slopes, transform=ax.transAxes, ha="left", va="bottom",
                color=".28", fontsize=8.3)
        ax.set(xlim=(.95, 10.05), ylim=limits, xticks=[1, 5, 10], yticks=[-2, 0, 2])
        ax.tick_params(axis="x", labelbottom=True)
        ax.tick_params(length=2.4, pad=1.5, labelsize=8)
    for ax in axes.flat[len(codes):]:
        ax.set_visible(False)
    fig.supxlabel("WVS income category", y=.013, fontsize=10.5)
    fig.supylabel("Fitted ZSM relative to income category 1 (WVS points)", x=.013, fontsize=10.5)
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / "Figures" / f"country_income_profiles_{number}.{ext}", dpi=300,
                    facecolor="white")
    if "IPython" not in sys.modules:
        plt.close(fig)


def main():
    panels, results = build_curves()
    (ROOT / "Results").mkdir(exist_ok=True)
    (ROOT / "Figures").mkdir(exist_ok=True)
    results.to_csv(ROOT / "Results/country_income_profiles.csv", index=False)
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42, "axes.linewidth": .55,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": ".48", "xtick.color": ".3", "ytick.color": ".3"})
    all_curves = np.asarray([(panel[1], panel[2]) for panel in panels.values()])
    limits = (np.floor(all_curves.min() * 2) / 2, np.ceil(all_curves.max() * 2) / 2 + .08)
    codes = list(panels)
    page_size = PANEL_ROWS * PANEL_COLUMNS
    for first in range(0, len(codes), page_size):
        draw_page(codes[first:first + page_size], panels, first // page_size + 1, limits)
    if "IPython" in sys.modules:
        plt.show()
    print(f"Validated and plotted {len(panels)} countries and {len(results)} category contrasts.")


if __name__ == "__main__":
    main()
