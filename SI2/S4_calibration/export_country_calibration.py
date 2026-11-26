"""Export the national calibration estimates and observations used in Study 2."""

from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
PART2 = HERE.parents[1] / "study2_model" / "version5" / "part2" / "Results"
OUT = HERE / "Results"
INDICATORS = {
    "food": "wvs_food_shortage_pct",
    "medical": "wvs_medical_shortage_pct",
    "cash": "wvs_cash_shortage_pct",
    "savings": "wvs_drew_on_savings_pct",
    "findex_saving": "findex_saved_pct",
    "findex": "findex_lacked_emergency_funds_pct",
    "ilo": "ilo_vulnerable_employment_pct",
}


def country_series():
    inputs = PART2 / "Inputs"
    resources = pd.read_csv(
        inputs / "countries52.csv",
        usecols=["country", "country_name", "year", "gini_disp", "omega"],
    ).set_index("country", verify_integrity=True)
    demand = pd.read_csv(inputs / "country_sigma_calibration.csv").set_index(
        "country", verify_integrity=True
    )
    if set(resources.index) != set(demand.index):
        raise ValueError("The resource and demand inputs cover different countries.")
    countries = resources.join(demand[["nu", "sigma"]], validate="one_to_one")
    with np.load(inputs / "model_inputs52.npz") as archive:
        grid = archive["resource"]
    countries["median_demand_outside_grid"] = (
        (countries.nu < grid.min(axis=1)) | (countries.nu > grid.max(axis=1))
    )

    points = pd.read_csv(PART2 / "external_validation_countries.csv")
    rates = points.pivot(index="country", columns="indicator", values="external_pct")
    below = points[["country", "below_threshold_pct"]].drop_duplicates().set_index(
        "country", verify_integrity=True
    )
    countries = countries.join(below).join(rates[list(INDICATORS)].rename(columns=INDICATORS))

    cells = pd.read_csv(PART2 / "financial_calibration.csv").query("weight > 0").copy()
    if cells.observed.isna().any():
        raise ValueError("A positive-weight income category has no financial satisfaction rate.")
    cells["weighted_low"] = cells.weight * cells.observed
    totals = cells.groupby("country")[["weighted_low", "weight"]].sum()
    countries["wvs_low_satisfaction_pct"] = 100 * totals.weighted_low / totals.weight

    groups = pd.read_csv(PART2 / "findex_income_groups.csv").set_index("country")
    countries = countries.join(groups.drop(columns="year"), validate="one_to_one")
    ilo_year = points.loc[points.indicator == "ilo"].set_index("country").source_year
    countries["ilo_year"] = ilo_year.astype("Int64")
    countries["findex_year"] = countries.pop("findex_year").astype("Int64")

    # Reproduce the correlations for all seven national indicators and the three
    # income-group comparisons from the assembled country rows.
    checks = pd.read_csv(PART2 / "external_validation_summary.csv").set_index("indicator")
    for key, column in INDICATORS.items():
        pairs = countries[["below_threshold_pct", column]].dropna()
        if len(pairs) != checks.loc[key, "countries"]:
            raise ValueError(f"Unexpected number of observations for {key}.")
        np.testing.assert_allclose(pairs.corr().iloc[0, 1], checks.loc[key, "pearson_r"])
    group_checks = pd.read_csv(PART2 / "findex_income_correlations.csv").set_index("comparison")
    for label, key in [("Bottom 40%", "bottom40"), ("Top 60%", "top60"), ("Bottom − top", "gap")]:
        pairs = countries[[f"model_{key}", f"survey_{key}"]].dropna()
        if len(pairs) != group_checks.loc[label, "countries"]:
            raise ValueError(f"Unexpected number of observations for {label}.")
        np.testing.assert_allclose(pairs.corr().iloc[0, 1], group_checks.loc[label, "pearson_r"])
    return countries.sort_values("country_name")


def write_table(countries):
    OUT.mkdir(parents=True, exist_ok=True)
    countries.to_csv(OUT / "country_calibration.csv", encoding="utf-8")
    columns = [
        "gini_disp", "omega", "nu", "sigma", "below_threshold_pct",
        "wvs_low_satisfaction_pct", *INDICATORS.values(), "model_gap", "survey_gap",
    ]
    rows = []
    for row in countries.itertuples():
        cells = [row.country_name.replace("&", r"\&"), str(row.year)]
        for column in columns:
            value = getattr(row, column)
            digits = 3 if column in {"omega", "nu", "sigma"} else 1
            cell = r"\textemdash" if pd.isna(value) else f"{value:.{digits}f}"
            if column == "nu" and row.median_demand_outside_grid:
                cell += r"\textsuperscript{\(\dagger\)}"
            cells.append(cell)
        rows.append(" & ".join(cells) + r" \\")
    (OUT / "country_calibration_rows.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")


if __name__ == "__main__":
    write_table(country_series())
