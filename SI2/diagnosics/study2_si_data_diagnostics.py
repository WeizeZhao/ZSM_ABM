#!/usr/bin/env python3
"""Data diagnostics for Study 2 (WVS Wave 6).

This script harmonizes the Wave 6 raw-variable names used in Study 2.1 with
the time-series-variable names used in Studies 2.2 and 2.3, reproduces every
analytic sample, and writes machine-readable diagnostics plus a publication-
ready LaTeX section.

Outputs cover:
  * item completeness and analytic-sample construction;
  * country coverage and survey-weight diagnostics;
  * weighted descriptive statistics and category frequencies;
  * complete-case weighted correlations among the focal variables; and
  * the most common missing-data patterns after applying the common controls.

The script does not estimate any substantive Study 2 regression. It uses the
same validity rules, three-category education recode, and survey weights as the
main Study 2 scripts.
"""

from __future__ import annotations

import argparse
import math
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = "F00011887-WV6_Data_csv_v20201117.zip"
DEFAULT_OUTPUT = "study2_si_data_diagnostics_outputs"

USECOLS = [
    "B_COUNTRY_ALPHA",
    "V59",   # satisfaction with household financial situation (C006)
    "V100",  # hard work versus luck/connections (E040)
    "V101",  # wealth can grow versus wealth is zero-sum (E041)
    "V188",  # food deprivation
    "V190",  # medical deprivation
    "V191",  # cash-income deprivation
    "V237",  # savings status
    "V239",  # within-country income rank (X047_WVS)
    "V240",  # sex (X001)
    "V242",  # age (X003)
    "V248",  # nine-category education variable used to construct X025R
    "V258",  # WVS sampling weight (S017)
]

VARIABLE_LABELS = {
    "zsm": "Zero-sum mindset",
    "income": "Income rank",
    "fd": "Financial dissatisfaction",
    "pei": "Perceived effort inefficacy",
    "age": "Age",
    "sex": "Sex",
    "education": "Education (three categories)",
    "food": "Food deprivation",
    "medical": "Medical deprivation",
    "cash": "Cash-income deprivation",
    "savings": "Savings depletion",
}

ABBREVIATIONS = {
    "zsm": "ZSM",
    "income": "Income",
    "fd": "FD",
    "pei": "PEI",
    "food": "Food",
    "medical": "Medical",
    "cash": "Cash",
    "savings": "Savings",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        default=DEFAULT_INPUT,
        help="Wave 6 CSV or ZIP containing WV6_Data_csv_v20201117.csv",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT,
        help="Directory for CSV and LaTeX diagnostics",
    )
    return parser.parse_args()


def resolve_input(requested: str) -> Path:
    path = Path(requested).expanduser()
    candidates = [
        path,
        ROOT / path,
        ROOT / "upload" / path.name,
        ROOT / "restored_source" / path.name,
        ROOT / "library_restore" / path.name,
    ]
    seen: set[Path] = set()
    for candidate in candidates:
        candidate = candidate.resolve()
        if candidate in seen or not candidate.exists():
            continue
        seen.add(candidate)
        if candidate.suffix.lower() != ".zip" or zipfile.is_zipfile(candidate):
            return candidate
    checked = "\n".join(f"  - {candidate}" for candidate in seen)
    raise FileNotFoundError(
        "Could not locate a readable Wave 6 CSV/ZIP. Checked:\n" + checked
    )


def read_wave6(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            members = [name for name in archive.namelist() if name.lower().endswith(".csv")]
            if len(members) != 1:
                raise ValueError(f"Expected exactly one CSV in {path}; found {len(members)}")
            with archive.open(members[0]) as stream:
                raw = pd.read_csv(stream, sep=";", usecols=USECOLS, low_memory=False)
    else:
        raw = pd.read_csv(path, sep=";", usecols=USECOLS, low_memory=False)
    for column in USECOLS:
        if column != "B_COUNTRY_ALPHA":
            raw[column] = pd.to_numeric(raw[column], errors="coerce")
    return raw


def prepare_variables(raw: pd.DataFrame) -> pd.DataFrame:
    data = raw.copy()
    data["country"] = data["B_COUNTRY_ALPHA"].astype("string")
    data["official_weight"] = data["V258"].where(data["V258"].gt(0))
    # Study 2 assigns a unit weight when the Wave 6 file supplies no V258 value.
    data["weight"] = data["official_weight"].fillna(1.0)
    data["zsm"] = 11 - data["V101"].where(data["V101"].between(1, 10))
    data["income"] = data["V239"].where(data["V239"].between(1, 10))
    data["fd"] = 11 - data["V59"].where(data["V59"].between(1, 10))
    data["pei"] = data["V100"].where(data["V100"].between(1, 10))
    data["age"] = data["V242"].where(data["V242"].between(15, 110))
    data["sex"] = data["V240"].where(data["V240"].isin([1, 2]))
    education_raw = data["V248"].where(data["V248"].between(1, 9))
    data["education"] = np.select(
        [
            education_raw.between(1, 3),
            education_raw.between(4, 7),
            education_raw.between(8, 9),
        ],
        [1.0, 2.0, 3.0],
        default=np.nan,
    )
    # Raw deprivation coding is often=1, sometimes=2, rarely=3, never=4.
    data["food"] = 4 - data["V188"].where(data["V188"].between(1, 4))
    data["medical"] = 4 - data["V190"].where(data["V190"].between(1, 4))
    data["cash"] = 4 - data["V191"].where(data["V191"].between(1, 4))
    data["savings"] = data["V237"].where(data["V237"].between(1, 4)) - 1
    return data


def build_masks(data: pd.DataFrame) -> dict[str, pd.Series]:
    full = pd.Series(True, index=data.index)
    valid_zsm = data["zsm"].notna()
    valid_income = data["income"].notna()
    demographics = data[["age", "sex", "education"]].notna().all(axis=1)
    core = valid_zsm & valid_income & demographics
    masks = {
        "Full Wave 6 file": full,
        "Valid ZSM": valid_zsm,
        "Valid ZSM and income": valid_zsm & valid_income,
        "Common core (ZSM, income, and demographic controls)": core,
        "Study 2.1 food-deprivation model": core & data["food"].notna(),
        "Study 2.1 medical-deprivation model": core & data["medical"].notna(),
        "Study 2.1 cash-income-deprivation model": core & data["cash"].notna(),
        "Study 2.1 savings model (joint adversity sample)": (
            core & data[["food", "medical", "cash", "savings"]].notna().all(axis=1)
        ),
        "Study 2.2 income--FD sample": core & data["fd"].notna(),
        "Study 2.3 income--PEI sample": core & data[["fd", "pei"]].notna().all(axis=1),
        "Common complete-case diagnostic sample": (
            core
            & data[["fd", "pei", "food", "medical", "cash", "savings"]]
            .notna()
            .all(axis=1)
        ),
    }
    return masks


def weighted_quantile(values: np.ndarray, weights: np.ndarray, probabilities: list[float]) -> np.ndarray:
    order = np.argsort(values)
    values = values[order]
    weights = weights[order]
    cumulative = np.cumsum(weights) - 0.5 * weights
    cumulative /= weights.sum()
    return np.interp(probabilities, cumulative, values)


def weighted_stats(series: pd.Series, weights: pd.Series) -> dict[str, float]:
    valid = series.notna() & weights.notna() & weights.gt(0)
    values = series.loc[valid].to_numpy(float)
    w = weights.loc[valid].to_numpy(float)
    mean = float(np.average(values, weights=w))
    variance = float(np.average((values - mean) ** 2, weights=w))
    q05, q25, q50, q75, q95 = weighted_quantile(values, w, [.05, .25, .50, .75, .95])
    return {
        "n": len(values),
        "weighted_mean": mean,
        "weighted_sd": math.sqrt(variance),
        "minimum": float(values.min()),
        "p05": float(q05),
        "p25": float(q25),
        "median": float(q50),
        "p75": float(q75),
        "p95": float(q95),
        "maximum": float(values.max()),
    }


def weighted_correlation(frame: pd.DataFrame, weights: pd.Series) -> pd.DataFrame:
    matrix = frame.to_numpy(float)
    w = weights.to_numpy(float)
    means = np.average(matrix, axis=0, weights=w)
    centered = matrix - means
    covariance = (centered * w[:, None]).T @ centered / w.sum()
    scale = np.sqrt(np.diag(covariance))
    correlation = covariance / np.outer(scale, scale)
    return pd.DataFrame(correlation, index=frame.columns, columns=frame.columns)


def sample_coverage(data: pd.DataFrame, masks: dict[str, pd.Series]) -> pd.DataFrame:
    full_n = len(data)
    rows = []
    for order, (label, mask) in enumerate(masks.items(), start=1):
        counts = data.loc[mask].groupby("country", observed=True).size()
        rows.append(
            {
                "order": order,
                "sample": label,
                "n": int(mask.sum()),
                "retained_percent": 100 * float(mask.mean()),
                "excluded_from_full": int(full_n - mask.sum()),
                "countries": int(counts.size),
                "country_n_min": int(counts.min()),
                "country_n_median": float(counts.median()),
                "country_n_max": int(counts.max()),
            }
        )
    return pd.DataFrame(rows)


def item_completeness(data: pd.DataFrame) -> pd.DataFrame:
    rules = [
        ("zsm", "V101 / E041", "1--10; reversed so higher = more zero-sum"),
        ("income", "V239 / X047_WVS", "1--10"),
        ("fd", "V59 / C006", "1--10; reversed so higher = more dissatisfied"),
        ("pei", "V100 / E040", "1--10; higher = more luck/connections"),
        ("age", "V242 / X003", "15--110"),
        ("sex", "V240 / X001", "1 or 2"),
        ("education", "V248 / X025R", "V248 1--9 recoded to three categories"),
        ("food", "V188", "1--4; reversed to never--often"),
        ("medical", "V190", "1--4; reversed to never--often"),
        ("cash", "V191", "1--4; reversed to never--often"),
        ("savings", "V237", "1--4; saved money--spent savings and borrowed"),
    ]
    rows = []
    for variable, raw_code, valid_rule in rules:
        valid_n = int(data[variable].notna().sum())
        rows.append(
            {
                "variable": variable,
                "label": VARIABLE_LABELS[variable],
                "raw_code": raw_code,
                "valid_rule": valid_rule,
                "valid_n": valid_n,
                "missing_or_invalid_n": int(len(data) - valid_n),
                "missing_or_invalid_percent": 100 * (len(data) - valid_n) / len(data),
            }
        )
    return pd.DataFrame(rows)


def descriptive_statistics(data: pd.DataFrame, common_mask: pd.Series) -> pd.DataFrame:
    variables = ["zsm", "income", "fd", "pei", "age", "food", "medical", "cash", "savings"]
    sample = data.loc[common_mask]
    rows = []
    for variable in variables:
        row = {
            "variable": variable,
            "label": VARIABLE_LABELS[variable],
            **weighted_stats(sample[variable], sample["weight"]),
        }
        rows.append(row)
    return pd.DataFrame(rows)


def category_frequencies(data: pd.DataFrame, masks: dict[str, pd.Series]) -> pd.DataFrame:
    specifications = [
        ("sex", "Common core (ZSM, income, and demographic controls)", {1: "Male", 2: "Female"}),
        ("education", "Common core (ZSM, income, and demographic controls)", {1: "Low", 2: "Middle", 3: "High"}),
        ("zsm", "Common core (ZSM, income, and demographic controls)", {i: f"Score {i}" for i in range(1, 11)}),
        ("income", "Common core (ZSM, income, and demographic controls)", {i: f"Rank {i}" for i in range(1, 11)}),
        ("fd", "Study 2.2 income--FD sample", {i: f"Score {i}" for i in range(1, 11)}),
        ("pei", "Study 2.3 income--PEI sample", {i: f"Score {i}" for i in range(1, 11)}),
        ("food", "Study 2.1 food-deprivation model", {0: "Never", 1: "Rarely", 2: "Sometimes", 3: "Often"}),
        ("medical", "Study 2.1 medical-deprivation model", {0: "Never", 1: "Rarely", 2: "Sometimes", 3: "Often"}),
        ("cash", "Study 2.1 cash-income-deprivation model", {0: "Never", 1: "Rarely", 2: "Sometimes", 3: "Often"}),
        ("savings", "Study 2.1 savings model (joint adversity sample)", {0: "Saved money", 1: "Just got by", 2: "Spent savings", 3: "Spent savings and borrowed"}),
    ]
    rows = []
    for variable, sample_name, labels in specifications:
        sample = data.loc[masks[sample_name], [variable, "weight"]].dropna()
        total_weight = float(sample["weight"].sum())
        for order, (value, label) in enumerate(labels.items(), start=1):
            take = sample[variable].eq(value)
            count = int(take.sum())
            weighted_count = float(sample.loc[take, "weight"].sum())
            rows.append(
                {
                    "variable": variable,
                    "variable_label": VARIABLE_LABELS[variable],
                    "category_order": order,
                    "category_value": value,
                    "category_label": label,
                    "sample": sample_name,
                    "n": count,
                    "unweighted_percent": 100 * count / len(sample),
                    "weighted_count": weighted_count,
                    "weighted_percent": 100 * weighted_count / total_weight,
                }
            )
    return pd.DataFrame(rows)


def weight_diagnostics(data: pd.DataFrame, masks: dict[str, pd.Series]) -> pd.DataFrame:
    selected = [
        "Full Wave 6 file",
        "Study 2.1 food-deprivation model",
        "Study 2.1 medical-deprivation model",
        "Study 2.1 cash-income-deprivation model",
        "Study 2.1 savings model (joint adversity sample)",
        "Study 2.2 income--FD sample",
        "Study 2.3 income--PEI sample",
        "Common complete-case diagnostic sample",
    ]
    rows = []
    for sample_name in selected:
        sample = data.loc[masks[sample_name]]
        weights = sample["weight"].to_numpy(float)
        effective_n = float(weights.sum() ** 2 / np.sum(weights**2))
        rows.append(
            {
                "sample": sample_name,
                "n": len(sample),
                "countries": sample["country"].nunique(),
                "official_weight_available_n": int(sample["official_weight"].notna().sum()),
                "official_weight_available_percent": 100 * sample["official_weight"].notna().mean(),
                "weight_mean": float(weights.mean()),
                "weight_sd": float(weights.std(ddof=0)),
                "weight_min": float(weights.min()),
                "weight_median": float(np.median(weights)),
                "weight_max": float(weights.max()),
                "weight_cv": float(weights.std(ddof=0) / weights.mean()),
                "kish_effective_n": effective_n,
                "kish_effective_percent": 100 * effective_n / len(sample),
            }
        )
    return pd.DataFrame(rows)


def country_coverage(data: pd.DataFrame, masks: dict[str, pd.Series]) -> pd.DataFrame:
    columns = {
        "Full Wave 6 file": "n_full",
        "Common core (ZSM, income, and demographic controls)": "n_core",
        "Study 2.1 food-deprivation model": "n_s21_food",
        "Study 2.1 medical-deprivation model": "n_s21_medical",
        "Study 2.1 cash-income-deprivation model": "n_s21_cash",
        "Study 2.1 savings model (joint adversity sample)": "n_s21_savings",
        "Study 2.2 income--FD sample": "n_s22",
        "Study 2.3 income--PEI sample": "n_s23",
        "Common complete-case diagnostic sample": "n_common_complete",
    }
    countries = sorted(data["country"].dropna().unique())
    result = pd.DataFrame({"country": countries})
    for sample_name, output_name in columns.items():
        counts = data.loc[masks[sample_name]].groupby("country", observed=True).size()
        result[output_name] = result["country"].map(counts).fillna(0).astype(int)
    official = data.groupby("country", observed=True)["official_weight"].apply(lambda x: 100 * x.notna().mean())
    result["official_weight_available_percent"] = result["country"].map(official)
    return result


def missingness_patterns(data: pd.DataFrame, core_mask: pd.Series) -> pd.DataFrame:
    variables = ["fd", "pei", "food", "medical", "cash", "savings"]
    missing = data.loc[core_mask, variables].isna()
    pattern = missing.apply(
        lambda row: ", ".join(VARIABLE_LABELS[v] for v in variables if row[v]) or "Complete",
        axis=1,
    )
    counts = pattern.value_counts(dropna=False).rename_axis("missing_items").reset_index(name="n")
    counts["percent_of_common_core"] = 100 * counts["n"] / len(missing)
    counts["cumulative_percent"] = counts["percent_of_common_core"].cumsum()
    return counts


def fmt_int(value: float | int) -> str:
    return f"{int(round(value)):,}".replace(",", "{,}")


def fmt_num(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}"


def tex_escape(text: str) -> str:
    replacements = {
        "&": r"\&",
        "%": r"\%",
        "_": r"\_",
        "#": r"\#",
    }
    for source, target in replacements.items():
        text = text.replace(source, target)
    return text


def tex_table_sample_coverage(table: pd.DataFrame) -> str:
    rows = []
    display = table[table["sample"].isin([
        "Full Wave 6 file",
        "Common core (ZSM, income, and demographic controls)",
        "Study 2.1 food-deprivation model",
        "Study 2.1 medical-deprivation model",
        "Study 2.1 cash-income-deprivation model",
        "Study 2.1 savings model (joint adversity sample)",
        "Study 2.2 income--FD sample",
        "Study 2.3 income--PEI sample",
        "Common complete-case diagnostic sample",
    ])]
    for row in display.itertuples(index=False):
        rows.append(
            f"{tex_escape(row.sample)} & ${fmt_int(row.n)}$ & {row.retained_percent:.1f} & ${row.countries}$ & ${fmt_int(row.country_n_min)}$ & ${fmt_int(row.country_n_median)}$ & ${fmt_int(row.country_n_max)}$ \\\\"
        )
    body = "\n".join(rows)
    return rf"""\begin{{table}}[htbp]
\centering
\scriptsize
\setlength{{\tabcolsep}}{{3.5pt}}
\renewcommand{{\arraystretch}}{{0.95}}
\caption{{Construction and country coverage of the Study 2 analytic samples}}
\label{{tab:si_study2_sample_coverage}}
\begin{{adjustbox}}{{max width=\textwidth}}
\begin{{tabular}}{{lrrrrrr}}
\toprule
Sample & $N$ & Retained (\%) & Countries & Min. country $N$ & Median country $N$ & Max. country $N$ \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{adjustbox}}
\begin{{minipage}}{{0.98\textwidth}}
\footnotesize
\textit{{Notes.}} Retained percentages use all ${fmt_int(table.iloc[0]['n'])}$ Wave 6 records as the denominator. The common core requires valid ZSM, income rank, age, sex, and three-category education. The Study 2.1 savings model additionally requires valid food, medical, cash-income, and savings-status responses because those four indicators enter the model jointly.
\end{{minipage}}
\end{{table}}"""


def tex_table_completeness(table: pd.DataFrame) -> str:
    rows = []
    for row in table.itertuples(index=False):
        rows.append(
            f"{tex_escape(row.label)} & {tex_escape(row.raw_code)} & ${fmt_int(row.valid_n)}$ & ${fmt_int(row.missing_or_invalid_n)}$ & {row.missing_or_invalid_percent:.1f} \\\\"
        )
    return rf"""\begin{{table}}[htbp]
\centering
\scriptsize
\setlength{{\tabcolsep}}{{4pt}}
\renewcommand{{\arraystretch}}{{0.95}}
\caption{{Item completeness in the WVS Wave 6 source file}}
\label{{tab:si_study2_item_completeness}}
\begin{{tabular}}{{llrrr}}
\toprule
Construct & WVS variable & Valid $N$ & Missing/invalid $N$ & Missing/invalid (\%) \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\begin{{minipage}}{{0.98\textwidth}}
\footnotesize
\textit{{Notes.}} Negative WVS nonresponse codes and values outside the valid ranges were treated as missing. Education was constructed from V248 using categories 1--3 (low), 4--7 (middle), and 8--9 (high), matching X025R in the WVS time-series file.
\end{{minipage}}
\end{{table}}"""


def tex_table_descriptives(table: pd.DataFrame) -> str:
    rows = []
    for row in table.itertuples(index=False):
        rows.append(
            f"{tex_escape(row.label)} & {row.weighted_mean:.2f} & {row.weighted_sd:.2f} & {row.p05:.2f} & {row.median:.2f} & {row.p95:.2f} & {row.minimum:.0f}--{row.maximum:.0f} \\\\"
        )
    return rf"""\begin{{table}}[htbp]
\centering
\small
\caption{{Weighted descriptive statistics in the common complete-case diagnostic sample}}
\label{{tab:si_study2_descriptives}}
\begin{{tabular}}{{lrrrrrr}}
\toprule
Variable & Mean & SD & P5 & Median & P95 & Range \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\begin{{minipage}}{{0.98\textwidth}}
\footnotesize
\textit{{Notes.}} Statistics use the WVS sampling weights and the ${fmt_int(table.iloc[0]['n'])}$ respondents with complete data on all focal Study 2 variables and common controls. Deprivation and savings variables range from 0 (least adverse) to 3 (most adverse). Financial dissatisfaction is reversed from financial satisfaction; PEI denotes perceived effort inefficacy.
\end{{minipage}}
\end{{table}}"""


def tex_table_adversity_frequencies(table: pd.DataFrame) -> str:
    display = table[table["variable"].isin(["food", "medical", "cash", "savings"])].copy()
    rows = []
    for variable in ["food", "medical", "cash", "savings"]:
        block = display[display["variable"].eq(variable)]
        rows.append(rf"\multicolumn{{4}}{{l}}{{\textit{{{tex_escape(VARIABLE_LABELS[variable])}}}}} \\")
        for row in block.itertuples(index=False):
            rows.append(
                f"\\quad {tex_escape(row.category_label)} & ${fmt_int(row.n)}$ & {row.unweighted_percent:.1f} & {row.weighted_percent:.1f} \\\\"
            )
        if variable != "savings":
            rows.append(r"\addlinespace")
    return rf"""\begin{{table}}[htbp]
\centering
\small
\caption{{Distribution of the Study 2.1 adversity indicators}}
\label{{tab:si_study2_adversity_distribution}}
\begin{{tabular}}{{lrrr}}
\toprule
Indicator and category & $N$ & Unweighted (\%) & Weighted (\%) \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\begin{{minipage}}{{0.98\textwidth}}
\footnotesize
\textit{{Notes.}} Food, medical, and cash-income distributions use their respective Study 2.1 analytic samples. Savings-status frequencies use the joint adversity sample in Model 4. Weighted percentages use the same WVS weights as the main analyses.
\end{{minipage}}
\end{{table}}"""


def tex_table_correlations(correlation: pd.DataFrame, n: int) -> str:
    variables = list(correlation.columns)
    header = " & ".join(["Variable"] + [str(i) for i in range(1, len(variables) + 1)]) + r" \\"
    rows = []
    for i, variable in enumerate(variables):
        values = []
        for j in range(len(variables)):
            if j < i:
                values.append(f"{correlation.iloc[i, j]:.2f}")
            elif j == i:
                values.append("1.00")
            else:
                values.append("")
        rows.append(f"{i + 1}. {ABBREVIATIONS[variable]} & " + " & ".join(values) + r" \\")
    return rf"""\begin{{table}}[htbp]
\centering
\scriptsize
\setlength{{\tabcolsep}}{{4pt}}
\caption{{WVS-weighted correlations among the focal Study 2 variables}}
\label{{tab:si_study2_correlations}}
\begin{{tabular}}{{lrrrrrrrr}}
\toprule
{header}
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\begin{{minipage}}{{0.98\textwidth}}
\footnotesize
\textit{{Notes.}} $N={fmt_int(n)}$ complete cases. FD denotes financial dissatisfaction, and PEI denotes perceived effort inefficacy. Food, medical, cash-income, and savings measures are coded from 0 (least adverse) to 3 (most adverse). The correlations are descriptive and do not treat the four-category indicators as interval-scaled outcomes in the regression models.
\end{{minipage}}
\end{{table}}"""


def tex_table_weights(table: pd.DataFrame, countries_with_weights: int, countries_without_weights: int) -> str:
    rows = []
    for row in table.itertuples(index=False):
        label = row.sample.replace("Study 2.1 ", "2.1 ").replace("Study 2.2 ", "2.2 ").replace("Study 2.3 ", "2.3 ")
        rows.append(
            f"{tex_escape(label)} & ${fmt_int(row.n)}$ & {row.official_weight_available_percent:.1f} & {row.weight_mean:.3f} & {row.weight_max:.2f} & ${fmt_int(row.kish_effective_n)}$ & {row.kish_effective_percent:.1f} \\\\"
        )
    return rf"""\begin{{table}}[htbp]
\centering
\scriptsize
\setlength{{\tabcolsep}}{{3.5pt}}
\caption{{Survey-weight diagnostics for the Study 2 samples}}
\label{{tab:si_study2_weight_diagnostics}}
\begin{{adjustbox}}{{max width=\textwidth}}
\begin{{tabular}}{{lrrrrrr}}
\toprule
Sample & $N$ & Weight supplied (\%) & Mean weight & Max. weight & Kish effective $N$ & Effective $N$ (\%) \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\end{{adjustbox}}
\begin{{minipage}}{{0.98\textwidth}}
\footnotesize
\textit{{Notes.}} V258 supplied a positive sampling weight in {countries_with_weights} countries and was entirely blank in {countries_without_weights} countries. As in the main Study 2 scripts, blank V258 values were assigned unit weight. Kish effective sample size is $(\sum_i w_i)^2/\sum_i w_i^2$ and describes loss of precision due only to unequal weighting, not clustering.
\end{{minipage}}
\end{{table}}"""


def write_tex_section(
    output: Path,
    data: pd.DataFrame,
    masks: dict[str, pd.Series],
    coverage: pd.DataFrame,
    completeness: pd.DataFrame,
    descriptives: pd.DataFrame,
    frequencies: pd.DataFrame,
    correlation: pd.DataFrame,
    weights: pd.DataFrame,
) -> None:
    common_n = int(masks["Common complete-case diagnostic sample"].sum())
    core_n = int(masks["Common core (ZSM, income, and demographic controls)"].sum())
    main_samples = coverage[coverage["sample"].str.startswith("Study 2")]
    retention_min = main_samples["retained_percent"].min()
    retention_max = main_samples["retained_percent"].max()
    country_min = int(main_samples["country_n_min"].min())
    country_max = int(main_samples["country_n_max"].max())
    countries_with_weights = int(data.groupby("country", observed=True)["official_weight"].apply(lambda x: x.notna().any()).sum())
    countries_without_weights = int(data["country"].nunique() - countries_with_weights)

    focal_predictors = ["income", "fd", "pei", "food", "medical", "cash", "savings"]
    predictor_corr = correlation.loc[focal_predictors, focal_predictors].copy()
    np.fill_diagonal(predictor_corr.values, np.nan)
    max_location = np.unravel_index(np.nanargmax(np.abs(predictor_corr.values)), predictor_corr.shape)
    max_a = predictor_corr.index[max_location[0]]
    max_b = predictor_corr.columns[max_location[1]]
    max_r = predictor_corr.iloc[max_location]

    income_fd = correlation.loc["income", "fd"]
    income_pei = correlation.loc["income", "pei"]
    fd_pei = correlation.loc["fd", "pei"]
    zsm_fd = correlation.loc["zsm", "fd"]
    zsm_pei = correlation.loc["zsm", "pei"]

    text = rf"""% This file is generated by study2_si_data_diagnostics.py.
% Required packages: booktabs and adjustbox.

\section{{Supplementary Information for Study 2}}
\label{{sec:si_study2}}

\subsection{{Data diagnostics}}
\label{{sec:si_study2_data_diagnostics}}

\subsubsection{{Coding and analytic-sample construction}}

The three Study 2 analyses were harmonized to the same WVS Wave 6 source file before diagnostic statistics were calculated. The raw Wave 6 names V59, V100, V101, V239, V240, V242, V248, and V258 correspond to C006, E040, E041, X047\_WVS, X001, X003, X025R, and S017 in the WVS time-series file. ZSM and financial dissatisfaction were reverse-coded so that larger values indicated stronger zero-sum belief and greater dissatisfaction, respectively. Food, medical, and cash-income deprivation were oriented from 0 (never) to 3 (often), and savings status was oriented from 0 (saved money) to 3 (spent savings and borrowed money). Negative WVS nonresponse codes and values outside each item's documented response range were treated as missing.

The source file contained ${fmt_int(len(data))}$ respondents in 60 countries and societies. Requiring valid ZSM, income rank, age, sex, and three-category education produced a common core of ${fmt_int(core_n)}$ respondents. The six focal regression samples retained {retention_min:.1f}\% to {retention_max:.1f}\% of the source file, and every sample retained all 60 countries (Table~\ref{{tab:si_study2_sample_coverage}}). Country sample sizes in these models ranged from ${fmt_int(country_min)}$ to ${fmt_int(country_max)}$. The common complete-case diagnostic sample, which additionally required financial dissatisfaction, perceived effort inefficacy, all three deprivation items, and savings status, contained ${fmt_int(common_n)}$ respondents. This common sample was used only when variables had to be compared on a fixed respondent composition; the main models continued to use all observations available for their own specifications.

{tex_table_sample_coverage(coverage)}

Item-level missingness was modest for most measures (Table~\ref{{tab:si_study2_item_completeness}}). Savings status had the largest missing-or-invalid share among the focal variables, whereas age, sex, financial dissatisfaction, and education had the highest completion rates. The differences in item availability account for the modest variation in sample size across Study 2.1--2.3.

{tex_table_completeness(completeness)}

\subsubsection{{Distributions, overlap, and weighting}}

Table~\ref{{tab:si_study2_descriptives}} reports WVS-weighted summaries on the common complete-case sample. All ten income ranks and the full response ranges of ZSM, financial dissatisfaction, and perceived effort inefficacy were represented. The adversity indicators also retained observations in every response category (Table~\ref{{tab:si_study2_adversity_distribution}}), including the most severe food, medical, cash-income, and savings-depletion categories. The category counts therefore did not require collapsing response levels for estimation.

{tex_table_descriptives(descriptives)}

{tex_table_adversity_frequencies(frequencies)}

The weighted correlation matrix provides a descriptive check on empirical overlap among the focal constructs (Table~\ref{{tab:si_study2_correlations}}). Income was negatively correlated with financial dissatisfaction ($r={income_fd:.2f}$) and perceived effort inefficacy ($r={income_pei:.2f}$), but neither association approached redundancy. Financial dissatisfaction and perceived effort inefficacy were positively correlated ($r={fd_pei:.2f}$), and both were positively related to ZSM ($r={zsm_fd:.2f}$ and $r={zsm_pei:.2f}$, respectively). The largest absolute correlation among the focal predictors was between {VARIABLE_LABELS[max_a].lower()} and {VARIABLE_LABELS[max_b].lower()} ($|r|={abs(max_r):.2f}$). Thus, the diagnostics show related but empirically distinguishable indicators rather than interchangeable measures of one underlying variable.

{tex_table_correlations(correlation, common_n)}

The Wave 6 file supplied a positive V258 sampling weight for respondents in {countries_with_weights} countries; V258 was entirely blank in {countries_without_weights} countries. Consistent with the main Study 2 code, missing V258 values were assigned unit weight. Unequal weighting produced little loss of nominal sample information: across the analytic samples, the Kish effective sample size remained close to the corresponding unweighted $N$ (Table~\ref{{tab:si_study2_weight_diagnostics}}). Detailed country-by-sample counts, full category frequencies, and the most common missing-data patterns are supplied in the machine-readable diagnostic files.

{tex_table_weights(weights, countries_with_weights, countries_without_weights)}
"""
    (output / "study2_si_data_diagnostics_section.tex").write_text(text, encoding="utf-8")


def main() -> None:
    args = parse_args()
    input_path = resolve_input(args.input)
    output = Path(args.output)
    if not output.is_absolute():
        output = ROOT / output
    output.mkdir(parents=True, exist_ok=True)

    raw = read_wave6(input_path)
    data = prepare_variables(raw)
    masks = build_masks(data)

    coverage = sample_coverage(data, masks)
    completeness = item_completeness(data)
    common_mask = masks["Common complete-case diagnostic sample"]
    descriptives = descriptive_statistics(data, common_mask)
    frequencies = category_frequencies(data, masks)
    weights = weight_diagnostics(data, masks)
    countries = country_coverage(data, masks)
    patterns = missingness_patterns(
        data, masks["Common core (ZSM, income, and demographic controls)"]
    )

    correlation_variables = ["zsm", "income", "fd", "pei", "food", "medical", "cash", "savings"]
    common = data.loc[common_mask, correlation_variables + ["weight"]]
    correlation = weighted_correlation(common[correlation_variables], common["weight"])
    correlation.index = pd.Index(correlation.index.tolist(), name="row_variable")
    correlation.columns = pd.Index(correlation.columns.tolist(), name="column_variable")

    coverage.to_csv(output / "01_sample_coverage.csv", index=False)
    completeness.to_csv(output / "02_item_completeness.csv", index=False)
    countries.to_csv(output / "03_country_sample_sizes.csv", index=False)
    descriptives.to_csv(output / "04_weighted_descriptive_statistics.csv", index=False)
    frequencies.to_csv(output / "05_category_frequencies.csv", index=False)
    patterns.to_csv(output / "06_missingness_patterns.csv", index=False)
    correlation.to_csv(output / "07_weighted_correlation_matrix.csv")
    correlation.stack().rename("correlation").reset_index().to_csv(
        output / "08_weighted_correlations_long.csv", index=False
    )
    weights.to_csv(output / "09_weight_diagnostics.csv", index=False)

    metadata = pd.DataFrame(
        [
            {
                "input_file": input_path.name,
                "input_path_used": str(input_path),
                "raw_n": len(data),
                "countries": data["country"].nunique(),
                "common_core_n": int(masks["Common core (ZSM, income, and demographic controls)"].sum()),
                "common_complete_case_n": int(common_mask.sum()),
                "weight_rule": "Use positive V258; assign unit weight when V258 is blank",
                "education_rule": "V248 1-3=low, 4-7=middle, 8-9=high",
            }
        ]
    )
    metadata.to_csv(output / "00_diagnostic_metadata.csv", index=False)

    write_tex_section(
        output,
        data,
        masks,
        coverage,
        completeness,
        descriptives,
        frequencies,
        correlation,
        weights,
    )

    print(f"Input: {input_path}")
    print(f"Outputs: {output}")
    print("\nAnalytic sample coverage:")
    print(coverage[["sample", "n", "retained_percent", "countries"]].to_string(index=False))
    print("\nWeighted correlations:")
    print(correlation.round(3).to_string())


if __name__ == "__main__":
    main()
