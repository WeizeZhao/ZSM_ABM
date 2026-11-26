import os, sys

for _thread in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[_thread] = "1"
sys.dont_write_bytecode = True
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path

"""Shared survey utilities and the three-outcome nonlinearity comparison."""
# %% Parameters
BOOTSTRAP_REPETITIONS = 5000
RANDOM_SEED = 20261114
RUN_INCOME_PROFILES = True
RUN_SHAPE_COMPARISON = True
WAVE6_REVERSE_V59 = ("KAZ", "UZB")
WAVE6_REVERSE_C006 = ("KAZ", "KGZ")
SATISFACTION_SOURCE = "Wave 6 retains Kazakh interviews in Kazakhstan and Russian interviews in Uzbekistan, with satisfaction = 11 minus V59 for these respondents; V59 in Kyrgyzstan and C006 elsewhere; other waves use C006"
FD_SOURCE = "11 minus financial satisfaction (" + SATISFACTION_SOURCE + "); higher scores indicate dissatisfaction."

import hashlib
import json
import numpy as np
import pandas as pd
import importlib.util
from scipy import stats, optimize

"""Categorical marital, employment and settlement controls for the common WVS6 specification."""

MARITAL_LABELS = {
    1: "Married",
    2: "Cohabiting",
    3: "Divorced",
    4: "Separated",
    5: "Widowed",
    6: "Single / never married",
}
EMPLOYMENT_LABELS = {
    1: "Full-time",
    2: "Part-time",
    3: "Self-employed",
    4: "Retired",
    5: "Homemaker",
    6: "Student",
    7: "Unemployed",
    8: "Other",
}
TOWN_LABELS = {
    1: "Under 2,000",
    2: "2,000-5,000",
    3: "5,000-10,000",
    4: "10,000-20,000",
    5: "20,000-50,000",
    6: "50,000-100,000",
    7: "100,000-500,000",
    8: "500,000+",
}
MAIN_TERMS = [f"marital_{j}" for j in range(2, 7)] + [f"employment_{j}" for j in range(2, 9)]
TOWN_TERMS = [f"town_size_{j}" for j in range(2, 9)]


def add_design(data):
    d = data.copy()
    for variable, labels in [
        ("marital", MARITAL_LABELS),
        ("employment", EMPLOYMENT_LABELS),
        ("town_size", TOWN_LABELS),
    ]:
        if not d[variable].dropna().isin(labels).all():
            raise ValueError("Invalid categorical control code: " + variable)
        for j in list(labels)[1:]:
            d[f"{variable}_{j}"] = d[variable].eq(j).astype(float).where(d[variable].notna())
    return d


def restrict(q, main=True, town=False):
    fields = (["marital", "employment"] if main else []) + (["town_size"] if town else [])
    return q.dropna(subset=fields).copy() if fields else q.copy()


def write_coverage(data, path):
    rows = []
    for country, q in data.groupby("country"):
        rows.append(
            dict(
                country=country,
                n=len(q),
                marital_valid=int(q.marital.notna().sum()),
                employment_valid=int(q.employment.notna().sum()),
                town_size_valid=int(q.town_size.notna().sum()),
            )
        )
    pd.DataFrame(rows).to_csv(path, index=False)


def describe():
    return dict(
        marital=dict(source="V57", coding=MARITAL_LABELS, reference="Married"),
        employment=dict(source="V229", coding=EMPLOYMENT_LABELS, reference="Full-time"),
        residence=dict(
            source="V253",
            coding=TOWN_LABELS,
            reference="Under 2,000",
            scope="Settlement-size sensitivity only; not an urban/rural classification",
        ),
        urban_rural="Harmonized X050, X050B and X050C are -4 for all 89,565 WVS6 records; no binary urban/rural variable is fabricated",
    )


"""Data construction, weighted fixed-effect estimation, and common outputs."""
IDEOLOGY_MODE = "continuous"

for _name in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[_name] = "1"

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parent
PAPER = Path(os.environ.get("ZSM_PAPER_ROOT", "D:\\zerosumABM_paper"))
OUT = ROOT / "Results" / "Data"
OUT.mkdir(parents=True, exist_ok=True)
DATA = PAPER / "codes/datasets"
FINDEX_SPECS = [
    (
        "findex_formal_saving_2011",
        "Saving at a financial institution",
        "fin17a",
        2011,
        "all",
        "all",
    ),
    ("findex_account_2014", "Financial-account ownership", "account_t_d", 2014, "all", "all"),
    ("findex_emergency_2014", "Emergency-fund capacity", "fin24aP", 2014, "all", "all"),
    ("findex_saving_2014", "Any saving in past year", "save_any_t_d", 2014, "all", "all"),
    ("findex_medical_borrow_2014", "Borrowing for medical expenses", "fin22d", 2014, "all", "all"),
    ("findex_family_borrow_2014", "Borrowing from family / friends", "fin22b", 2014, "all", "all"),
    (
        "findex_poor_capacity_2014",
        "Emergency capacity: poorest 40%",
        "fin24aP",
        2014,
        "income",
        "poorest 40%",
    ),
    (
        "findex_capacity_gap_2014",
        "Emergency capacity: rich–poor gap",
        "capacity_gap",
        2014,
        "income",
        "gap",
    ),
]


def merge_findex(d):
    a = pd.read_csv(DATA / "Findex/GlobalFindexDatabase2025.csv", low_memory=False)
    invalid = a.fin24aP.eq(0) & a.fin24aN.eq(0)
    a.loc[invalid, ["fin24aP", "fin24aN"]] = np.nan
    countries = d.groupby("country", as_index=False).year.first()
    links, definitions = ([], [])
    for variable, label, source, year, group, group2 in FINDEX_SPECS:
        q = a[a.year.eq(year) & a.group.eq(group)].copy()
        if source == "capacity_gap":
            q = q[q.group2.isin(["poorest 40%", "richest 60%"])]
            wide = q.pivot(index="codewb", columns="group2", values="fin24aP")
            values = wide["richest 60%"] - wide["poorest 40%"]
        else:
            q = q[q.group2.eq(group2)]
            assert not q.codewb.duplicated().any()
            values = q.set_index("codewb")[source]
            assert values.dropna().between(0, 1).all(), variable
        d[variable] = d.country.map(values)
        d[variable + "__year"] = float(year)
        d.loc[d[variable].isna(), variable + "__year"] = np.nan
        country_values = countries.copy()
        country_values["variable"] = variable
        country_values["label"] = label
        country_values["value"] = country_values.country.map(values)
        country_values["findex_year"] = year
        country_values["year_gap"] = year - country_values.year
        country_values["large_time_gap"] = country_values.year_gap.abs().ge(5)
        links.append(country_values)
        definitions.append(
            dict(
                variable=variable,
                label=label,
                source_column=source,
                source_year=year,
                group=group,
                group2=group2,
                units="population proportion or proportion-point gap",
                temporal_status="Observed historical context",
            )
        )
    pd.concat(links, ignore_index=True).to_csv(OUT / "findex_country_links.csv", index=False)
    pd.DataFrame(definitions).to_csv(OUT / "findex_model_variables.csv", index=False)
    return d


def crosswave_fd(rating, wave, country):
    """Return dissatisfaction on a common scale, with country-by-wave scoring."""
    valid = rating.where(rating.between(1, 10))
    reverse = wave.eq(6) & country.isin(WAVE6_REVERSE_C006)
    return (11 - valid).where(~reverse, valid)


def prepare_data():
    raw_path = DATA / "WVSdataset/wave6/F00011887-WV6_Data_csv_v20201117/WV6_Data_csv_v20201117.csv"
    vars_ = [
        "V3",
        "V4",
        "V5",
        "V6",
        "V8",
        "V9",
        "V11",
        "V24",
        "V55",
        "V56",
        "V57",
        "V58",
        "V59",
        "V71",
        "V72",
        "V95",
        "V96",
        "V98",
        "V99",
        "V100",
        "V101",
        "V115",
        "V188",
        "V190",
        "V191",
        "V229",
        "V237",
        "V239",
        "V240",
        "V242",
        "V248",
        "V253",
        "V257",
        "V258",
        "V262",
        "Y001",
        "Y002",
    ]
    vars_ += [f"V{x}" for x in range(26, 34)]
    a = pd.read_csv(raw_path, sep=";", decimal=",", usecols=["B_COUNTRY_ALPHA", "COW"] + vars_)
    for c in ["COW"] + vars_:
        a[c] = pd.to_numeric(a[c], errors="coerce")
    d = pd.DataFrame(
        {
            "country": a.B_COUNTRY_ALPHA,
            "id": a.V3,
            "interview_language": a.V257,
            "cow": a.COW,
            "year": a.V262,
            "weight": a.V258.where(a.V258 > 0),
        }
    )

    def val(v, low, high):
        return a[v].where(a[v].between(low, high))

    d["income"] = val("V239", 1, 10)
    d["zsm"] = 11 - val("V101", 1, 10)
    d["fd"] = 11 - val("V59", 1, 10)
    d["pei"] = val("V100", 1, 10)
    d["ideology"] = val("V95", 1, 10)
    d["age"] = val("V242", 15, 110)
    d["female"] = val("V240", 1, 2) - 1
    d["age_c"] = (d.age - 45) / 10
    d["age2"] = d.age_c**2
    d["trust"] = 2 - val("V24", 1, 2)
    d["fairness"] = val("V56", 1, 10)
    d["agency"] = val("V55", 1, 10)
    d["gov_confidence"] = 5 - val("V115", 1, 4)
    d["competition"] = 11 - val("V99", 1, 10)
    d["inequality_acceptance"] = val("V96", 1, 10)
    d["individual_responsibility"] = val("V98", 1, 10)
    d["religion"] = 5 - val("V9", 1, 4)
    d["rich_importance"] = 7 - val("V71", 1, 6)
    d["security_importance"] = 7 - val("V72", 1, 6)
    d["work_leisure"] = val("V6", 1, 4) - val("V8", 1, 4)
    d["friends_family"] = val("V4", 1, 4) - val("V5", 1, 4)
    d["materialism"] = 5 - val("Y001", 0, 5)
    d["poor_health"] = val("V11", 1, 4)
    d["marital"] = val("V57", 1, 6)
    d["children"] = val("V58", 0, 8)
    d["employment"] = val("V229", 1, 8)
    d["town_size"] = val("V253", 1, 8)
    for src, name in [("V188", "food"), ("V190", "medical"), ("V191", "cash")]:
        d[name] = 4 - val(src, 1, 4)
    d["savings"] = val("V237", 1, 4) - 1
    cv = pd.concat([val(f"V{x}", 0, 2) for x in range(26, 34)], axis=1)
    d["civic_active"] = (cv == 2).any(axis=1).astype(float).where(cv.notna().all(axis=1))
    ts_cache = OUT / "harmonized_wave6.csv"
    if ts_cache.exists():
        h = pd.read_csv(ts_cache)
    else:
        pieces = []
        cols = ["S002VS", "COUNTRY_ALPHA", "S006", "X025R", "X047_WVS", "E041", "S017", "C006"]
        for c in pd.read_csv(
            PAPER / "empirical connection/WVS_Time_Series_1981-2022_csv_v5_0.csv",
            usecols=cols,
            chunksize=100000,
            low_memory=False,
        ):
            pieces.append(c.loc[c.S002VS.eq(6)])
        h = pd.concat(pieces, ignore_index=True)
        h.to_csv(ts_cache, index=False)
    h = h.rename(columns={"COUNTRY_ALPHA": "country", "S006": "harmonized_id"})
    d["record"] = d.groupby("country").cumcount()
    h["record"] = h.groupby("country").cumcount()
    if "C006" not in h:
        raise ValueError(
            "The harmonized cache lacks C006. Remove Results/Data/harmonized_wave6.csv and rerun to rebuild it."
        )
    d = d.merge(
        h[["country", "record", "X025R", "X047_WVS", "E041", "S017", "C006"]],
        on=["country", "record"],
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    checks = {"raw_n": len(d), "matched_harmonized": int(d._merge.eq("both").sum())}
    d["raw_zsm"] = 11 - d.zsm
    for left, right in [("income", "X047_WVS"), ("weight", "S017"), ("raw_zsm", "E041")]:
        ok = d[left].notna() & d[right].ge(0)
        checks[f"{left}_mismatches"] = int((~np.isclose(d.loc[ok, left], d.loc[ok, right])).sum())
    assert (
        checks["income_mismatches"]
        == checks["weight_mismatches"]
        == checks["raw_zsm_mismatches"]
        == 0
    ), checks
    d["education"] = d.X025R.where(d.X025R.isin([1, 2, 3]))
    d["edu_mid"] = d.education.eq(2).astype(float).where(d.education.notna())
    d["edu_high"] = d.education.eq(3).astype(float).where(d.education.notna())
    d["fd_raw_wave6"] = d.fd
    d["fd_harmonized"] = 11 - d.C006.where(d.C006.between(1, 10))
    d["fd"] = d.fd_raw_wave6.where(~d.country.isin(WAVE6_REVERSE_V59), 11 - d.fd_raw_wave6)
    compared = d.fd_harmonized.notna() & d.fd_raw_wave6.notna()
    mismatch = compared & ~np.isclose(d.fd_harmonized, d.fd_raw_wave6, equal_nan=True)
    reconstructed = crosswave_fd(d.C006, pd.Series(6, index=d.index), d.country)
    if not np.allclose(d.fd, reconstructed, rtol=0, atol=0, equal_nan=True):
        raise ValueError("The time-series response no longer matches the national coding rule.")
    audit = pd.DataFrame(
        {"country": d.country, "compared": compared.astype(int), "different": mismatch.astype(int)}
    )
    audit.groupby("country", as_index=False)[["compared", "different"]].sum().to_csv(
        OUT / "financial_satisfaction_export_audit.csv", index=False
    )
    checks["fd_export_differences"] = int(mismatch.sum())
    checks["fd_source"] = FD_SOURCE
    d = d.drop(columns=["X025R", "X047_WVS", "E041", "S017", "C006", "_merge"])
    # Apply the language restriction after assigning the original country record keys.
    admissible = ((d.country.ne("KAZ") | d.interview_language.eq(2230))
                  & (d.country.ne("UZB") | d.interview_language.eq(3630)))
    checks["language_exclusions"] = d.loc[~admissible].groupby("country").size().to_dict()
    assert checks["language_exclusions"] == {"KAZ": 1149, "UZB": 1380}
    d = d.loc[admissible].copy()
    m = pd.read_csv(OUT / "wvs6_external_coverage.csv")
    m = m.rename(
        columns={
            "iso3": "country",
            "country": "country_name",
            "NY.GDP.PCAP.PP.KD": "gdp",
            "SL.UEM.TOTL.ZS": "unemployment",
            "SP.URB.TOTL.IN.ZS": "urbanization",
        }
    )
    d = d.merge(
        m[
            [
                "country",
                "country_name",
                "gdp",
                "gini_disp",
                "gini_mkt",
                "abs_red",
                "unemployment",
                "urbanization",
            ]
        ],
        on="country",
        how="left",
        validate="many_to_one",
    )
    d["log_gdp"] = np.log(d.gdp)
    print("WVS merge", checks, flush=True)
    gallup_cache = OUT / "gallup_country_year.csv"
    political = ["v2xcl_disc", "v2mecenefm", "polity2", "leader_ideology_corrected"]
    if gallup_cache.exists():
        g = pd.read_csv(gallup_cache)
    else:
        bits = []
        selected = ["country", "year", "ccode"] + political
        for chunk in pd.read_stata(
            DATA / "Gallup/Gallup20052023 full only.dta",
            columns=selected,
            chunksize=150000,
            convert_categoricals=False,
        ):
            years = pd.to_datetime(chunk.year).dt.year
            x = chunk.loc[years.between(2010, 2014)].copy()
            x["year"] = years.loc[x.index]
            bits.append(x.drop_duplicates())
        g = pd.concat(bits, ignore_index=True).drop_duplicates()
        g.to_csv(gallup_cache, index=False)
    rows, audit = ([], [])
    for (cow, year), q in g.groupby(["ccode", "year"]):
        row = {"cow": cow, "year": year}
        for p in political:
            values = q[p].dropna()
            if p == "leader_ideology_corrected":
                values = values[values.astype(str).str.strip().ne("")]
            values = values.unique()
            row[p] = values[0] if len(values) == 1 else np.nan
            audit.append(
                dict(
                    cow=cow,
                    year=year,
                    variable=p,
                    unique_nonmissing=len(values),
                    values=" | ".join(map(str, values)),
                    source_countries=" | ".join(map(str, q.country.dropna().unique())),
                )
            )
        rows.append(row)
    g = pd.DataFrame(rows)
    d = d.merge(g, on=["cow", "year"], how="left", validate="many_to_one")
    d = merge_findex(d)
    context = [
        "trust",
        "gov_confidence",
        "competition",
        "ideology",
        "religion",
        "rich_importance",
        "work_leisure",
        "friends_family",
        "materialism",
        "civic_active",
        "pei",
        "fd",
    ]
    crows = []
    for country, q in d.groupby("country"):
        row = {
            "country": country,
            "year": int(q.year.iloc[0]),
            "cow": int(q.cow.iloc[0]),
            "n_raw": len(q),
        }
        for p in context:
            ok = q[p].notna() & q.weight.notna()
            row["national_" + p] = (
                np.average(q.loc[ok, p], weights=q.loc[ok, "weight"]) if ok.sum() >= 100 else np.nan
            )
            row["n_" + p] = int(ok.sum())
        for p in [
            "gdp",
            "log_gdp",
            "gini_disp",
            "gini_mkt",
            "abs_red",
            "unemployment",
            "urbanization",
        ] + political:
            row[p] = q[p].iloc[0]
        for variable, *_ in FINDEX_SPECS:
            row[variable] = q[variable].iloc[0]
        crows.append(row)
    contexts = pd.DataFrame(crows)
    d = d.merge(
        contexts[["country"] + ["national_" + p for p in context]],
        on="country",
        validate="many_to_one",
    )
    pd.DataFrame(audit).to_csv(OUT / "gallup_consistency_audit.csv", index=False)
    contexts.to_csv(OUT / "country_contexts.csv", index=False)
    d.to_csv(OUT / "prepared_data.csv.gz", index=False, compression="gzip")
    checks.update(
        base_n=int(
            d.dropna(
                subset=["income", "zsm", "weight", "age", "female", "education", "ideology"]
            ).shape[0]
        ),
        raw_countries=d.country.nunique(),
        gallup_context_years="2010-2014 exact year; multiple context values excluded",
        findex_variables=len(FINDEX_SPECS),
        findex_source_years=[2011, 2014],
        findex_join="Country only; observed source-year values; no historical backcast or respondent-level linkage",
    )
    (OUT / "data_audit.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    print(
        contexts[["gdp", "gini_disp", "abs_red"] + political].notna().sum().to_string(), flush=True
    )


DEM = ["age_c", "age2", "female", "edu_mid", "edu_high"]
RB = ["income_linear", "income_rcs1", "income_rcs2"]
BANDS = {"Income 1-5": (1, 5), "Income 6-10": (6, 10)}
KNOTS = (1.0, 4.0, 6.0, 8.0)


def load_data(rebuild=False):
    cache = OUT / "prepared_data.csv.gz"
    audit_path = OUT / "data_audit.json"
    audit_source = json.loads(audit_path.read_text(encoding="utf-8")).get("fd_source") if audit_path.exists() else None
    if rebuild or not cache.exists() or audit_source != FD_SOURCE:
        prepare_data()
    d = pd.read_csv(cache, float_precision="round_trip", low_memory=False)
    if "children" not in d:
        raw_path = (
            DATA / "WVSdataset/wave6/F00011887-WV6_Data_csv_v20201117/WV6_Data_csv_v20201117.csv"
        )
        raw = pd.read_csv(
            raw_path,
            sep=";",
            decimal=",",
            usecols=["B_COUNTRY_ALPHA", "V3", "V58", "V239", "V101", "V258"],
        )
        raw["country"] = raw.B_COUNTRY_ALPHA
        raw["record"] = raw.groupby("country").cumcount()
        raw["children"] = raw.V58.where(raw.V58.between(0, 8))
        raw["_check_id"] = raw.V3
        raw["_check_income"] = raw.V239.where(raw.V239.between(1, 10))
        raw["_check_zsm"] = 11 - raw.V101.where(raw.V101.between(1, 10))
        raw["_check_weight"] = raw.V258.where(raw.V258.gt(0))
        check = ["id", "income", "zsm", "weight"]
        d = d.merge(
            raw[["country", "record", "children"] + ["_check_" + x for x in check]],
            on=["country", "record"],
            how="left",
            validate="one_to_one",
            indicator=True,
        )
        if not d._merge.eq("both").all():
            raise ValueError("Child-count records do not match the existing WVS cache.")
        for name in check:
            if not np.allclose(
                d[name], d["_check_" + name], equal_nan=True, rtol=1e-10, atol=1e-10
            ):
                raise ValueError("Child-count record alignment failed for " + name)
        d = d.drop(columns=["_merge"] + ["_check_" + x for x in check])
        d.to_csv(cache, index=False, compression="gzip")
    if not d.children.dropna().isin(range(9)).all():
        raise ValueError("V58 must contain integers 0-8; 8 denotes eight or more children.")
    child_audit = OUT / "children_export_audit.csv"
    if rebuild or not child_audit.exists():
        audit = d.groupby("country").agg(
            raw_n=("record", "size"), children_valid_n=("children", "count")
        )
        audit["children_missing_n"] = audit.raw_n - audit.children_valid_n
        audit.to_csv(child_audit)
    if any((c.endswith("_2024") for c in d)):
        raise ValueError("The analysis cache must not contain 2024 Findex variables.")
    if d[["country", "record"]].duplicated().any():
        raise ValueError("Duplicate respondent record keys.")
    for j, name in enumerate(RB):
        d[name] = spline(d.income)[:, j]
    for i in range(2, 11):
        d[f"ideology_{i}"] = d.ideology.eq(i).astype(float).where(d.ideology.notna())
    d["ideology_c"] = d.ideology - 5.5
    d["income_c"] = d.income - 5.5
    d["income_c2"] = d.income_c**2
    return add_design(d)


def load_wave_data(wave):
    """Load the harmonized archive with observed survey-year macro indicators."""
    source = ROOT / "Crosswave/Results/Data/prepared_crosswave.csv.gz"
    if not source.exists():
        raise FileNotFoundError("Run the shared harmonized-data preparation first: " + str(source))
    data = pd.read_csv(source, float_precision="round_trip", low_memory=False)
    data = data.loc[data.wave.eq(int(wave))].copy()
    if data.empty:
        raise ValueError("The harmonized archive contains no records for this wave.")
    data["country_name"] = data.swiid_name.fillna(data.country)
    # A country-wave can span years. Average exact-year contexts over its
    # survey-weighted observations; incomplete year coverage remains missing.
    columns = ["gini_disp", "gini_mkt", "abs_red", "gdp", "unemployment", "urbanization"]
    for country, group in data.groupby("country", sort=True):
        if group.year.nunique() < 2:
            continue
        for variable in columns:
            if group.groupby("year")[variable].count().eq(0).any():
                value = np.nan
            else:
                valid = group[variable].notna() & group.weight.gt(0)
                value = np.average(group.loc[valid, variable], weights=group.loc[valid, "weight"])
            data.loc[group.index, variable] = value
    data["log_gdp"] = np.log(data.gdp)
    return add_design(data)


def spline(x, knots=KNOTS):
    x = np.asarray(x, float)
    k = np.asarray(knots, float)
    h = lambda v: np.maximum(x - v, 0.0) ** 3
    nonlinear = [
        (h(v) - h(k[-2]) * (k[-1] - v) / (k[-1] - k[-2]) + h(k[-1]) * (k[-2] - v) / (k[-1] - k[-2]))
        / (k[-1] - k[0]) ** 2
        for v in k[:-2]
    ]
    return np.stack([x] + nonlinear, axis=-1)


def controls(ideology=True, mode=None):
    if not ideology:
        return DEM.copy()
    mode = IDEOLOGY_MODE if mode is None else mode
    if mode not in ["continuous", "categorical"]:
        raise ValueError("Ideology mode must be continuous or categorical.")
    terms = ["ideology_c"] if mode == "continuous" else [f"ideology_{j}" for j in range(2, 11)]
    return DEM + terms


IDEOLOGY_UNAVAILABLE_COUNTRIES = ("CHN", "JOR", "SGP")


def complete_country(d, extras=(), ideology=True):
    """Retain countries where political self-placement was entirely unavailable."""
    q = complete(d, extras, ideology=False)
    if ideology:
        exempt = q.country.isin(IDEOLOGY_UNAVAILABLE_COUNTRIES)
        if q.loc[exempt, "ideology"].notna().any():
            raise ValueError("An ideology-exempt country contains observed self-placement.")
        q = q.loc[q.ideology.notna() | exempt].copy()
        q.loc[
            q.country.isin(IDEOLOGY_UNAVAILABLE_COUNTRIES),
            ["ideology_c"] + [f"ideology_{j}" for j in range(2, 11)],
        ] = 0.0
    return q


def complete(d, extras=(), ideology=True):
    required = ["country", "weight", "income", "zsm"] + DEM + list(extras)
    if ideology:
        required += ["ideology"]
    q = d.dropna(subset=list(dict.fromkeys(required))).copy()
    return q.loc[q.weight.gt(0)].copy()


def study_controls(ideology=True):
    """Common individual covariates for all current Study 1 analyses."""
    return controls(ideology) + MAIN_TERMS


CONTROL_DOMAINS = {
    "age": ["age_c", "age2"],
    "female": ["female"],
    "education": ["edu_mid", "edu_high"],
    "ideology": ["ideology_c"],
    "marital": [f"marital_{j}" for j in range(2, 7)],
    "employment": [f"employment_{j}" for j in range(2, 9)],
}
MAX_UNAVAILABLE_DOMAINS = 2
MIN_COUNTRY_N = 100
MIN_INCOME_CATEGORIES = 8


def available_country_sample(data, extras=(), controls=None, matrix_zeros=False,
                             outcomes=("zsm",), min_n=0, min_categories=0):
    """Use observed covariates, omitting wholly unavailable domains by survey.

    A survey is one country-wave when multiple waves are supplied. Zero design
    columns omit unavailable country-control blocks in pooled models; raw
    covariates remain missing. All measured required items use complete cases.
    """
    controls = study_controls() if controls is None else list(controls)
    groups = ["wave", "country"] if "wave" in data else ["country"]
    pieces, audit = [], []
    for identity, raw in data.groupby(groups, sort=True):
        identity = identity if isinstance(identity, tuple) else (identity,)
        key = dict(zip(groups, identity))
        missing, omitted = [], []
        for domain, terms in CONTROL_DOMAINS.items():
            selected = [term for term in terms if term in controls]
            if selected and raw[selected].isna().all().all():
                missing.append(domain)
                omitted.extend(selected)
        required = (["income", "weight"] + list(outcomes) + list(extras)
                    + [term for term in controls if term not in omitted])
        q = raw.dropna(subset=list(dict.fromkeys(required))).copy()
        q = q.loc[q.weight.gt(0)]
        allowed = len(missing) <= MAX_UNAVAILABLE_DOMAINS
        support = len(q) >= min_n and q.income.nunique() >= min_categories
        audit.append(dict(**key, raw_n=len(raw), complete_n=len(q),
                          retained_n=len(q) if allowed and support else 0,
                          omitted_domains=";".join(missing),
                          omitted_terms=";".join(omitted),
                          unavailable_domain_count=len(missing),
                          eligible_controls=allowed, eligible_support=support,
                          observed_income_categories=q.income.nunique()))
        if allowed and support and len(q):
            if matrix_zeros and omitted:
                q.loc[:, omitted] = 0.0
            pieces.append(q)
    return (pd.concat(pieces, ignore_index=True) if pieces else data.iloc[:0].copy(),
            pd.DataFrame(audit))


def expanded_complete(data, extras=(), outcomes=("zsm",)):
    """Country-survey eligibility shared with the national first-stage models."""
    q, _ = available_country_sample(data, extras, matrix_zeros=True,
                                    outcomes=outcomes, min_n=MIN_COUNTRY_N,
                                    min_categories=MIN_INCOME_CATEGORIES)
    return q


def study_complete(d, extras=(), ideology=True):
    """Complete covariates and the common three-country exclusion policy."""
    d = d.loc[~d.country.isin(IDEOLOGY_UNAVAILABLE_COUNTRIES)].copy()
    return restrict(complete(d, extras, ideology=ideology), main=True)


def study_fit(q, terms, equal=False, **kwargs):
    """WLS using original survey weights; optional alternative country weighting."""
    model = fit(q, terms, equal=equal, **kwargs)
    if not equal:
        ratio = model["w"] / model["q"].weight.to_numpy(float)
        if not np.allclose(ratio, ratio[0], rtol=1e-10, atol=1e-12):
            raise ValueError("Original survey-weight ratios were not preserved.")
    return model


def fit(q, terms, equal=False, outcome="zsm", min_countries=2):
    terms = list(dict.fromkeys(terms))
    q = q.dropna(subset=terms + [outcome, "country", "weight"]).copy()
    q = q.loc[q.weight.gt(0)].copy()
    c, levels = pd.factorize(q.country, sort=True)
    g, n = (len(levels), len(q))
    if g < min_countries:
        raise ValueError(f"Only {g} countries in {outcome} model.")
    w = q.weight.to_numpy(float, copy=True)
    if equal:
        w = w / np.bincount(c, weights=w)[c]
    w = w / w.mean()
    sw = np.bincount(c, weights=w)
    original_x = q[terms].to_numpy(float)
    y = q[outcome].to_numpy(float)
    if not (np.isfinite(original_x).all() and np.isfinite(y).all()):
        raise ValueError("Non-finite observations in the design.")
    xmeans = np.column_stack(
        [np.bincount(c, weights=w * original_x[:, j]) / sw for j in range(len(terms))]
    )
    ymeans = np.bincount(c, weights=w * y) / sw
    x = original_x - xmeans[c]
    yc = y - ymeans[c]
    norms = np.sqrt(np.average(x * x, weights=w, axis=0))
    keep = norms > 1e-10
    dropped = list(np.asarray(terms)[~keep])
    terms = list(np.asarray(terms)[keep])
    original_x, x, xmeans, norms = (original_x[:, keep], x[:, keep], xmeans[:, keep], norms[keep])
    if n <= len(terms) + g:
        raise ValueError("Insufficient residual degrees of freedom.")
    xs = x / norms
    info = xs.T * w @ xs
    if np.linalg.matrix_rank(info, tol=1e-08) != len(terms):
        raise ValueError("Rank-deficient design: " + ", ".join(terms))
    bread_scaled = np.linalg.inv(info)
    rhs = xs.T * w @ yc
    bs = bread_scaled @ rhs
    residual = yc - xs @ bs
    score = np.zeros((g, len(terms)))
    np.add.at(score, c, xs * (w * residual)[:, None])
    correction = g / (g - 1) * (n - 1) / (n - len(terms) - g)
    cov = bread_scaled @ score.T @ score @ bread_scaled * correction
    b, cov = (bs / norms, cov / norms[:, None] / norms[None, :])
    cov = (cov + cov.T) / 2
    sse = np.dot(w, residual**2)
    sst = np.dot(w, (y - np.average(y, weights=w)) ** 2)
    within_sst = np.dot(w, yc**2)
    return dict(
        b=b,
        V=cov,
        terms=terms,
        dropped=dropped,
        n=n,
        g=g,
        df=g - 1,
        r2=1 - sse / sst,
        adjusted_r2=1 - sse / (n - len(terms) - g) / (sst / (n - 1)),
        within_r2=1 - sse / within_sst,
        adjusted_within_r2=1 - sse / (n - len(terms) - g) / (within_sst / (n - g)),
        rmse=np.sqrt(sse / w.sum()),
        q=q,
        x=xs,
        y=yc,
        w=w,
        c=c,
        norms=norms,
        A=info,
        rhs=rhs,
        countries=list(levels),
        e=residual,
        xmean=np.average(original_x, weights=w, axis=0),
        ymean=np.average(y, weights=w),
        xmeans=xmeans,
        ymeans=ymeans,
        outcome=outcome,
        correction=correction,
        country_equal=bool(equal),
        bread=bread_scaled / norms[:, None] / norms[None, :],
    )


def estimate(f, L):
    if isinstance(L, dict):
        unknown = set(L).difference(f["terms"])
        if unknown:
            raise KeyError(f"Unknown contrast terms: {unknown}")
        L = np.array([L.get(t, 0.0) for t in f["terms"]])
    L = np.asarray(L, float)
    value = float(L @ f["b"])
    se = float(np.sqrt(max(0.0, L @ f["V"] @ L)))
    critical = stats.t.ppf(0.975, f["df"])
    return dict(
        estimate=value,
        se=se,
        lo=value - critical * se,
        hi=value + critical * se,
        p=float(2 * stats.t.sf(abs(value / se), f["df"])) if se else np.nan,
    )


def joint(f, terms):
    ii = [f["terms"].index(t) for t in terms]
    b, v = (f["b"][ii], f["V"][np.ix_(ii, ii)])
    rank = np.linalg.matrix_rank(v)
    if rank == 0:
        raise ValueError("No estimable covariance in joint test.")
    value = float(b @ np.linalg.pinv(v) @ b / rank)
    return dict(F=value, df1=rank, df2=f["df"], p=float(stats.f.sf(value, rank, f["df"])))


def within_z(q, var):
    result = pd.Series(np.nan, index=q.index)
    support = []
    for country, sub in q.groupby("country"):
        mean = np.average(sub[var], weights=sub.weight)
        sd = np.sqrt(np.average((sub[var] - mean) ** 2, weights=sub.weight))
        if sd > 1e-08:
            result.loc[sub.index] = (sub[var] - mean) / sd
        support.append(
            dict(
                country=country,
                mean=float(mean),
                sd=float(sd),
                minus1=float(mean - sd),
                plus1=float(mean + sd),
                observed_min=float(sub[var].min()),
                observed_max=float(sub[var].max()),
                n=len(sub),
                minus1_outside=mean - sd < sub[var].min(),
                plus1_outside=mean + sd > sub[var].max(),
            )
        )
    return (result, support)


def bh(p):
    p = np.asarray(p, float)
    result = np.full(len(p), np.nan)
    ix = np.flatnonzero(np.isfinite(p))
    ix = ix[np.argsort(p[ix])]
    result[ix] = np.minimum(
        1.0, np.minimum.accumulate((p[ix] * len(ix) / np.arange(1, len(ix) + 1))[::-1])[::-1]
    )
    return result


def prediction(f, overrides, **labels):
    profile = f["xmean"].copy()
    for t, value in overrides.items():
        profile[f["terms"].index(t)] = value
    L = profile - f["xmean"]
    result = estimate(f, L)
    result["estimate"] += f["ymean"]
    result["lo"] += f["ymean"]
    result["hi"] += f["ymean"]
    result.pop("p")
    return dict(**labels, **result)


def band_vector(f, band, moderator=None, value=0.0, method="adjacent"):
    low, high = BANDS[band]
    if method == "adjacent":
        delta = (spline(high) - spline(low)) / (high - low)
    elif method == "ols":
        grid = np.arange(low, high + 1.0)
        z = grid - grid.mean()
        delta = z @ spline(grid) / (z @ z)
    else:
        raise ValueError(method)
    L = np.zeros(len(f["terms"]))
    for j, term in enumerate(RB):
        L[f["terms"].index(term)] = delta[j]
        if moderator is not None:
            L[f["terms"].index(term + "_" + moderator)] = delta[j] * value
    return L


def export_models(out, models):
    out.mkdir(parents=True, exist_ok=True)
    (out / "models").mkdir(exist_ok=True)
    coefficients, fits, country_rows, weight_rows = ([], [], [], [])
    for name, f in models.items():
        for j, term in enumerate(f["terms"]):
            L = np.zeros(len(f["terms"]))
            L[j] = 1.0
            coefficients.append(dict(model=name, term=term, **estimate(f, L)))
        fits.append(
            dict(
                model=name,
                n=f["n"],
                countries=f["g"],
                parameters=len(f["terms"]) + f["g"],
                r2=f["r2"],
                adjusted_r2=f["adjusted_r2"],
                within_r2=f["within_r2"],
                adjusted_within_r2=f["adjusted_within_r2"],
                rmse=f["rmse"],
                kish_effective_n=f["w"].sum() ** 2 / (f["w"] @ f["w"]),
                weighting=(
                    "Equal country totals" if f.get("country_equal", False) else "Survey weights"
                ),
                dropped_constant_terms=";".join(f["dropped"]),
            )
        )
        for j, country in enumerate(f["countries"]):
            country_rows.append(
                dict(
                    model=name,
                    country=country,
                    n=int((f["c"] == j).sum()),
                    intercept=float(f["ymeans"][j] - f["xmeans"][j] @ f["b"]),
                )
            )
            total = float(f["w"][f["c"] == j].sum())
            weight_rows.append(
                dict(
                    model=name,
                    country=country,
                    n=int((f["c"] == j).sum()),
                    total_weight=total,
                    proportion_weight=total / f["w"].sum(),
                    original_survey_weight=float(f["q"].loc[f["c"] == j, "weight"].sum()),
                )
            )
        np.savez_compressed(
            out / "models" / f"{name}.npz",
            terms=np.array(f["terms"]),
            beta=f["b"],
            covariance=f["V"],
            df=f["df"],
            xmean=f["xmean"],
            ymean=f["ymean"],
        )
    write_csv(coefficients, out / "coefficients.csv")
    write_csv(fits, out / "model_fit.csv")
    write_csv(country_rows, out / "country_fixed_effects.csv")
    write_csv(weight_rows, out / "country_estimation_weights.csv")
    table = pd.DataFrame(coefficients)
    row_terms = list(dict.fromkeys(table.term))
    lines = [
        "\\begin{tabular}{l" + "r" * len(models) + "}",
        "\\hline",
        "Term & " + " & ".join((n.replace("_", "\\_") for n in models)) + " \\\\",
        "\\hline",
    ]
    for term in row_terms:
        cells = []
        for name in models:
            sub = table.loc[table.model.eq(name) & table.term.eq(term)]
            cells.append(f"{sub.iloc[0].estimate:.3f} ({sub.iloc[0].se:.3f})" if len(sub) else "--")
        lines.append(term.replace("_", "\\_") + " & " + " & ".join(cells) + " \\\\")
    for metric in ["n", "countries", "r2", "adjusted_r2", "within_r2"]:
        entries = [
            str(fits[i][metric]) if metric in ["n", "countries"] else f"{fits[i][metric]:.3f}"
            for i in range(len(fits))
        ]
        lines.append(metric.replace("_", "\\_") + " & " + " & ".join(entries) + " \\\\")
    lines += ["\\hline", "\\end{tabular}"]
    (out / "regression_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_csv(rows, path):
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")


def write_json(value, path):
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8"
    )


def style():
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def save_figure(fig, name, dpi=240):
    folder = ROOT / "Figures"
    folder.mkdir(exist_ok=True)
    for suffix in ["png", "pdf"]:
        fig.savefig(folder / f"{name}.{suffix}", dpi=dpi, facecolor="white", bbox_inches="tight")


u = sys.modules[__name__]
extra = u
sys.modules["analyze_nonlinearity"] = u
u.__dict__.update(globals())


class CrosswaveContexts:
    """Country-year contextual data from supplied sources."""

    @staticmethod
    def attach_country_data(d, rebuild=False):
        """Attach one documented contextual value per country and survey year; never impute years."""
        CrosswaveContexts.OUT.mkdir(exist_ok=True, parents=True)
        files = [
            CrosswaveContexts.DATA / "ASPIRE/ASPIRE performance indicators.dta",
            CrosswaveContexts.DATA / "DPI/DPI2020/DPI2020.dta",
            CrosswaveContexts.DATA / "GPS/country.dta",
            CrosswaveContexts.DATA / "GDIM/GDIM_2023_03.csv",
            *sorted((CrosswaveContexts.DATA / "ILOSTAT").glob("*.csv")),
            *sorted((CrosswaveContexts.DATA / "V-Dem").glob("*.csv")),
            *sorted((CrosswaveContexts.DATA / "WGI").glob("*.csv")),
            *sorted((CrosswaveContexts.DATA / "WHO").glob("*.xlsx")),
            *sorted((CrosswaveContexts.DATA / "WHO/service-coverage/data").glob("*.csv")),
        ]
        signature = dict(
            code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            files=[
                dict(
                    path=str(f.relative_to(CrosswaveContexts.DATA)),
                    size=f.stat().st_size,
                    mtime_ns=f.stat().st_mtime_ns,
                )
                for f in files
            ],
            keys=d[["country", "year"]]
            .drop_duplicates()
            .sort_values(["country", "year"])
            .to_dict("records"),
        )
        cache, manifest = (
            CrosswaveContexts.OUT / "external_country_contexts.csv",
            CrosswaveContexts.OUT / "external_context_manifest.json",
        )
        if not rebuild and cache.exists() and manifest.exists():
            if json.loads(manifest.read_text(encoding="utf-8")) == signature:
                contexts = pd.read_csv(cache)
                return CrosswaveContexts._attach(d, contexts)
        keys = d[["country", "year", "cow"]].drop_duplicates().copy()
        if keys.duplicated(["country", "year"]).any():
            raise ValueError("Country-year COW identifiers conflict.")
        contexts = keys[["country", "year"]].copy()
        links, definitions = ([], [])

        def add(
            variable,
            frame,
            country="country",
            year="year",
            value="value",
            source="",
            source_code="",
            units="",
            match="nearest",
            note="",
        ):
            a = (
                frame[[country, year, value]]
                .rename(columns={country: "country", year: "source_year", value: "value"})
                .copy()
            )
            a["country"] = (
                a.country.astype(str)
                .str.strip()
                .replace({"ROM": "ROU", "TMP": "TLS", "ZAR": "COD"})
            )
            a["source_year"] = pd.to_numeric(a.source_year, errors="coerce")
            a["value"] = pd.to_numeric(a.value, errors="coerce")
            a = a[a.country.isin(keys.country)].dropna(subset=["value", "source_year"])
            group = a.groupby(["country", "source_year"], as_index=False).agg(
                value=("value", "first"),
                minimum=("value", "min"),
                maximum=("value", "max"),
                records=("value", "size"),
            )
            if not np.allclose(group.minimum, group.maximum, rtol=1e-07, atol=1e-08):
                raise ValueError(
                    f"Conflicting sources require an explicit priority rule: {variable}"
                )
            q = keys[["country", "year"]].merge(group, on="country", how="left")
            q["year_gap"] = q.source_year - q.year
            q["absolute_gap"] = q.year_gap.abs()
            q = q.sort_values(
                ["country", "year", "absolute_gap", "year_gap"], na_position="last"
            ).drop_duplicates(["country", "year"])
            if match == "exact":
                eligible = q.absolute_gap.eq(0)
            elif match == "cohort":
                eligible = q.value.notna()
            else:
                eligible = q.absolute_gap.le(CrosswaveContexts.MAX_YEAR_GAP)
            q["eligible"] = eligible
            q["variable"] = variable
            q["source"] = source
            q["source_code"] = source_code
            q["match_rule"] = match
            q["note"] = note
            links.append(q)
            values = q.set_index(["country", "year"]).value.where(
                q.set_index(["country", "year"]).eligible
            )
            dates = q.set_index(["country", "year"]).source_year.where(
                q.set_index(["country", "year"]).eligible
            )
            contexts[variable] = pd.MultiIndex.from_frame(contexts[["country", "year"]]).map(values)
            contexts[variable + "__year"] = pd.MultiIndex.from_frame(
                contexts[["country", "year"]]
            ).map(dates)
            definitions.append(
                dict(
                    variable=variable,
                    source=source,
                    source_code=source_code,
                    units=units,
                    match_rule=match,
                    max_gap=CrosswaveContexts.MAX_YEAR_GAP if match == "nearest" else None,
                    note=note,
                    source_files=";".join(
                        (
                            str(f.relative_to(CrosswaveContexts.DATA))
                            for f in files
                            if source.split()[0].lower()
                            in str(f.relative_to(CrosswaveContexts.DATA)).lower()
                        )
                    ),
                )
            )
            print(
                f"Context {variable:32s} country-years={contexts[variable].notna().sum():2d}",
                flush=True,
            )

        aspire_specs = {
            "per_sa_allsa.cov_q1_tot": "aspire_sa_poor_coverage",
            "per_sa_allsa.adq_q1_tot": "aspire_sa_poor_adequacy",
            "per_allsp.cov_pop_tot": "aspire_sp_coverage",
        }
        pieces = []
        for q in pd.read_stata(
            CrosswaveContexts.DATA / "ASPIRE/ASPIRE performance indicators.dta",
            columns=["Country_Code", "Year", "Indicator_Code", "val"],
            chunksize=100000,
            convert_categoricals=False,
        ):
            q = q[q.Indicator_Code.isin(aspire_specs)].copy()
            q["Year"] = pd.to_numeric(q.Year, errors="coerce")
            pieces.append(
                q[
                    q.Year.between(
                        keys.year.min() - CrosswaveContexts.MAX_YEAR_GAP,
                        keys.year.max() + CrosswaveContexts.MAX_YEAR_GAP,
                    )
                ]
            )
        aspire = pd.concat(pieces, ignore_index=True)
        for code, var in aspire_specs.items():
            add(
                var,
                aspire[aspire.Indicator_Code.eq(code)],
                "Country_Code",
                "Year",
                "val",
                source="ASPIRE",
                source_code=code,
                units="percent",
                note="Post-transfer welfare quintiles; adequacy is benefits / beneficiary income or consumption, not coverage.",
            )
        who = CrosswaveContexts.DATA / "WHO"
        gh = pd.read_excel(
            next(who.glob("GHED*.xlsx")),
            sheet_name="Data",
            usecols=["code", "year", "oops_che", "gghed_gdp"],
        )
        for code, var in [("oops_che", "who_oop_share"), ("gghed_gdp", "who_public_health_gdp")]:
            add(var, gh, "code", "year", code, source="WHO GHED", source_code=code, units="percent")
        uhc = pd.read_csv(who / "service-coverage/data/UHC_INDEX_REPORTED.csv", low_memory=False)
        add(
            "who_uhc",
            uhc[uhc.SpatialDimension.eq("COUNTRY")],
            "SpatialDimensionValueCode",
            "TimeDim",
            "NumericValue",
            source="WHO UHC",
            source_code="UHC_INDEX_REPORTED",
            units="index 0-100",
            note="2025 revision of historical series.",
        )
        hardship = who / "financialhardship_who_gho.xlsx"
        h = pd.read_excel(hardship, sheet_name="FINPROTECTION_COUNTRY_COMPONENT")
        h = h[
            h.IndicatorLevel.eq("Total") & h.IndicatorCode.eq("FINANCIALHARDSHIP_PROPORTIONOFPOP")
        ]
        note = "SDG3.8.2 2025 definition: positive OOP exceeding 40% of discretionary household budget; actual survey year."
        add(
            "who_health_hardship",
            h,
            "SpatialDimensionValueCode",
            "TimeDim",
            "Numeric",
            source="WHO financial hardship",
            source_code="Total",
            units="percent",
            note=note,
        )
        h = pd.read_excel(hardship, sheet_name="FINPROTECTION_COUNTRY_WEALTHQUI")
        h = h[
            h.HOUSEHOLD_WELFARE_QUINTILE.str.startswith("Q1")
            & h.IndicatorCode.eq("FINANCIALHARDSHIP_PROPORTIONOFPOP")
        ]
        add(
            "who_health_hardship_poor",
            h,
            "SpatialDimensionValueCode",
            "YEAR",
            "Numeric",
            source="WHO financial hardship",
            source_code="Q1",
            units="percent",
            note=note,
        )
        ilo = CrosswaveContexts.DATA / "ILOSTAT"
        q = pd.read_csv(next(ilo.glob("SDG_0852*.csv")))
        q = q[q.sex.eq("SEX_T") & q.classif1.eq("AGE_YTHADULT_Y15-24")]
        add(
            "ilo_youth_unemployment",
            q,
            "ref_area",
            "time",
            "obs_value",
            source="ILOSTAT",
            source_code="SDG_0852_SEX_AGE_RT:SEX_T:AGE_YTHADULT_Y15-24",
            units="percent",
        )
        q = pd.read_csv(next(ilo.glob("EMP_TEMP*.csv")))
        q = q[
            q.sex.eq("SEX_T")
            & q.classif1.isin(["STE_ICSE93_TOTAL", "STE_ICSE93_3", "STE_ICSE93_5"])
        ]
        if q.duplicated(["ref_area", "time", "source", "classif1"]).any():
            raise ValueError("Duplicate ILO employment source/classification records.")
        p = q.pivot(index=["ref_area", "time", "source"], columns="classif1", values="obs_value")
        p = p.dropna(subset=["STE_ICSE93_TOTAL", "STE_ICSE93_3", "STE_ICSE93_5"]).reset_index()
        p["value"] = 100 * (p["STE_ICSE93_3"] + p["STE_ICSE93_5"]) / p["STE_ICSE93_TOTAL"]
        add(
            "ilo_vulnerable_employment",
            p,
            "ref_area",
            "time",
            "value",
            source="ILOSTAT",
            source_code="ICSE93:100*(3+5)/TOTAL",
            units="percent",
            note="Own-account and contributing-family workers; numerator/denominator share the same source.",
        )
        q = pd.read_csv(next(ilo.glob("SDG_0131*.csv")))
        q = q[q.sex.eq("SEX_T") & q.classif1.eq("SOC_CONTIG_UNE")]
        add(
            "ilo_unemployment_benefits",
            q,
            "ref_area",
            "time",
            "obs_value",
            source="ILOSTAT",
            source_code="SOC_CONTIG_UNE",
            units="percent of unemployed",
        )
        for prefix, var in [
            ("ILR_TUMT", "ilo_union_density"),
            ("ILR_CBCT", "ilo_bargaining_coverage"),
        ]:
            q = pd.read_csv(next(ilo.glob(prefix + "*.csv")))
            add(
                var,
                q,
                "ref_area",
                "time",
                "obs_value",
                source="ILOSTAT",
                source_code=prefix,
                units="percent",
            )
        vdvars = {
            "v2peedueq": "vdem_education_equality",
            "v2pehealth": "vdem_health_equality",
            "v2dlunivl": "vdem_public_universalism",
            "v2pepwrses": "vdem_power_equality",
            "v2xcl_disc": "v2xcl_disc",
            "v2mecenefm": "v2mecenefm",
        }
        vd = pd.read_csv(
            next((CrosswaveContexts.DATA / "V-Dem").glob("*.csv")),
            usecols=["country_text_id", "COWcode", "year"] + list(vdvars),
            low_memory=False,
        )
        vd = vd[vd.year.between(keys.year.min(), keys.year.max())]
        hk = vd[vd.country_text_id.eq("HKG")].copy()
        hk["country"] = "HKG"
        vd = vd.merge(
            keys[["country", "cow"]].drop_duplicates(),
            left_on="COWcode",
            right_on="cow",
            how="inner",
            validate="many_to_one",
        )
        vd = pd.concat([vd, hk], ignore_index=True)
        for code, var in vdvars.items():
            add(
                var,
                vd,
                value=code,
                source="V-Dem v16",
                source_code=code,
                units="interval estimate or composite index",
                match="exact",
                note="West Bank and Gaza not pooled into the combined WVS Palestine sample. Negative interval estimates are valid.",
            )
        gps = pd.read_stata(CrosswaveContexts.DATA / "GPS/country.dta", convert_categoricals=False)
        gps["year"] = 2012
        for code, var in [
            ("trust", "gps_trust"),
            ("posrecip", "gps_positive_reciprocity"),
            ("negrecip", "gps_negative_reciprocity"),
            ("altruism", "gps_altruism"),
            ("risktaking", "gps_risk_taking"),
            ("patience", "gps_patience"),
        ]:
            add(
                var,
                gps,
                "isocode",
                "year",
                code,
                source="GPS",
                source_code=code,
                units="standardized country mean",
                note="Independent 2012 Gallup preference sample; match only when WVS year is within two years.",
            )
        wgi = pd.read_csv(next((CrosswaveContexts.DATA / "WGI").glob("*.csv")), low_memory=False)
        add(
            "wgi_voice",
            wgi[wgi["Governance dimension"].eq("va")],
            "Economy (code)",
            "Year",
            "Governance estimate (approx. -2.5 to +2.5)",
            source="WGI",
            source_code="va",
            units="governance estimate",
            match="exact",
            note="2026 release. Other WGI dimensions are not supplied in the current file.",
        )
        dpi = pd.read_stata(
            CrosswaveContexts.DATA / "DPI/DPI2020/DPI2020.dta",
            convert_categoricals=False,
            convert_dates=False,
        )
        q = dpi[dpi.execrlc.isin([1, 2, 3])].copy()
        q["left"] = q.execrlc.eq(3).astype(float)
        add(
            "dpi_left_executive",
            q,
            "ifs",
            "year",
            "left",
            source="DPI",
            source_code="execrlc:3 vs 1/2",
            units="left=1, right/center=0",
            match="exact",
            note="Categorical contrast, not a one-SD shift. Unknown orientation 0 and missing code -999 are excluded.",
        )
        add(
            "dpi_checks",
            dpi[dpi.checks.ge(0)],
            "ifs",
            "year",
            "checks",
            source="DPI",
            source_code="checks",
            units="institutional-checks index",
            match="exact",
        )
        gd = pd.read_csv(CrosswaveContexts.DATA / "GDIM/GDIM_2023_03.csv")
        gd = gd[
            gd.cohort.eq(1970)
            & gd.parent.eq("avg")
            & gd.child.eq("all")
            & gd.status.eq("Retrospective question")
        ].copy()
        if gd.code.duplicated().any():
            raise ValueError("GDIM source selection is not unique by country.")
        gd["mobility"] = 1 - gd.COR
        add(
            "gdim_education_mobility",
            gd,
            "code",
            "year",
            "mobility",
            source="GDIM",
            source_code="1-COR:1970:avg:all:retrospective",
            units="1 minus parent-child schooling correlation",
            match="cohort",
            note="Historical 1970-1979 birth cohort, retrospective parental education only. Survey year is provenance, not the date of mobility.",
        )
        contexts.to_csv(cache, index=False)
        pd.concat(links, ignore_index=True).to_csv(
            CrosswaveContexts.OUT / "external_country_links.csv", index=False
        )
        pd.DataFrame(definitions).to_csv(
            CrosswaveContexts.OUT / "external_indicator_definitions.csv", index=False
        )
        manifest.write_text(json.dumps(signature, indent=2), encoding="utf-8")
        return CrosswaveContexts._attach(d, contexts)

    @staticmethod
    def _attach(d, contexts):
        columns = [c for c in contexts if c not in ["country", "year"]]
        d = d.drop(columns=[c for c in columns if c in d])
        return d.merge(
            contexts[["country", "year"] + columns],
            on=["country", "year"],
            how="left",
            validate="many_to_one",
        )


CrosswaveContexts.ROOT = ROOT / "Crosswave"
CrosswaveContexts.DATA = (
    Path(os.environ.get("ZSM_PAPER_ROOT", "D:\\zerosumABM_paper")) / "codes/datasets"
)
CrosswaveContexts.OUT = CrosswaveContexts.ROOT / "Results/Data"
CrosswaveContexts.MAX_YEAR_GAP = 2
CrosswaveContexts.NEW_COUNTRY = [
    (
        "who_oop_share",
        "Out-of-pocket share of health spending",
        "Health and social protection",
        None,
    ),
    ("who_public_health_gdp", "Public health spending / GDP", "Health and social protection", None),
    ("who_uhc", "Universal health service coverage", "Health and social protection", None),
    (
        "who_health_hardship",
        "Health-spending financial hardship",
        "Health and social protection",
        None,
    ),
    (
        "who_health_hardship_poor",
        "Health hardship: poorest welfare quintile",
        "Health and social protection",
        None,
    ),
    (
        "aspire_sa_poor_coverage",
        "Social assistance coverage: poorest quintile",
        "Health and social protection",
        None,
    ),
    (
        "aspire_sa_poor_adequacy",
        "Benefit adequacy: poorest quintile",
        "Health and social protection",
        None,
    ),
    (
        "aspire_sp_coverage",
        "Population covered by social protection",
        "Health and social protection",
        None,
    ),
    ("ilo_youth_unemployment", "Youth unemployment rate", "Labour markets", None),
    ("ilo_vulnerable_employment", "Vulnerable employment share", "Labour markets", None),
    (
        "ilo_unemployment_benefits",
        "Unemployed receiving benefits",
        "Health and social protection",
        None,
    ),
    ("ilo_union_density", "Trade union density", "Labour markets", None),
    ("ilo_bargaining_coverage", "Collective bargaining coverage", "Labour markets", None),
    (
        "vdem_education_equality",
        "Equality in access to education",
        "Opportunity and public services",
        None,
    ),
    (
        "vdem_health_equality",
        "Equality in access to health care",
        "Opportunity and public services",
        None,
    ),
    (
        "vdem_public_universalism",
        "Universal provision of public services",
        "Opportunity and public services",
        None,
    ),
    ("vdem_power_equality", "Political power across economic groups", "Politics", None),
    ("gps_trust", "Trust: independent GPS sample", "Social climate", None),
    ("gps_positive_reciprocity", "Positive reciprocity", "Social climate", None),
    ("gps_negative_reciprocity", "Negative reciprocity", "Social climate", None),
    ("gps_altruism", "Altruism", "Social climate", None),
    ("gps_risk_taking", "Willingness to take risks", "Culture and preferences", None),
    ("gps_patience", "Patience", "Culture and preferences", None),
    ("wgi_voice", "Voice and accountability", "Politics", None),
    ("dpi_left_executive", "Left-wing executive party", "Politics", None),
    ("dpi_checks", "Institutional checks and balances", "Politics", None),
    (
        "gdim_education_mobility",
        "Intergenerational educational mobility",
        "Opportunity and public services",
        None,
    ),
]


class CrosswavePreparation:
    """Harmonize WVS Waves 3, 5 and 6 and audit country-year linkage."""

    @staticmethod
    def extract():
        path = CrosswavePreparation.OUT / "harmonized_raw.csv.gz"
        if path.exists():
            cached = pd.read_csv(path, low_memory=False, float_precision="round_trip")
            if set(CrosswavePreparation.COLS).issubset(cached):
                return cached
        frames = []
        for chunk in pd.read_csv(
            CrosswavePreparation.SOURCE,
            usecols=CrosswavePreparation.COLS,
            chunksize=50000,
            low_memory=False,
        ):
            wave = pd.to_numeric(chunk.S002VS, errors="coerce")
            chunk = chunk.loc[wave.isin(CrosswavePreparation.WAVES)].copy()
            if len(chunk):
                frames.append(chunk)
        d = pd.concat(frames, ignore_index=True)
        for key in CrosswavePreparation.COLS:
            if key != "COUNTRY_ALPHA":
                d[key] = pd.to_numeric(
                    d[key].astype(str).str.replace(",", ".", regex=False), errors="coerce"
                )
        d.to_csv(path, index=False, compression="gzip")
        return d

    @staticmethod
    def measure(raw):

        def valid(key, low, high):
            return raw[key].where(raw[key].between(low, high))

        d = pd.DataFrame(
            dict(
                wave=raw.S002VS.astype(int),
                country=raw.COUNTRY_ALPHA,
                year=raw.S020.astype(int),
                cow=raw.COW_NUM,
                weight=valid("S017", 1e-12, np.inf),
                income=valid("X047_WVS", 1, 10),
                zsm=11 - valid("E041", 1, 10),
                age=valid("X003", 15, 110),
                female=valid("X001", 1, 2) - 1,
                education=valid("X025R", 1, 3),
                ideology=valid("E033", 1, 10),
                fd=crosswave_fd(raw.C006, raw.S002VS, raw.COUNTRY_ALPHA),
                savings=valid("X044", 1, 4) - 1,
                pei=valid("E040", 1, 10),
                competition=11 - valid("E039", 1, 10),
                inequality_acceptance=valid("E035", 1, 10),
                individual_responsibility=11 - valid("E037", 1, 10),
                agency=valid("A173", 1, 10),
                fairness=valid("A168A", 1, 10),
                gov_confidence=5 - valid("E069_11", 1, 4),
                trust=2 - valid("A165", 1, 2),
                religion=5 - valid("A006", 1, 4),
                rich_importance=valid("A190", 1, 6),
                security_importance=valid("A191", 1, 6),
                work_leisure=valid("A003", 1, 4) - valid("A005", 1, 4),
                friends_family=valid("A001", 1, 4) - valid("A002", 1, 4),
                materialism=5 - valid("Y001", 0, 5),
                poor_health=valid("A009", 1, 4),
                marital=valid("X007", 1, 6),
                children=valid("X011", 0, 8),
                employment=valid("X028", 1, 8),
                town_size=valid("X049", 1, 8),
            )
        )
        cv = pd.concat([valid(f"A{x:03d}", 0, 2) for x in range(98, 106)], axis=1)
        d["civic_active"] = cv.eq(2).any(axis=1).astype(float).where(cv.notna().all(axis=1))
        d["record"] = d.groupby(["wave", "country"]).cumcount()
        d["age_c"] = (d.age - 45) / 10.0
        d["age2"] = d.age_c**2
        d["edu_mid"] = d.education.eq(2).astype(float).where(d.education.notna())
        d["edu_high"] = d.education.eq(3).astype(float).where(d.education.notna())
        d["ideology_c"] = d.ideology - 5.5
        d["income_c"] = d.income - 5.5
        d["income_c2"] = d.income_c**2
        for j, name in enumerate(u.RB):
            d[name] = u.spline(d.income)[:, j]
        for name in ["food", "medical", "cash"]:
            d[name] = np.nan
        six = u.load_data()
        harm = d[d.wave.eq(6)].copy()
        compare = harm.merge(
            six.drop(columns="fd_harmonized"),
            on=["country", "record"],
            suffixes=("_harmonized", "_current"),
            validate="one_to_one",
        )
        rows = []
        for name in [x for x in d if x in six and x not in ["country", "record"]]:
            a, b = (compare[name + "_harmonized"], compare[name + "_current"])
            try:
                jointly = a.notna() & b.notna()
                rows.append(
                    dict(
                        variable=name,
                        joint_n=int(jointly.sum()),
                        value_differences=int((~np.isclose(a[jointly], b[jointly])).sum()),
                        missingness_differences=int((a.isna() != b.isna()).sum()),
                    )
                )
            except TypeError:
                pass
        pd.DataFrame(rows).to_csv(
            CrosswavePreparation.OUT / "wave6_harmonization_audit.csv", index=False
        )
        for name in [
            "income",
            "zsm",
            "weight",
            "age_c",
            "female",
            "education",
            "ideology",
            "fd",
            "savings",
        ]:
            row = next((x for x in rows if x["variable"] == name))
            if row["value_differences"] or row["missingness_differences"]:
                print("Harmonization discrepancy:", row, flush=True)
        six["wave"] = 6
        wanted = list(d.columns)
        d = pd.concat([d[d.wave.ne(6)], six.reindex(columns=wanted)], ignore_index=True)
        return d

    @staticmethod
    def macros(d):
        legacy = CrosswavePreparation.PAPER / "codes/SI/study1_3_wave_replication"
        mapping = pd.read_csv(legacy / "inputs/country_mapping.csv")
        old = pd.read_csv(CrosswavePreparation.EMP / "Results/Data/wvs6_external_coverage.csv")
        names = (
            pd.concat([mapping[["iso3", "swiid_name"]], old[["iso3", "swiid_name"]]])
            .dropna()
            .drop_duplicates()
        )
        if names.iso3.duplicated().any():
            raise ValueError("Inconsistent SWIID country mapping.")
        keys = d[["country", "year", "cow"]].drop_duplicates().copy()
        keys["swiid_name"] = keys.country.map(names.set_index("iso3").swiid_name)
        sw = pd.read_csv(
            CrosswavePreparation.PAPER
            / "codes/datasets/SWIID/swiid9_92/swiid9_92/swiid9_92_summary.csv"
        )
        keys = keys.merge(
            sw.rename(columns={"country": "swiid_name"}),
            on=["swiid_name", "year"],
            how="left",
            validate="many_to_one",
        )
        payload = json.loads((legacy / "inputs/worldbank_gdp.json").read_text())
        gdp = pd.DataFrame(
            [
                dict(country=x["countryiso3code"], year=int(x["date"]), gdp=x["value"])
                for x in payload[1]
            ]
        )
        gdp = gdp[gdp.country.str.len().eq(3)].copy()
        later = old[
            ["iso3", "year", "NY.GDP.PCAP.PP.KD", "SL.UEM.TOTL.ZS", "SP.URB.TOTL.IN.ZS"]
        ].rename(
            columns={
                "iso3": "country",
                "NY.GDP.PCAP.PP.KD": "gdp",
                "SL.UEM.TOTL.ZS": "unemployment",
                "SP.URB.TOTL.IN.ZS": "urbanization",
            }
        )
        shared = gdp.merge(later, on=["country", "year"]).dropna(subset=["gdp_x", "gdp_y"])
        assert np.allclose(shared.gdp_x, shared.gdp_y, rtol=0, atol=1e-08)
        all_gdp = (
            pd.concat([gdp, later[["country", "year", "gdp"]]])
            .dropna(subset=["gdp"])
            .drop_duplicates(["country", "year"], keep="last")
        )
        if all_gdp.duplicated(["country", "year"]).any():
            raise ValueError("Conflicting GDP vintages.")
        keys = keys.merge(all_gdp, on=["country", "year"], how="left", validate="many_to_one")
        keys = keys.merge(
            later[["country", "year", "unemployment", "urbanization"]],
            on=["country", "year"],
            how="left",
            validate="many_to_one",
        )
        keys["log_gdp"] = np.log(keys.gdp)
        keys.to_csv(CrosswavePreparation.OUT / "macro_country_years.csv", index=False)
        prior = pd.read_csv(legacy / "country_year_coverage.csv")
        audit = prior.merge(keys, on=["country", "year"], suffixes=("_prior", "_new"))
        for key in ["gini_disp", "gini_mkt", "abs_red", "gdp"]:
            if not np.allclose(
                audit[key + "_prior"], audit[key + "_new"], equal_nan=True, rtol=1e-12, atol=1e-09
            ):
                raise ValueError("Historical macro linkage differs for " + key)
        return d.merge(
            keys.drop(columns=["cow"]), on=["country", "year"], how="left", validate="many_to_one"
        )

    @staticmethod
    def main():
        raw = CrosswavePreparation.extract()
        d = CrosswavePreparation.macros(CrosswavePreparation.measure(raw))
        d.to_csv(
            CrosswavePreparation.OUT / "prepared_crosswave.csv.gz", index=False, compression="gzip"
        )
        summary = d.groupby("wave").agg(
            raw_n=("country", "size"),
            countries=("country", "nunique"),
            earliest_year=("year", "min"),
            latest_year=("year", "max"),
            valid_zsm=("zsm", "count"),
            valid_income=("income", "count"),
            valid_fd=("fd", "count"),
            valid_savings=("savings", "count"),
        )
        summary.to_csv(CrosswavePreparation.OUT / "wave_coverage.csv")
        rows = []
        for wave, group in d.groupby("wave"):
            for variable in [x for x in d if x not in ["country", "wave", "record"]]:
                rows.append(
                    dict(
                        wave=wave,
                        variable=variable,
                        n=int(group[variable].notna().sum()),
                        countries=int(group.loc[group[variable].notna(), "country"].nunique()),
                    )
                )
        pd.DataFrame(rows).to_csv(CrosswavePreparation.OUT / "item_coverage.csv", index=False)
        (CrosswavePreparation.OUT / "provenance.json").write_text(
            json.dumps(
                dict(
                    source=str(CrosswavePreparation.SOURCE),
                    waves=CrosswavePreparation.WAVES,
                    WVS6="Current analysis cache retained; harmonized variables audited against it",
                    financial_satisfaction=SATISFACTION_SOURCE,
                    source_size=CrosswavePreparation.SOURCE.stat().st_size,
                    source_mtime_ns=CrosswavePreparation.SOURCE.stat().st_mtime_ns,
                    GDP="Cached World Bank October 2026 vintage; overlapping 2010 country values exactly agree",
                    SWIID="Exact survey-year official values; missing abs_red never constructed from two Ginis",
                ),
                indent=2,
            ),
            encoding="utf-8",
        )
        if CrosswavePreparation.BUILD_EXTERNAL_CONTEXTS:
            CrosswaveContexts.attach_country_data(d)
        print(summary.to_string(), flush=True)


CrosswavePreparation.PROJECT = "D:\\zerosumABM_paper"
CrosswavePreparation.WAVES = [3, 5, 6]
CrosswavePreparation.BUILD_EXTERNAL_CONTEXTS = True
for CrosswavePreparation.k in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[CrosswavePreparation.k] = "1"
sys.dont_write_bytecode = True
CrosswavePreparation.ROOT = ROOT / "Crosswave"
CrosswavePreparation.OUT = CrosswavePreparation.ROOT / "Results/Data"
CrosswavePreparation.OUT.mkdir(parents=True, exist_ok=True)
CrosswavePreparation.PAPER = Path(CrosswavePreparation.PROJECT)
CrosswavePreparation.EMP = ROOT
sys.path.insert(0, str(CrosswavePreparation.EMP))
CrosswavePreparation.SOURCE = (
    CrosswavePreparation.PAPER / "empirical connection/WVS_Time_Series_1981-2022_csv_v5_0.csv"
)
CrosswavePreparation.COLS = [
    "S002VS",
    "COUNTRY_ALPHA",
    "COW_NUM",
    "S020",
    "S017",
    "E041",
    "X047_WVS",
    "X003",
    "X001",
    "X025R",
    "E033",
    "C006",
    "X044",
    "E040",
    "E039",
    "E035",
    "E037",
    "A173",
    "A168A",
    "E069_11",
    "A165",
    "A006",
    "A190",
    "A191",
    "A001",
    "A002",
    "A003",
    "A005",
    "Y001",
    "A009",
    "X007",
    "X011",
    "X028",
    "X049",
] + [f"A{x:03d}" for x in range(98, 106)]


class IncomeProfiles:
    """Adjusted income profiles for ZSM and two satisfaction outcomes."""

    @staticmethod
    def extract_life():
        """Extract all records in source order, including those with missing outcomes."""
        source = (
            Path(IncomeProfiles.PROJECT)
            / "empirical connection/WVS_Time_Series_1981-2022_csv_v5_0.csv"
        )
        cache = IncomeProfiles.OUT / "Data" / "life_satisfaction_items.csv.gz"
        signature_path = IncomeProfiles.OUT / "Data" / "life_source_signature.json"
        signature = dict(
            path=str(source),
            bytes=source.stat().st_size,
            modified_ns=source.stat().st_mtime_ns,
            waves=IncomeProfiles.WAVES,
        )
        if cache.exists() and signature_path.exists():
            if json.loads(signature_path.read_text()) == signature:
                return pd.read_csv(cache, float_precision="round_trip")
        cols = ["S002VS", "COUNTRY_ALPHA", "S020", "A170", "E041", "X047_WVS", "C006", "S017"]
        pieces = []
        for chunk in pd.read_csv(source, usecols=cols, chunksize=50000, low_memory=False):
            wave = pd.to_numeric(chunk.S002VS, errors="coerce")
            part = chunk.loc[wave.isin(IncomeProfiles.WAVES)].copy()
            if len(part):
                pieces.append(part)
        raw = pd.concat(pieces, ignore_index=True)
        for key in cols:
            if key != "COUNTRY_ALPHA":
                raw[key] = pd.to_numeric(
                    raw[key].astype(str).str.replace(",", ".", regex=False), errors="coerce"
                )
        raw = raw.rename(columns={"S002VS": "wave", "COUNTRY_ALPHA": "country", "S020": "year"})
        raw["wave"] = raw.wave.astype(int)
        raw["record"] = raw.groupby(["wave", "country"]).cumcount()
        raw.to_csv(cache, index=False, compression="gzip")
        signature_path.write_text(json.dumps(signature, indent=2), encoding="utf-8")
        return raw

    @staticmethod
    def prepare():
        d = pd.read_csv(
            IncomeProfiles.CROSSWAVE / "Results/Data/prepared_crosswave.csv.gz",
            float_precision="round_trip",
            low_memory=False,
        )
        raw = IncomeProfiles.extract_life()
        keys = ["wave", "country", "record"]
        d = d.merge(
            raw[keys + ["A170", "E041", "X047_WVS", "C006", "S017"]],
            on=keys,
            how="left",
            validate="one_to_one",
            indicator=True,
        )
        if not d._merge.eq("both").all():
            raise ValueError(
                "Life-satisfaction rows do not align with the existing cross-wave data."
            )
        audit = []
        for name, original in [
            ("zsm", 11 - raw.E041.where(raw.E041.between(1, 10))),
            ("income", raw.X047_WVS.where(raw.X047_WVS.between(1, 10))),
            ("fd", crosswave_fd(raw.C006, raw.wave, raw.country)),
            ("weight", raw.S017.where(raw.S017.gt(0))),
        ]:
            check = raw[keys].copy()
            check["expected"] = original
            joined = d[keys + [name]].merge(check, on=keys, validate="one_to_one")
            absolute_tolerance = 5.1e-07 if name == "weight" else 1e-10
            bad = ~np.isclose(
                joined[name], joined.expected, equal_nan=True, rtol=0.0, atol=absolute_tolerance
            )
            audit.append(
                dict(
                    variable=name,
                    mismatches=int(bad.sum()),
                    absolute_tolerance=absolute_tolerance,
                    maximum_absolute_difference=float((joined[name] - joined.expected).abs().max()),
                )
            )
            if bad.any():
                raise ValueError("Cross-wave record alignment failed for " + name)
        d["financial_satisfaction"] = 11 - d.fd
        d["life_satisfaction"] = d.A170.where(d.A170.between(1, 10))
        d = d.drop(columns=["A170", "E041", "X047_WVS", "C006", "S017", "_merge"])
        for j, name in enumerate(u.RB):
            d[name] = u.spline(d.income, knots=IncomeProfiles.KNOTS)[:, j]
        pd.DataFrame(audit).to_csv(
            IncomeProfiles.OUT / "Data/record_alignment_audit.csv", index=False
        )
        coverage = []
        for wave, group in d.groupby("wave"):
            for outcome in IncomeProfiles.OUTCOMES:
                valid = group[outcome].notna()
                coverage.append(
                    dict(
                        wave=int(wave),
                        outcome=outcome,
                        raw_n=len(group),
                        valid_n=int(valid.sum()),
                        valid_countries=group.loc[valid, "country"].nunique(),
                    )
                )
        pd.DataFrame(coverage).to_csv(IncomeProfiles.OUT / "Data/outcome_coverage.csv", index=False)
        return d

    @staticmethod
    def complete(d, outcomes):
        d = extra.add_design(d)
        return u.expanded_complete(d, ["wave"] + list(outcomes), outcomes=())

    @staticmethod
    def fit(q, outcome, terms, pooled_equal=False):
        """Country-wave fixed effects, CR1 inference clustered by original country."""
        q = q.copy()
        q["iso3"] = q.country
        q["unit"] = q.wave.astype(str) + "_" + q.country
        pooled = q.wave.nunique() > 1
        if pooled and pooled_equal:
            q["weight"] = q.weight / q.groupby("unit").weight.transform("sum")
            count = q[["iso3", "unit"]].drop_duplicates().groupby("iso3").size()
            q["weight"] = q.weight / q.iso3.map(count)
        q["country"] = q.unit
        f = u.fit(q, terms, outcome=outcome)
        fixed_effects = f["g"]
        cluster, levels = pd.factorize(f["q"].iso3, sort=True)
        groups, n, p = (len(levels), f["n"], len(f["terms"]))
        score = np.zeros((groups, p))
        np.add.at(score, cluster, f["x"] * (f["w"] * f["e"])[:, None])
        inverse = np.linalg.inv(f["A"])
        covariance = inverse @ score.T @ score @ inverse
        covariance *= groups / (groups - 1) * (n - 1) / (n - p - fixed_effects)
        f["V"] = covariance / f["norms"][:, None] / f["norms"][None, :]
        f["V"] = (f["V"] + f["V"].T) / 2
        f.update(g=groups, df=groups - 1, country_waves=fixed_effects)
        return f

    @staticmethod
    def validate_estimator(d):
        """Independently reproduce the pooled life model with statsmodels WLS."""
        import statsmodels.api as sm
        from statsmodels.stats.sandwich_covariance import cov_cluster

        q = IncomeProfiles.complete(d, IncomeProfiles.OUTCOMES)
        f = IncomeProfiles.fit(q, "life_satisfaction", IncomeProfiles.TERMS)
        unit = q.wave.astype(str) + "_" + q.country
        w = q.weight.copy()
        assert np.allclose(w / q.weight, 1.0, rtol=0.0, atol=1e-12)
        total = w.groupby(unit).transform("sum")
        x = q[IncomeProfiles.TERMS] - q[IncomeProfiles.TERMS].mul(w, axis=0).groupby(
            unit
        ).transform("sum").div(total, axis=0)
        y = q.life_satisfaction - (q.life_satisfaction * w).groupby(unit).transform("sum") / total
        check = sm.WLS(y.to_numpy(), x.to_numpy(), weights=w.to_numpy()).fit()
        covariance = (
            cov_cluster(check, q.country)
            * (len(q) - len(IncomeProfiles.TERMS))
            / (len(q) - len(IncomeProfiles.TERMS) - unit.nunique())
        )
        assert np.allclose(check.params, f["b"], rtol=1e-08, atol=1e-10)
        assert np.allclose(covariance, f["V"], rtol=1e-08, atol=1e-10)
        fs = IncomeProfiles.fit(q, "financial_satisfaction", IncomeProfiles.TERMS)
        fd = IncomeProfiles.fit(q, "fd", IncomeProfiles.TERMS)
        assert np.allclose(fs["b"], -fd["b"], rtol=1e-08, atol=1e-10)
        assert np.allclose(fs["V"], fd["V"], rtol=1e-08, atol=1e-10)
        (IncomeProfiles.OUT / "validation.json").write_text(
            json.dumps(
                dict(
                    pooled_life_coefficients_max_error=float(np.max(np.abs(check.params - f["b"]))),
                    pooled_life_covariance_max_error=float(np.max(np.abs(covariance - f["V"]))),
                    financial_satisfaction_reversal="All slope coefficients exactly reverse FD; covariance is unchanged",
                    country_weights="Original survey-weight ratios preserved across countries and waves",
                    record_alignment="ZSM, income and FD match exactly; source weight rounding differs by at most 5e-7",
                    manuscript_modified=False,
                ),
                indent=2,
            ),
            encoding="utf-8",
        )

    @staticmethod
    def main():
        d = IncomeProfiles.prepare()
        _, coverage = u.available_country_sample(
            extra.add_design(d), ["wave"] + list(IncomeProfiles.OUTCOMES),
            outcomes=(), matrix_zeros=True, min_n=u.MIN_COUNTRY_N,
            min_categories=u.MIN_INCOME_CATEGORIES)
        coverage.to_csv(IncomeProfiles.OUT / "control_domain_coverage.csv", index=False)
        shared = IncomeProfiles.complete(d, IncomeProfiles.OUTCOMES)
        common = set.intersection(
            *(set(shared.loc[shared.wave.eq(w), "country"]) for w in IncomeProfiles.WAVES)
        )
        fits, coefficients, tests, curves, contrasts, validation = ([], [], [], [], [], [])
        designs = [("Common outcomes", None, False)]
        if IncomeProfiles.RUN_OUTCOME_SPECIFIC_SAMPLES:
            designs.append(("Outcome-specific", None, False))
        if IncomeProfiles.RUN_COMMON_COUNTRY_CHECK:
            designs.append(("Common countries", common, False))
        if IncomeProfiles.RUN_POOLED_COUNTRY_EQUAL_CHECK:
            designs.append(("Pooled country equal", None, True))
        for scope, countries, pooled_equal in designs:
            for cohort in IncomeProfiles.COHORTS:
                if scope == "Pooled country equal" and cohort != "Pooled":
                    continue
                source = d if cohort == "Pooled" else d.loc[d.wave.eq(int(cohort))]
                if countries is not None:
                    source = source.loc[source.country.isin(countries)]
                common_sample = IncomeProfiles.complete(source, IncomeProfiles.OUTCOMES)
                for outcome, label in IncomeProfiles.OUTCOMES.items():
                    q = (
                        IncomeProfiles.complete(source, [outcome])
                        if scope == "Outcome-specific"
                        else common_sample
                    )
                    f = IncomeProfiles.fit(q, outcome, IncomeProfiles.TERMS, pooled_equal)
                    linear = IncomeProfiles.fit(
                        q, outcome, ["income_linear"] + u.study_controls(), pooled_equal
                    )
                    ident = dict(scope=scope, cohort=cohort, outcome=outcome, label=label)
                    fits.append(
                        dict(
                            **ident,
                            n=f["n"],
                            countries=f["g"],
                            country_waves=f["country_waves"],
                            r2=f["r2"],
                            adjusted_r2=f["adjusted_r2"],
                            within_r2=f["within_r2"],
                            linear_r2=linear["r2"],
                            delta_r2=f["r2"] - linear["r2"],
                            rmse=f["rmse"],
                        )
                    )
                    test = u.joint(f, u.RB[1:])
                    tests.append(dict(**ident, n=f["n"], countries=f["g"], **test))
                    for term in f["terms"]:
                        coefficients.append(dict(**ident, term=term, **u.estimate(f, {term: 1.0})))
                    for income in np.linspace(1.0, 10.0, IncomeProfiles.GRID_POINTS):
                        basis = u.spline(income, knots=IncomeProfiles.KNOTS)
                        predicted = u.prediction(f, dict(zip(u.RB, basis)))
                        relative = u.estimate(
                            f, dict(zip(u.RB, basis - u.spline(1.0, knots=IncomeProfiles.KNOTS)))
                        )
                        curves.append(
                            dict(
                                **ident,
                                income=income,
                                **predicted,
                                relative_to_1=relative["estimate"],
                                relative_lo=relative["lo"],
                                relative_hi=relative["hi"],
                            )
                        )
                    vectors = {}
                    for band, (lo, hi) in u.BANDS.items():
                        delta = (
                            u.spline(hi, knots=IncomeProfiles.KNOTS)
                            - u.spline(lo, knots=IncomeProfiles.KNOTS)
                        ) / (hi - lo)
                        vectors[band] = np.array(
                            [dict(zip(u.RB, delta)).get(term, 0.0) for term in f["terms"]]
                        )
                        contrasts.append(
                            dict(**ident, contrast=band, **u.estimate(f, vectors[band]))
                        )
                    contrasts.append(
                        dict(
                            **ident,
                            contrast="Lower minus upper gradient",
                            **u.estimate(f, vectors["Income 1-5"] - vectors["Income 6-10"]),
                        )
                    )
                    total_change = u.spline(10.0, knots=IncomeProfiles.KNOTS) - u.spline(
                        1.0, knots=IncomeProfiles.KNOTS
                    )
                    contrasts.append(
                        dict(
                            **ident,
                            contrast="Category 10 minus category 1",
                            **u.estimate(f, dict(zip(u.RB, total_change))),
                        )
                    )
                    filename = f"{scope}_{cohort}_{outcome}".replace(" ", "_")
                    np.savez_compressed(
                        IncomeProfiles.OUT / "Models" / (filename + ".npz"),
                        terms=np.array(f["terms"]),
                        beta=f["b"],
                        covariance=f["V"],
                        df=f["df"],
                    )
                    print(
                        f"{scope:22s} {cohort:7s} {outcome:24s} N={f['n']} G={f['g']} nonlinear p={test['p']:.7g}",
                        flush=True,
                    )
        for rows, name in [
            (fits, "model_fit"),
            (coefficients, "coefficients"),
            (curves, "curves"),
            (contrasts, "contrasts"),
        ]:
            pd.DataFrame(rows).to_csv(IncomeProfiles.OUT / (name + ".csv"), index=False)
        test_table = pd.DataFrame(tests)
        test_table["q_within_design"] = test_table.groupby("scope").p.transform(u.bh)
        test_table.to_csv(IncomeProfiles.OUT / "nonlinearity_tests.csv", index=False)
        (IncomeProfiles.OUT / "design.json").write_text(
            json.dumps(
                dict(
                    waves=IncomeProfiles.WAVES,
                    outcomes=IncomeProfiles.OUTCOMES,
                    sources=dict(
                        zsm="11-E041",
                        financial_satisfaction=SATISFACTION_SOURCE,
                        life_satisfaction="A170",
                    ),
                    scales="All outcomes 1-10; higher ZSM is more zero-sum; higher satisfaction is more satisfied",
                    controls=u.study_controls(),
                    knots=IncomeProfiles.KNOTS,
                    excluded_countries=[],
                    control_policy="At most two wholly unavailable domains omitted within each country-wave; all measured covariates complete",
                    minimum_country_n=u.MIN_COUNTRY_N,
                    minimum_income_categories=u.MIN_INCOME_CATEGORIES,
                    main_sample="Same complete-case individuals across all three outcomes",
                    single_wave="Original survey weights; country fixed effects; country-clustered CR1",
                    pooled="Country-wave fixed effects; country-clustered CR1; original survey weights, preserving all within- and between-country ratios",
                    robustness="Outcome-specific samples; common-country subset; pooled equal-country alternative",
                    mean_curves="Sample-standardized predictions at the sample means of controls; fixed effects averaged with estimation weights",
                    figure_intervals="Main figure contains fitted curves only; relative-to-category-1 confidence intervals and all gradient contrasts are in CSV files",
                    test="Joint F test of both nonlinear RCS terms, with G-1 denominator degrees of freedom",
                    multiplicity="BH q values across the twelve primary nonlinear tests, and separately within each sensitivity design",
                    common_countries=sorted(common),
                    validation=validation,
                    interpretation="Repeated cross-sectional associations; no individual panel or causal effect is inferred",
                    life_item_documentation="https://access.gesis.org/dbk/69548?download_purpose=-99",
                ),
                indent=2,
            ),
            encoding="utf-8",
        )
        IncomeProfiles.write_report(test_table, pd.DataFrame(fits), pd.DataFrame(contrasts))
        IncomeProfiles.validate_estimator(d)

    @staticmethod
    def write_report(tests, fits, contrasts):

        def pformat(value):
            return "<.000001" if value < 1e-06 else f"{value:.6f}"

        main = tests[tests.scope.eq("Common outcomes")].copy()
        lines = [
            "# Income–ZSM / financial satisfaction / life satisfaction",
            "",
            "## Material Passport",
            "",
            "- Task: fixed-specification WVS3/5/6 income-curve comparison.",
            "- Data: local WVS time-series export and audited Crosswave cache; no external data upload.",
            "- Financial satisfaction: " + SATISFACTION_SOURCE + ".",
            "",
            "## 主分析设计",
            "",
            "主图三项结果使用同一完整样本；三个因变量均为1–10分，财务与生活满意度越高表示越满意。控制年龄、年龄平方、性别、教育、婚姻、就业和连续政治意识形态，各国家和波次按实测控制项纳入，收入RCS节点固定为1、4、6、8。逐波使用国家固定效应及原调查权重；合并使用国家×波次固定效应、国家聚类标准误及原调查权重。主图画调整后的预测水平，未将不同波次截距差异解释为时间趋势。",
            "",
            "非线性检验为两个非线性RCS项的联合F检验，而不是检验收入关系是否显著。完整估计、拟合指标、区间梯度及其直接差异见同目录CSV。主图给出国家层面重新抽样的95%置信区间。",
            "",
            "| 波次 | 因变量 | N | 国家 | 非线性F | p | BH q（12项） |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for row in main.itertuples():
            lines.append(
                f"| {row.cohort} | {row.label} | {row.n:,} | {row.countries} | {row.F:.3f} | {pformat(row.p)} | {pformat(row.q_within_design)} |"
            )
        lines += [
            "",
            "## 梯度与样本敏感性",
            "",
            "| 波次 | 因变量 | 收入1–5平均梯度 | 收入6–10平均梯度 | 低−高梯度差 | 95% CI | p |",
            "|---|---|---:|---:|---:|---|---:|",
        ]
        for cohort in IncomeProfiles.COHORTS:
            for outcome, label in IncomeProfiles.OUTCOMES.items():
                sub = contrasts[
                    contrasts.scope.eq("Common outcomes")
                    & contrasts.cohort.eq(cohort)
                    & contrasts.outcome.eq(outcome)
                ]
                low = sub[sub.contrast.eq("Income 1-5")].iloc[0]
                high = sub[sub.contrast.eq("Income 6-10")].iloc[0]
                diff = sub[sub.contrast.eq("Lower minus upper gradient")].iloc[0]
                lines.append(
                    f"| {cohort} | {label} | {low.estimate:.4f} | {high.estimate:.4f} | {diff.estimate:.4f} | [{diff.lo:.4f}, {diff.hi:.4f}] | {pformat(diff.p)} |"
                )
        lines += [
            "",
            "各自最大可用样本、三波共同国家和合并国家等权替代规格的所有检验同时保存在nonlinearity_tests.csv。所有逐波及合并结果均保留；正式图使用三项因变量的共同完整样本、原调查权重、统一的国家与波次纳入规则和可用协变量。总体非线性不意味着每一收入位置均单调变化，也不等于每个波次都存在相同形状。不同样条系数或因变量的p值不能直接用来检验二者的曲率差异。",
            "",
            "A170题目定义：[GESIS联合EVS/WVS数据说明](https://access.gesis.org/dbk/69548?download_purpose=-99)。此处实际估计使用本地WVS3、5、6记录。",
            "",
        ]
        (IncomeProfiles.OUT / "results_summary.md").write_text("\n".join(lines), encoding="utf-8")


IncomeProfiles.PROJECT = "D:\\zerosumABM_paper"
IncomeProfiles.WAVES = [3, 5, 6]
IncomeProfiles.KNOTS = [1.0, 4.0, 6.0, 8.0]
IncomeProfiles.GRID_POINTS = 181
IncomeProfiles.RUN_OUTCOME_SPECIFIC_SAMPLES = True
IncomeProfiles.RUN_COMMON_COUNTRY_CHECK = True
IncomeProfiles.RUN_POOLED_COUNTRY_EQUAL_CHECK = True
for IncomeProfiles.key in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[IncomeProfiles.key] = "1"
sys.dont_write_bytecode = True
IncomeProfiles.ROOT = ROOT / "Crosswave"
IncomeProfiles.OUT = IncomeProfiles.ROOT / "Results" / "Income_outcomes"
for IncomeProfiles.folder in [
    IncomeProfiles.OUT,
    IncomeProfiles.OUT / "Data",
    IncomeProfiles.OUT / "Models",
]:
    IncomeProfiles.folder.mkdir(parents=True, exist_ok=True)
IncomeProfiles.EMP = ROOT
IncomeProfiles.CROSSWAVE = ROOT / "Crosswave"
sys.path.insert(0, str(IncomeProfiles.EMP))
IncomeProfiles.OUTCOMES = {
    "zsm": "Zero-sum mindset",
    "financial_satisfaction": "Financial satisfaction",
    "life_satisfaction": "Life satisfaction",
}
IncomeProfiles.COHORTS = ["3", "5", "6", "Pooled"]
IncomeProfiles.TERMS = u.RB + u.study_controls()


class ShapeComparison:
    """Paired cross-country comparisons of profile shape and nonlinearity."""

    @staticmethod
    def prepare():
        base = pd.read_csv(
            ShapeComparison.SOURCE / "Results/Data/prepared_crosswave.csv.gz",
            float_precision="round_trip",
            low_memory=False,
        )
        life = pd.read_csv(
            ShapeComparison.SOURCE / "Results/Income_outcomes/Data/life_satisfaction_items.csv.gz",
            float_precision="round_trip",
        )
        keys = ["wave", "country", "record"]
        q = base.merge(life[keys + ["A170"]], on=keys, how="left", validate="one_to_one")
        q["financial_satisfaction"] = 11 - q.fd
        q["life_satisfaction"] = q.A170.where(q.A170.between(1, 10))
        q = extra.add_design(q)
        q, coverage = u.available_country_sample(
            q, ["wave"] + ShapeComparison.OUTCOMES, outcomes=(), matrix_zeros=True,
            min_n=u.MIN_COUNTRY_N, min_categories=u.MIN_INCOME_CATEGORIES)
        coverage.to_csv(ShapeComparison.OUT / "control_domain_coverage.csv", index=False)
        for j, name in enumerate(u.RB):
            q[name] = u.spline(q.income, knots=ShapeComparison.KNOTS)[:, j]
        return q

    @staticmethod
    def derivative(x):
        x = np.asarray(x, float)
        k = np.asarray(ShapeComparison.KNOTS)
        h = lambda v: 3.0 * np.maximum(x - v, 0.0) ** 2
        pieces = [
            (
                h(v)
                - h(k[-2]) * (k[-1] - v) / (k[-1] - k[-2])
                + h(k[-1]) * (k[-2] - v) / (k[-1] - k[-2])
            )
            / (k[-1] - k[0]) ** 2
            for v in k[:-2]
        ]
        return np.stack([np.ones_like(x)] + pieces, axis=-1)

    @staticmethod
    def holm(p):
        p = np.asarray(p, float)
        order = np.argsort(p)
        out = np.empty(len(p))
        out[order] = np.minimum(1.0, np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p)))))
        return out

    @staticmethod
    def linear_estimate(beta, cov, L, df):
        value = float(L @ beta)
        se = float(np.sqrt(max(0.0, L @ cov @ L)))
        critical = stats.t.ppf(0.975, df)
        return dict(
            estimate=value,
            se=se,
            lo=value - critical * se,
            hi=value + critical * se,
            p=float(2 * stats.t.sf(abs(value / se), df)) if se else np.nan,
        )

    @staticmethod
    def wald(theta, cov, df):
        rank = np.linalg.matrix_rank(cov)
        value = float(theta @ np.linalg.pinv(cov) @ theta / rank)
        return dict(F=value, df1=rank, df2=df, p=float(stats.f.sf(value, rank, df)))

    @staticmethod
    def proportionality_test(s, k):
        """Minimum-distance test allowing a free common multiplier of the income profile."""
        p = len(ShapeComparison.TERMS)
        z = s["beta"][0, :3]
        other = -s["beta"][k, :3]
        vz = s["cov"][:3, :3]
        vo = s["cov"][k * p : k * p + 3, k * p : k * p + 3]
        cross = -s["cov"][:3, k * p : k * p + 3]

        def criterion(phi):
            scale = np.tan(phi)
            delta = z - scale * other
            covariance = vz + scale**2 * vo - scale * (cross + cross.T)
            return float(delta @ np.linalg.solve(covariance, delta))

        grid = np.linspace(-np.pi / 2 + 1e-05, np.pi / 2 - 1e-05, 401)
        index = int(np.argmin([criterion(phi) for phi in grid]))
        if index in [0, len(grid) - 1]:
            raise ValueError("Proportionality optimum reached infinite scale.")
        result = optimize.minimize_scalar(
            criterion, bounds=(grid[index - 1], grid[index + 1]), method="bounded"
        )
        if not result.success:
            raise ValueError("Proportionality optimization failed.")
        F = float(result.fun / 2.0)
        return dict(
            F=F,
            df1=2,
            df2=s["g"] - 1,
            p=float(stats.f.sf(F, 2, s["g"] - 1)),
            asymptotic_chi2_p=float(stats.chi2.sf(result.fun, 2)),
            multiplier=float(np.tan(result.x)),
        )

    @staticmethod
    def sufficient_statistics(q, pooled_equal=False):
        unit = q.wave.astype(str) + "_" + q.country
        c, countries = pd.factorize(q.country, sort=True)
        cell, units = pd.factorize(unit, sort=True)
        w = q.weight.to_numpy(float, copy=True)
        if q.wave.nunique() > 1 and pooled_equal:
            w /= np.bincount(cell, weights=w)[cell]
            count = q[["country", "wave"]].drop_duplicates().groupby("country").size()
            w /= q.country.map(count).to_numpy()
        w /= w.mean()
        cell_weight = np.bincount(cell, weights=w)
        x = q[ShapeComparison.TERMS].to_numpy(float)
        y = q[ShapeComparison.OUTCOMES].to_numpy(float)
        xm = np.stack(
            [np.bincount(cell, weights=w * x[:, j]) / cell_weight for j in range(x.shape[1])],
            axis=1,
        )
        ym = np.stack(
            [np.bincount(cell, weights=w * y[:, j]) / cell_weight for j in range(3)], axis=1
        )
        x = x - xm[cell]
        y = y - ym[cell]
        norms = np.sqrt(np.average(x * x, weights=w, axis=0))
        xs = x / norms
        g, p = (len(countries), x.shape[1])
        A = np.zeros((g, p, p))
        rhs = np.zeros((g, p, 3))
        yy = np.zeros((g, 3))
        for j in range(p):
            for k in range(p):
                A[:, j, k] = np.bincount(c, weights=w * xs[:, j] * xs[:, k], minlength=g)
            for k in range(3):
                rhs[:, j, k] = np.bincount(c, weights=w * xs[:, j] * y[:, k], minlength=g)
        for k in range(3):
            yy[:, k] = np.bincount(c, weights=w * y[:, k] ** 2, minlength=g)
        info = A.sum(axis=0)
        right = rhs.sum(axis=0)
        inverse = np.linalg.inv(info)
        b = inverse @ right
        residual = y - xs @ b
        score = np.zeros((g, 3 * p))
        for k in range(3):
            np.add.at(score[:, k * p : (k + 1) * p], c, xs * (w * residual[:, k])[:, None])
        bread = np.kron(np.eye(3), inverse)
        covariance = (
            bread @ score.T @ score @ bread * g / (g - 1) * (len(q) - 1) / (len(q) - p - len(units))
        )
        scale = np.tile(norms, 3)
        covariance /= scale[:, None] * scale[None, :]
        return dict(
            A=A,
            rhs=rhs,
            yy=yy,
            weight=np.bincount(c, weights=w),
            norms=norms,
            beta=(b / norms[:, None]).T,
            cov=covariance,
            n=len(q),
            g=g,
            cells=len(units),
            countries=list(countries),
        )

    @staticmethod
    def evaluate(s, multiplicity):
        A = np.einsum("c,cij->ij", multiplicity, s["A"])
        rhs = np.einsum("c,cik->ik", multiplicity, s["rhs"])
        yy = np.einsum("c,ck->k", multiplicity, s["yy"])
        weight = float(multiplicity @ s["weight"])
        b = np.linalg.solve(A, rhs)
        full = yy - np.sum(b * rhs, axis=0)
        residual = []
        for index in [
            [0] + list(range(3, len(ShapeComparison.TERMS))),
            list(range(3, len(ShapeComparison.TERMS))),
        ]:
            sub = A[np.ix_(index, index)]
            right = rhs[index]
            small = np.linalg.solve(sub, right)
            residual.append(yy - np.sum(small * right, axis=0))
        linear, controls = residual
        sd = np.sqrt(yy / weight)
        raw = (b / s["norms"][:, None]).T
        standardized = raw / sd[:, None]
        grid = np.arange(1.0, 11.0)
        profiles = u.spline(grid, knots=ShapeComparison.KNOTS) @ standardized[:, :3].T
        line = np.c_[np.ones(10), grid]
        deviations = profiles - line @ np.linalg.lstsq(line, profiles, rcond=None)[0]
        metrics = np.stack(
            [
                (linear - full) / (controls - full),
                (linear - full) / yy,
                (linear - full) / linear,
                np.sqrt(np.mean(deviations**2, axis=0)),
            ],
            axis=1,
        )
        return (standardized, metrics, sd)

    @staticmethod
    def analyze(q, cohort, scope, rng):
        s = ShapeComparison.sufficient_statistics(q, pooled_equal=scope == "Pooled country equal")
        beta, metrics, sd = ShapeComparison.evaluate(s, np.ones(s["g"]))
        p = len(ShapeComparison.TERMS)
        df = s["g"] - 1
        scale = np.repeat(sd, p)
        cov = s["cov"] / scale[:, None] / scale[None, :]
        draws = np.empty((ShapeComparison.BOOTSTRAP_REPETITIONS, 3, p))
        metric_draws = np.empty((ShapeComparison.BOOTSTRAP_REPETITIONS, 3, 4))
        for b in range(ShapeComparison.BOOTSTRAP_REPETITIONS):
            selected = rng.multinomial(s["g"], np.full(s["g"], 1.0 / s["g"]))
            draws[b], metric_draws[b], _ = ShapeComparison.evaluate(s, selected)
        identity = dict(
            cohort=cohort, scope=scope, n=s["n"], countries=s["g"], country_waves=s["cells"]
        )
        tests = []
        features = []
        comparisons = []
        curves = []
        slopes = []
        for k, outcome in enumerate(ShapeComparison.OUTCOMES):
            for j, name in enumerate(ShapeComparison.METRICS):
                lo, hi = np.quantile(metric_draws[:, k, j], [0.025, 0.975])
                features.append(
                    dict(
                        **identity,
                        outcome=outcome,
                        metric=name,
                        estimate=metrics[k, j],
                        lo=lo,
                        hi=hi,
                    )
                )
            ends = []
            for rank in [1.0, 10.0]:
                L = np.zeros(3 * p)
                L[k * p : k * p + 3] = ShapeComparison.derivative(rank)
                item = ShapeComparison.linear_estimate(beta.ravel(), cov, L, df)
                for field in ["estimate", "se", "lo", "hi"]:
                    item[field] *= sd[k]
                ends.append(item)
                slopes.append(dict(**identity, outcome=outcome, income=rank, **item))
            p_left = float(stats.t.sf(ends[0]["estimate"] / ends[0]["se"], df))
            p_right = float(stats.t.cdf(ends[1]["estimate"] / ends[1]["se"], df))
            grid = np.linspace(1.0, 10.0, ShapeComparison.GRID_POINTS)
            values = u.spline(grid, knots=ShapeComparison.KNOTS) @ s["beta"][k, :3]
            gradient = ShapeComparison.derivative(grid) @ s["beta"][k, :3]
            tests.append(
                dict(
                    **identity,
                    test="Positive left and negative right endpoint derivatives",
                    outcome=outcome,
                    p=max(p_left, p_right),
                    left_one_sided_p=p_left,
                    right_one_sided_p=p_right,
                    peak_income=float(grid[np.argmax(values)]),
                    estimated_derivative_sign_changes=int(np.sum(np.diff(np.sign(gradient)) != 0)),
                )
            )
            delta = u.spline(grid, knots=ShapeComparison.KNOTS) - u.spline(
                1.0, knots=ShapeComparison.KNOTS
            )
            curve = delta @ beta[k, :3] * ShapeComparison.SIGNS[k]
            bootstrap_curve = draws[:, k, :3] @ delta.T * ShapeComparison.SIGNS[k]
            lo, hi = np.quantile(bootstrap_curve, [0.025, 0.975], axis=0)
            dg = ShapeComparison.derivative(grid) @ beta[k, :3]
            derivative_draws = draws[:, k, :3] @ ShapeComparison.derivative(grid).T
            se = derivative_draws.std(axis=0, ddof=1)
            critical = np.quantile(np.max(np.abs((derivative_draws - dg) / se), axis=1), 0.95)
            for j, rank in enumerate(grid):
                curves.append(
                    dict(
                        **identity,
                        outcome=outcome,
                        income=rank,
                        estimate=curve[j],
                        lo=lo[j],
                        hi=hi[j],
                        original_derivative=dg[j],
                        simultaneous_derivative_lo=dg[j] - critical * se[j],
                        simultaneous_derivative_hi=dg[j] + critical * se[j],
                    )
                )
            tests.append(
                dict(
                    **identity,
                    test="Derivative uniformly positive: 95% bootstrap band",
                    outcome=outcome,
                    all_lower_bounds_positive=bool(np.all(dg - critical * se > 0)),
                    simultaneous_critical=float(critical),
                )
            )
        for k in [1, 2]:
            tests.append(
                dict(
                    **identity,
                    test="Proportional income profiles with free amplitude",
                    outcome="zsm vs " + ShapeComparison.OUTCOMES[k],
                    **ShapeComparison.proportionality_test(s, k),
                )
            )
            L = np.zeros((2, 3 * p))
            for j in range(2):
                L[j, j + 1] = 1.0
                L[j, k * p + j + 1] = -ShapeComparison.SIGNS[k]
            theta = L @ beta.ravel()
            V = L @ cov @ L.T
            sampled = draws[:, 0, 1:3] - ShapeComparison.SIGNS[k] * draws[:, k, 1:3]
            Vboot = np.cov(sampled, rowvar=False)
            tests.append(
                dict(
                    **identity,
                    test="Paired equality of standardized nonlinear terms",
                    outcome="zsm vs " + ShapeComparison.OUTCOMES[k],
                    **ShapeComparison.wald(theta, V, df),
                )
            )
            tests.append(
                dict(
                    **identity,
                    test="Paired equality with bootstrap SD uncertainty",
                    outcome="zsm vs " + ShapeComparison.OUTCOMES[k],
                    **ShapeComparison.wald(theta, Vboot, df),
                )
            )
            for j, name in enumerate(ShapeComparison.METRICS):
                point = metrics[0, j] - metrics[k, j]
                boot = metric_draws[:, 0, j] - metric_draws[:, k, j]
                lo, hi = np.quantile(boot, [0.025, 0.975])
                centered = boot - point
                pvalue = (1.0 + np.sum(np.abs(centered) >= abs(point))) / (len(boot) + 1.0)
                comparisons.append(
                    dict(
                        **identity,
                        comparison="zsm minus " + ShapeComparison.OUTCOMES[k],
                        metric=name,
                        estimate=point,
                        lo=lo,
                        hi=hi,
                        p=pvalue,
                    )
                )
        if scope == "Main":
            for k, outcome in enumerate(ShapeComparison.OUTCOMES):
                old = np.load(
                    ShapeComparison.SOURCE
                    / "Results/Income_outcomes/Models"
                    / f"Common_outcomes_{cohort}_{outcome}.npz"
                )
                assert list(old["terms"]) == ShapeComparison.TERMS
                assert np.allclose(s["beta"][k], old["beta"], rtol=1e-07, atol=1e-09)
                assert np.allclose(
                    s["cov"][k * p : (k + 1) * p, k * p : (k + 1) * p],
                    old["covariance"],
                    rtol=1e-07,
                    atol=1e-09,
                )
        np.savez_compressed(
            ShapeComparison.OUT / f"{scope}_{cohort}_joint_system.npz".replace(" ", "_"),
            terms=np.array(ShapeComparison.TERMS),
            outcomes=np.array(ShapeComparison.OUTCOMES),
            beta=beta,
            covariance=cov,
            raw_beta=s["beta"],
            raw_covariance=s["cov"],
            outcome_within_sd=sd,
            bootstrap_beta=draws,
            bootstrap_metrics=metric_draws,
            df=df,
        )
        print(scope, cohort, "N", s["n"], "G", s["g"], flush=True)
        print(
            pd.DataFrame(features)
            .query("metric=='nonlinear_share'")[["outcome", "estimate", "lo", "hi"]]
            .to_string(index=False),
            flush=True,
        )
        return (tests, features, comparisons, curves, slopes)

    @staticmethod
    def main():
        d = ShapeComparison.prepare()
        rng = np.random.default_rng(ShapeComparison.RANDOM_SEED)
        collected = [[] for _ in range(5)]
        jobs = [(str(w), "Main", d[d.wave.eq(w)]) for w in [3, 5, 6]] + [("Pooled", "Main", d)]
        if ShapeComparison.RUN_POOLED_SENSITIVITY:
            common = set.intersection(*(set(d.loc[d.wave.eq(w), "country"]) for w in [3, 5, 6]))
            jobs += [
                ("Pooled", "Common countries", d[d.country.isin(common)]),
                ("Pooled", "Pooled country equal", d),
            ]
        for cohort, scope, q in jobs:
            result = ShapeComparison.analyze(q, cohort, scope, rng)
            for target, rows in zip(collected, result):
                target.extend(rows)
        for rows, name in zip(
            collected,
            [
                "shape_tests",
                "shape_metrics",
                "paired_metric_differences",
                "standardized_curves",
                "endpoint_slopes",
            ],
        ):
            frame = pd.DataFrame(rows)
            if name == "shape_tests":
                frame["holm_within_cohort"] = np.nan
                mask = frame.test.str.startswith("Paired equality") | frame.test.str.startswith(
                    "Proportional income"
                )
                for _, index in frame[mask].groupby(["scope", "cohort", "test"]).groups.items():
                    frame.loc[index, "holm_within_cohort"] = ShapeComparison.holm(
                        frame.loc[index, "p"]
                    )
                frame["q_across_waves"] = np.nan
                for _, index in frame[mask & frame.scope.eq("Main")].groupby("test").groups.items():
                    frame.loc[index, "q_across_waves"] = u.bh(frame.loc[index, "p"])
                reversed_mask = (
                    frame.scope.eq("Main")
                    & frame.outcome.eq("zsm")
                    & frame.test.str.startswith("Positive left")
                )
                frame.loc[reversed_mask, "q_across_waves"] = u.bh(frame.loc[reversed_mask, "p"])
            frame.to_csv(ShapeComparison.OUT / (name + ".csv"), index=False)
        (ShapeComparison.OUT / "design.json").write_text(
            json.dumps(
                dict(
                    bootstrap=ShapeComparison.BOOTSTRAP_REPETITIONS,
                    seed=ShapeComparison.RANDOM_SEED,
                    knots=ShapeComparison.KNOTS,
                    controls=u.study_controls(),
                    excluded_countries=[],
                    control_policy="At most two wholly unavailable domains omitted within each country-wave; all measured covariates complete",
                    minimum_country_n=u.MIN_COUNTRY_N,
                    minimum_income_categories=u.MIN_INCOME_CATEGORIES,
                    weighting="Original survey weights",
                    common_sample="Identical complete cases across three outcomes; original survey weights and available controls within each country-wave",
                    clustering="Countries resampled jointly across outcomes and waves; all three answers remain paired",
                    standardization="Weighted within-country-wave outcome SD, recomputed within every country bootstrap draw",
                    orientation="Original outcome directions for reversal tests; satisfaction is reversed only for cross-outcome equality and standardized plots",
                    shape_test="Two nonlinear coefficients compared across equations, retaining all cross-equation covariances; linear slopes may differ",
                    proportionality="Minimum-distance Wald test of three income coefficients proportional across equations; free multiplier permits arbitrary scale/sign differences; two restrictions; conservative cluster-F reference and asymptotic chi-square p both saved",
                    reversal_test="Intersection-union test: left derivative >0 and right derivative <0 over fixed interval [1,10]; p=max(one-sided p values)",
                    reversal_scope="Endpoint reversal implies an interior maximum but does not by itself establish a globally single-peaked spline; derivative sign changes also reported",
                    nonlinear_share="(SSE_linear-SSE_RCS)/(SSE_controls_only-SSE_RCS): fraction of incremental income fit attributable to nonlinear terms",
                    metrics="Relative fit share is distinct from absolute curvature and individual-level variance explained",
                    inference="CR1 t/F; 5000 paired country-bootstrap percentile intervals; Holm adjustment for two ZSM pairwise shape tests per cohort",
                    validation="All main raw coefficients and every covariance diagonal block reproduce the preceding separate fits",
                    manuscript_modified=False,
                ),
                indent=2,
            ),
            encoding="utf-8",
        )


ShapeComparison.PROJECT = "D:\\zerosumABM_paper"
ShapeComparison.BOOTSTRAP_REPETITIONS = BOOTSTRAP_REPETITIONS
ShapeComparison.RANDOM_SEED = RANDOM_SEED
ShapeComparison.KNOTS = [1.0, 4.0, 6.0, 8.0]
ShapeComparison.GRID_POINTS = 181
ShapeComparison.RUN_POOLED_SENSITIVITY = True
for ShapeComparison.key in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[ShapeComparison.key] = "1"
sys.dont_write_bytecode = True
ShapeComparison.ROOT = ROOT / "Crosswave"
ShapeComparison.EMP = ROOT
ShapeComparison.SOURCE = ROOT / "Crosswave"
ShapeComparison.OUT = ShapeComparison.ROOT / "Results/Income_shape"
ShapeComparison.OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ShapeComparison.EMP))
ShapeComparison.OUTCOMES = ["zsm", "financial_satisfaction", "life_satisfaction"]
ShapeComparison.TERMS = u.RB + u.study_controls()
ShapeComparison.SIGNS = np.array([1.0, -1.0, -1.0])
ShapeComparison.METRICS = [
    "nonlinear_share",
    "incremental_within_r2",
    "partial_r2_nonlinear",
    "rms_nonlinear_sd",
]


def main():
    data_dir = ROOT / "Crosswave/Results/Data"
    provenance_path = data_dir / "provenance.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8")) if provenance_path.exists() else {}
    if (not (data_dir / "prepared_crosswave.csv.gz").exists()
            or provenance.get("financial_satisfaction") != SATISFACTION_SOURCE):
        CrosswavePreparation.main()
    if RUN_INCOME_PROFILES:
        IncomeProfiles.main()
    if RUN_SHAPE_COMPARISON:
        ShapeComparison.main()


u.__dict__.update(globals())

if __name__ == "__main__":
    main()
