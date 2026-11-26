"""Build a documented Wave 6 moderator dataset without changing manuscript inputs."""
from pathlib import Path
import json
import os
import sys
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PAPER = Path(os.environ.get("ZSM_PAPER_ROOT", r"D:\zerosumABM_paper"))
OUT = ROOT / "Results"
OUT.mkdir(exist_ok=True)
DATA = PAPER / "codes/datasets"

# Each item remains an observed country statistic from the stated survey year.
FINDEX_SPECS = [
    ("findex_formal_saving_2011", "Saving at a financial institution", "fin17a", 2011, "all", "all"),
    ("findex_account_2014", "Financial-account ownership", "account_t_d", 2014, "all", "all"),
    ("findex_emergency_2014", "Emergency-fund capacity", "fin24aP", 2014, "all", "all"),
    ("findex_saving_2014", "Any saving in past year", "save_any_t_d", 2014, "all", "all"),
    ("findex_medical_borrow_2014", "Borrowing for medical expenses", "fin22d", 2014, "all", "all"),
    ("findex_family_borrow_2014", "Borrowing from family / friends", "fin22b", 2014, "all", "all"),
    ("findex_poor_capacity_2014", "Emergency capacity: poorest 40%", "fin24aP", 2014, "income", "poorest 40%"),
    ("findex_capacity_gap_2014", "Emergency capacity: rich–poor gap", "capacity_gap", 2014, "income", "gap"),
    ("findex_buffer_lt2weeks_2024", "Income-loss cover: under 2 weeks", "fin24ba", 2024, "all", "all"),
    ("findex_buffer_gt2months_2024", "Income-loss cover: over 2 months", "fin24bd", 2024, "all", "all"),
    ("findex_emergency_easy_2024", "Emergency funds without major difficulty", "fin24aSD_ND", 2024, "all", "all"),
    ("findex_emergency_saving_2024", "Savings as emergency-fund source", "fin24sav", 2024, "all", "all"),
    ("findex_worry_medical_2024", "Main financial worry: medical costs", "fin45c", 2024, "all", "all"),
    ("findex_worry_expenses_2024", "Main financial worry: monthly expenses", "fin45d", 2024, "all", "all"),
]


def merge_findex(d):
    a = pd.read_csv(DATA / "Findex/GlobalFindexDatabase2025.csv", low_memory=False)
    invalid = a.fin24aP.eq(0) & a.fin24aN.eq(0)
    a.loc[invalid, ["fin24aP", "fin24aN"]] = np.nan
    countries = d.groupby("country", as_index=False).year.first()
    links, definitions = [], []
    for variable, label, source, year, group, group2 in FINDEX_SPECS:
        q = a[a.year.eq(year) & a.group.eq(group)].copy()
        if source == "capacity_gap":
            q = q[q.group2.isin(["poorest 40%", "richest 60%"])]
            wide = q.pivot(index="codewb", columns="group2", values="fin24aP")
            values = (wide["richest 60%"]-wide["poorest 40%"])
        else:
            q = q[q.group2.eq(group2)]
            assert not q.codewb.duplicated().any()
            values = q.set_index("codewb")[source]
            assert values.dropna().between(0, 1).all(), variable
        d[variable] = d.country.map(values)
        d[variable+"__year"] = float(year)
        d.loc[d[variable].isna(), variable+"__year"] = np.nan
        country_values = countries.copy()
        country_values["variable"] = variable
        country_values["label"] = label
        country_values["value"] = country_values.country.map(values)
        country_values["findex_year"] = year
        country_values["year_gap"] = year-country_values.year
        country_values["large_time_gap"] = country_values.year_gap.abs().ge(5)
        links.append(country_values)
        definitions.append(dict(variable=variable, label=label, source_column=source, source_year=year,
                                group=group, group2=group2, units="population proportion or proportion-point gap",
                                temporal_status="Observed later context; not backcast" if year == 2024 else "Observed historical context"))
    pd.concat(links, ignore_index=True).to_csv(OUT / "findex_country_links.csv", index=False)
    pd.DataFrame(definitions).to_csv(OUT / "findex_model_variables.csv", index=False)
    return d


def main():
    raw_path = DATA / "WVSdataset/wave6/F00011887-WV6_Data_csv_v20201117/WV6_Data_csv_v20201117.csv"
    vars_ = ["V3", "V4", "V5", "V6", "V8", "V9", "V11", "V24", "V55", "V56",
             "V57", "V59", "V71", "V72", "V95", "V96", "V98", "V99", "V100", "V101",
             "V115", "V188", "V190", "V191", "V229", "V237", "V239", "V240", "V242",
             "V248", "V253", "V258", "V262", "Y001", "Y002"]
    vars_ += [f"V{x}" for x in range(26, 34)]
    a = pd.read_csv(raw_path, sep=";", decimal=",", usecols=["B_COUNTRY_ALPHA", "COW"]+vars_)
    for c in ["COW"]+vars_:
        a[c] = pd.to_numeric(a[c], errors="coerce")
    d = pd.DataFrame({"country": a.B_COUNTRY_ALPHA, "id": a.V3, "cow": a.COW,
                      "year": a.V262, "weight": a.V258.where(a.V258 > 0)})
    def val(v, low, high):
        return a[v].where(a[v].between(low, high))
    d["income"] = val("V239", 1, 10)
    d["zsm"] = 11-val("V101", 1, 10)
    d["fd"] = 11-val("V59", 1, 10)
    d["pei"] = val("V100", 1, 10)
    d["ideology"] = val("V95", 1, 10)
    d["age"] = val("V242", 15, 110)
    d["female"] = val("V240", 1, 2)-1
    d["age_c"] = (d.age-45)/10
    d["age2"] = d.age_c**2
    d["trust"] = 2-val("V24", 1, 2)
    d["fairness"] = val("V56", 1, 10)
    d["agency"] = val("V55", 1, 10)
    d["gov_confidence"] = 5-val("V115", 1, 4)
    d["competition"] = 11-val("V99", 1, 10)
    d["inequality_acceptance"] = val("V96", 1, 10)
    d["individual_responsibility"] = val("V98", 1, 10)
    d["religion"] = 5-val("V9", 1, 4)
    d["rich_importance"] = 7-val("V71", 1, 6)
    d["security_importance"] = 7-val("V72", 1, 6)
    d["work_leisure"] = val("V6", 1, 4)-val("V8", 1, 4)
    d["friends_family"] = val("V4", 1, 4)-val("V5", 1, 4)
    d["materialism"] = 5-val("Y001", 0, 5)
    d["poor_health"] = val("V11", 1, 4)
    d["marital"] = val("V57", 1, 6)
    d["employment"] = val("V229", 1, 8)
    d["town_size"] = val("V253", 1, 8)
    for src, name in [("V188", "food"), ("V190", "medical"), ("V191", "cash")]:
        d[name] = 4-val(src, 1, 4)
    d["savings"] = val("V237", 1, 4)-1
    cv = pd.concat([val(f"V{x}", 0, 2) for x in range(26, 34)], axis=1)
    d["civic_active"] = (cv == 2).any(axis=1).astype(float).where(cv.notna().all(axis=1))
    # X025R is the three-category education measure used by the current main analysis.
    ts_cache = OUT / "harmonized_wave6.csv"
    if ts_cache.exists():
        h = pd.read_csv(ts_cache)
    else:
        pieces = []
        cols = ["S002VS", "COUNTRY_ALPHA", "S006", "X025R", "X047_WVS", "E041", "S017"]
        for c in pd.read_csv(PAPER / "empirical connection/WVS_Time_Series_1981-2022_csv_v5_0.csv",
                             usecols=cols, chunksize=100000, low_memory=False):
            pieces.append(c.loc[c.S002VS.eq(6)])
        h = pd.concat(pieces, ignore_index=True)
        h.to_csv(ts_cache, index=False)
    h = h.rename(columns={"COUNTRY_ALPHA": "country", "S006": "harmonized_id"})
    # Original V3 contains duplicate respondent IDs. The harmonized export preserves
    # within-country record order; verify that alignment against three common fields.
    d["record"] = d.groupby("country").cumcount()
    h["record"] = h.groupby("country").cumcount()
    d = d.merge(h[["country", "record", "X025R", "X047_WVS", "E041", "S017"]],
                on=["country", "record"], how="left", validate="one_to_one", indicator=True)
    checks = {"raw_n": len(d), "matched_harmonized": int(d._merge.eq("both").sum())}
    d["raw_zsm"] = 11-d.zsm
    for left, right in [("income", "X047_WVS"), ("weight", "S017"), ("raw_zsm", "E041")]:
        ok = d[left].notna() & d[right].ge(0)
        checks[f"{left}_mismatches"] = int((~np.isclose(d.loc[ok, left], d.loc[ok, right])).sum())
    assert checks["income_mismatches"] == checks["weight_mismatches"] == checks["raw_zsm_mismatches"] == 0, checks
    d["education"] = d.X025R.where(d.X025R.isin([1, 2, 3]))
    d["edu_mid"] = d.education.eq(2).astype(float).where(d.education.notna())
    d["edu_high"] = d.education.eq(3).astype(float).where(d.education.notna())
    d = d.drop(columns=["X025R", "X047_WVS", "E041", "S017", "_merge"])
    m = pd.read_csv(PAPER / "codes/study1_extensions_common/inputs/wvs6_external_coverage.csv")
    m = m.rename(columns={"iso3": "country", "country": "country_name",
                          "NY.GDP.PCAP.PP.KD": "gdp", "SL.UEM.TOTL.ZS": "unemployment",
                          "SP.URB.TOTL.IN.ZS": "urbanization"})
    d = d.merge(m[["country", "country_name", "gdp", "gini_disp", "gini_mkt", "abs_red",
                   "unemployment", "urbanization"]], on="country", how="left", validate="many_to_one")
    d["log_gdp"] = np.log(d.gdp)
    print("WVS merge", checks, flush=True)
    # The Gallup file includes externally merged context variables, not the full GWP index battery.
    gallup_cache = OUT / "gallup_country_year.csv"
    political = ["v2xcl_disc", "v2mecenefm", "polity2", "leader_ideology_corrected"]
    if gallup_cache.exists():
        g = pd.read_csv(gallup_cache)
    else:
        bits = []
        selected = ["country", "year", "ccode"]+political
        for chunk in pd.read_stata(DATA / "Gallup/Gallup20052023 full only.dta", columns=selected,
                                   chunksize=150000, convert_categoricals=False):
            years = pd.to_datetime(chunk.year).dt.year
            x = chunk.loc[years.between(2010, 2014)].copy()
            x["year"] = years.loc[x.index]
            bits.append(x.drop_duplicates())
        g = pd.concat(bits, ignore_index=True).drop_duplicates()
        g.to_csv(gallup_cache, index=False)
    rows, audit = [], []
    for (cow, year), q in g.groupby(["ccode", "year"]):
        row = {"cow": cow, "year": year}
        for p in political:
            values = q[p].dropna()
            if p == "leader_ideology_corrected":
                values = values[values.astype(str).str.strip().ne("")]
            values = values.unique()
            row[p] = values[0] if len(values) == 1 else np.nan
            audit.append(dict(cow=cow, year=year, variable=p, unique_nonmissing=len(values),
                              values=" | ".join(map(str, values)), source_countries=" | ".join(map(str, q.country.dropna().unique()))))
        rows.append(row)
    g = pd.DataFrame(rows)
    d = d.merge(g, on=["cow", "year"], how="left", validate="many_to_one")
    d = merge_findex(d)
    # Country-level WVS aggregates are computed on all item-valid respondents, not only outcome complete cases.
    context = ["trust", "gov_confidence", "competition", "ideology", "religion", "rich_importance",
               "work_leisure", "friends_family", "materialism", "civic_active", "pei", "fd"]
    crows = []
    for country, q in d.groupby("country"):
        row = {"country": country, "year": int(q.year.iloc[0]), "cow": int(q.cow.iloc[0]), "n_raw": len(q)}
        for p in context:
            ok = q[p].notna() & q.weight.notna()
            row["national_"+p] = np.average(q.loc[ok, p], weights=q.loc[ok, "weight"]) if ok.sum() >= 100 else np.nan
            row["n_"+p] = int(ok.sum())
        for p in ["gdp", "log_gdp", "gini_disp", "gini_mkt", "abs_red", "unemployment", "urbanization"]+political:
            row[p] = q[p].iloc[0]
        for variable, *_ in FINDEX_SPECS:
            row[variable] = q[variable].iloc[0]
        crows.append(row)
    contexts = pd.DataFrame(crows)
    d = d.merge(contexts[["country"]+["national_"+p for p in context]], on="country", validate="many_to_one")
    pd.DataFrame(audit).to_csv(OUT / "gallup_consistency_audit.csv", index=False)
    contexts.to_csv(OUT / "country_contexts.csv", index=False)
    d.to_pickle(OUT / "prepared_data.pkl")
    checks.update(base_n=int(d.dropna(subset=["income", "zsm", "weight", "age", "female", "education", "ideology"]).shape[0]),
                  raw_countries=d.country.nunique(), gallup_context_years="2010-2014 exact year; multiple context values excluded",
                  findex_variables=len(FINDEX_SPECS), findex_source_years=[2011, 2014, 2024],
                  findex_join="Country only; observed source-year values; no historical backcast or respondent-level linkage")
    (OUT / "data_audit.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    print(contexts[["gdp", "gini_disp", "abs_red"]+political].notna().sum().to_string(), flush=True)


if __name__ == "__main__":
    main()
