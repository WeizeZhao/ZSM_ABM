"""Audit local Findex variables, dates, subgroup definitions and WVS6 overlap."""
from pathlib import Path
from zipfile import ZipFile
import xml.etree.ElementTree as ET
import json
import os
import sys
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PAPER = Path(os.environ.get("ZSM_PAPER_ROOT", r"D:\zerosumABM_paper"))
OUT = ROOT / "Results"
DATA = PAPER / "codes/datasets/Findex"
GLOSSARY_URL = "https://thedocs.worldbank.org/en/doc/be6615202d1f08a25855c8ac2d615122-0050012025/related/GlobalFindex2025-glossary.xlsx"
SELECTED = ["fin24aP", "fin24aN", "fin24aSD_ND", "fin24aND", "fin24aVD", "fin24sav",
            "fin24fam", "fin24work", "fin24ba", "fin24bb", "fin24bc", "fin24bd",
            "save_any_t_d", "fin17a", "fin17c", "fin22d", "fin22b", "fin22a",
            "account_t_d", "borrow_any_t_d", "fin45a", "fin45c", "fin45d", "fin45e"]


def main():
    path = OUT / "Findex2025_glossary.xlsx"
    if not path.exists():
        raise FileNotFoundError(f"Download official variable definitions from {GLOSSARY_URL} to {path}")
    ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    definitions = {}
    with ZipFile(path) as z:
        strings = ["".join(x.itertext()) for x in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("s:si", ns)]
        for name in z.namelist():
            if name.startswith("xl/worksheets/sheet") and name.endswith(".xml"):
                for row in ET.fromstring(z.read(name)).findall(".//s:sheetData/s:row", ns):
                    vals = []
                    for c in row.findall("s:c", ns):
                        v = c.find("s:v", ns)
                        vals.append(strings[int(v.text)] if c.attrib.get("t") == "s" and v is not None else (v.text if v is not None else ""))
                    if len(vals) >= 3:
                        definitions[vals[0].replace(".", "_")] = dict(label=vals[1], definition=vals[2])
    a = pd.read_csv(DATA / "GlobalFindexDatabase2025.csv", low_memory=False)
    unasked = a.fin24aP.eq(0) & a.fin24aN.eq(0)
    a.loc[unasked, ["codewb", "year", "group", "group2", "fin24aP", "fin24aN"]].to_csv(
        OUT / "findex_unasked_zero_pairs.csv", index=False)
    a.loc[unasked, ["fin24aP", "fin24aN"]] = np.nan
    m = pd.read_csv(DATA / "findex_microdata_2025_labelled_update112425.csv", low_memory=False)
    w = pd.read_pickle(OUT / "prepared_data.pkl")
    base = w.dropna(subset=["income", "zsm", "age", "female", "education", "ideology", "weight"])
    country = w.groupby("country", as_index=False).agg(wvs_year=("year", "first"), raw_n=("id", "size"))
    counts = base.groupby("country").size()
    country["complete_n"] = country.country.map(counts).fillna(0).astype(int)
    all_ = a[a.group.eq("all") & a.group2.eq("all")].copy()
    assert not all_.duplicated(["codewb", "year"]).any()
    coverage = []
    for v in SELECTED:
        for year in sorted(a.year.unique()):
            s = all_.loc[all_.year.eq(year), ["codewb", v]]
            x = country.merge(s, left_on="country", right_on="codewb", how="left")
            ok = x[v].notna()
            row = dict(variable=v, findex_year=int(year), country_rows_nonmissing=int(s[v].notna().sum()),
                       wvs_countries=int(ok.sum()), wvs_respondents=int(x.loc[ok, "raw_n"].sum()),
                       complete_countries=int((ok & x.complete_n.gt(0)).sum()),
                       complete_respondents=int(x.loc[ok, "complete_n"].sum()),
                       exact_year_countries=int((ok & x.wvs_year.eq(year)).sum()),
                       preceding_or_same_year_countries=int((ok & x.wvs_year.ge(year)).sum()),
                       min_year_gap=float((year-x.loc[ok, "wvs_year"]).min()) if ok.any() else np.nan,
                       max_year_gap=float((year-x.loc[ok, "wvs_year"]).max()) if ok.any() else np.nan,
                       **definitions.get(v, dict(label="Definition unavailable", definition="")))
            coverage.append(row)
    pd.DataFrame(coverage).to_csv(OUT / "findex_variable_coverage.csv", index=False)
    # Store the 2014 context and income-group resilience measures separately.
    s = all_.loc[all_.year.eq(2014), ["codewb"]+SELECTED]
    x = country.merge(s, left_on="country", right_on="codewb", how="left")
    x["findex_year"] = 2014
    x["year_gap_findex_minus_wvs"] = 2014-x.wvs_year
    x.to_csv(OUT / "findex2014_wvs6_overlap.csv", index=False)
    s = a.loc[a.year.eq(2014) & a.group.eq("income"), ["codewb", "group2", "fin24aP", "fin24aN", "save_any_t_d", "fin22d"]]
    s = s.pivot(index="codewb", columns="group2", values=["fin24aP", "fin24aN", "save_any_t_d", "fin22d"])
    s.columns = [v+"_"+g.replace(" ", "_").replace("%", "pct") for v, g in s.columns]
    s["emergency_capacity_rich60_minus_poor40"] = s["fin24aP_richest_60pct"]-s["fin24aP_poorest_40pct"]
    country.merge(s.reset_index(), left_on="country", right_on="codewb", how="left").to_csv(OUT / "findex2014_income_subgroups.csv", index=False)
    microfields = ["wgt", "female", "age", "educ", "inc_q", "emp_in", "urbanicity", "fin24", "fin24a", "fin24b", "saved", "fin22d", "fin45"]
    mi = []
    for v in microfields:
        mi.append(dict(variable=v, nonmissing=int(m[v].notna().sum()), valid_economies=int(m.loc[m[v].notna(), "economycode"].nunique()),
                       values=" | ".join(map(str, sorted(m[v].dropna().unique())[:20]))))
    pd.DataFrame(mi).to_csv(OUT / "findex2024_microdata_coverage.csv", index=False)
    info = dict(country_file_rows=len(a), country_file_columns=len(a.columns), country_file_years=sorted(map(int, a.year.unique())),
                microdata_rows=len(m), microdata_columns=len(m.columns), microdata_years=sorted(map(int, m.year.unique())),
                microdata_economies=m.economycode.nunique(), questionnaire="Findex-English.pdf; 2024 questionnaire",
                zsm_item_present=False, individual_link_to_wvs=False, glossary_source=GLOSSARY_URL,
                unasked_zero_pairs_excluded=int(unasked.sum()),
                fin24aN_definition_warning="The published negative category includes don't know and refused; it is not a pure inability rate.",
                income_group_warning="Findex poorest 40% / richest 60% are not WVS self-reported categories 1-5 / 6-10.")
    (OUT / "findex_audit.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))
    print(pd.DataFrame(coverage).query("findex_year==2014")[
        ["variable", "wvs_countries", "complete_countries", "complete_respondents", "exact_year_countries"]].to_string(index=False))


if __name__ == "__main__":
    main()
