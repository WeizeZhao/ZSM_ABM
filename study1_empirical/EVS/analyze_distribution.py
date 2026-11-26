"""EVS income gradients and distributional moderation, aligned with WVS Wave 6."""

# %% Parameters
from pathlib import Path
import os
import sys

PAPER_ROOT = Path(os.environ.get("ZSM_PAPER_ROOT", r"D:\zerosumABM_paper"))
OUTPUT_ROOT = Path(__file__).resolve().parent
MIN_COUNTRY_N = 100
MIN_INCOME_CATEGORIES = 8
RUN_POOLED_MODELS = True
RUN_LEAVE_ONE_COUNTRY_OUT = True
CURVE_POINTS = 181

for _key in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[_key] = "1"
sys.dont_write_bytecode = True
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import hashlib
import json
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(PAPER_ROOT / "codes/study1_empirical"))
import analyze_nonlinearity as survey
import analyze_distribution as wvs

RESULTS = OUTPUT_ROOT / "Results"
DATA = RESULTS / "Data"
MODERATORS = {"gini_disp": "Disposable-income Gini", "abs_red": "Absolute redistribution"}
OUTCOMES = {
    "E039": {
        "label": "Competition viewed as harmful",
        "source": "E039",
        "coding": "Original 1-10: 1 competition good; 10 competition harmful",
        "unit": "Scale points per income-category step",
    },
    "C002_01": {
        "label": "Native-worker job priority",
        "source": "C002_01",
        "coding": "6 - original response; 1 strongly disagree; 5 strongly agree",
        "unit": "Scale points per income-category step",
    },
    "A165": {
        "label": "Interpersonal distrust",
        "source": "A165",
        "coding": "Original response minus 1; 0 most people trusted; 1 cannot be too careful",
        "unit": "Probability change per income-category step",
    },
}
COUNTRIES = {
    "AL": ("ALB", "Albania"), "AM": ("ARM", "Armenia"),
    "AT": ("AUT", "Austria"), "AZ": ("AZE", "Azerbaijan"),
    "BA": ("BIH", "Bosnia and Herzegovina"), "BG": ("BGR", "Bulgaria"),
    "BY": ("BLR", "Belarus"), "CH": ("CHE", "Switzerland"),
    "CZ": ("CZE", "Czech Republic"), "DE": ("DEU", "Germany"),
    "DK": ("DNK", "Denmark"), "EE": ("EST", "Estonia"),
    "ES": ("ESP", "Spain"), "FI": ("FIN", "Finland"),
    "FR": ("FRA", "France"), "GB": ("GBR", "United Kingdom"),
    "GE": ("GEO", "Georgia"), "HR": ("HRV", "Croatia"),
    "HU": ("HUN", "Hungary"), "IS": ("ISL", "Iceland"),
    "IT": ("ITA", "Italy"), "LT": ("LTU", "Lithuania"),
    "LV": ("LVA", "Latvia"), "ME": ("MNE", "Montenegro"),
    "MK": ("MKD", "North Macedonia"), "NL": ("NLD", "Netherlands"),
    "NO": ("NOR", "Norway"), "PL": ("POL", "Poland"),
    "PT": ("PRT", "Portugal"), "RO": ("ROU", "Romania"),
    "RS": ("SRB", "Serbia"), "RU": ("RUS", "Russia"),
    "SE": ("SWE", "Sweden"), "SI": ("SVN", "Slovenia"),
    "SK": ("SVK", "Slovakia"), "UA": ("UKR", "Ukraine"),
}


def write_json(data, path):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def prepare_data():
    source = PAPER_ROOT / "codes/datasets/EVS/ZA7505_v5-0-0.dta"
    columns = ["study", "wave", "cntry_AN", "year", "gwght", "E039", "C002_01",
               "A165", "E033", "X001", "X003", "X007", "X025R", "X028", "X047E_EVS5"]
    a = pd.read_stata(source, columns=columns, convert_categoricals=False)
    a = a.loc[a.study.eq(1) & a.wave.eq(5)].copy()
    if set(a.cntry_AN) - set(COUNTRIES):
        raise ValueError("Unmapped EVS countries: " + str(set(a.cntry_AN) - set(COUNTRIES)))

    def valid(name, low, high):
        return a[name].where(a[name].between(low, high)).astype(float)

    d = pd.DataFrame(index=a.index)
    d["country"] = a.cntry_AN.map({k: v[0] for k, v in COUNTRIES.items()})
    d["swiid_name"] = a.cntry_AN.map({k: v[1] for k, v in COUNTRIES.items()})
    d["year"] = a.year.astype(int)
    d["wave"] = 5
    d["weight"] = a.gwght.where(a.gwght.gt(0)).astype(float)
    d["income"] = valid("X047E_EVS5", 1, 10)
    d["E039"] = valid("E039", 1, 10)
    d["C002_01"] = 6 - valid("C002_01", 1, 5)
    d["A165"] = valid("A165", 1, 2) - 1
    d["age_c"] = (valid("X003", 15, 110) - 45) / 10
    d["age2"] = d.age_c ** 2
    d["female"] = valid("X001", 1, 2) - 1
    d["education"] = valid("X025R", 1, 3)
    d["edu_mid"] = d.education.eq(2).astype(float).where(d.education.notna())
    d["edu_high"] = d.education.eq(3).astype(float).where(d.education.notna())
    d["ideology_c"] = valid("E033", 1, 10) - 5.5
    d["marital"] = valid("X007", 1, 6)
    d["employment"] = valid("X028", 1, 8)
    d["town_size"] = np.nan
    d = survey.add_design(d)
    for j, term in enumerate(survey.RB):
        d[term] = survey.spline(d.income)[:, j]

    sw_path = PAPER_ROOT / "codes/datasets/SWIID/swiid9_92/swiid9_92/swiid9_92_summary.csv"
    sw = pd.read_csv(sw_path).rename(columns={"country": "swiid_name"})
    gdppath = DATA / "worldbank_gdp_2017_2021.csv"
    if not gdppath.exists():
        raise FileNotFoundError("Missing cached survey-year World Bank GDP data: " + str(gdppath))
    gdp = pd.read_csv(gdppath).rename(columns={"Code": "country", "Year": "year", "GDP per capita": "gdp"})
    gdp = gdp[["country", "year", "gdp"]].dropna(subset=["country", "year"])
    if gdp.duplicated(["country", "year"]).any():
        raise ValueError("GDP country-year keys are not unique.")
    keys = d[["country", "swiid_name", "year"]].drop_duplicates()
    if keys.country.duplicated().any():
        raise ValueError("Expected one survey year per EVS country.")
    keys = keys.merge(sw, on=["swiid_name", "year"], how="left", validate="many_to_one")
    keys = keys.merge(gdp, on=["country", "year"], how="left", validate="one_to_one")
    keys["log_gdp"] = np.log(keys.gdp.where(keys.gdp.gt(0)))
    keys["gini_identity_error"] = keys.gini_mkt - keys.gini_disp - keys.abs_red
    keys.to_csv(DATA / "country_year_links.csv", index=False)
    fields = ["country", "gini_disp", "gini_mkt", "abs_red", "gini_disp_se", "abs_red_se", "gdp", "log_gdp"]
    d = d.merge(keys[fields], on="country", how="left", validate="many_to_one")
    coverage = d.groupby(["country", "year"], as_index=False).agg(
        raw_n=("income", "size"), income_n=("income", "count"),
        competition_n=("E039", "count"), native_priority_n=("C002_01", "count"),
        distrust_n=("A165", "count"), ideology_n=("ideology_c", "count"),
        weight_n=("weight", "count"))
    coverage.to_csv(DATA / "raw_variable_coverage.csv", index=False)
    write_json(dict(source=str(source), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                    raw_n=len(d), countries=int(d.country.nunique()),
                    years=[int(d.year.min()), int(d.year.max())], outcomes=OUTCOMES,
                    income_source="X047E_EVS5: country-specific household income deciles",
                    survey_weight="gwght; positive supplied weights, no imputation",
                    swiid_source=str(sw_path), exact_year_matching=True,
                    gdp_source=json.loads((DATA / "worldbank_source.json").read_text(encoding="utf-8"))),
               DATA / "provenance.json")
    return d


def verify_wvs_alignment():
    """Reproduce the saved WVS6 second-stage results with the same functions."""
    base = PAPER_ROOT / "codes/study1_empirical/Results/Fairness"
    stage = pd.read_csv(base / "country_gradients.csv", float_precision="round_trip")
    saved = pd.read_csv(base / "country_meta_regressions.csv", float_precision="round_trip")
    errors = []
    for r in saved.itertuples():
        q = stage.loc[stage.band.eq(r.band)].dropna(subset=[r.variable, "log_gdp"])
        new, *_ = wvs.fit_country(q, r.variable)
        for col in ["estimate", "se", "lo", "hi", "p", "tau2"]:
            errors.append(abs(new[col] - getattr(r, col)))
    maximum = float(max(errors))
    if maximum > 1e-7:
        raise AssertionError("WVS6 estimator check failed: " + str(maximum))
    return maximum


def meta_regressions(stage, covariances):
    summaries, coefficients, weights, curves, points, comparisons, loco = [], [], [], [], [], [], []
    for outcome in OUTCOMES:
        local = stage.loc[stage.outcome.eq(outcome)]
        for variable in MODERATORS:
            for band in wvs.BANDS:
                q = local.loc[local.band.eq(band)].dropna(subset=[variable, "log_gdp"]).copy()
                result, beta, cov, coefs, ws = wvs.fit_country(q, variable)
                tag = dict(outcome=outcome, variable=variable, band=band)
                summaries.append(dict(outcome=outcome, **result))
                coefficients.extend([dict(**tag, **row) for row in coefs])
                weights.extend(ws.assign(**tag).to_dict("records"))
                print(outcome, variable, band, "K", len(q), "b", round(result["estimate"], 5),
                      "p", round(result["p"], 5), flush=True)
                g = q.log_gdp - result["log_gdp_center"]
                adjusted = q.estimate - beta[2] * g - beta[3] * g**2
                for idx, row in q.iterrows():
                    points.append(dict(**tag, country=row.country, year=row.year, n=row.n,
                                       x=row[variable], y=adjusted.loc[idx],
                                       raw_gradient=row.estimate, sampling_se=row.se))
                values = np.linspace(q[variable].min(), q[variable].max(), 151)
                x = np.c_[np.ones(len(values)), (values-result["moderator_center"])/5,
                          np.zeros((len(values), 2))]
                mean = x @ beta
                se = np.sqrt(np.einsum("ij,jk,ik->i", x, cov, x))
                critical = stats.t.ppf(.975, result["df"])
                curves.extend(dict(**tag, x=value, estimate=mu, lo=mu-critical*error,
                                   hi=mu+critical*error)
                              for value, mu, error in zip(values, mean, se))
                if RUN_LEAVE_ONE_COUNTRY_OUT:
                    for country in q.country:
                        r, *_ = wvs.fit_country(q.loc[q.country.ne(country)], variable)
                        loco.append(dict(**tag, omitted_country=country,
                                         **{key:r[key] for key in ["estimate", "se", "lo", "hi", "p", "tau2"]}))
            lo = local.loc[local.band.eq("Income 1-5")].set_index("country")
            hi = local.loc[local.band.eq("Income 6-10")].set_index("country")
            cv = covariances.loc[covariances.outcome.eq(outcome)
                                & covariances.band1.eq("Income 1-5")
                                & covariances.band2.eq("Income 6-10")].set_index("country").covariance
            difference = lo.copy()
            difference["estimate"] = lo.estimate - hi.estimate
            difference["variance"] = lo.variance + hi.variance - 2*cv
            difference["band"] = "Income 1-5 minus Income 6-10"
            difference = difference.reset_index().dropna(subset=[variable, "log_gdp"])
            r, *_ = wvs.fit_country(difference, variable)
            comparisons.append(dict(outcome=outcome, **r))
    a = pd.DataFrame(summaries)
    a["q_fdr_18_tests"] = survey.bh(a.p)
    a["q_fdr_six_within_outcome"] = a.groupby("outcome").p.transform(lambda x:survey.bh(x))
    a.to_csv(RESULTS / "country_meta_regressions.csv", index=False)
    pd.DataFrame(coefficients).to_csv(RESULTS / "country_meta_coefficients.csv", index=False)
    pd.DataFrame(weights).to_csv(RESULTS / "country_meta_weights.csv", index=False)
    pd.DataFrame(points).to_csv(RESULTS / "country_meta_points.csv", index=False)
    pd.DataFrame(curves).to_csv(RESULTS / "country_meta_curves.csv", index=False)
    paired = pd.DataFrame(comparisons)
    paired["q_fdr_six_between_band_tests"] = survey.bh(paired.p)
    paired.to_csv(RESULTS / "between_band_tests.csv", index=False)
    if loco:
        pd.DataFrame(loco).to_csv(RESULTS / "leave_one_country_out.csv", index=False)
    return a


def pooled_models(data):
    """Preserve the WVS6 pooled RCS interaction models as a separate estimator."""
    contrasts, curves, coefficients, fits, joints, coverage = [], [], [], [], [], []
    for outcome in OUTCOMES:
        d = data.copy()
        d["zsm"] = d[outcome]
        for variable in MODERATORS:
            q, audit = survey.available_country_sample(
                d, [variable, "log_gdp"], matrix_zeros=True,
                min_n=MIN_COUNTRY_N, min_categories=MIN_INCOME_CATEGORIES)
            coverage.append(audit.assign(outcome=outcome, variable=variable))
            f, scalar = wvs.DistributionAnalysis.macro_model(q, variable, equal=False)
            tag = dict(outcome=outcome, variable=variable)
            fits.append(dict(**tag, n=f["n"], countries=f["g"],
                             **{x:f[x] for x in ["r2", "adjusted_r2", "within_r2", "rmse"]},
                             **scalar))
            joints.append(dict(**tag, **survey.joint(f, [b+"_moderator" for b in survey.RB])))
            for i, term in enumerate(f["terms"]):
                coefficients.append(dict(**tag, term=term, estimate=f["b"][i],
                                         se=np.sqrt(max(0, f["V"][i, i]))))
            targets = [max(-1.,(scalar["min"]-scalar["mean"])/scalar["sd"]),
                       min(1.,(scalar["max"]-scalar["mean"])/scalar["sd"])]
            for band, grid in wvs.BANDS.items():
                z = grid-grid.mean()
                basis = z @ survey.spline(grid)/(z@z)
                vectors = []
                for condition, target in zip(["-1 SD", "+1 SD"], targets):
                    L = np.zeros(len(f["terms"]))
                    for j, term in enumerate(survey.RB):
                        L[f["terms"].index(term)] = basis[j]
                        L[f["terms"].index(term+"_moderator")] = basis[j]*target
                    vectors.append(L)
                    contrasts.append(dict(**tag, band=band, condition=condition,
                                          **survey.estimate(f,L)))
                contrasts.append(dict(**tag, band=band, condition="Higher minus lower",
                                      **survey.estimate(f,vectors[1]-vectors[0])))
            for condition, target in zip(["-1 SD", "+1 SD"], targets):
                for income in np.linspace(1,10,CURVE_POINTS):
                    delta = survey.spline(income)-survey.spline(1.)
                    L = np.zeros(len(f["terms"]))
                    for j, term in enumerate(survey.RB):
                        L[f["terms"].index(term)] = delta[j]
                        L[f["terms"].index(term+"_moderator")] = delta[j]*target
                    curves.append(dict(**tag, condition=condition, income=income,
                                       **survey.estimate(f,L)))
    c = pd.DataFrame(contrasts)
    focal = c.condition.eq("Higher minus lower")
    c["q_fdr_18_tests"] = np.nan
    c.loc[focal,"q_fdr_18_tests"] = survey.bh(c.loc[focal,"p"])
    c.to_csv(RESULTS / "pooled_moderation_contrasts.csv", index=False)
    pd.DataFrame(curves).to_csv(RESULTS / "pooled_conditional_curves.csv", index=False)
    pd.DataFrame(coefficients).to_csv(RESULTS / "pooled_regression_coefficients.csv", index=False)
    pd.DataFrame(fits).to_csv(RESULTS / "pooled_model_fit.csv", index=False)
    pd.DataFrame(joints).to_csv(RESULTS / "pooled_joint_tests.csv", index=False)
    pd.concat(coverage,ignore_index=True).to_csv(RESULTS / "pooled_control_coverage.csv", index=False)


def report(summary, validation):
    lines = ["# EVS: income gradients and distributional context", "",
             "EVS 2017-2021 only (study=1, wave=5); WVS7 records in the joint file are excluded.", "",
             "## Outcomes", ""]
    for key, info in OUTCOMES.items():
        lines.append(f"- {key}: {info['label']}. {info['coding']}.")
    lines += ["", "These are competition, native-worker priority and distrust outcomes, not a direct ZSM scale.",
              "", "## Design", "",
              "Independent original-weight WLS models in each country use income RCS knots 1, 4, 6 and 8, "
              "age/age squared, sex, education, marital/employment categories and continuous ideology. "
              "At most two wholly unavailable control domains are omitted only within that country; "
              "other measured required variables use complete cases. Country models require N>=100 "
              "and at least eight observed income categories. Sampling covariance is HC1.", "",
              "Country gradients are OLS slopes through every integer-category RCS prediction in the stated band. "
              "Separate Gini and redistribution REML meta-regressions control centered log real PPP GDP per "
              "capita and its square, with inverse sampling-plus-heterogeneity weights and modified "
              "Knapp-Hartung t(K-4) inference. Macro indicators match the EVS survey year exactly. "
              "SWIID point estimates are used; its uncertainty is not propagated, matching WVS6.", "",
              "A165 uses a linear probability model for alignment with the WVS6 estimator; coefficients "
              "are probability changes. E039 and C002_01 use their scale units.", "",
              "The tables provide both the six-test correction within each outcome and an 18-test "
              "correction across all outcomes. Pooled country-fixed-effect RCS moderation is reported "
              "separately and is not substituted for the two-stage primary estimator.", "",
              "## Country-gradient results", "",
              "Coefficients below are changes in the income gradient per five Gini points.", "",
              "| Outcome | Moderator | Income range | K | N | Estimate | 95% CI | p | q (18) |",
              "|---|---|---|---:|---:|---:|---|---:|---:|"]
    for r in summary.itertuples():
        lines.append(f"| {r.outcome} | {r.variable} | {r.band} | {r.countries} | {r.respondents:,} | "
                     f"{r.estimate:.5f} | [{r.lo:.5f}, {r.hi:.5f}] | {r.p:.4g} | {r.q_fdr_18_tests:.4g} |")
    if RUN_LEAVE_ONE_COUNTRY_OUT:
        a = pd.read_csv(RESULTS / "leave_one_country_out.csv")
        lines += ["", "## Leave-one-country-out diagnostics", "",
                  "| Outcome | Moderator | Income range | Coefficient range | p-value range |",
                  "|---|---|---|---|---|"]
        for key,q in a.groupby(["outcome","variable","band"],sort=False):
            lines.append(f"| {' | '.join(key)} | [{q.estimate.min():.5f}, {q.estimate.max():.5f}] | "
                         f"[{q.p.min():.4g}, {q.p.max():.4g}] |")
    lines += ["", "## Reproducibility", "", json.dumps(validation,indent=2), ""]
    (RESULTS / "analysis_summary.md").write_text("\n".join(lines),encoding="utf-8")


def main():
    RESULTS.mkdir(parents=True,exist_ok=True)
    DATA.mkdir(exist_ok=True)
    maximum = verify_wvs_alignment()
    data = prepare_data()
    stages, covariances, coefficients, exclusions, fits, coverages = [], [], [], [], [], []
    for outcome in OUTCOMES:
        d = data.copy()
        d["zsm"] = d[outcome]
        q, coverage = survey.available_country_sample(
            d, ["log_gdp"], min_n=MIN_COUNTRY_N, min_categories=MIN_INCOME_CATEGORIES)
        coverages.append(coverage.assign(outcome=outcome))
        stage, covariance, coef, excluded, fit = wvs.country_gradients(
            q, context_columns=["gini_disp","gini_mkt","abs_red","log_gdp"],
            min_n=MIN_COUNTRY_N,min_categories=MIN_INCOME_CATEGORIES)
        stages.append(stage.assign(outcome=outcome))
        covariances.append(covariance.assign(outcome=outcome))
        coefficients.append(coef.assign(outcome=outcome))
        fits.append(fit.assign(outcome=outcome))
        if len(excluded):
            exclusions.append(excluded.assign(outcome=outcome))
    stage = pd.concat(stages,ignore_index=True)
    covariance = pd.concat(covariances,ignore_index=True)
    stage.to_csv(RESULTS / "country_gradients.csv",index=False)
    covariance.to_csv(RESULTS / "country_gradient_covariances.csv",index=False)
    pd.concat(coefficients,ignore_index=True).to_csv(RESULTS / "country_control_coefficients.csv",index=False)
    pd.concat(fits,ignore_index=True).to_csv(RESULTS / "country_model_fit.csv",index=False)
    pd.concat(coverages,ignore_index=True).to_csv(RESULTS / "country_control_coverage.csv",index=False)
    if exclusions:
        pd.concat(exclusions,ignore_index=True).to_csv(RESULTS / "country_support_exclusions.csv",index=False)
    summary = meta_regressions(stage,covariance)
    if RUN_POOLED_MODELS:
        pooled_models(data)
    assert len(summary)==18 and not summary[["estimate","se","lo","hi","p"]].isna().any().any()
    assert stage.variance.gt(0).all()
    validation = dict(status="VERIFIED",raw_evs_n=len(data), raw_evs_countries=data.country.nunique(),
                      wvs6_reproduction_max_absolute_error=maximum,
                      country_gradient_tests=len(summary), outcomes=list(OUTCOMES),
                      knots=list(survey.KNOTS), controls=survey.study_controls(),
                      exact_year_linkage=True, original_survey_weights=True,
                      uncertainty="HC1 first stage; REML with modified Knapp-Hartung second stage",
                      all_three_bands=True,
                      source_hashes={name:hashlib.sha256(path.read_bytes()).hexdigest() for name,path in
                                     [("shared/analyze_nonlinearity.py",Path(survey.__file__)),
                                      ("shared/analyze_distribution.py",Path(wvs.__file__)),
                                      ("EVS/analyze_distribution.py",Path(__file__))]})
    write_json(validation,RESULTS / "validation.json")
    report(summary,validation)
    print(summary[["outcome","variable","band","countries","estimate","lo","hi","p","q_fdr_18_tests"]].to_string(index=False),flush=True)


if __name__ == "__main__":
    main()
