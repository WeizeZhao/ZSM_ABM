"""Audit income-category support and fixed-reference gradient sensitivity in WVS6."""

# %% Parameters
from pathlib import Path
import os
import sys

PAPER_ROOT=Path(os.environ.get("ZSM_PAPER_ROOT",r"D:\zerosumABM_paper"))
ROOT=Path(__file__).resolve().parent
SPARSE_N=10

for name in ["OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"]:
    os.environ[name]="1"
sys.dont_write_bytecode=True
if hasattr(sys.stdout,"reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
import hashlib
import json
import numpy as np
import pandas as pd
from scipy import stats

SOURCE=PAPER_ROOT/"codes/study1_empirical"
sys.path.insert(0,str(SOURCE))
import analyze_nonlinearity as survey
import analyze_distribution as distribution
RESULTS=ROOT/"Results"


def main():
    RESULTS.mkdir(parents=True,exist_ok=True)
    path=SOURCE/"Results/Data/prepared_data.csv.gz"
    data=pd.read_csv(path,float_precision="round_trip",low_memory=False)
    data["ideology_c"]=data.ideology-5.5
    for j,term in enumerate(survey.RB):data[term]=survey.spline(data.income)[:,j]
    data=survey.add_design(data)
    controls=survey.study_controls(True)
    q,coverage=distribution.available_country_sample(data,["log_gdp"],controls)
    old=pd.read_csv(SOURCE/"Results/Fairness/country_gradients.csv",float_precision="round_trip")
    old_meta=pd.read_csv(SOURCE/"Results/Fairness/country_meta_regressions.csv",float_precision="round_trip")
    q=q.loc[q.country.isin(old.country.unique())].copy()
    assert q.groupby("country").size().equals(old.groupby("country").n.first().astype("int64").rename(None))
    coverage.to_csv(RESULTS/"country_control_coverage.csv",index=False)
    cells=[]
    for country,g in q.groupby("country"):
        for income in range(1,11):
            z=g.loc[g.income.eq(income)]
            sw=float(z.weight.sum());sw2=float((z.weight**2).sum())
            cells.append(dict(country=country,income=income,n=len(z),weight_sum=sw,
                              weight_share=sw/g.weight.sum(),kish_n=sw*sw/sw2 if sw2 else 0.))
    cells=pd.DataFrame(cells)
    cells.to_csv(RESULTS/"country_income_support.csv",index=False)
    reference=cells.groupby("income").weight_share.mean().reindex(range(1,11))
    reference.rename("reference_weight").to_csv(RESULTS/"income_reference_distribution.csv")
    counts=cells.pivot(index="country",columns="income",values="n")
    cohorts={"All eligible":old.country.unique()}
    for variable in ["gini_disp","abs_red"]:
        cohorts[variable]=old.loc[old.band.eq("Income 1-10")].dropna(subset=[variable,"log_gdp"]).country.to_numpy()
    summaries=[]
    for cohort,countries in cohorts.items():
        for income in range(1,11):
            z=cells.loc[cells.country.isin(countries)&cells.income.eq(income)]
            summaries.append(dict(cohort=cohort,income=income,countries=len(countries),respondents=int(z.n.sum()),
                                  countries_n_below_10=int(z.n.lt(SPARSE_N).sum()),
                                  countries_no_observations=int(z.n.eq(0).sum()),median_country_n=float(z.n.median()),
                                  median_kish_n=float(z.kish_n.median()),
                                  mean_country_weight_share=float(z.weight_share.mean())))
    summary=pd.DataFrame(summaries)
    summary.to_csv(RESULTS/"support_summary.csv",index=False)
    stage=[];error=[]
    for country,g in q.groupby("country",sort=True):
        f=distribution.country_model(g,controls)
        for method in ["Uniform positions","Common reference"]:
            for band,grid in distribution.BANDS.items():
                weights=np.ones(len(grid)) if method=="Uniform positions" else reference.reindex(grid).to_numpy()
                centered=grid-np.average(grid,weights=weights)
                L=np.zeros(len(f["terms"]));L[1:4]=(weights*centered)@survey.spline(grid)/np.sum(weights*centered**2)
                estimate=float(L@f["beta"]);variance=float(L@f["covariance"]@L)
                stage.append(dict(method=method,country=country,band=band,n=len(g),estimate=estimate,variance=variance,
                                  se=np.sqrt(variance),gini_disp=g.gini_disp.iloc[0],abs_red=g.abs_red.iloc[0],log_gdp=g.log_gdp.iloc[0]))
                if method=="Uniform positions":
                    previous=old.loc[old.country.eq(country)&old.band.eq(band)].iloc[0]
                    error.extend([abs(estimate-previous.estimate),abs(variance-previous.variance)])
    stage=pd.DataFrame(stage)
    stage.to_csv(RESULTS/"country_gradient_comparison.csv",index=False)
    fits,weights=[],[]
    for method in stage.method.unique():
        for variable in ["gini_disp","abs_red"]:
            for band in distribution.BANDS:
                z=stage.loc[stage.method.eq(method)&stage.band.eq(band)].dropna(subset=[variable,"log_gdp"])
                r,*rest=distribution.fit_country(z,variable)
                fits.append(dict(gradient_method=method,**r))
                weights.extend(rest[-1].assign(method=method,variable=variable,band=band).to_dict("records"))
    fits=pd.DataFrame(fits);fits["q_six"]=fits.groupby("gradient_method").p.transform(survey.bh)
    fits.to_csv(RESULTS/"meta_regression_sensitivity.csv",index=False)
    meta_weights=pd.DataFrame(weights)
    meta_weights.to_csv(RESULTS/"meta_weights.csv",index=False)
    precision=[]
    for variable in ["gini_disp","abs_red"]:
        for band in ["Income 1-5","Income 6-10"]:
            z=meta_weights.loc[meta_weights.method.eq("Uniform positions")&meta_weights.variable.eq(variable)&meta_weights.band.eq(band)]
            z=z.merge(cells.loc[cells.income.eq(10),["country","n"]].rename(columns={"n":"income10_n"}),on="country")
            sparse=z.income10_n.lt(SPARSE_N)
            gradient=stage.loc[stage.method.eq("Uniform positions")&stage.band.eq(band)].merge(z[["country"]],on="country")
            precision.append(dict(variable=variable,band=band,median_first_stage_se=float(gradient.se.median()),
                                  sparse_country_fraction=float(sparse.mean()),
                                  sparse_country_weight_share=float(z.loc[sparse,"weight_proportion"].sum())))
    pd.DataFrame(precision).to_csv(RESULTS/"precision_weight_diagnostics.csv",index=False)
    z=fits.loc[fits.gradient_method.eq("Uniform positions")].merge(old_meta,on=["variable","band"],suffixes=("_new","_old"),validate="one_to_one")
    meta_error=max(float(abs(z[c+"_new"]-z[c+"_old"]).max()) for c in ["estimate","se","lo","hi","p","tau2"])
    assert max(error)<1e-8 and meta_error<1e-7
    counts["n_9_10"]=counts[9]+counts[10]
    tail=[]
    for cohort,countries in cohorts.items():
        z=counts.loc[countries]
        tail.append(dict(cohort=cohort,countries=len(z),countries_top_two_below_10=int(z.n_9_10.lt(SPARSE_N).sum()),
                         median_top_two_n=float(z.n_9_10.median())))
    pd.DataFrame(tail).to_csv(RESULTS/"top_two_support.csv",index=False)
    knots=(np.searchsorted(reference.cumsum().to_numpy(),[.05,.35,.65,.95])+1).tolist()
    validation=dict(status="VERIFIED",eligible_countries=int(q.country.nunique()),respondents=len(q),
                    first_stage_reproduction_error=max(error),meta_reproduction_error=meta_error,
                    observed_distribution_quantile_knots=knots,current_knots=list(survey.KNOTS),
                    same_respondents_and_controls_across_sensitivity=True,
                    first_stage="Original survey weights, country-specific RCS and controls, HC1 covariance",
                    reference="Equal-country mean of survey-weighted income-category proportions; fixed across countries",
                    source_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (RESULTS/"validation.json").write_text(json.dumps(validation,indent=2),encoding="utf-8")
    lines=["# WVS6 income-position support audit", "", "## Material Passport", "",
           "Task: diagnostic and limited sensitivity analysis. Verification status: VERIFIED. "
           "Main manuscript and formal analysis outputs were not edited.", "",
           "## Samples and definitions", "", "This audit uses the exact respondent sample and "
           "available-control policy behind the current country-gradient regressions. There are "
           "58 eligible first-stage countries, including 52 with disposable Gini and 33 with "
           "redistribution. Sparsity is reported as observed cell N, supplemented by Kish effective "
           "N. Ten reported income categories are not assumed to contain equal respondent counts.", "",
           "Restricted cubic splines constrain the curve to be linear above income 8, so the "
           "upper-range slope is not estimated from categories 9-10 alone. The current integer-grid "
           "gradient gives every income position equal importance; sparse cells primarily affect "
           "precision and reliance on functional form. They do not automatically bias that estimand. "
           "HC1 sampling covariance enters REML inverse-total-variance country weighting, but these "
           "weights do not remove functional-form uncertainty in sparsely observed regions.", "",
           "## Cell coverage", "", "| Sample | Position | K | Countries N<10 | Empty countries | Median N | Median Kish N |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for r in summary.itertuples():
        lines.append(f"| {r.cohort} | {r.income} | {r.countries} | {r.countries_n_below_10} | {r.countries_no_observations} | {r.median_country_n:.1f} | {r.median_kish_n:.1f} |")
    lines += ["", "## Fixed-node, matched-sample gradient sensitivity", "",
              "The reference-weighted gradient is the weighted OLS slope through integer RCS "
              "predictions, using one common reference distribution of income categories. It "
              "changes the gradient summary, not survey respondent weights, country inclusion or "
              "the fitted first-stage curve. It is not an average derivative. Both the original "
              "and reference-weighted estimands are retained; their significance is not used to "
              "choose the primary analysis. Macro regressions retain log GDP and its square.", "",
              "| Method | Moderator | Range | K | Effect per 5 points | 95% CI | p | q (6) |",
              "|---|---|---|---:|---:|---|---:|---:|"]
    for r in fits.itertuples():
        lines.append(f"| {r.gradient_method} | {r.variable} | {r.band} | {r.countries} | {r.estimate:.5f} | [{r.lo:.5f},{r.hi:.5f}] | {r.p:.4g} | {r.q_six:.4g} |")
    lines += ["", "## Reproducibility", "", "```json",json.dumps(validation,indent=2),"```",""]
    (RESULTS/"analysis_summary.md").write_text("\n".join(lines),encoding="utf-8")
    print(summary.loc[summary.income.isin([1,9,10])].to_string(index=False),flush=True)
    print(fits[["gradient_method","variable","band","estimate","lo","hi","p","q_six"]].to_string(index=False),flush=True)


if __name__=="__main__":
    main()
