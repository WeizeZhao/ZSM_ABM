"""Run all four robustness modules, or validate and summarize the existing outputs."""
import hashlib
import json
from shared import *
import income_shapes
import hardship
import financial_satisfaction
import fd_additional
import fd_country_household
import distribution
import distribution_additional


def verify_and_summarize():
    root=HERE/"Results"
    def read(file):
        return pd.read_csv(root/file)
    shapes=read("income_shapes/gradients.csv")
    fd=read("financial_satisfaction/gradients.csv")
    additional=read("financial_satisfaction/additional_checks.csv")
    assert len(additional)==42 and additional.spec.nunique()==5
    fd_checks=read("financial_satisfaction/country_household_checks.csv")
    fd_deletions=read("financial_satisfaction/country_deletions.csv")
    fd_country_household.verify(fd_checks,fd_deletions)
    h=read("hardship/contrasts.csv")
    macro=read("distribution/meta_regressions.csv")
    new_macro=read("distribution_additional/meta_regressions.csv")
    distribution_additional.verify(new_macro)
    loo=read("distribution/leave_one_country_out.csv")
    for (indicator, band), case in loo.groupby(["indicator","band"]):
        row=new_macro.query("spec=='country_jackknife' and indicator==@indicator and band==@band").iloc[0]
        estimates=case.estimate.to_numpy()
        jack_se=np.sqrt((len(case)-1)/len(case)*sum((estimates-estimates.mean())**2))
        match(jack_se,row.se,f"{indicator} {band} independent country jackknife SE")
    mi=read("distribution/swiid_draw_fits.csv")
    assert mi.groupby(["indicator","band"]).draw.nunique().eq(100).all()
    assert len(mi)==600
    assert len(loo)==3*(51+33)
    assert len(h)==4*4*3 and len(fd)==8*3*3
    assert len(shapes)==(4*3+1)*3*3*2 and len(macro)==7*6
    for table in [shapes,h,fd,additional,fd_checks,fd_deletions,macro,loo,mi]:
        bounds=table[["lo","estimate","hi"]].to_numpy()
        assert np.isfinite(bounds).all() and (bounds[:,0]<=bounds[:,2]).all()
    for (_,band),g in macro.groupby(["indicator","band"]):
        assert g.spec.is_unique
    assert (root/"income_shapes/income_shapes.pdf").stat().st_size>1000
    assert (root/"income_shapes/income_shapes.png").stat().st_size>1000
    # Record the exact inputs that define the estimates and the reproduced baselines.
    inputs=[RES/"Data/prepared_data.csv.gz",RES/"Data/wvs6_external_coverage.csv",
            RES/"Adversity/category_effects.csv",RES/"Satisfaction/income_gradients.csv",
            RES/"Fairness/country_meta_regressions.csv",RES/"Fairness/country_gradients.csv",
            RES/"Fairness/country_control_coverage.csv",RES/"Moderators/moderator_contrasts.csv",
            RES/"Moderators/country_moderator_summary.csv",RES/"Moderators/between_band_moderation.csv",
            CROSS/"Data/prepared_crosswave.csv.gz",CROSS/"Income_outcomes/Data/life_satisfaction_items.csv.gz",
            CROSS/"Income_outcomes/contrasts.csv",CROSS/"Income_shape/shape_tests.csv",
            *[EMP/f"analyze_{name}.py" for name in ["adversity","nonlinearity","distribution"]],
            *list((CODES/"datasets/SWIID").rglob("swiid9_92.dta")),
            *list((CODES/"datasets/SWIID").rglob("swiid9_92_summary.csv"))]
    def digest(p):
        with p.open("rb") as src:
            return hashlib.file_digest(src,"sha256").hexdigest()
    record=dict(bootstrap_repetitions=income_shapes.N_BOOT,seed=income_shapes.SEED,
                fd_country_deletions=fd_deletions.omitted.nunique(),
                imputation_fits=len(mi),leave_one_country_out_fits=len(loo),
                additional_macro_estimates=len(new_macro),additional_macro_specifications=len(distribution_additional.ALTERNATIVES),
                complete_case_n=int(shapes.loc[shapes.cohort.eq("Pooled") & shapes.spec.eq("rcs"),"n"].max()),files={str(p.relative_to(CODES)):digest(p) for p in inputs})
    (root/"validation.json").write_text(json.dumps(record,indent=2),encoding="utf-8")

    lines=["# Study 1 robustness results","",
        "Estimates are reported with 95% intervals. Full output, including all income ranges, is in the linked files.",""]
    def report(title,table,link):
        lines.extend(["## "+title,"","| Comparison | N | Countries | Estimate [95% CI] |",
                      "|---|---:|---:|---:|"])
        for label,row in table:
            lines.append(f"| {label} | {int(row.n):,} | {int(row.countries)} | {row.estimate:.3f} [{row.lo:.3f}, {row.hi:.3f}] |")
        lines.extend(["",f"[Complete estimates]({link})",""])
    g=shapes.query("outcome=='zsm' and method=='average_adjacent' and band=='Lower minus upper gradient'")
    report("Income gradient in the lower band minus the upper band",
           [(row.cohort+" / "+row.spec,row) for row in g.itertuples() if row.cohort.startswith("Pooled")],"income_shapes/gradients.csv")
    lines.extend(["Category units are one reported bracket. Midrank units are ten within-survey percentiles. "
        "The alternative percentile scale compares P10–P50 with P50–P90. The supported-sample row retains "
        "country-waves covering both positions.",""])
    g=h.query("spec=='joint_sample_category' and (category=='Often' or category.str.startswith('Spent'))",engine="python")
    report("Hardship at fixed income categories on the joint sample",
           [(row.indicator+" / "+row.category,row) for row in g.itertuples()],"hardship/contrasts.csv")
    g=fd.query("condition=='High minus low FD' and band=='Income 1-5'")
    g=g[~g.spec.isin(["matched_harmonized","matched_wave6","omit_discordant_countries"])]
    report("Higher minus lower financial dissatisfaction in the lower income band",
           [(row.spec,row) for row in g.itertuples()],"financial_satisfaction/gradients.csv")
    lines.extend(["High and low FD are plus and minus one within-country standard deviation. "
                  "The output includes the paired difference between lower- and upper-band moderation.",""])
    a=additional.query("band=='Income 1-5'")
    selected=a[(a.spec.eq("free_income_categories") & a.method.eq("ols")) |
               (a.spec.isin(["matched_fd_only","joint_fd_life","flexible_fd"]) & a.method.eq("adjacent"))]
    report("Alternative income and FD specifications and joint life-appraisal model",
           [(row.spec+" / "+row.moderator+" / "+row.method,row) for row in selected.itertuples()],
           "financial_satisfaction/additional_checks.csv")
    lines.extend(["OLS here is the slope through all five adjusted category estimates within a band. "
                  "The flexible specification crosses the three income spline terms with three FD spline terms. "
                  "The joint model includes both appraisal measures, their quadratic terms and each measure's "
                  "income interactions. The FD-minus-life row compares the two moderation contrasts in the same fit.",""])
    g=macro.query("band=='Income 1-5'")
    report("Financial appraisal, national curves and household hardship",
           [(row.spec,row) for row in fd_checks.query("band=='Income 1-5'").itertuples()],
           "financial_satisfaction/country_household_checks.csv")
    lines.extend(["[All leave-one-country-out estimates](financial_satisfaction/country_deletions.csv)", ""])
    report("Country moderation per five Gini points in the lower income band",
           [(row.indicator+" / "+row.spec,row) for row in g.itertuples()],"distribution/meta_regressions.csv")
    lines.extend(["The six-test BH adjustment is calculated within each specification. "
                  "MI combines coefficient uncertainty within and across all 100 SWIID draws. "
                  "The draw-mean check isolates the effect of using the centre of the supplied draws. "
                  "The observed-endpoint check retains a country if its observed range covers both ends of that band.",
                  "", "[Country influence](distribution/influence_summary.csv) · "
                  "[Paired lower-minus-upper moderation](distribution/paired_band_tests.csv) · "
                  "[Full moderator screening families](moderator_families.csv) · "
                  "[Comparison figure](income_shapes/income_shapes.pdf)"])
    lines.extend(["", "## Additional distributional moderation checks", "",
        "Seven alternative specifications vary the national income curve, GDP control, country weighting, "
        "uncertainty estimate, exposure window, or control for market-income inequality. "
        "Matched-country benchmarks accompany the categorical and lagged fits.", "",
        "[Effects by income band and direct comparisons](distribution_additional/summary.md) · "
        "[All estimates and multiple-testing adjustments](distribution_additional/meta_regressions.csv)"])
    (root/"summary.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    if "--validate-only" not in sys.argv:
        for procedure in [income_shapes,hardship,financial_satisfaction,fd_additional,fd_country_household,
                          distribution,distribution_additional]:
            print("Running",procedure.__name__,flush=True)
            procedure.main()
    verify_and_summarize()

