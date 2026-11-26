"""Additional country-level sensitivity analyses for the WVS 6 income–ZSM gradients."""
from shared import CODES, RES, folder, match, np, pd, sample, wvs
import analyze_distribution as dist
from scipy import stats

INDICATORS = ("gini_disp", "abs_red")
PAIRED = "Lower minus upper"
BANDS = [*dist.BANDS, PAIRED]
ALTERNATIVES = {
    "separate_segments", "free_categories", "linear_gdp", "equal_country_hc3",
    "country_jackknife", "previous_three_years", "market_gini_adjusted",
}


def fit_first_stage(q, form):
    grid = np.arange(1., 11.)
    x = q.income.to_numpy()
    levels = np.unique(x)
    controls = q[wvs.study_controls()]
    controls = controls.loc[:, controls.max()-controls.min() > 1e-10].to_numpy()
    if form == "main":
        f = dist.country_model(q)
        return f["beta"][1:4], f["covariance"][1:4,1:4], wvs.spline(grid), levels
    if form == "free_categories":
        def basis(values):
            return (values[:,None] == levels[None,1:]).astype(float)
    elif form == "separate_segments":
        def basis(values):
            upper = values >= 6
            return np.c_[np.minimum(values-1, 4), upper, np.maximum(values-6, 0)]
    else:
        raise ValueError(form)
    # Use the same survey-weighted HC1 covariance as the main country fits.
    b = basis(x)
    design = np.column_stack((np.ones(len(q)), b, controls))
    w = q.weight.to_numpy()
    w = w / w.mean()
    xw = design * np.sqrt(w[:,None])
    inv = np.linalg.inv(xw.T @ xw)
    y = q.zsm.to_numpy()
    coef, _, rank, _ = np.linalg.lstsq(xw, y*np.sqrt(w), rcond=None)
    if rank != design.shape[1]:
        raise ValueError("Nonidentified national design: "+q.country.iloc[0]+" "+form)
    scores = design * (w*(y-design@coef))[:,None]
    cov = inv @ (scores.T@scores) @ inv * len(q)/(len(q)-rank)
    keep = slice(1,1+b.shape[1])
    return coef[keep], cov[keep,keep], basis(grid), levels


def country_data(out):
    original = pd.read_csv(RES/"Fairness/country_gradients.csv")
    ctx = original.loc[original.band.eq("Income 1-10") & original.gini_disp.notna()].set_index("country")
    q = sample(wvs.load_data(), [])
    rows = []
    for country, g in q[q.country.isin(ctx.index)].groupby("country"):
        info = ctx.loc[country]
        match(len(g), info.n, country)
        for form in ("main", "separate_segments", "free_categories"):
            coef, cov, grid_basis, observed = fit_first_stage(g,form)
            vectors = {}
            for band, positions in dist.BANDS.items():
                if form == "free_categories" and not np.isin(positions,observed).all():
                    continue
                z = positions-positions.mean()
                vectors[band] = z @ grid_basis[positions.astype(int)-1] / (z@z)
            if "Income 1-5" in vectors and "Income 6-10" in vectors:
                vectors[PAIRED] = vectors["Income 1-5"]-vectors["Income 6-10"]
            for band,v in vectors.items():
                estimate = float(v@coef)
                variance = float(v@cov@v)
                if form=="main" and band!=PAIRED:
                    ref = original[(original.country==country)&(original.band==band)].iloc[0]
                    match([estimate,variance],[ref.estimate,ref.variance],country+" "+band)
                rows.append(dict(country=country, n=len(g), year=int(info.year), form=form, band=band,
                            estimate=estimate, variance=variance, categories=len(observed),
                            gini_disp=info.gini_disp, abs_red=info.abs_red,
                            gini_mkt=info.gini_mkt, log_gdp=info.log_gdp))
    estimates=pd.DataFrame(rows)
    estimates.to_csv(out/"country_estimates.csv", index=False)
    return estimates


def match_swiid_years(out, country):
    data_path=next((CODES/"datasets/SWIID").rglob("swiid9_92_summary.csv"))
    data=pd.read_csv(data_path).set_index(["country","year"],verify_integrity=True)
    keys=pd.read_csv(RES/"Data/wvs6_external_coverage.csv").set_index("iso3",verify_integrity=True)
    rows=[]
    for row in country.itertuples():
        name=keys.loc[row.country,"swiid_name"]
        for var in INDICATORS:
            if pd.isna(getattr(row,var)):
                continue
            match(data.loc[(name,row.year),var],getattr(row,var),row.country+" "+var)
            years=np.arange(row.year-3,row.year)
            past=data[var].reindex(pd.MultiIndex.from_product([[name],years])).to_numpy()
            rows.append(dict(country=row.country,swiid_name=name,indicator=var,year=row.year,
                        current=getattr(row,var),year_minus_3=past[0],year_minus_2=past[1],
                        year_minus_1=past[2],complete_three=bool(np.isfinite(past).all()),
                        previous_mean=np.mean(past)))
    matched=pd.DataFrame(rows)
    matched.to_csv(out/"swiid_exposure.csv",index=False)
    return matched


def meta_estimate(q, var, spec):
    linear = spec=="linear_gdp"
    x, _ = dist.country_design(q,var,gdp_degree=1 if linear else 2)
    if spec=="market_gini_adjusted":
        x=np.c_[x,(q.gini_mkt-q.gini_mkt.mean())/5]
    k,p=x.shape
    y=q.estimate.to_numpy()
    v=q.variance.to_numpy()
    df=k-p
    tau=np.nan
    if spec=="equal_country_hc3":
        inv=np.linalg.inv(x.T@x)
        beta=inv@(x.T@y)
        h=np.sum((x@inv)*x,axis=1)
        scores=x*((y-x@beta)/(1-h))[:,None]
        cov=inv@scores.T@scores@inv
        se=float(cov[1,1]**.5)
    else:
        f=dist.reml(y,x,v)
        beta=f["beta"]
        tau=f["tau2"]
        se=f["covariance"][1,1]**.5
        if spec=="country_jackknife":
            deleted=[]
            for i in range(k):
                use=np.arange(k)!=i
                # Re-centering macro covariates changes only nuisance parameterization.
                deleted.append(dist.reml(y[use],x[use],v[use])["beta"][1])
            se=float(np.sqrt((k-1)/k*np.sum((deleted-np.mean(deleted))**2)))
    coef=float(beta[1])
    crit=stats.t.ppf(.975,df)
    other=np.delete(x,1,axis=1)
    residual=x[:,1]-other@np.linalg.lstsq(other,x[:,1],rcond=None)[0]
    return dict(estimate=coef,se=se,lo=coef-crit*se,hi=coef+crit*se,
                p=float(2*stats.t.sf(abs(coef/se),df)),df=df,tau2=tau,countries=k,
                n=int(q.n.sum()),exposure_vif=float(np.sum((x[:,1]-x[:,1].mean())**2)/(residual@residual)))


def main():
    out=folder("distribution_additional")
    national=country_data(out)
    current=national.loc[national.form.eq("main") & national.band.eq("Income 1-10")]
    past=match_swiid_years(out,current)
    original=pd.read_csv(RES/"Fairness/country_meta_regressions.csv")
    paired=pd.read_csv(RES/"Moderators/between_band_moderation.csv")
    rows, sample_log = [], []
    for var in INDICATORS:
        for band in BANDS:
            all_forms=national[national.band.eq(band)].dropna(subset=[var,"log_gdp"])
            base=all_forms[all_forms.form.eq("main")].copy()
            cats=all_forms[all_forms.form.eq("free_categories")]
            lag=base.merge(past[past.indicator.eq(var)][["country","previous_mean"]].dropna(),
                           on="country",validate="one_to_one")
            assert base.gini_mkt.notna().all()
            models={"main":base, "linear_gdp":base, "equal_country_hc3":base, "country_jackknife":base,
                    "separate_segments":all_forms[all_forms.form.eq("separate_segments")],
                    "free_categories":cats, "category_sample_main":base[base.country.isin(cats.country)],
                    "previous_three_years":lag.assign(**{var:lag.previous_mean}),
                    "lag_sample_main":lag,"market_gini_adjusted":base}
            for spec, q in models.items():
                q=q.sort_values("country")
                res=meta_estimate(q,var,spec)
                if spec=="main" and band!=PAIRED:
                    ref=original.query("variable==@var and band==@band").iloc[0]
                    match([res[key] for key in ("estimate","se","lo","hi","p")],
                          ref[["estimate","se","lo","hi","p"]].to_numpy(float),var+" "+band)
                if spec=="main" and band==PAIRED:
                    ref=paired[paired.variable.eq(var)].iloc[0]
                    match(res["p"],ref.p,var+" paired-band p")
                rows.append(dict(spec=spec,indicator=var,band=band,**res))
                sample_log.append(dict(spec=spec,indicator=var,band=band,countries=len(q),
                                   omitted_from_main=",".join(sorted(set(base.country)-set(q.country)))))
    table=pd.DataFrame(rows)
    table["test_family"]=np.where(table.band.eq(PAIRED),"paired two","six slopes")
    table["q_within_spec"]=table.groupby(["spec","test_family"]).p.transform(wvs.bh)
    table["q_across_alternatives"]=np.nan
    use=table.spec.isin(ALTERNATIVES)
    table.loc[use,"q_across_alternatives"]=table[use].groupby("test_family").p.transform(wvs.bh)
    verify(table)
    table.to_csv(out/"meta_regressions.csv", index=False)
    pd.DataFrame(sample_log).to_csv(out/"sample_changes.csv",index=False)
    report(table,out)


def verify(table):
    if set(table.spec)!=ALTERNATIVES|{"main","category_sample_main","lag_sample_main"}:
        raise ValueError("Incomplete set of specifications.")
    assert len(table)==80 and not table.duplicated(["spec","indicator","band"]).any()
    for _,part in table.groupby("spec"):
        assert set(part.band)==set(BANDS) and set(part.indicator)==set(INDICATORS) and len(part)==8
    assert np.isfinite(table[["estimate","se","lo","hi","p","q_within_spec","exposure_vif"]]).all().all()
    assert (table.lo<table.estimate).all() and (table.estimate<table.hi).all()
    assert (table.countries >= table.df+3).all()
    assert (table.q_across_alternatives.notna()==table.spec.isin(ALTERNATIVES)).all()


def report(t,out):
    labels={"main":"Main specification","separate_segments":"Separate linear segments",
            "free_categories":"Free income categories","category_sample_main":"Main spline on category-supported countries",
            "linear_gdp":"Linear log GDP","equal_country_hc3":"Equal country weights, HC3",
            "country_jackknife":"Country jackknife interval","previous_three_years":"Previous three-year mean",
            "lag_sample_main":"Current indicator on countries with three prior years",
            "market_gini_adjusted":"Adjusted for market-income Gini"}
    lines=["# Additional checks of distributional moderation","",
           "Each cell gives the change in the income–ZSM gradient per five Gini points, with its two-sided 95% interval and country count. "
           "The paired test compares moderation of the two ranges directly, retaining first-stage covariance.",""]
    alternatives = t[t.spec.isin(ALTERNATIVES)]
    lines.extend(["## Consistency across the seven alternatives", "",
                  "| Indicator | Income range | Coefficient range | 95% intervals excluding zero | BH q < .05 within specification |",
                  "|---|---|---:|---:|---:|"])
    for var, name in zip(INDICATORS, ("Disposable Gini", "Absolute redistribution")):
        for band in BANDS:
            check = alternatives[(alternatives.indicator == var) & (alternatives.band == band)]
            intervals = int(((check.lo > 0) | (check.hi < 0)).sum())
            adjusted = int((check.q_within_spec < .05).sum())
            lines.append(f"| {name} | {band} | {check.estimate.min():+.4f} to {check.estimate.max():+.4f} "
                         f"| {intervals}/{len(check)} | {adjusted}/{len(check)} |")
    lines += ["", "The jackknife changes uncertainty while retaining the main coefficient. Country sets overlap across all comparisons. "
              "The market-Gini adjustment conditions on pre-fiscal dispersion; the two conditional indicators share an accounting identity.", ""]
    for band in BANDS:
        lines += ["## "+band,"","| Specification | Disposable Gini | Absolute redistribution |",
                  "|---|---|---|"]
        for spec,title in labels.items():
            cells=[]
            for var in INDICATORS:
                row=t.query("band==@band and spec==@spec and indicator==@var").iloc[0]
                cells.append(f"{row.estimate:+.4f} [{row.lo:+.4f}, {row.hi:+.4f}], K={row.countries}")
            lines.append("| "+" | ".join([title,*cells])+" |")
        lines.append("")
    lines+=["[Full estimates, country counts, VIFs and BH-adjusted values](meta_regressions.csv) · "
            "[Country exclusions by specification](sample_changes.csv) · [SWIID year matches](swiid_exposure.csv).","",
            "The seven alternative specifications use overlapping countries. Agreement across specifications describes sensitivity to modeling choices. "
            "The supplementary 42-test BH adjustment pools the six range-specific coefficients across all seven alternatives; the 14 paired-band tests form a second family. "
            "Sample-matched main fits are displayed to distinguish a change of measure from a change of country composition."]
    (out/"summary.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()

