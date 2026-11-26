"""Country-gradient robustness with REML, observed support, influence, and SWIID draws."""
from shared import *
import analyze_distribution as dist
from scipy import stats

INDICATORS = ("gini_disp","abs_red")
BANDS = dist.BANDS


def country_slopes(out):
    d = wvs.add_design(wvs.load_data())
    q = sample(d, [])
    grid = np.arange(1,11)
    counts = q.pivot_table(index="country",columns="income",values="weight",aggfunc="sum",
                           fill_value=0).reindex(columns=grid,fill_value=0)
    shares = counts.div(counts.sum(axis=1),axis=0).mean()
    shares.to_csv(out/"income_reference_mass.csv",header=["reference_mass"])
    ref = pd.read_csv(RES/"Fairness/country_gradients.csv")
    rows=[]
    for country,g in q[q.country.isin(ref.country)].groupby("country"):
        fit=dist.country_model(g)
        for band, positions in BANDS.items():
            v=fit["beta"][1:4]
            cov=fit["covariance"][1:4,1:4]
            record=ref.loc[ref.country.eq(country) & ref.band.eq(band)].iloc[0].to_dict()
            match(len(g),record["n"],country)
            for spec, weights in [("uniform",np.ones(len(positions))),
                                  ("reference_mass",shares.loc[positions].to_numpy())]:
                ctr=positions-np.average(positions,weights=weights)
                vector=(weights*ctr) @ wvs.spline(positions)/np.dot(weights,ctr**2)
                est=float(vector@v)
                var=float(vector@cov@vector)
                if spec=="uniform":
                    match([est,var],[record["estimate"],record["variance"]],country)
                rows.append(dict(**{**record,"estimate":est,"variance":var,"se":var**.5},
                    gradient=spec,observed_min=int(g.income.min()),observed_max=int(g.income.max()),
                    endpoints_supported=bool(g.income.min()<=positions.min() and g.income.max()>=positions.max())))
    data=pd.DataFrame(rows)
    data.to_csv(out/"country_gradients.csv",index=False)
    return data


def load_draws(out):
    loc=next((CODES/"datasets/SWIID").rglob("swiid9_92.dta"))
    summary=pd.read_csv(loc.with_name("swiid9_92_summary.csv"))
    keys=pd.read_csv(RES/"Data/wvs6_external_coverage.csv")[["iso3","swiid_name","year"]]
    keys=keys.rename(columns={"iso3":"country"})
    cols=["_"+str(i)+"_"+v for v in INDICATORS for i in range(1,101)]
    sw=pd.read_stata(loc,columns=["country","year"]+cols,convert_categoricals=False)
    merged=keys.merge(sw.rename(columns={"country":"swiid_name"}),on=["swiid_name","year"],
                      how="left",validate="one_to_one")
    merged=merged.merge(summary[["country","year",*INDICATORS]].rename(columns={"country":"swiid_name"}),
                        on=["swiid_name","year"],how="left",validate="one_to_one")
    return merged.set_index("country")


def meta(q, variable):
    x,_=dist.country_design(q,variable)
    fit=dist.reml(q.estimate,x,q.variance)
    val,se=float(fit["beta"][1]),float(fit["covariance"][1,1]**.5)
    crit=stats.t.ppf(.975,fit["df"])
    return dict(estimate=val,se=se,lo=val-crit*se,hi=val+crit*se,p=2*stats.t.sf(abs(val/se),fit["df"]),
                df=fit["df"],tau2=fit["tau2"],countries=len(q),n=int(q.n.sum()))


def pool_draws(values, k):
    """Rubin total variance and Barnard-Rubin finite-complete-sample degrees of freedom."""
    vals=pd.DataFrame(values)
    mean=vals.estimate.mean()
    within=(vals.se**2).mean()
    between=vals.estimate.var(ddof=1)
    m=len(vals)
    total=within+(1+1/m)*between
    lam=(1+1/m)*between/total
    df_obs=(k-4)*(k-3)/(k-1)*(1-lam)
    df=1/(lam**2/(m-1)+1/df_obs)
    se=total**.5
    crit=stats.t.ppf(.975,df)
    return dict(estimate=mean,se=se,lo=mean-crit*se,hi=mean+crit*se,p=2*stats.t.sf(abs(mean/se),df),
                df=df,countries=k,n=int(vals.n.iloc[0]),within_variance=within,between_variance=between)


def main():
    out=folder("distribution")
    gradients=country_slopes(out)
    draws=load_draws(out)
    official=pd.read_csv(RES/"Fairness/country_meta_regressions.csv")
    common=set(gradients.dropna(subset=["gini_disp","abs_red","log_gdp"]).country)
    assert len(common)==33
    domains=pd.read_csv(RES/"Fairness/country_control_coverage.csv")
    fully_measured=set(domains.loc[domains.unavailable_domain_count.eq(0),"country"])
    results, influence, imputations, audit=[],[],[],[]
    for var in INDICATORS:
        for band in BANDS:
            key=dict(indicator=var,band=band)
            use=gradients.loc[gradients.band.eq(band)].dropna(subset=[var,"log_gdp"])
            q=use.loc[use.gradient.eq("uniform")].copy()
            for spec,group in [("main",q),("common_33",q[q.country.isin(common)]),
                               ("observed_endpoints",q[q.endpoints_supported]),
                               ("all_control_domains",q[q.country.isin(fully_measured)]),
                               ("reference_income_mass",use[use.gradient.eq("reference_mass")])]:
                fit=meta(group,var)
                if spec=="main":
                    baseline=fit
                    ref=official.query("variable==@var and band==@band").iloc[0]
                    match([fit[k] for k in ("estimate","lo","hi","p")],ref[["estimate","lo","hi","p"]].to_numpy(float),str(key))
                results.append(dict(**key,spec=spec,**fit))
            for c in q.country:
                fit=meta(q.loc[q.country.ne(c)],var)
                influence.append(dict(**key,omitted=c,shift=fit["estimate"]-baseline["estimate"],**fit))
            cols=[f"_{i}_{var}" for i in range(1,101)]
            block=draws.loc[q.country,cols].to_numpy(float)
            assert np.isfinite(block).all()
            match(draws.loc[q.country,var].to_numpy(),q[var].to_numpy(),var)
            match(draws.loc[q.country,"year"].to_numpy(),q.year.to_numpy(),var+" years")
            if band=="Income 1-10":
                for i,(_,row) in enumerate(q.iterrows()):
                    audit.append(dict(indicator=var,country=row.country,year=row.year,summary=row[var],
                                draw_mean=block[i].mean(),draw_sd=block[i].std(ddof=1)))
            q[var]=block.mean(axis=1)
            results.append(dict(**key,spec="mean_of_100_draws",**meta(q,var)))
            values=[]
            for i in range(100):
                q[var]=block[:,i]
                fit=meta(q,var)
                values.append(fit)
                imputations.append(dict(**key,draw=i+1,**fit))
            results.append(dict(**key,spec="SWIID_multiple_imputation",**pool_draws(values,len(q))))
    summary=pd.DataFrame(results)
    summary["q_six"]=summary.groupby("spec").p.transform(wvs.bh)
    summary.to_csv(out/"meta_regressions.csv",index=False)
    loo=pd.DataFrame(influence)
    loo.to_csv(out/"leave_one_country_out.csv",index=False)
    grouped=loo.groupby(["indicator","band"])
    limits=grouped.estimate.agg(["min","max"])
    extreme=loo.loc[grouped["shift"].apply(lambda x:x.abs().idxmax())].set_index(["indicator","band"])
    limits.join(extreme[["omitted","shift","lo","hi"]]).to_csv(out/"influence_summary.csv")
    pd.DataFrame(imputations).to_csv(out/"swiid_draw_fits.csv",index=False)
    pd.DataFrame(audit).to_csv(out/"swiid_match_audit.csv",index=False)
    paired=pd.read_csv(RES/"Moderators/between_band_moderation.csv")
    paired[paired.variable.isin(INDICATORS)].to_csv(out/"paired_band_tests.csv",index=False)
    broad=pd.read_csv(RES/"Moderators/country_moderator_summary.csv")
    assert len(broad)==168 and broad.variable.nunique()==56
    screens=pd.read_csv(RES/"Moderators/moderator_contrasts.csv")
    screen_rows=[]
    for family,g in screens.groupby("family"):
        match(wvs.bh(g.p),g.q_fdr,family+" screening correction")
        screen_rows.append(dict(family=family,indicators=g.variable.nunique(),comparisons=len(g),
                                nominal_05=(g.p<.05).sum(),BH_05=(g.q_fdr<.05).sum()))
    pd.DataFrame(screen_rows).to_csv(out.parent/"moderator_families.csv",index=False)


if __name__=="__main__":
    main()

