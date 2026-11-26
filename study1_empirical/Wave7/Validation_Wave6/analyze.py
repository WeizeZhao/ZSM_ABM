"""Validate the available WVS7 proxy against the WVS6 economic ZSM item."""

# %% Parameters
from pathlib import Path
import os
import sys

PAPER_ROOT = Path(os.environ.get("ZSM_PAPER_ROOT", r"D:\zerosumABM_paper"))
MIN_COUNTRY_N = 100
MIN_INCOME_CATEGORIES = 8

for name in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[name] = "1"
sys.dont_write_bytecode = True
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import json
import hashlib
import numpy as np
import pandas as pd
from scipy import stats, optimize

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "Results"
KNOTS = (1., 4., 6., 8.)
RB = ["income_linear", "income_rcs1", "income_rcs2"]
DOMAINS = {"age": ["age_c", "age2"], "sex": ["female"],
           "education": ["edu_mid", "edu_high"], "ideology": ["ideology_c"],
           "marital": [f"marital_{j}" for j in range(2, 7)],
           "employment": [f"employment_{j}" for j in range(2, 9)]}
CONTROLS = [term for terms in DOMAINS.values() for term in terms]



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

def reml(y, x, variance):
    y = np.asarray(y, float)
    x = np.asarray(x, float)
    variance = np.asarray(variance, float)
    k, p = x.shape
    df = k - p
    if df < 2 or not np.isfinite(y).all() or (not np.isfinite(x).all()):
        raise ValueError("Invalid meta-regression design.")
    if not np.isfinite(variance).all() or np.any(variance <= 0):
        raise ValueError("Country sampling variances must be positive and finite.")
    if np.linalg.matrix_rank(x) != p:
        raise ValueError("Rank-deficient meta-regression.")

    def solve(tau2):
        w = 1 / (variance + tau2)
        info = x.T * w @ x
        inv = np.linalg.inv(info)
        beta = inv @ (x.T * w @ y)
        residual = y - x @ beta
        sign, logdet = np.linalg.slogdet(info)
        if sign <= 0:
            raise ValueError("Nonpositive meta-regression information.")
        objective = 0.5 * (np.log(variance + tau2).sum() + logdet + np.dot(w, residual**2))
        return (objective, beta, inv, w, residual)

    upper = max(1.0, np.var(y) * 20.0)
    optimum = optimize.minimize_scalar(
        lambda t: solve(t)[0], bounds=(0.0, upper), method="bounded", options={"xatol": 1e-12}
    )
    if not optimum.success:
        raise ValueError("REML optimization failed.")
    tau2 = float(optimum.x) if optimum.fun < solve(0.0)[0] else 0.0
    if tau2 > 0.99 * upper:
        raise ValueError("REML heterogeneity optimum is at the search boundary.")
    objective, beta, inverse, w, residual = solve(tau2)
    qe = float(np.dot(w, residual**2))
    scale = max(1.0, qe / df)
    return dict(
        beta=beta,
        covariance=inverse * scale,
        weights=w,
        df=df,
        tau2=tau2,
        kh_scale=scale,
        qe=qe,
        rmse=float(np.sqrt(np.mean(residual**2))),
        restricted_loglik=-objective,
    )

def write_json(value, path):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False,
                               default=lambda x: x.item() if isinstance(x, np.generic) else x.tolist()),
                    encoding="utf-8")


def prepare():
    source=PAPER_ROOT/"codes/datasets/WVSdataset/wave6/F00011887-WV6_Data_csv_v20201117/WV6_Data_csv_v20201117.csv"
    cache=PAPER_ROOT/"codes/study1_empirical/Results/Data/prepared_data.csv.gz"
    d=pd.read_csv(cache,float_precision="round_trip",low_memory=False)
    raw=pd.read_csv(source,sep=";",decimal=",",usecols=["B_COUNTRY_ALPHA","V3","V46","V101","V239","V245","V258"],low_memory=False)
    raw["country"]=raw.B_COUNTRY_ALPHA
    raw["record"]=raw.groupby("country").cumcount()
    raw=raw.rename(columns={"V3":"criterion_source_id","V101":"criterion_source_zsm",
                            "V239":"criterion_source_income","V258":"criterion_source_weight"})
    d=d.merge(raw.drop(columns="B_COUNTRY_ALPHA"),on=["country","record"],how="left",validate="one_to_one",indicator=True)
    assert d._merge.eq("both").all() and len(d)==len(raw)
    checks={"id":d.criterion_source_id,
            "income":d.criterion_source_income.where(d.criterion_source_income.between(1,10)),
            "zsm":11-d.criterion_source_zsm.where(d.criterion_source_zsm.between(1,10)),
            "weight":d.criterion_source_weight.where(d.criterion_source_weight.gt(0))}
    for term,values in checks.items():
        if not np.allclose(d[term],values,equal_nan=True,rtol=1e-10,atol=1e-10):
            raise AssertionError(f"Wave6 record linkage failed: {term}")
    d["priority"]=3-d.V46.where(d.V46.between(1,3))
    d["foreign_born"]=d.V245.where(d.V245.between(1,2))-1
    d["ideology_c"]=d.ideology-5.5
    for variable,maximum in [("marital",6),("employment",8)]:
        for j in range(2,maximum+1):
            d[f"{variable}_{j}"]=d[variable].eq(j).astype(float).where(d[variable].notna())
    for j,term in enumerate(RB):d[term]=spline(d.income)[:,j]
    availability=d.groupby("country").agg(raw_n=("priority","size"),priority_n=("priority","count"),
                                            zsm_n=("zsm","count"),foreign_born_n=("foreign_born","count"))
    availability.to_csv(RESULTS/"variable_coverage.csv")
    write_json(dict(source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                    cache=str(cache),cache_sha256=hashlib.sha256(cache.read_bytes()).hexdigest(),
                    raw_n=len(d),raw_countries=int(d.country.nunique()),record_alignment="Verified IDs, income, ZSM and weights",
                    Q34=dict(wave6="V46",coding="3-V46: disagree=0, neither=1, agree=2"),
                    Q128=dict(wave6=None,status="No matching standard Wave6 item; direct criterion validation unavailable"),
                    zsm="11-V101, range1-10; higher=stronger economic zero-sum belief",
                    weight="Positive original V258; no imputation"),RESULTS/"provenance.json")
    return d


def select(data):
    pieces,audits=[],[]
    for country,raw in data.groupby("country",sort=True):
        missing,omitted=[],[]
        for domain,terms in DOMAINS.items():
            if raw[terms].isna().all().all():missing.append(domain);omitted+=terms
        required=["priority","zsm","income","weight"]+[term for term in CONTROLS if term not in omitted]
        q=raw.dropna(subset=required).copy();q=q.loc[q.weight.gt(0)]
        eligible=len(missing)<=2 and len(q)>=MIN_COUNTRY_N and q.income.nunique()>=MIN_INCOME_CATEGORIES and q.priority.nunique()>1
        audits.append(dict(country=country,raw_n=len(raw),complete_n=len(q),retained_n=len(q) if eligible else 0,
                           omitted_domains=";".join(missing),income_categories=q.income.nunique(),eligible=eligible))
        if eligible:
            q.loc[:,omitted]=0.
            pieces.append(q)
    pd.DataFrame(audits).to_csv(RESULTS/"sample_coverage.csv",index=False)
    return pd.concat(pieces,ignore_index=True)


def weighted_correlation(q,x="priority",y="zsm"):
    w=q.weight.to_numpy(float)
    a=q[x].to_numpy(float,copy=True);b=q[y].to_numpy(float,copy=True)
    a-=np.average(a,weights=w);b-=np.average(b,weights=w)
    return float(np.dot(w*a,b)/np.sqrt(np.dot(w,a*a)*np.dot(w,b*b)))


def within_correlation(q):
    q=q.copy()
    for term in ["priority","zsm"]:
        for country,group in q.groupby("country"):
            q.loc[group.index,term]=group[term]-np.average(group[term],weights=group.weight)
    return weighted_correlation(q)


def fit_models(q,label,extra=()):
    results,coefficients=[],[]
    previous=None
    for name,terms in [("Country FE",["priority"]),
                        ("Country FE + income RCS",["priority",*RB]),
                        ("Country FE + income RCS + individual controls",["priority",*RB,*CONTROLS,*extra])]:
        f=fit(q,terms,equal=False)
        base=fit(q,[term for term in terms if term!="priority"],equal=False) if len(terms)>1 else None
        row=dict(sample=label,model=name,n=f["n"],countries=f["g"],
                 **estimate(f,{"priority":1}),r2=f["r2"],within_r2=f["within_r2"])
        if base is not None:
            xfit=fit(q,[term for term in terms if term!="priority"],equal=False,outcome="priority")
            rx=xfit["e"];ry=base["e"];w=f["w"]
            partial=float(np.dot(w*rx,ry)/np.sqrt(np.dot(w,rx*rx)*np.dot(w,ry*ry)))
            independent=float(np.dot(w*rx,ry)/np.dot(w,rx*rx))
            if abs(independent-row["estimate"])>1e-9:
                raise AssertionError("Independent FWL coefficient check failed.")
            row.update(partial_r=partial,partial_r2=partial**2,
                       incremental_within_r2=f["within_r2"]-base["within_r2"],fwl_error=abs(independent-row["estimate"]))
        results.append(row)
        for j,term in enumerate(f["terms"]):
            vector=np.zeros(len(f["terms"]));vector[j]=1.
            coefficients.append(dict(sample=label,model=name,term=term,**estimate(f,vector)))
        previous=f
    return results,coefficients,previous


def categorical_model(q):
    q=q.copy()
    q["priority_neutral"]=q.priority.eq(1).astype(float)
    q["priority_agree"]=q.priority.eq(2).astype(float)
    f=fit(q,["priority_neutral","priority_agree",*RB,*CONTROLS],equal=False)
    rows=[]
    for term,label in [("priority_neutral","Neither minus disagree"),("priority_agree","Agree minus disagree")]:
        rows.append(dict(comparison=label,n=f["n"],countries=f["g"],**estimate(f,{term:1})))
    rows.append(dict(comparison="Agree minus neither",n=f["n"],countries=f["g"],
                     **estimate(f,{"priority_agree":1,"priority_neutral":-1})))
    pd.DataFrame(rows).to_csv(RESULTS/"categorical_contrasts.csv",index=False)
    write_json(joint(f,["priority_neutral","priority_agree"]),RESULTS/"categorical_joint_test.json")
    return rows


def country_models(data):
    rows=[]
    for country,q in data.groupby("country",sort=True):
        x=np.c_[np.ones(len(q)),q.priority.to_numpy(float),spline(q.income)]
        terms=["Intercept","priority",*RB]
        rank=np.linalg.matrix_rank(x/np.sqrt(np.mean(x*x,axis=0)))
        for term in CONTROLS:
            values=q[term].to_numpy(float)
            if np.ptp(values)<1e-10:continue
            trial=np.c_[x,values]
            new_rank=np.linalg.matrix_rank(trial/np.sqrt(np.mean(trial*trial,axis=0)))
            if new_rank>rank:x,rank=trial,new_rank;terms.append(term)
        w=q.weight.to_numpy(float).copy();w/=w.mean()
        y=q.zsm.to_numpy(float)
        scale=np.sqrt(np.average(x*x,weights=w,axis=0));xs=x/scale
        bread=np.linalg.inv(xs.T*w@xs)
        beta_scaled=bread@(xs.T*w@y);residual=y-xs@beta_scaled
        scores=xs*(w*residual)[:,None]
        covariance=bread@scores.T@scores@bread*len(q)/(len(q)-len(terms))
        covariance=covariance/scale[:,None]/scale[None,:]
        beta=beta_scaled/scale;se=np.sqrt(covariance[1,1]);df=len(q)-len(terms)
        critical=stats.t.ppf(.975,df)
        rows.append(dict(country=country,n=len(q),estimate=beta[1],se=se,variance=se*se,
                         lo=beta[1]-critical*se,hi=beta[1]+critical*se,p=2*stats.t.sf(abs(beta[1]/se),df),
                         weighted_raw_r=weighted_correlation(q)))
    a=pd.DataFrame(rows)
    a.to_csv(RESULTS/"country_associations.csv",index=False)
    f=reml(a.estimate,np.ones((len(a),1)),a.variance)
    se=np.sqrt(f["covariance"][0,0]);critical=stats.t.ppf(.975,f["df"])
    summary=dict(countries=len(a),n=int(a.n.sum()),estimate=float(f["beta"][0]),se=float(se),
                 lo=float(f["beta"][0]-critical*se),hi=float(f["beta"][0]+critical*se),
                 p=float(2*stats.t.sf(abs(f["beta"][0]/se),f["df"])),tau2=f["tau2"],
                 positive_countries=int(a.estimate.gt(0).sum()),negative_countries=int(a.estimate.lt(0).sum()))
    write_json(summary,RESULTS/"country_reml_summary.json")
    return summary


def main():
    RESULTS.mkdir(parents=True,exist_ok=True)
    data=prepare()
    pairs=data.dropna(subset=["priority","zsm","weight"]).copy()
    pairs=pairs.loc[pairs.weight.gt(0)]
    q=select(data)
    rows,coefs,f=fit_models(q,"Common complete sample")
    immigrant=q.dropna(subset=["foreign_born"]).copy()
    immigrant=immigrant.groupby("country",group_keys=False).filter(
        lambda g:len(g)>=MIN_COUNTRY_N and g.income.nunique()>=MIN_INCOME_CATEGORIES)
    sensitivity,scoefs,_=fit_models(immigrant,"Immigrant-status complete sample",["foreign_born"])
    pd.DataFrame(rows+sensitivity).to_csv(RESULTS/"regression_results.csv",index=False)
    pd.DataFrame(coefs+scoefs).to_csv(RESULTS/"regression_coefficients.csv",index=False)
    category_rows=categorical_model(q)
    summary=country_models(q)
    correlations=dict(all_valid_pair_n=len(pairs),all_valid_pair_countries=int(pairs.country.nunique()),
                      all_valid_pair_weighted_r=weighted_correlation(pairs),
                      model_sample_n=len(q),model_sample_countries=int(q.country.nunique()),
                      model_sample_weighted_r=weighted_correlation(q),within_country_weighted_r=within_correlation(q))
    write_json(correlations,RESULTS/"correlations.json")
    grouped=[]
    for priority,g in q.groupby("priority"):
        grouped.append(dict(priority=int(priority),label={0:"Disagree",1:"Neither",2:"Agree"}[priority],
                            n=len(g),weighted_mean_zsm=float(np.average(g.zsm,weights=g.weight))))
    pd.DataFrame(grouped).to_csv(RESULTS/"descriptive_group_means.csv",index=False)
    write_json(dict(status="VERIFIED",wvs6_record_alignment=True,available_proxy="Q34 -> V46",
                    unavailable_proxy="Q128 has no corresponding standard Wave6 item",
                    largest_fwl_error=max(row.get("fwl_error",0) for row in rows+sensitivity),
                    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),RESULTS/"validation.json")
    lines=["# Wave6 criterion association for the Wave7 proxy", "",
           "Q34 maps directly to V46. Q128 has no standard Wave6 counterpart and cannot be "
           "directly validated here. No different question is substituted for it.", "",
           "Both variables are coded so higher values indicate stronger native-worker priority "
           "or economic zero-sum belief. V46 is coded 3 minus its original response (0-2); "
           "ZSM is 11-V101 (1-10). A coefficient is ZSM scale points per priority step.", "",
           "## Descriptive correlations", "", "```json",json.dumps(correlations,indent=2),"```", "",
           "## Survey-weighted country-fixed-effects regressions", "",
           "All three common-sample models use exactly the same respondents. The immigrant-status "
           "sensitivity models use a smaller explicitly reported common sample. Individual controls "
           "are age/age squared, sex, education, marital/employment status and political self-placement. "
           "Income uses RCS knots [1,4,6,8]. Inference is CR1 country-clustered with t(K-1).", "",
           "| Sample | Model | N | K | Coefficient | 95% CI | p | Partial r | Partial R2 |",
           "|---|---|---:|---:|---:|---|---:|---:|---:|"]
    for r in rows+sensitivity:
        lines.append(f"| {r['sample']} | {r['model']} | {r['n']:,} | {r['countries']} | {r['estimate']:.5f} | "
                     f"[{r['lo']:.5f}, {r['hi']:.5f}] | {r['p']:.4g} | {r.get('partial_r',np.nan):.4f} | "
                     f"{r.get('partial_r2',np.nan):.5f} |")
    lines += ["", "## Categorical association without an ordinal linearity assumption", "",
              "The reference is disagreement with native-worker priority. Income RCS, all common "
              "individual controls, survey weights and country fixed intercepts are retained.", "",
              "| Comparison | ZSM difference | 95% CI | p |", "|---|---:|---|---:|"]
    for r in category_rows:
        lines.append(f"| {r['comparison']} | {r['estimate']:.5f} | [{r['lo']:.5f}, {r['hi']:.5f}] | {r['p']:.4g} |")
    lines += ["", "## Country-specific controlled association, REML summary", "", "```json",json.dumps(summary,indent=2),"```", "",
              "A positive association is evidence of convergence, not interchangeability of the measures. "
              "The explained residual variance and categorical contrasts help assess its magnitude. "
              "Raw pooled correlations mix within- and between-country differences; the adjusted models "
              "remove country intercepts and the specified individual covariates.", ""]
    (RESULTS/"analysis_summary.md").write_text("\n".join(lines),encoding="utf-8")
    print(json.dumps(correlations,indent=2),flush=True)
    print(pd.DataFrame(rows+sensitivity).to_string(index=False),flush=True)
    print('Country REML:',json.dumps(summary),flush=True)


if __name__=="__main__":
    main()
