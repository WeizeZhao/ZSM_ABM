"""WVS7 income gradients and distributional moderation of related beliefs."""

# %% Parameters
from pathlib import Path
import os
import sys

PAPER_ROOT = Path(os.environ.get("ZSM_PAPER_ROOT", r"D:\zerosumABM_paper"))
MIN_COUNTRY_N = 100
MIN_INCOME_CATEGORIES = 8
MIN_BINARY_CELL = 10
MAX_MIGRANT_STOCK_LAG = 4
RUN_POOLED_MODELS = True
RUN_LEAVE_ONE_COUNTRY_OUT = True

for key in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[key] = "1"
sys.dont_write_bytecode = True
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import hashlib
import json
import numpy as np
import pandas as pd
from scipy import stats, optimize

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "Results"
DATA = RESULTS / "Data"
SOURCE = PAPER_ROOT / "codes/datasets/WVSdataset/wave7/WVS_Cross-National_Wave_7_csv_v6_0.csv"
KNOTS = (1., 4., 6., 8.)
RB = ["income_linear", "income_rcs1", "income_rcs2"]
BANDS = {"Income 1-10": np.arange(1., 11.), "Income 1-5": np.arange(1., 6.),
         "Income 6-10": np.arange(6., 11.)}
MODERATORS = {"gini_disp": "Disposable-income Gini", "abs_red": "Absolute redistribution"}
CONTROL_DOMAINS = {"age": ["age_c", "age2"], "sex": ["female"],
                   "education": ["edu_mid", "edu_high"], "ideology": ["ideology_c"],
                   "marital": [f"marital_{j}" for j in range(2, 7)],
                   "employment": [f"employment_{j}" for j in range(2, 9)]}
COMMON_CONTROLS = [term for terms in CONTROL_DOMAINS.values() for term in terms]
OUTCOMES = {
    "Q128": dict(label="Immigration increases unemployment", binary=True, family="Main",
                 individual=["foreign_born"], macro=["migrant_share", "unemployment"]),
    "Q34": dict(label="Native-worker job priority", binary=False, family="Main",
                individual=["foreign_born"], macro=["migrant_share", "unemployment"]),
    "Q33": dict(label="Male-worker job priority", binary=False, family="Main",
                individual=["gender_traditionalism"], macro=["v2x_gender", "unemployment"]),
    "Q122": dict(label="Rejection of immigrants' productive job contribution", binary=True, family="Main",
                 individual=["foreign_born"], macro=["migrant_share", "unemployment"]),
    "Q109": dict(label="Competition viewed as harmful", binary=False, family="Main", individual=[], macro=[]),
    "Q57": dict(label="Interpersonal caution", binary=True, family="Main", individual=[], macro=[]),
    "Q128_all": dict(label="Explicit unemployment-threat agreement, all valid answers", binary=True,
                     family="Sensitivity", individual=["foreign_born"], macro=["migrant_share", "unemployment"]),
    "Q122_all": dict(label="Explicit productive-contribution rejection, all valid answers", binary=True,
                     family="Sensitivity", individual=["foreign_born"], macro=["migrant_share", "unemployment"]),
}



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

def bh(p):
    p = np.asarray(p, float)
    result = np.full(len(p), np.nan)
    ix = np.flatnonzero(np.isfinite(p))
    ix = ix[np.argsort(p[ix])]
    result[ix] = np.minimum(
        1.0, np.minimum.accumulate((p[ix] * len(ix) / np.arange(1, len(ix) + 1))[::-1])[::-1]
    )
    return result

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
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare():
    DATA.mkdir(parents=True, exist_ok=True)
    cols = ["B_COUNTRY_ALPHA", "A_YEAR", "Q288", "Q260", "Q262", "Q275", "Q273", "Q279",
            "Q240", "Q263", "Q29", "Q30", "Q31", "Q33", "Q34", "Q57", "Q109", "Q122", "Q128", "W_WEIGHT"]
    a = pd.read_csv(SOURCE, usecols=cols, low_memory=False)
    d = pd.DataFrame(index=a.index)
    d["country"] = a.B_COUNTRY_ALPHA.replace({"NIR": "GBR"})
    d["year"] = a.A_YEAR.astype(int)
    d["weight"] = a.W_WEIGHT.where(a.W_WEIGHT.gt(0))
    d["income"] = a.Q288.where(a.Q288.between(1, 10))
    d["female"] = a.Q260.where(a.Q260.between(1, 2)) - 1
    d["age_c"] = (a.Q262.where(a.Q262.between(15, 110)) - 45) / 10
    d["age2"] = d.age_c**2
    education = a.Q275.where(a.Q275.between(0, 8))
    d["edu_mid"] = education.between(3, 4).astype(float).where(education.notna())
    d["edu_high"] = education.ge(5).astype(float).where(education.notna())
    d["ideology_c"] = a.Q240.where(a.Q240.between(1, 10)) - 5.5
    for raw, prefix, maximum in [("Q273", "marital", 6), ("Q279", "employment", 8)]:
        x = a[raw].where(a[raw].between(1, maximum))
        for j in range(2, maximum + 1):
            d[f"{prefix}_{j}"] = x.eq(j).astype(float).where(x.notna())
    d["foreign_born"] = a.Q263.where(a.Q263.between(1, 2)) - 1
    gender_items = a[["Q29", "Q30", "Q31"]]
    gender_items = 5 - gender_items.where(gender_items.ge(1) & gender_items.le(4))
    d["gender_traditionalism"] = gender_items.mean(axis=1, skipna=False) - 2.5
    d["Q128"] = (a.Q128 / 2).where(a.Q128.isin([0, 2]))
    d["Q122"] = (1 - a.Q122 / 2).where(a.Q122.isin([0, 2]))
    d["Q128_all"] = a.Q128.eq(2).astype(float).where(a.Q128.between(0, 2))
    d["Q122_all"] = a.Q122.eq(0).astype(float).where(a.Q122.between(0, 2))
    d["Q34"] = 6 - a.Q34.where(a.Q34.between(1, 5))
    d["Q33"] = 6 - a.Q33.where(a.Q33.between(1, 5))
    d["Q109"] = a.Q109.where(a.Q109.between(1, 10))
    d["Q57"] = a.Q57.where(a.Q57.between(1, 2)) - 1
    keys = d[["country", "year"]].drop_duplicates()
    if keys.country.duplicated().any():
        raise ValueError("Each country must have one survey year after combining UK study units.")
    mapping = pd.read_csv(DATA / "country_mapping.csv").rename(columns={"iso3": "country"})
    if set(keys.country) - set(mapping.country):
        raise ValueError("Unmapped country codes.")
    keys = keys.merge(mapping, on="country", how="left", validate="one_to_one")
    sw = pd.read_csv(PAPER_ROOT / "codes/datasets/SWIID/swiid9_92/swiid9_92/swiid9_92_summary.csv")
    keys = keys.merge(sw.rename(columns={"country": "swiid_name"}), on=["swiid_name", "year"],
                      how="left", validate="many_to_one")
    for file, column, term in [("worldbank_gdp.csv", "GDP per capita", "gdp"),
                                ("unemployment.csv", "Unemployment rate", "unemployment")]:
        table = pd.read_csv(DATA / file).rename(columns={"Code": "country", "Year": "year", column: term})
        table["country"] = table.country.replace({"OWID_KOS": "XKX", "OWID_TWN": "TWN"})
        table = table[["country", "year", term]].dropna(subset=["country"])
        if table.duplicated(["country", "year"]).any():
            raise ValueError(f"Duplicate macro keys: {file}")
        keys = keys.merge(table, on=["country", "year"], how="left", validate="one_to_one")
    migration = pd.read_csv(DATA / "migrant_share.csv").rename(columns={
        "Code": "country", "Year": "stock_year", "Share of the population born in another country": "migrant_share"})
    migrant_links = []
    for row in keys.itertuples():
        q = migration.loc[migration.country.eq(row.country) & migration.stock_year.le(row.year)
                          & migration.stock_year.ge(row.year - MAX_MIGRANT_STOCK_LAG)].dropna(subset=["migrant_share"])
        if len(q):
            last = q.sort_values("stock_year").iloc[-1]
            migrant_links.append(dict(country=row.country, stock_year=int(last.stock_year),
                                      stock_lag=int(row.year - last.stock_year), migrant_share=float(last.migrant_share)))
        else:
            migrant_links.append(dict(country=row.country, stock_year=np.nan, stock_lag=np.nan, migrant_share=np.nan))
    keys = keys.merge(pd.DataFrame(migrant_links), on="country", how="left", validate="one_to_one")
    women = pd.read_csv(DATA / "vdem_women_empowerment.csv")
    keys = keys.merge(women, on=["country", "year"], how="left", validate="one_to_one")
    keys["log_gdp"] = np.log(keys.gdp.where(keys.gdp.gt(0)))
    keys["country_name"] = keys.swiid_name
    keys.to_csv(DATA / "country_year_links.csv", index=False)
    selected = ["country", "year", "country_name", "gini_disp", "abs_red", "gdp", "log_gdp",
                "unemployment", "migrant_share", "stock_year", "stock_lag", "v2x_gender"]
    d = d.merge(keys[selected], on=["country", "year"], how="left", validate="many_to_one")
    coverage = []
    for country, q in d.groupby("country"):
        for outcome in OUTCOMES:
            coverage.append(dict(country=country, outcome=outcome, raw_n=len(q), valid_outcome_n=int(q[outcome].notna().sum()),
                                 income_n=int(q.income.notna().sum()), ideology_n=int(q.ideology_c.notna().sum())))
    pd.DataFrame(coverage).to_csv(DATA / "raw_coverage.csv", index=False)
    write_json(dict(raw_source=str(SOURCE), raw_sha256=sha256(SOURCE), raw_n=len(a),
                    raw_study_units=int(a.B_COUNTRY_ALPHA.nunique()), countries=int(d.country.nunique()),
                    years=[int(d.year.min()), int(d.year.max())], outcomes=OUTCOMES,
                    common_controls=COMMON_CONTROLS, knots=KNOTS, income="Q288, reported household income category",
                    weight="Positive original W_WEIGHT; no imputation or country equalization",
                    migration="UN DESA migrant stock percentage, latest prior estimate with lag<=4; no interpolation",
                    macro_sources=dict(gdp="OWID gdp-per-capita-worldbank; constant 2021 PPP dollars",
                                       unemployment="ILO estimates via World Bank/OWID unemployment-rate",
                                       migrant_share="UN DESA 2024 via OWID migrant-stock-share",
                                       women="Annual V-Dem v16 v2x_gender", distribution="SWIID9.92 exact survey year")), DATA / "provenance.json")
    return d


def select_sample(data, outcome):
    rows, audits = [], []
    spec = OUTCOMES[outcome]
    controls = COMMON_CONTROLS + spec["individual"]
    for country, raw in data.groupby("country", sort=True):
        missing, omitted = [], []
        for domain, terms in CONTROL_DOMAINS.items():
            if raw[terms].isna().all().all():
                missing.append(domain)
                omitted += terms
        required = [outcome, "income", "weight"] + [term for term in controls if term not in omitted]
        q = raw.dropna(subset=required).copy()
        q = q.loc[q.weight.gt(0)]
        cells = q[outcome].value_counts()
        response_eligible = (len(cells) == 2 and cells.min() >= MIN_BINARY_CELL) if spec["binary"] else len(cells) > 1
        eligible = len(missing) <= 2 and len(q) >= MIN_COUNTRY_N and q.income.nunique() >= MIN_INCOME_CATEGORIES and response_eligible
        audits.append(dict(outcome=outcome, country=country, raw_n=len(raw), complete_n=len(q),
                           retained_n=len(q) if eligible else 0, income_categories=q.income.nunique(),
                           omitted_domains=";".join(missing), response_eligible=response_eligible,
                           smallest_response_cell=int(cells.min()) if len(cells) else 0, eligible=eligible))
        if eligible:
            q.loc[:, omitted] = 0.
            q["zsm"] = q[outcome]
            rows.append(q)
    pd.DataFrame(audits).to_csv(DATA / f"sample_{outcome}.csv", index=False)
    if not rows:
        raise ValueError(f"No eligible country for {outcome}")
    return pd.concat(rows, ignore_index=True), controls


def country_fit(q, controls):
    x = np.c_[np.ones(len(q)), spline(q.income)]
    rank = np.linalg.matrix_rank(x / np.sqrt(np.mean(x*x, axis=0)))
    retained, dropped = [], []
    for name in controls:
        values = q[name].to_numpy(float)
        if np.ptp(values) <= 1e-10:
            dropped.append(name)
            continue
        trial = np.c_[x, values]
        new_rank = np.linalg.matrix_rank(trial / np.sqrt(np.mean(trial*trial, axis=0)))
        if new_rank > rank:
            x, rank = trial, new_rank
            retained.append(name)
        else:
            dropped.append(name)
    terms = ["Intercept", *RB, *retained]
    w = q.weight.to_numpy(float).copy()
    w /= w.mean()
    y = q.zsm.to_numpy(float)
    scales = np.sqrt(np.average(x*x, weights=w, axis=0))
    xs = x / scales
    bread = np.linalg.inv(xs.T * w @ xs)
    beta_scaled = bread @ (xs.T * w @ y)
    residual = y - xs @ beta_scaled
    scores = xs * (w*residual)[:, None]
    covariance = bread @ scores.T @ scores @ bread * len(q) / (len(q)-len(terms))
    covariance = covariance / scales[:, None] / scales[None, :]
    sse = np.dot(w, residual**2)
    sst = np.dot(w, (y-np.average(y, weights=w))**2)
    return dict(beta=beta_scaled/scales, covariance=covariance, terms=terms, dropped=dropped,
                df=len(q)-len(terms), r2=1-sse/sst,
                adjusted_r2=1-sse/(len(q)-len(terms))/(sst/(len(q)-1)), rmse=np.sqrt(sse/w.sum()))


def gradient_basis(band, method="ols"):
    grid = BANDS[band]
    if method == "adjacent":
        return (spline(grid[-1])-spline(grid[0]))/(grid[-1]-grid[0])
    centered = grid-grid.mean()
    return centered @ spline(grid)/(centered@centered)


def first_stage(data, outcome, controls):
    rows, covariances, coefficients, fits = [], [], [], []
    for country, q in data.groupby("country", sort=True):
        f = country_fit(q, controls)
        vectors = {}
        for band, grid in BANDS.items():
            vector = np.zeros(len(f["terms"]))
            vector[1:4] = gradient_basis(band)
            vectors[band] = vector
            variance = float(vector @ f["covariance"] @ vector)
            if not variance > 0:
                raise ValueError(f"Nonpositive country gradient variance: {outcome}, {country}, {band}")
            rows.append(dict(outcome=outcome, family=OUTCOMES[outcome]["family"], country=country,
                             country_name=q.country_name.iloc[0], year=int(q.year.iloc[0]), n=len(q), band=band,
                             estimate=float(vector@f["beta"]), variance=variance, se=np.sqrt(variance),
                             extrapolated=bool(grid.min()<q.income.min() or grid.max()>q.income.max()),
                             **{v:q[v].iloc[0] for v in [*MODERATORS,"log_gdp","unemployment","migrant_share","v2x_gender"]}))
        for band1,v1 in vectors.items():
            for band2,v2 in vectors.items():
                covariances.append(dict(outcome=outcome,country=country,band1=band1,band2=band2,covariance=float(v1@f["covariance"]@v2)))
        for i,term in enumerate(f["terms"]):
            se=np.sqrt(max(0.,f["covariance"][i,i]));critical=stats.t.ppf(.975,f["df"])
            coefficients.append(dict(outcome=outcome,country=country,term=term,estimate=f["beta"][i],se=se,
                                     lo=f["beta"][i]-critical*se,hi=f["beta"][i]+critical*se))
        fits.append(dict(outcome=outcome,country=country,n=len(q),parameters=len(f["terms"]),df=f["df"],
                         r2=f["r2"],adjusted_r2=f["adjusted_r2"],rmse=f["rmse"],dropped=";".join(f["dropped"])))
    return pd.DataFrame(rows),pd.DataFrame(covariances),coefficients,fits


def meta_fit(q, variable, extras=()):
    g=q.log_gdp.to_numpy()-q.log_gdp.mean()
    x=np.c_[np.ones(len(q)),(q[variable]-q[variable].mean())/5,g,g*g]
    names=["Intercept","distributional_measure_per_5","log_gdp","log_gdp_squared"]
    for term in extras:
        values=q[term].to_numpy()
        x=np.c_[x,values-values.mean()]
        names.append(term)
    f=reml(q.estimate,x,q.variance)
    se=np.sqrt(np.diag(f["covariance"]));critical=stats.t.ppf(.975,f["df"])
    coeff=pd.DataFrame(dict(term=names,estimate=f["beta"],se=se,lo=f["beta"]-critical*se,
                             hi=f["beta"]+critical*se,p=2*stats.t.sf(abs(f["beta"]/se),f["df"])))
    row=coeff.iloc[1].drop("term").to_dict()
    row.update(countries=len(q),respondents=int(q.n.sum()),df=f["df"],tau2=f["tau2"],kh_scale=f["kh_scale"],
               rmse=f["rmse"],moderator_center=float(q[variable].mean()),macro_controls=";".join(names[2:]))
    return row,coeff,f,x


def meta_models(stage,covariance):
    summaries,coefs,weights,points,curves,paired,influence=[],[],[],[],[],[],[]
    for outcome,spec in OUTCOMES.items():
        local=stage.loc[stage.outcome.eq(outcome)]
        for variable in MODERATORS:
            for band in BANDS:
                q=local.loc[local.band.eq(band)].dropna(subset=[variable,"log_gdp",*spec["macro"]]).copy()
                row,c,f,x=meta_fit(q,variable,spec["macro"])
                tag=dict(outcome=outcome,family=spec["family"],variable=variable,band=band)
                summaries.append(dict(**tag,**row))
                coefs.extend(c.assign(**tag).to_dict("records"))
                w=q[["country","n","estimate","variance"]].copy()
                w["meta_weight"]=f["weights"];w["weight_proportion"]=f["weights"]/f["weights"].sum()
                w["fitted"]=x@f["beta"];w["residual"]=q.estimate.to_numpy()-w.fitted
                weights.extend(w.assign(**tag).to_dict("records"))
                adjusted=q.estimate.to_numpy()-x[:,2:]@f["beta"][2:]
                points.extend(dict(**tag,country=r.country,n=r.n,x=getattr(r,variable),y=float(value))
                              for r,value in zip(q.itertuples(),adjusted))
                grid=np.linspace(q[variable].min(),q[variable].max(),151)
                profile=np.c_[np.ones(len(grid)),(grid-q[variable].mean())/5,np.zeros((len(grid),x.shape[1]-2))]
                prediction=profile@f["beta"];se=np.sqrt(np.einsum("ij,jk,ik->i",profile,f["covariance"],profile))
                critical=stats.t.ppf(.975,f["df"])
                curves.extend(dict(**tag,x=v,estimate=y,lo=y-critical*s,hi=y+critical*s)
                              for v,y,s in zip(grid,prediction,se))
                if RUN_LEAVE_ONE_COUNTRY_OUT and spec["family"]=="Main":
                    for country in q.country:
                        leave,*_=meta_fit(q.loc[q.country.ne(country)],variable,spec["macro"])
                        influence.append(dict(**tag,omitted_country=country,**leave))
                print(outcome,variable,band,'K=',len(q),'b=',round(row['estimate'],5),'p=',round(row['p'],5),flush=True)
            lower=local.loc[local.band.eq("Income 1-5")].set_index("country")
            upper=local.loc[local.band.eq("Income 6-10")].set_index("country")
            cv=covariance.loc[covariance.outcome.eq(outcome)&covariance.band1.eq("Income 1-5")
                              &covariance.band2.eq("Income 6-10")].set_index("country").covariance
            q=lower.copy();q["estimate"]=lower.estimate-upper.estimate
            q["variance"]=lower.variance+upper.variance-2*cv
            q=q.reset_index().dropna(subset=[variable,"log_gdp",*spec["macro"]])
            row,*_=meta_fit(q,variable,spec["macro"])
            paired.append(dict(outcome=outcome,family=spec["family"],variable=variable,band="Lower minus upper",**row))
    a=pd.DataFrame(summaries)
    a["q_family"]=a.groupby("family").p.transform(bh)
    a["q_six_within_outcome"]=a.groupby("outcome").p.transform(bh)
    a.to_csv(RESULTS/"country_meta_regressions.csv",index=False)
    for name,rows in [("country_meta_coefficients",coefs),("country_meta_weights",weights),
                      ("country_meta_points",points),("country_meta_curves",curves),("leave_one_country_out",influence)]:
        pd.DataFrame(rows).to_csv(RESULTS/f"{name}.csv",index=False)
    p=pd.DataFrame(paired);p["q_family"]=p.groupby("family").p.transform(bh)
    p.to_csv(RESULTS/"between_band_tests.csv",index=False)
    return a


def pooled_models(data,controls,outcome):
    spec=OUTCOMES[outcome]
    rows,joints,coefficients,fits,curves=[],[],[],[],[]
    for variable in MODERATORS:
        q=data.dropna(subset=[variable,"log_gdp",*spec["macro"]]).copy()
        contexts=q.groupby("country")[[variable,"log_gdp",*spec["macro"]]].first()
        mean,sd=contexts[variable].mean(),contexts[variable].std(ddof=0)
        q["moderator"]=(q[variable]-mean)/sd
        q["development"]=q.log_gdp-contexts.log_gdp.mean()
        q["development2"]=q.development**2
        modifiers=["moderator","development","development2"]
        for term in spec["macro"]:
            modifier="context_"+term
            q[modifier]=q[term]-contexts[term].mean();modifiers.append(modifier)
        terms=[*RB,*controls]
        basis=spline(q.income)
        for j,term in enumerate(RB):q[term]=basis[:,j]
        columns={}
        for term in RB:
            for modifier in modifiers:
                name=term+"_"+modifier;columns[name]=q[term]*q[modifier];terms.append(name)
        q=pd.concat([q,pd.DataFrame(columns,index=q.index)],axis=1)
        f=fit(q,terms,equal=False)
        tag=dict(outcome=outcome,family=spec["family"],variable=variable,countries=f["g"],respondents=f["n"])
        joints.append(dict(**tag,**joint(f,[term+"_moderator" for term in RB])))
        fits.append(dict(**tag,r2=f["r2"],adjusted_r2=f["adjusted_r2"],within_r2=f["within_r2"],rmse=f["rmse"],
                         moderator_mean=float(mean),moderator_sd=float(sd),df=f["df"]))
        for i,term in enumerate(f["terms"]):
            vector=np.zeros(len(f["terms"]));vector[i]=1
            coefficients.append(dict(**tag,term=term,**estimate(f,vector)))
        for method in ["ols","adjacent"]:
            for band in BANDS:
                vector=np.zeros(len(f["terms"]))
                gradient=gradient_basis(band,method)
                for j,term in enumerate(RB):vector[f["terms"].index(term+"_moderator")]=gradient[j]*5/sd
                rows.append(dict(**tag,method=method,band=band,**estimate(f,vector)))
        for label,target in [("-1 SD",-1.),("+1 SD",1.)]:
            for income in np.linspace(1,10,91):
                delta=spline(income)-spline(1.)
                vector=np.zeros(len(f["terms"]))
                for j,term in enumerate(RB):
                    vector[f["terms"].index(term)]=delta[j]
                    vector[f["terms"].index(term+"_moderator")]=delta[j]*target
                curves.append(dict(**tag,condition=label,income=income,**estimate(f,vector)))
    return rows,joints,coefficients,fits,curves


def verify_wvs():
    root=PAPER_ROOT/"codes/study1_empirical/Results/Fairness"
    stage=pd.read_csv(root/"country_gradients.csv",float_precision="round_trip")
    saved=pd.read_csv(root/"country_meta_regressions.csv",float_precision="round_trip")
    errors=[]
    for row in saved.itertuples():
        q=stage.loc[stage.band.eq(row.band)].dropna(subset=[row.variable,"log_gdp"])
        new,*_=meta_fit(q,row.variable)
        errors.extend(abs(new[term]-getattr(row,term)) for term in ["estimate","se","lo","hi","p","tau2"])
    error=float(max(errors))
    if error>1e-7:raise AssertionError(f"Main Study 1 estimator reproduction failed: {error}")
    return error


def report(meta):
    lines=["# WVS7 proxy outcomes: income gradients and distributional context", "",
           "Primary method: independent survey-weighted country RCS, knots [1,4,6,8]; OLS-projection "
           "gradients over income 1-10, 1-5, 6-10; HC1 sampling variance; controlled REML and modified "
           "Knapp-Hartung t(K-p) inference. Coefficients are slope changes per five Gini points.", "",
           "Q128/Q122 are binary comparisons of explicit answers; Q33/Q34 use original five-point "
           "responses reversed so higher scores indicate stronger group priority. Q109 measures "
           "negative evaluation of competition and Q57 interpersonal caution, not general economic ZSM.", ""]
    for outcome,spec in OUTCOMES.items():
        lines += ["## "+outcome+": "+spec["label"],"",
                  "Additional individual controls: "+(", ".join(spec["individual"]) or "None")+".",
                  "Additional macro controls beyond log GDP and its square: "+(", ".join(spec["macro"]) or "None")+".","",
                  "| Moderator | Income range | K | N | Effect | 95% CI | p | q within six | q family |",
                  "|---|---|---:|---:|---:|---|---:|---:|---:|"]
        for r in meta.loc[meta.outcome.eq(outcome)].itertuples():
            lines.append(f"| {MODERATORS[r.variable]} | {r.band} | {r.countries} | {r.respondents:,} | "
                         f"{r.estimate:.5f} | [{r.lo:.5f}, {r.hi:.5f}] | {r.p:.4g} | "
                         f"{r.q_six_within_outcome:.4g} | {r.q_family:.4g} |")
        lines.append("")
    pooled_path=RESULTS/"pooled_moderation_contrasts.csv"
    if pooled_path.exists():
        pooled=pd.read_csv(pooled_path)
        pooled=pooled.loc[pooled.family.eq("Main")&pooled.method.eq("ols")]
        lines += ["## Pooled respondent models: the same OLS-projection contrasts", "",
                  "These models use common individual-control coefficients and country fixed intercepts; "
                  "the country-gradient models above allow country-specific coefficients. Both use the "
                  "same outcome-specific respondents and macro controls. Results below are secondary checks.", "",
                  "| Outcome | Moderator | Range | Effect | 95% CI | p | q across 36 |",
                  "|---|---|---|---:|---|---:|---:|"]
        for r in pooled.itertuples():
            lines.append(f"| {r.outcome} | {r.variable} | {r.band} | {r.estimate:.5f} | "
                         f"[{r.lo:.5f}, {r.hi:.5f}] | {r.p:.4g} | {r.q_family:.4g} |")
        lines.append("")
    lines += ["## Interpretation", "",
              "Main q-family corrections cover all 36 tests (six outcomes, two moderators, three ranges). "
              "Sensitivity corrections cover 12 tests separately. Different p values in lower and upper "
              "ranges do not test their difference; direct cross-band tests are saved separately. "
              "The proxy meanings are kept distinct; no composite or preferred result is selected by significance.", "",
              "Migrant stock is not net migration. The UN estimates use the latest observation at or before "
              "each country's survey, with a maximum four-year lag; the exact lag is recorded. "
              "Country-specific missing control domains follow the main Study 1 rule. No measured response is imputed.", ""]
    (RESULTS/"analysis_summary.md").write_text("\n".join(lines),encoding="utf-8")


def main():
    data=prepare()
    all_stage,all_cov,all_coef,all_fits=[],[],[],[]
    pooled_rows,pooled_joint,pooled_coef,pooled_fit,pooled_curves=[],[],[],[],[]
    for outcome in OUTCOMES:
        q,controls=select_sample(data,outcome)
        stage,covariance,coefficients,fits=first_stage(q,outcome,controls)
        all_stage.append(stage);all_cov.append(covariance);all_coef.extend(coefficients);all_fits.extend(fits)
        if RUN_POOLED_MODELS:
            rows,joints,coefs,fit_rows,curves=pooled_models(q,controls,outcome)
            pooled_rows.extend(rows);pooled_joint.extend(joints);pooled_coef.extend(coefs)
            pooled_fit.extend(fit_rows);pooled_curves.extend(curves)
    stage=pd.concat(all_stage,ignore_index=True);covariance=pd.concat(all_cov,ignore_index=True)
    stage.to_csv(RESULTS/"country_gradients.csv",index=False)
    covariance.to_csv(RESULTS/"country_gradient_covariance.csv",index=False)
    pd.DataFrame(all_coef).to_csv(RESULTS/"country_coefficients.csv",index=False)
    pd.DataFrame(all_fits).to_csv(RESULTS/"country_model_fit.csv",index=False)
    meta=meta_models(stage,covariance)
    if RUN_POOLED_MODELS:
        a=pd.DataFrame(pooled_rows)
        a["q_family"]=a.groupby(["family","method"]).p.transform(bh)
        a["q_six_within_outcome"]=a.groupby(["outcome","method"]).p.transform(bh)
        a.to_csv(RESULTS/"pooled_moderation_contrasts.csv",index=False)
        j=pd.DataFrame(pooled_joint);j["q_family"]=j.groupby("family").p.transform(bh)
        j.to_csv(RESULTS/"pooled_joint_tests.csv",index=False)
        pd.DataFrame(pooled_coef).to_csv(RESULTS/"pooled_coefficients.csv",index=False)
        pd.DataFrame(pooled_fit).to_csv(RESULTS/"pooled_model_fit.csv",index=False)
        pd.DataFrame(pooled_curves).to_csv(RESULTS/"pooled_conditional_curves.csv",index=False)
        match=meta.merge(a.loc[a.method.eq("ols")],on=["outcome","variable","band"],suffixes=("_country","_pooled"))
        for term in ["countries","respondents"]:
            if not match[term+"_country"].eq(match[term+"_pooled"]).all():raise AssertionError("Pooled and country samples differ.")
        match.to_csv(RESULTS/"model_comparison.csv",index=False)
    if len(meta)!=48 or not np.isfinite(meta[["estimate","se","lo","hi","p"]].to_numpy()).all():
        raise AssertionError("Incomplete or nonfinite moderation output.")
    alignment=verify_wvs()
    write_json(dict(status="VERIFIED",wvs6_meta_reproduction_error=alignment,main_tests=36,sensitivity_tests=12,
                    all_outcomes_retained=True,protocol_sha256=sha256(ROOT/"protocol.md"),script_sha256=sha256(Path(__file__)),
                    binary_cell_minimum=MIN_BINARY_CELL,raw_input_sha256=sha256(SOURCE),
                    python=sys.version.split()[0],numpy=np.__version__,pandas=pd.__version__),RESULTS/"validation.json")
    report(meta)
    print('Analysis complete:',RESULTS,flush=True)


if __name__=="__main__":
    main()
