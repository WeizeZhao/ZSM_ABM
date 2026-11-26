"""TGH items 1+3: status-quantile splines and reference-weighted gradients.

Run this file directly in Spyder or Python. All estimators are contained here;
only the original TGH data and the retained country-context input are needed.
"""

# %% Parameters
from pathlib import Path
import os
import sys

PAPER_ROOT = Path(os.environ.get("ZSM_PAPER_ROOT", r"D:\zerosumABM_paper"))
REFERENCE_YEAR = 2019
KNOT_PROBABILITIES = [.05, .35, .65, .95]
MIN_COUNTRY_N = 100
MIN_STATUS_CATEGORIES = 8
OUTCOME_ITEMS = (1, 3)

for name in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[name] = "1"
sys.dont_write_bytecode = True
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import hashlib
import json
import numpy as np
import pandas as pd
from scipy import optimize, stats

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "Results"
DATA = RESULTS / "Data"
SOURCE = PAPER_ROOT / "codes/datasets/Towards Gender Harmony/Repo/DataBaseTGH.csv"
KNOTS = (3., 5., 7., 8.)
RB = ["status_linear", "status_rcs1", "status_rcs2"]
MODERATORS = {"gini_disp": "Disposable-income Gini",
              "abs_red": "Absolute redistribution"}
BANDS = {"Status 0-10": np.arange(0., 11.),
         "Status 0-5": np.arange(0., 6.),
         "Status 6-10": np.arange(6., 11.)}



COUNTRY_MAP = {
    "Albania":("ALB","Albania"), "Argentina":("ARG","Argentina"),
    "Armenia":("ARM","Armenia"), "Australia":("AUS","Australia"),
    "Belgium":("BEL","Belgium"), "Bosnia and. Herz.":("BIH","Bosnia and Herzegovina"),
    "Brazil":("BRA","Brazil"), "Canada":("CAN","Canada"), "Chile":("CHL","Chile"),
    "China":("CHN","China"), "Colombia":("COL","Colombia"), "Croatia":("HRV","Croatia"),
    "Czechia":("CZE","Czech Republic"), "Denmark":("DNK","Denmark"),
    "England":("GBR","United Kingdom"), "Finland":("FIN","Finland"),
    "France":("FRA","France"), "Georgia":("GEO","Georgia"), "Germany":("DEU","Germany"),
    "Ghana":("GHA","Ghana"), "Greece":("GRC","Greece"), "Hungary":("HUN","Hungary"),
    "India":("IND","India"), "Indonesia":("IDN","Indonesia"), "Iran":("IRN","Iran"),
    "Ireland":("IRL","Ireland"), "Italy":("ITA","Italy"), "Japan":("JPN","Japan"),
    "Kazakhstan":("KAZ","Kazakhstan"), "Kosovo":("XKX","Kosovo"),
    "Lebanon":("LBN","Lebanon"), "Lithuania":("LTU","Lithuania"),
    "Luxembourg":("LUX","Luxembourg"), "Malta":("MLT","Malta"), "Mexico":("MEX","Mexico"),
    "Morocco":("MAR","Morocco"), "Nepal":("NPL","Nepal"), "Netherlands":("NLD","Netherlands"),
    "New Zealand":("NZL","New Zealand"), "Nigeria":("NGA","Nigeria"),
    "Northern Ireland":("GBR","United Kingdom"), "Norway":("NOR","Norway"),
    "Pakistan":("PAK","Pakistan"), "Philippines":("PHL","Philippines"),
    "Poland":("POL","Poland"), "Portugal":("PRT","Portugal"), "Romania":("ROU","Romania"),
    "Russia":("RUS","Russia"), "Serbia":("SRB","Serbia"),
    "SlovakRepublic":("SVK","Slovakia"), "South Africa":("ZAF","South Africa"),
    "Spain":("ESP","Spain"), "Suriname":("SUR","Suriname"), "Sweden":("SWE","Sweden"),
    "Switzerland":("CHE","Switzerland"), "Turkey":("TUR","Turkey"),
    "UEA":("ARE","United Arab Emirates"), "Ukraine":("UKR","Ukraine"),
    "Uruguay":("URY","Uruguay"), "USA":("USA","United States"),
    "Vietnam":("VNM","Vietnam"), "Wales":("GBR","United Kingdom"),
}

CATEGORIES = {
    "Gender": ["Female", "Male", "I don't identify myself with any gender",
               "Non-binary - Third Gender", "Prefer to self-describe"],
    "Highest_education": ["Secondary school", "Elementary school", "I don't have any",
                          "Bachelor", "Masters", "Doctoral", "I'm still studying"],
    "Marital_status": ["Married/Common law/Domestic partnership",
                       "In a committed non-marital relationship", "Single (never married)",
                       "Divorced", "Widow/Widower"],
}

PREFIXES = {"Gender":"gender", "Highest_education":"education", "Marital_status":"marital"}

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

# %% Data preparation
CONTROL_DOMAINS = {"age": ["age_c", "age2"],
                   "political_values": ["tradition_c", "equality_c"]}
for variable, values in CATEGORIES.items():
    CONTROL_DOMAINS[variable] = [f"{PREFIXES[variable]}_{i}"
                                 for i in range(1, len(values))]
CONTROLS = [term for terms in CONTROL_DOMAINS.values() for term in terms]
CONTROLS += ["role_men", "role_women", "awareness"]


def write_json(value, path):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare_data():
    raw = pd.read_csv(SOURCE, low_memory=False)
    unknown = set(raw.Country) - set(COUNTRY_MAP)
    if unknown:
        raise ValueError(f"Unmapped country labels: {unknown}")
    d = pd.DataFrame(index=raw.index)
    d["country"] = raw.Country.map({k: v[0] for k, v in COUNTRY_MAP.items()})
    d["country_name"] = raw.Country.map({k: v[1] for k, v in COUNTRY_MAP.items()})
    d["status"] = raw.Social_status.where(raw.Social_status.between(0, 10))
    d["weight"] = 1.
    d["age_c"] = (raw.Age.where(raw.Age.between(16, 110)) - 45) / 10
    d["age2"] = d.age_c**2
    definitions = [("tradition_c", "Political_orientation_tradition", 1, 7, 4),
                   ("equality_c", "Political_orientation_equality", 1, 7, 4),
                   ("role_men", "Gender_ideology_Men_should_prioritize", 0, 10, 5),
                   ("role_women", "Gender_ideology_Women_should_prioritize", 0, 10, 5),
                   ("awareness", "Awareness_gender_inequality", 1, 7, 4)]
    coding = []
    for term, source, lower, upper, center in definitions:
        d[term] = raw[source].where(raw[source].between(lower, upper)) - center
        coding.append(dict(term=term, source=source, lower=lower, upper=upper,
                           center=center, reference=False))
    for variable, values in CATEGORIES.items():
        unknown = set(raw[variable].dropna()) - set(values)
        if unknown:
            raise ValueError(f"Unmapped {variable}: {unknown}")
        for i, value in enumerate(values):
            term = f"{PREFIXES[variable]}_{i}"
            coding.append(dict(term=term, source=variable, label=value, reference=i == 0))
            if i:
                d[term] = raw[variable].eq(value).astype(float).where(raw[variable].notna())
    items = raw[[f"ZeroSum_GenderPerspective_{i}" for i in OUTCOME_ITEMS]]
    items = items.where(items.ge(0) & items.le(5))
    d["zsm"] = items.mean(axis=1, skipna=False)
    a = items.dropna().to_numpy(float)
    reliability = 2 * (1 - np.var(a, axis=0, ddof=1).sum()
                       / np.var(a.sum(axis=1), ddof=1))
    pd.DataFrame(coding).to_csv(DATA / "control_coding.csv", index=False)
    metadata = dict(raw_respondents=len(raw), raw_study_units=int(raw.Country.nunique()),
                    raw_countries=int(d.country.nunique()), raw_source=str(SOURCE),
                    raw_sha256=sha256(SOURCE), outcome_items=list(OUTCOME_ITEMS),
                    outcome="Complete-case mean of items 1 and 3; original 0-5 scale",
                    item_1="More good jobs for women mean fewer good jobs for men",
                    item_3="Women's economic gains translate into men's economic losses",
                    complete_item_pair_n=len(a), two_item_alpha=float(reliability),
                    predictor="Social_status: subjective 0-10 ladder of money, education and jobs",
                    sampling_weights_available=False, employment_available=False,
                    observed_country_fieldwork_dates_available=False,
                    reported_fieldwork="January 2018-February 2020",
                    dataset_article="https://doi.org/10.1038/s41597-024-03235-x")
    write_json(metadata, DATA / "measurement.json")
    return d


def select_sample(data, extras=()):
    pieces, rows = [], []
    for country, raw in data.groupby("country", sort=True):
        omitted, missing = [], []
        for domain, terms in CONTROL_DOMAINS.items():
            if raw[terms].isna().all().all():
                omitted.extend(terms)
                missing.append(domain)
        required = ["status", "zsm", *extras,
                    *[term for term in CONTROLS if term not in omitted]]
        q = raw.dropna(subset=required).copy()
        support = len(q) >= MIN_COUNTRY_N and q.status.nunique() >= MIN_STATUS_CATEGORIES
        # Employment is unavailable in all countries; at most one other domain may be absent.
        control_eligible = 1 + len(missing) <= 2
        eligible = support and control_eligible
        rows.append(dict(country=country, country_name=raw.country_name.iloc[0],
                         raw_n=len(raw), complete_n=len(q),
                         retained_n=len(q) if eligible else 0,
                         status_categories=q.status.nunique(),
                         omitted_domains=";".join(["employment", *missing]),
                         support_eligible=support, controls_eligible=control_eligible))
        if eligible:
            if omitted:
                q.loc[:, omitted] = 0.
            pieces.append(q)
    if not pieces:
        raise ValueError("No country satisfies the sample rules.")
    return pd.concat(pieces, ignore_index=True), pd.DataFrame(rows)


def prepare():
    DATA.mkdir(parents=True, exist_ok=True)
    raw = prepare_data()
    data, coverage = select_sample(raw)
    coverage.to_csv(DATA / "sample_coverage.csv", index=False)
    proportions = data.groupby("country").status.value_counts(normalize=True)
    proportions = proportions.unstack(fill_value=0).reindex(columns=range(11), fill_value=0)
    reference = proportions.mean().to_numpy()
    knots = np.searchsorted(np.cumsum(reference), KNOT_PROBABILITIES).astype(float)
    if len(set(knots)) != 4 or not np.all(np.diff(knots) > 0):
        raise ValueError("The specified quantiles do not produce four distinct knots.")
    pd.DataFrame(dict(status=range(11), reference_weight=reference)).to_csv(
        DATA / "status_reference_distribution.csv", index=False)
    support = data.groupby("country").status.agg(n="size", minimum="min", maximum="max")
    for term, mask in [("n_0_2", data.status.le(2)), ("n_9_10", data.status.ge(9))]:
        support[term] = data.loc[mask].groupby("country").size().reindex(support.index, fill_value=0)
    support.to_csv(DATA / "status_support.csv")
    context_path = DATA / f"country_context_{REFERENCE_YEAR}.csv"
    if not context_path.exists():
        raise FileNotFoundError(f"Keep the supplied country-context input: {context_path}")
    context = pd.read_csv(context_path, float_precision="round_trip")
    if context.country.duplicated().any() or not context.reference_year.eq(REFERENCE_YEAR).all():
        raise ValueError("Country context must have unique keys in the reference year.")
    data = data.merge(context, on=["country", "country_name"], how="left", validate="many_to_one")
    protocol = dict(outcome_items=list(OUTCOME_ITEMS), knots=knots.tolist(),
                    knot_probabilities=KNOT_PROBABILITIES, reference_year=REFERENCE_YEAR,
                    respondents=len(data), countries=int(data.country.nunique()),
                    minimum_country_n=MIN_COUNTRY_N, minimum_status_categories=MIN_STATUS_CATEGORIES,
                    knot_selection="Equal-country status quantiles; no outcome values used",
                    reference_distribution="Mean within-country status proportions in the eligible sample",
                    gradient="Weighted OLS slope through integer-position RCS predictions",
                    respondent_weights="Unit weights; no survey weights supplied",
                    fixed_individual_controls=CONTROLS,
                    status_5_to_7_fraction=float(reference[5:8].sum()),
                    context_sha256=sha256(context_path))
    write_json(protocol, DATA / "protocol.json")
    return data, reference, knots, protocol


# %% Country-specific RCS models and reference-weighted gradients
def gradient_basis(knots, band, reference):
    grid = BANDS[band]
    w = reference[grid.astype(int)]
    centered = grid - np.average(grid, weights=w)
    return (w * centered) @ spline(grid, knots) / np.sum(w * centered**2)


def country_fit(q, knots):
    x = np.c_[np.ones(len(q)), spline(q.status, knots)]
    rank = np.linalg.matrix_rank(x / np.sqrt(np.mean(x * x, axis=0)))
    kept, dropped = [], []
    for term in CONTROLS:
        values = q[term].to_numpy(float)
        if np.ptp(values) <= 1e-10:
            dropped.append(term)
            continue
        trial = np.c_[x, values]
        new_rank = np.linalg.matrix_rank(trial / np.sqrt(np.mean(trial * trial, axis=0)))
        if new_rank > rank:
            kept.append(term)
            x, rank = trial, new_rank
        else:
            dropped.append(term)
    terms = ["Intercept", *RB, *kept]
    w = q.weight.to_numpy(float, copy=True)
    w /= w.mean()
    y = q.zsm.to_numpy(float)
    scales = np.sqrt(np.average(x * x, weights=w, axis=0))
    xs = x / scales
    bread = np.linalg.inv(xs.T * w @ xs)
    beta_scaled = bread @ (xs.T * w @ y)
    residual = y - xs @ beta_scaled
    scores = xs * (w * residual)[:, None]
    covariance = bread @ scores.T @ scores @ bread * len(q) / (len(q) - len(terms))
    beta = beta_scaled / scales
    covariance = covariance / scales[:, None] / scales[None, :]
    sse = float(np.dot(w, residual**2))
    sst = float(np.dot(w, (y - np.average(y, weights=w))**2))
    return dict(beta=beta, covariance=covariance, terms=terms, dropped=dropped,
                r2=1 - sse / sst,
                adjusted_r2=1 - sse / (len(q) - len(terms)) / (sst / (len(q) - 1)),
                rmse=float(np.sqrt(sse / w.sum())))


def country_gradients(data, reference, knots):
    rows, coefficients, fits, covariances = [], [], [], []
    for country, q in data.groupby("country", sort=True):
        f = country_fit(q, knots)
        for i, term in enumerate(f["terms"]):
            se = float(np.sqrt(max(0., f["covariance"][i, i])))
            critical = stats.t.ppf(.975, len(q) - len(f["terms"]))
            coefficients.append(dict(country=country, term=term, estimate=f["beta"][i],
                                     se=se, lo=f["beta"][i] - critical * se,
                                     hi=f["beta"][i] + critical * se))
        fits.append(dict(country=country, n=len(q), r2=f["r2"], adjusted_r2=f["adjusted_r2"],
                         rmse=f["rmse"], parameters=len(f["terms"]),
                         dropped=";".join(f["dropped"])))
        contrasts = {}
        for band in BANDS:
            vector = np.zeros(len(f["terms"]))
            vector[1:4] = gradient_basis(knots, band, reference)
            contrasts[band] = vector
            value = float(vector @ f["beta"])
            variance = float(vector @ f["covariance"] @ vector)
            rows.append(dict(country=country, country_name=q.country_name.iloc[0], band=band,
                             n=len(q), variance=variance,
                             extrapolated=bool(BANDS[band].min() < q.status.min()
                                               or BANDS[band].max() > q.status.max()),
                             observed_categories_in_band=int(q.loc[q.status.between(
                                 BANDS[band].min(), BANDS[band].max()), "status"].nunique()),
                             **intervals(value, np.sqrt(max(0., variance)), len(q) - len(f["terms"])),
                             **{v: q[v].iloc[0] for v in [*MODERATORS, "gdp", "log_gdp", "v2x_gender"]}))
        for band1, vector1 in contrasts.items():
            for band2, vector2 in contrasts.items():
                covariances.append(dict(country=country, band1=band1, band2=band2,
                                        covariance=float(vector1 @ f["covariance"] @ vector2)))
    pd.DataFrame(coefficients).to_csv(RESULTS / "country_coefficients.csv", index=False)
    pd.DataFrame(fits).to_csv(RESULTS / "country_model_fit.csv", index=False)
    pd.DataFrame(covariances).to_csv(RESULTS / "country_gradient_covariance.csv", index=False)
    stage = pd.DataFrame(rows)
    stage.to_csv(RESULTS / "country_gradients.csv", index=False)
    return stage


def inference_history(frame, estimator):
    """Retain multiplicity information from the method-comparison family."""
    path = DATA / "inference_history.csv"
    if not path.exists():
        raise FileNotFoundError(f"Keep the inference-family provenance file: {path}")
    history = pd.read_csv(path, float_precision="round_trip")
    history = history.loc[history.estimator.eq(estimator)].drop(columns="estimator")
    result = frame.copy()
    if "band" not in result:
        result["band"] = "Whole curve"
    result = result.merge(history.rename(columns={"p": "history_p"}),
                          on=["variable", "band"], how="left", validate="one_to_one")
    matched = np.isclose(result.p, result.history_p, rtol=1e-5, atol=1e-9)
    result.loc[~matched, ["q_previous_family", "family_size"]] = np.nan
    return result.drop(columns="history_p")


def macro_sample(stage, variable=None):
    """Use identical macro-data eligibility rules for forest and regression panels."""
    required = ["log_gdp", "v2x_gender"]
    if variable is not None:
        required.append(variable)
    return stage.dropna(subset=required).copy()


def write_country_meta_table(coefficients, fits):
    """Write the coefficient and diagnostic rows of supplementary Table S4."""
    keys = [(variable, band) for variable in MODERATORS for band in BANDS]
    coefficients = coefficients.set_index(["variable", "band", "term"])
    fits = fits.set_index(["variable", "band"]).reindex(keys)
    lines = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l*{6}{c}@{}}",
        r"\toprule",
        r"& \multicolumn{3}{c}{Disposable-income Gini} & \multicolumn{3}{c}{Redistribution}\\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        r"Status range & 0--10 & 0--5 & 6--10 & 0--10 & 0--5 & 6--10\\",
        r"\midrule",
    ]
    for term, label in [
        ("log_gdp", "Log GDP per capita"),
        ("log_gdp_squared", "Log GDP per capita squared"),
        ("women_empowerment_per_0.1", "Women's political empowerment (per 0.1)"),
        ("Intercept", "Intercept"),
        ("distributional_measure_per_5", "Distributional measure (per 5 points)"),
    ]:
        cells = []
        for variable, band in keys:
            c = coefficients.loc[(variable, band, term)]
            stars = "*" * sum(c.p < threshold for threshold in [.05, .01, .001])
            superscript = "^{" + stars + "}" if stars else ""
            cells.append(r"\shortstack{$" + f"{c.estimate:.4f}" + superscript
                         + r"$\\$(" + f"{c.se:.4f}" + r")$}")
        lines.append(label + " & " + " & ".join(cells) + r" \\")
    lines.append(r"\midrule")
    for term, label, digits in [
        ("countries", "Countries", 0),
        ("tau2", r"Residual between-country variance $\widehat\omega^2$", 5),
        ("variance_reduction_pct", r"Variance reduction beyond controls (\%)", 1),
        ("rmse", "RMSE", 3),
        ("q_fdr_six_tests", r"Focal-test FDR $q$", 4),
    ]:
        cells = ["---" if pd.isna(value) else f"{value:.{digits}f}" for value in fits[term]]
        lines.append(label + " & " + " & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular*}"])
    (RESULTS / "country_meta_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def country_meta(stage):
    summaries, coefficients, weights, diagnostics, curves, points = [], [], [], [], [], []
    for variable in MODERATORS:
        for band in BANDS:
            q = macro_sample(stage.loc[stage.band.eq(band)], variable)
            x = np.c_[np.ones(len(q)), (q[variable] - q[variable].mean()) / 5,
                      q.log_gdp - q.log_gdp.mean(), (q.log_gdp - q.log_gdp.mean())**2,
                      (q.v2x_gender - q.v2x_gender.mean()) / .1]
            names = ["Intercept", "distributional_measure_per_5", "log_gdp",
                     "log_gdp_squared", "women_empowerment_per_0.1"]
            f = reml(q.estimate, x, q.variance)
            baseline_design = x[:, [name != "distributional_measure_per_5" for name in names]]
            baseline_tau2 = reml(q.estimate, baseline_design, q.variance)["tau2"]
            reduction_pct = 100 * (1 - f["tau2"] / baseline_tau2) if baseline_tau2 > 0 else np.nan
            se = np.sqrt(np.diag(f["covariance"]))
            critical = stats.t.ppf(.975, f["df"])
            c = pd.DataFrame(dict(term=names, estimate=f["beta"], se=se,
                                  lo=f["beta"] - critical * se, hi=f["beta"] + critical * se,
                                  p=2 * stats.t.sf(abs(f["beta"] / se), f["df"])))
            row = c.iloc[1].drop("term").to_dict()
            independent = np.linalg.lstsq(x * np.sqrt(f["weights"])[:, None],
                                           q.estimate * np.sqrt(f["weights"]), rcond=None)[0]
            error = float(np.max(abs(independent - f["beta"])))
            if error > 1e-8:
                raise AssertionError("Independent meta-regression reconstruction failed.")
            tag = dict(variable=variable, band=band)
            row.update(**tag, countries=len(q), respondents=int(q.n.sum()), df=f["df"],
                       tau2=f["tau2"], kh_scale=f["kh_scale"], qe=f["qe"], rmse=f["rmse"],
                       tau2_without_moderator=baseline_tau2, variance_reduction_pct=reduction_pct,
                       independent_coefficient_error=error)
            summaries.append(row)
            coefficients.extend(c.assign(**tag).to_dict("records"))
            d = q[["country", "n", "estimate", "variance"]].copy()
            d["meta_weight"] = f["weights"]
            d["weight_proportion"] = f["weights"] / f["weights"].sum()
            d["fitted"] = x @ f["beta"]
            d["residual"] = q.estimate.to_numpy() - d.fitted
            weights.extend(d.assign(**tag).to_dict("records"))
            adjusted_gradient = q.estimate.to_numpy() - x[:, 2:] @ f["beta"][2:]
            for row, value in zip(q.itertuples(), adjusted_gradient):
                points.append(dict(**tag, country=row.country, n=row.n,
                                   x=getattr(row, variable), y=float(value), raw_gradient=row.estimate))
            grid = np.linspace(q[variable].min(), q[variable].max(), 151)
            profile = np.c_[np.ones(len(grid)), (grid - q[variable].mean()) / 5,
                            np.zeros((len(grid), 3))]
            prediction = profile @ f["beta"]
            prediction_se = np.sqrt(np.einsum("ij,jk,ik->i", profile, f["covariance"], profile))
            curves.extend(dict(**tag, x=float(value), estimate=float(value_y),
                               lo=float(value_y - critical * se_y), hi=float(value_y + critical * se_y))
                          for value, value_y, se_y in zip(grid, prediction, prediction_se))
            for j in range(1, len(names)):
                others = np.delete(x, j, axis=1)
                residual = x[:, j] - others @ np.linalg.lstsq(others, x[:, j], rcond=None)[0]
                total = np.sum((x[:, j] - x[:, j].mean())**2)
                diagnostics.append(dict(**tag, term=names[j], vif=float(total / (residual @ residual))))
    result = inference_history(pd.DataFrame(summaries), "Country REML")
    result["q_fdr_six_tests"] = stats.false_discovery_control(result.p.to_numpy(), method="bh")
    write_country_meta_table(pd.DataFrame(coefficients), result)
    result.to_csv(RESULTS / "country_meta_regressions.csv", index=False)
    pd.DataFrame(coefficients).to_csv(RESULTS / "country_meta_coefficients.csv", index=False)
    pd.DataFrame(weights).to_csv(RESULTS / "country_meta_weights.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(RESULTS / "country_design_diagnostics.csv", index=False)
    pd.DataFrame(curves).to_csv(RESULTS / "country_meta_curves.csv", index=False)
    pd.DataFrame(points).to_csv(RESULTS / "country_meta_points.csv", index=False)
    return result


# %% Country forest and descriptive country-group summaries
def intervals(value, se, df):
    result = dict(estimate=float(value), se=float(se), df=int(df),
                  p=float(2 * stats.t.sf(abs(value / se), df)) if se > 0 else np.nan)
    for level in [.90, .95, .99]:
        critical = stats.t.ppf((1 + level) / 2, df)
        suffix = str(round(level * 100))
        result["lo" + suffix] = float(value - critical * se)
        result["hi" + suffix] = float(value + critical * se)
    result["lo"], result["hi"] = result["lo95"], result["hi95"]
    return result


def country_forest(stage):
    eligible = macro_sample(stage)
    countries = eligible.loc[eligible.band.eq("Status 0-10"),
                             ["country", "country_name", "n", "gdp", "gini_disp", "abs_red", "v2x_gender"]].copy()
    countries = countries.rename(columns={"gini_disp": "gini", "abs_red": "redistribution"})
    order = stage.loc[stage.band.eq("Status 0-10")].sort_values(["estimate", "country"]).country
    ranking = {country: rank + 1 for rank, country in enumerate(order)}
    countries["sort_rank"] = countries.country.map(ranking)
    summaries, groups, coefficients, weights = [], [], [], []

    def summarize(selected, row_id, label, grouping, order_number, empowerment_reference):
        selected = list(selected)
        for band in BANDS:
            q = eligible.loc[eligible.country.isin(selected) & eligible.band.eq(band)]
            if len(q) != len(selected) or len(q) < 4:
                raise ValueError("An adjusted forest summary requires at least four matched countries.")
            x = np.c_[np.ones(len(q)), (q.v2x_gender - empowerment_reference) / .1]
            f = reml(q.estimate, x, q.variance)
            se = np.sqrt(np.diag(f["covariance"]))
            summaries.append(dict(row_id=row_id, label=label, grouping=grouping,
                                  order=order_number, countries=len(q), n=int(q.n.sum()), band=band,
                                  country_weights="REML inverse sampling-plus-heterogeneity variance",
                                  tau2=f["tau2"], kh_scale=f["kh_scale"],
                                  empowerment_reference=empowerment_reference,
                                  macro_controls="v2x_gender", gdp_adjusted=False,
                                  **intervals(f["beta"][0], np.sqrt(f["covariance"][0, 0]), f["df"])))
            for j, term in enumerate(["Intercept", "women_empowerment_per_0.1"]):
                coefficients.append(dict(row_id=row_id, grouping=grouping, band=band, term=term,
                                         empowerment_reference=empowerment_reference,
                                         **intervals(f["beta"][j], se[j], f["df"])))
            d = q[["country", "n", "estimate", "variance"]].copy()
            d["meta_weight"] = f["weights"]
            d["weight_proportion"] = f["weights"] / f["weights"].sum()
            d["fitted"] = x @ f["beta"]
            d["residual"] = q.estimate.to_numpy() - d.fitted
            weights.extend(d.assign(row_id=row_id, grouping=grouping, band=band).to_dict("records"))

    summarize(countries.country, "all", "All countries", "All countries", 0,
              float(countries.v2x_gender.mean()))
    for variable, label, levels, suffix in [
            ("gdp", "GDP per capita", ["Low", "Middle", "High"], "tertile"),
            ("gini", "Disposable-income Gini", ["Low", "Middle", "High"], "tertile"),
            ("redistribution", "Absolute redistribution", ["Low", "High"], "group")]:
        source_variable = {"gini": "gini_disp", "redistribution": "abs_red"}.get(variable)
        if source_variable:
            matched = macro_sample(stage, source_variable)
            valid = countries.country.isin(matched.country.unique())
        else:
            valid = countries.gdp.notna()
        empowerment_reference = float(countries.loc[valid, "v2x_gender"].mean())
        categories, edges = pd.qcut(countries.loc[valid, variable], len(levels),
                                    labels=levels, retbins=True)
        countries.loc[valid, variable + "_" + suffix] = categories.astype(object)
        for index, group in enumerate(levels):
            selected = countries.loc[countries[variable + "_" + suffix].eq(group)]
            summarize(selected.country, variable + "_" + group.lower(), group, label, index + 1,
                      empowerment_reference)
            groups.append(dict(variable=variable, grouping=label, group=group,
                               countries=len(selected), n=int(selected.n.sum()),
                               lower_cut=float(edges[index]), upper_cut=float(edges[index + 1]),
                               observed_min=float(selected[variable].min()),
                               observed_max=float(selected[variable].max())))
    countries.sort_values("sort_rank").to_csv(RESULTS / "forest_country_samples.csv", index=False)
    pd.DataFrame(summaries).to_csv(RESULTS / "forest_summary_gradients.csv", index=False)
    pd.DataFrame(groups).to_csv(RESULTS / "forest_group_definitions.csv", index=False)
    pd.DataFrame(coefficients).to_csv(RESULTS / "forest_coefficients.csv", index=False)
    pd.DataFrame(weights).to_csv(RESULTS / "forest_meta_weights.csv", index=False)
    write_json(dict(data="TGH items 1+3", predictor="Subjective social status, 0-10",
                    gradient="Common reference-distribution weighted projection through integer RCS predictions",
                    country_intervals="HC1 covariance, t(n-parameters), 90/95/99%",
                    group_summary="Within-group REML controlling national women empowerment; modified Knapp-Hartung t(K-2)",
                    shared_non_gdp_macro_controls=["v2x_gender"],
                    empowerment_center="Same mean of all matched countries within each grouping, not a separate group mean",
                    sample_rule="Gini and redistribution grouping samples exactly match the corresponding scatter regressions",
                    country_weights="Same inverse sampling-plus-heterogeneity variance formula; heterogeneity estimated separately per group",
                    gdp_adjustment="Only continuous country-gradient regressions include log GDP and its square",
                    grouping="GDP/Gini terciles and redistribution median split; ties are not split",
                    interpretation="Group mean gradients standardized to common national women empowerment; no GDP adjustment in strata",
                    sort="Ascending full-range status gradient; same order in all columns",
                    countries=len(countries), respondents=int(countries.n.sum()),
                    separate_summary_country_axes=True), RESULTS / "forest_design.json")


# %% Pooled country-fixed-effects RCS models
def pooled_models(data, reference, knots):
    summaries, joints, curves, coefficients, fits, samples = [], [], [], [], [], []
    for variable in MODERATORS:
        q, audit = select_sample(data, [variable, "log_gdp", "v2x_gender"])
        audit.assign(variable=variable).to_csv(DATA / f"sample_{variable}.csv", index=False)
        contexts = q.groupby("country")[[variable, "log_gdp", "v2x_gender"]].first()
        mean, sd = contexts[variable].mean(), contexts[variable].std(ddof=0)
        q["moderator"] = (q[variable] - mean) / sd
        q["development"] = q.log_gdp - contexts.log_gdp.mean()
        q["development2"] = q.development**2
        q["empowerment"] = (q.v2x_gender - contexts.v2x_gender.mean()) / .1
        basis = spline(q.status, knots)
        for j, term in enumerate(RB):
            q[term] = basis[:, j]
        terms = [*RB, *CONTROLS]
        features = {}
        for term in RB:
            for modifier in ["moderator", "development", "development2", "empowerment"]:
                name = term + "_" + modifier
                features[name] = q[term] * q[modifier]
                terms.append(name)
        q = pd.concat([q, pd.DataFrame(features, index=q.index)], axis=1)
        f = fit(q, terms, equal=False)
        tag = dict(variable=variable, countries=f["g"], respondents=f["n"])
        joints.append(dict(**tag, **joint(f, [term + "_moderator" for term in RB])))
        fits.append(dict(**tag, r2=f["r2"], adjusted_r2=f["adjusted_r2"],
                         within_r2=f["within_r2"], rmse=f["rmse"],
                         moderator_mean=float(mean), moderator_sd=float(sd),
                         parameters=len(f["terms"]) + f["g"]))
        for i, term in enumerate(f["terms"]):
            vector = np.zeros(len(f["terms"]))
            vector[i] = 1.
            coefficients.append(dict(**tag, term=term, **estimate(f, vector)))
        for band in BANDS:
            vector = np.zeros(len(f["terms"]))
            gradient = gradient_basis(knots, band, reference)
            for j, term in enumerate(RB):
                vector[f["terms"].index(term + "_moderator")] = gradient[j] * 5 / sd
            summaries.append(dict(**tag, band=band, **estimate(f, vector)))
        for condition, target in [("-1 SD", -1.), ("+1 SD", 1.)]:
            for status in np.linspace(0, 10, 101):
                delta = spline(status, knots) - spline(5., knots)
                vector = np.zeros(len(f["terms"]))
                for j, term in enumerate(RB):
                    vector[f["terms"].index(term)] = delta[j]
                    vector[f["terms"].index(term + "_moderator")] = delta[j] * target
                curves.append(dict(**tag, condition=condition, status=status,
                                   **estimate(f, vector)))
        samples.append(dict(**tag, countries_in_first_stage=int(data.country.nunique())))
    result = inference_history(pd.DataFrame(summaries), "Pooled FE")
    joint_result = inference_history(pd.DataFrame(joints), "Pooled joint")
    result.to_csv(RESULTS / "pooled_moderation_contrasts.csv", index=False)
    joint_result.to_csv(RESULTS / "pooled_joint_curve_tests.csv", index=False)
    pd.DataFrame(curves).to_csv(RESULTS / "pooled_conditional_curves.csv", index=False)
    pd.DataFrame(coefficients).to_csv(RESULTS / "pooled_coefficients.csv", index=False)
    pd.DataFrame(fits).to_csv(RESULTS / "pooled_model_fit.csv", index=False)
    pd.DataFrame(samples).to_csv(DATA / "model_samples.csv", index=False)
    return result, joint_result


def validate(country, pooled, joints, protocol, reference):
    if len(country) != 6 or len(pooled) != 6 or len(joints) != 2:
        raise AssertionError("Incomplete retained specification.")
    if not np.isclose(reference.sum(), 1) or np.any(reference < 0):
        raise AssertionError("Invalid common reference distribution.")
    for frame in [country, pooled]:
        if not np.isfinite(frame[["estimate", "se", "lo", "hi", "p"]].to_numpy()).all():
            raise AssertionError("Non-finite inference.")
        if not ((frame.lo <= frame.estimate) & (frame.estimate <= frame.hi)).all():
            raise AssertionError("Invalid confidence intervals.")
    same = country.merge(pooled, on=["variable", "band"], suffixes=("_country", "_pooled"))
    for term in ["countries", "respondents"]:
        if not same[term + "_country"].eq(same[term + "_pooled"]).all():
            raise AssertionError("Country and pooled models use different macro samples.")
    forest = pd.read_csv(RESULTS / "forest_country_samples.csv", float_precision="round_trip")
    points = pd.read_csv(RESULTS / "country_meta_points.csv", float_precision="round_trip")
    summaries = pd.read_csv(RESULTS / "forest_summary_gradients.csv", float_precision="round_trip")
    alignment = {}
    for variable, group_column in [("gini_disp", "gini_tertile"),
                                    ("abs_red", "redistribution_group")]:
        selected = forest.loc[forest[group_column].notna()]
        for band in BANDS:
            q = points.loc[points.variable.eq(variable) & points.band.eq(band)]
            if set(selected.country) != set(q.country):
                raise AssertionError("Forest grouping and scatter country samples differ.")
        block = summaries.loc[summaries.grouping.eq(MODERATORS[variable])]
        if not np.allclose(block.empowerment_reference, selected.v2x_gender.mean()):
            raise AssertionError("Forest and scatter empowerment references differ.")
        if not block.df.eq(block.countries - 2).all():
            raise AssertionError("Adjusted forest intervals use the wrong degrees of freedom.")
        alignment[variable] = dict(countries=len(selected), respondents=int(selected.n.sum()),
                                   country_codes=sorted(selected.country),
                                   empowerment_reference=float(selected.v2x_gender.mean()))
    write_json(dict(status="VERIFIED", matched_samples=alignment,
                    individual_controls_shared=CONTROLS, respondent_weights_shared="Unit weights",
                    knots_shared=protocol["knots"], gradient_shared=protocol["gradient"],
                    non_gdp_macro_controls_shared=["v2x_gender"],
                    forest="Separate group REML at one common empowerment reference per grouping",
                    scatter="Continuous moderator REML additionally controlling log GDP and its square",
                    country_weight_formula_shared="1 / (gradient_sampling_variance + REML_tau_squared)",
                    country_weight_values="Re-estimated for each group or regression"),
               RESULTS / "figure_method_alignment.json")
    validation = dict(status="VERIFIED", outcome_items=list(OUTCOME_ITEMS),
                      knots=protocol["knots"], common_reference_weight_sum=float(reference.sum()),
                      country_slope_tests=len(country), pooled_slope_tests=len(pooled),
                      pooled_joint_tests=len(joints), common_samples_verified=True,
                      independent_meta_error=float(country.independent_coefficient_error.max()),
                      script_sha256=sha256(Path(__file__)),
                      dependencies=dict(python=sys.version.split()[0], numpy=np.__version__,
                                        pandas=pd.__version__, scipy=__import__("scipy").__version__))
    write_json(validation, RESULTS / "validation.json")


def write_summary(country, pooled, joints, protocol):
    lines = ["# TGH economic gender zero-sum beliefs: items 1+3", "",
             f"Eligible reference sample: {protocol['respondents']:,} respondents in "
             f"{protocol['countries']} countries/territories. Quantile knots: {protocol['knots']}.", "",
             "The predictor is subjective social status (0-10), not household income. "
             "Effects below are changes in the reference-weighted status-ZSM slope per five "
             "Gini points, adjusted for log GDP, its square and national women's political empowerment.", ""]
    for title, frame in [("Country-gradient REML", country), ("Pooled country-fixed-effects model", pooled)]:
        lines += ["## " + title, "", "| Moderator | Status range | Countries | N | Effect | 95% CI | p | Prior-family q |",
                  "|---|---|---:|---:|---:|---|---:|---:|"]
        for r in frame.itertuples():
            lines.append(f"| {MODERATORS[r.variable]} | {r.band} | {r.countries} | {r.respondents:,} | "
                         f"{r.estimate:.5f} | [{r.lo:.5f}, {r.hi:.5f}] | {r.p:.4g} | {r.q_previous_family:.4g} |")
        lines.append("")
    lines += ["## Pooled joint tests of the three spline-interaction terms", "",
              "| Moderator | F | df | p | Prior-family q |", "|---|---:|---|---:|---:|"]
    for r in joints.itertuples():
        lines.append(f"| {MODERATORS[r.variable]} | {r.F:.4f} | {r.df1}, {r.df2} | "
                     f"{r.p:.4g} | {r.q_previous_family:.4g} |")
    lines += ["", "## Interpretation and provenance", "",
              "This specification was selected after exploratory outcome/method comparisons. "
              "The retained q values preserve correction across the original 48 slope tests "
              "(country and pooled families separately) and eight pooled joint tests. "
              "These are exploratory associations, with inference accounting for the original comparison families.", "",
              "Reference weights summarize one common status distribution; they are not survey "
              "weights. Respondent regressions use unit weights. Country-specific first-stage controls "
              "are followed by REML with HC1 sampling covariance and modified Knapp-Hartung intervals. "
              "Forest group summaries additionally control women's political empowerment and report "
              "predictions at a common empowerment reference within each grouping. The grouping "
              "samples exactly match the corresponding continuous country regressions; GDP and "
              "its square are included only in the continuous regressions. "
              "The pooled analysis instead shares individual control coefficients and uses country "
              "fixed intercepts with CR1 country-clustered intervals. Both results are retained.", "",
              "Conditional curves are expressed relative to status 5 within each macro condition. "
              "A common anchor does not imply equal absolute ZSM. Macro variables refer to 2019; "
              "country-specific fieldwork dates are unavailable. These convenience-sample associations "
              "do not identify causal effects.", ""]
    (RESULTS / "analysis_summary.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    data, reference, knots, protocol = prepare()
    stage = country_gradients(data, reference, knots)
    country = country_meta(stage)
    country_forest(stage)
    pooled, joints = pooled_models(data, reference, knots)
    validate(country, pooled, joints, protocol, reference)
    write_summary(country, pooled, joints, protocol)
    print("Country REML", flush=True)
    print(country[["variable", "band", "countries", "respondents", "estimate", "p"]].to_string(index=False))
    print("Pooled FE", flush=True)
    print(pooled[["variable", "band", "estimate", "p"]].to_string(index=False))
    print(f"Results saved to {RESULTS}", flush=True)


if __name__ == "__main__":
    main()
