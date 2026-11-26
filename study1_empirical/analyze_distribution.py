import os, sys

for _thread in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[_thread] = "1"
sys.dont_write_bytecode = True
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path

"""Gini/redistribution, country forest, table export and specification checks."""
# %% Parameters
RUN_DISTRIBUTIONAL_MODELS = True
RUN_COUNTRY_FOREST = True
EXPORT_MANUSCRIPT_TABLES = True
RUN_SPECIFICATION_AUDIT = True
import analyze_nonlinearity as u

distribution = sys.modules[__name__]
sys.modules["analyze_distribution"] = distribution

import numpy as np
import pandas as pd
from scipy import stats
import json
import textwrap

"""Random-effects meta-regression with REML and modified Knapp-Hartung inference."""
from scipy import optimize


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


def country_design(q, variable, adjust_gdp=True, gdp_degree=2, center=None, gdp_center=None):
    center = float(q[variable].mean()) if center is None else center
    gdp_center = float(q.log_gdp.mean()) if gdp_center is None else gdp_center
    x = np.c_[np.ones(len(q)), (q[variable] - center) / 5.0]
    names = ["Intercept", "moderator"]
    if adjust_gdp:
        x = np.c_[x, q.log_gdp - gdp_center]
        names.append("log_gdp")
    if gdp_degree == 2:
        x = np.c_[x, (q.log_gdp - gdp_center) ** 2]
        names.append("log_gdp_squared")
    elif gdp_degree != 1:
        raise ValueError("GDP degree must be one or two.")
    return (x, names)


def fit_country(
    q,
    variable,
    adjust_gdp=True,
    moderator_term="distributional_measure_per_5",
    unit="Per 5 Gini points",
    gdp_degree=2,
):
    center = float(q[variable].mean())
    gdp_center = float(q.log_gdp.mean())
    x, names = country_design(q, variable, adjust_gdp, gdp_degree, center, gdp_center)
    gradients = q.estimate.to_numpy()
    sampling_variances = q.variance.to_numpy()
    f = reml(gradients, x, sampling_variances)
    baseline_design = x[:, [name != "moderator" for name in names]]
    baseline_tau2 = reml(gradients, baseline_design, sampling_variances)["tau2"]
    reduction_pct = 100 * (1 - f["tau2"] / baseline_tau2) if baseline_tau2 > 0 else np.nan
    beta = f["beta"]
    cov = f["covariance"]
    se = np.sqrt(np.diag(cov))
    critical = stats.t.ppf(0.975, f["df"])
    names[1] = moderator_term
    coefs = []
    for j, name in enumerate(names):
        coefs.append(
            dict(
                term=name,
                estimate=float(beta[j]),
                se=float(se[j]),
                lo=float(beta[j] - critical * se[j]),
                hi=float(beta[j] + critical * se[j]),
                p=float(2 * stats.t.sf(abs(beta[j] / se[j]), f["df"])),
            )
        )
    result = dict(
        variable=variable,
        band=q.band.iloc[0],
        countries=len(q),
        respondents=int(q.n.sum()),
        **{k: v for k, v in coefs[1].items() if k != "term"},
        tau2=f["tau2"],
        tau2_without_moderator=baseline_tau2,
        variance_reduction_pct=reduction_pct,
        kh_scale=f["kh_scale"],
        df=f["df"],
        qe=f["qe"],
        rmse=f["rmse"],
        moderator_center=center,
        log_gdp_center=gdp_center,
        unit=unit,
        gdp_degree=gdp_degree,
        method="REML random-effects meta-regression",
        inference="Modified Knapp-Hartung; t(K-p)",
    )
    weights = q[["country", "n", "estimate", "variance"]].copy()
    weights["meta_weight"] = f["weights"]
    weights["weight_proportion"] = f["weights"] / f["weights"].sum()
    weights["fitted"] = x @ beta
    weights["residual"] = q.estimate.to_numpy() - x @ beta
    weights["standardized_residual"] = weights.residual / np.sqrt(q.variance.to_numpy() + f["tau2"])
    return (result, beta, cov, coefs, weights)


"""Shared country-specific RCS estimation and covariances of income gradients."""

BANDS = {
    "Income 1-10": np.arange(1.0, 11.0),
    "Income 1-5": np.arange(1.0, 6.0),
    "Income 6-10": np.arange(6.0, 11.0),
}
CONTROL_DOMAINS = u.CONTROL_DOMAINS
MAX_UNAVAILABLE_DOMAINS = u.MAX_UNAVAILABLE_DOMAINS
available_country_sample = u.available_country_sample


def country_model(q, controls=None):
    controls = u.study_controls() if controls is None else list(controls)
    extra = q[controls]
    extra = extra.loc[:, extra.max() - extra.min() > 1e-10]
    names = ["Intercept"] + u.RB + list(extra)
    x = np.c_[np.ones(len(q)), u.spline(q.income), extra.to_numpy(float)]
    w = q.weight.to_numpy(float, copy=True)
    w /= w.mean()
    y = q.zsm.to_numpy(float)
    scales = np.sqrt(np.average(x * x, weights=w, axis=0))
    xs = x / scales
    if np.linalg.matrix_rank(xs) != len(names):
        raise ValueError("Country-specific design is rank deficient.")
    bread = np.linalg.inv(xs.T * w @ xs)
    b_scaled = bread @ (xs.T * w @ y)
    residual = y - xs @ b_scaled
    leverage = w * np.einsum("ij,jk,ik->i", xs, bread, xs)
    scores = xs * (w * residual)[:, None]
    cov = bread @ scores.T @ scores @ bread * len(q) / (len(q) - len(names))
    beta = b_scaled / scales
    cov = cov / scales[:, None] / scales[None, :]
    sse = float(np.dot(w, residual**2))
    sst = float(np.dot(w, (y - np.average(y, weights=w)) ** 2))
    return dict(
        beta=beta,
        covariance=cov,
        terms=names,
        df=len(q) - len(names),
        r2=1 - sse / sst,
        adjusted_r2=1 - sse / (len(q) - len(names)) / (sst / (len(q) - 1)),
        rmse=np.sqrt(sse / w.sum()),
        profile=np.average(x, weights=w, axis=0),
        kish_effective_n=w.sum() ** 2 / (w @ w),
        leverage_max=float(leverage.max()),
    )


def gradient_vectors(terms):
    result = {}
    for band, grid in BANDS.items():
        z = grid - grid.mean()
        L = np.zeros(len(terms))
        L[1:4] = z @ u.spline(grid) / (z @ z)
        result[band] = L
    return result


def country_gradients(data, controls=None, context_columns=(), min_n=100, min_categories=8):
    controls = u.study_controls() if controls is None else list(controls)
    rows, covariances, coefficients, exclusions, fits = ([], [], [], [], [])
    for country, q in data.groupby("country", sort=True):
        if len(q) < min_n or q.income.nunique() < min_categories:
            exclusions.append(
                dict(
                    country=country,
                    n=len(q),
                    categories=q.income.nunique(),
                    reason="Insufficient complete respondents or income-category coverage",
                )
            )
            continue
        f = country_model(q, controls)
        vectors = gradient_vectors(f["terms"])
        context = {col: float(q[col].iloc[0]) for col in context_columns}
        for band, L in vectors.items():
            variance = float(L @ f["covariance"] @ L)
            rows.append(
                dict(
                    country=country,
                    n=len(q),
                    year=int(q.year.iloc[0]),
                    band=band,
                    estimate=float(L @ f["beta"]),
                    variance=variance,
                    se=np.sqrt(variance),
                    **context,
                )
            )
        for band1, L in vectors.items():
            for band2, Q in vectors.items():
                covariances.append(
                    dict(
                        country=country,
                        band1=band1,
                        band2=band2,
                        covariance=float(L @ f["covariance"] @ Q),
                    )
                )
        for j, term in enumerate(f["terms"]):
            coefficients.append(
                dict(
                    country=country,
                    n=len(q),
                    term=term,
                    estimate=float(f["beta"][j]),
                    se=float(np.sqrt(max(0.0, f["covariance"][j, j]))),
                    identified=True,
                    unidentified_reason="",
                )
            )
        for term in set(controls) - set(f["terms"]):
            assert q[term].isna().all() or q[term].max() - q[term].min() <= 1e-10
            coefficients.append(
                dict(
                    country=country,
                    n=len(q),
                    term=term,
                    estimate=np.nan,
                    se=np.nan,
                    identified=False,
                    unidentified_reason=(
                        "Country-wide unavailable"
                        if q[term].isna().all()
                        else "Constant among retained respondents"
                    ),
                )
            )
        fits.append(
            dict(
                country=country,
                n=len(q),
                parameters=len(f["terms"]),
                r2=f["r2"],
                adjusted_r2=f["adjusted_r2"],
                rmse=f["rmse"],
                kish_effective_n=f["kish_effective_n"],
            )
        )
    return (
        pd.DataFrame(rows),
        pd.DataFrame(covariances),
        pd.DataFrame(coefficients),
        pd.DataFrame(exclusions),
        pd.DataFrame(fits),
    )


class DistributionAnalysis:
    """Distributional moderation and GDP-adjusted country-gradient models."""

    @staticmethod
    def macro_model(q, variable, equal=None):
        if equal is None:
            equal = DistributionAnalysis.COUNTRY_EQUAL_WEIGHT
        q = q.copy()
        countries = q.groupby("country")[variable].first()
        mean, sd = (countries.mean(), countries.std(ddof=0))
        q["moderator"] = (q[variable] - mean) / sd
        development = q.groupby("country").log_gdp.first().mean()
        q["development"] = q.log_gdp - development
        q["development2"] = q.development**2
        terms = u.RB + u.study_controls(DistributionAnalysis.CONTROL_IDEOLOGY)
        for base in u.RB:
            for context in ["moderator", "development", "development2"]:
                name = base + "_" + context
                q[name] = q[base] * q[context]
                terms.append(name)
        model = u.fit(q, terms, equal=equal)
        scalars = dict(
            mean=float(mean),
            sd=float(sd),
            min=float(countries.min()),
            max=float(countries.max()),
            development_center=float(development),
            q25=float(countries.quantile(0.25)),
            q75=float(countries.quantile(0.75)),
        )
        return (model, scalars)

    @staticmethod
    def country_gradients(data):
        estimate_gradients = country_gradients
        rows, _, _, excluded, _ = estimate_gradients(
            data,
            u.study_controls(DistributionAnalysis.CONTROL_IDEOLOGY),
            DistributionAnalysis.MODERATORS + ["log_gdp", "gini_mkt"],
            DistributionAnalysis.COUNTRY_MIN_N,
            DistributionAnalysis.COUNTRY_MIN_INCOME_CATEGORIES,
        )
        return (rows, excluded.to_dict("records"))

    @staticmethod
    def main():
        DistributionAnalysis.OUT.mkdir(parents=True, exist_ok=True)
        data = u.load_data()
        models, robust, summaries, tests, curves, gradients, direct = ({}, {}, [], [], [], [], [])
        for variable in DistributionAnalysis.MODERATORS:
            q, _ = distribution.available_country_sample(
                data,
                [variable, "log_gdp"],
                u.study_controls(DistributionAnalysis.CONTROL_IDEOLOGY),
                matrix_zeros=True, min_n=u.MIN_COUNTRY_N, min_categories=u.MIN_INCOME_CATEGORIES,
            )
            model, scalar = DistributionAnalysis.macro_model(q, variable)
            models[variable] = model
            summaries.append(
                dict(
                    variable=variable,
                    label=DistributionAnalysis.LABELS[variable],
                    n=model["n"],
                    countries=model["g"],
                    **scalar,
                )
            )
            tests.append(
                dict(variable=variable, **u.joint(model, [b + "_moderator" for b in u.RB]))
            )
            targets = [
                max(-1.0, (scalar["min"] - scalar["mean"]) / scalar["sd"]),
                min(1.0, (scalar["max"] - scalar["mean"]) / scalar["sd"]),
            ]
            grid = np.linspace(1.0, 10.0, DistributionAnalysis.CURVE_POINTS)
            for condition, target in zip(["-1 SD", "+1 SD"], targets):
                for income in grid:
                    basis = u.spline(income)
                    override = dict(zip(u.RB, basis))
                    override.update({b + "_moderator": x * target for b, x in zip(u.RB, basis)})
                    override.update({b + "_development": 0.0 for b in u.RB})
                    override.update({b + "_development2": 0.0 for b in u.RB})
                    row = u.prediction(
                        model,
                        override,
                        variable=variable,
                        condition=condition,
                        income=income,
                        actual_value=scalar["mean"] + target * scalar["sd"],
                    )
                    L = np.zeros(len(model["terms"]))
                    delta = basis - u.spline(1.0)
                    for j, term in enumerate(u.RB):
                        L[model["terms"].index(term)] = delta[j]
                        L[model["terms"].index(term + "_moderator")] = delta[j] * target
                    relative = u.estimate(model, L)
                    row.update(
                        {f"relative_{k}": relative[k] for k in ["estimate", "se", "lo", "hi"]}
                    )
                    curves.append(row)
            for method in ["adjacent", "ols"]:
                differences = {}
                for band in u.BANDS:
                    vectors = []
                    for condition, target in zip(["-1 SD", "+1 SD"], targets):
                        L = u.band_vector(model, band, "moderator", target, method)
                        vectors.append(L)
                        gradients.append(
                            dict(
                                variable=variable,
                                method=method,
                                band=band,
                                condition=condition,
                                **u.estimate(model, L),
                            )
                        )
                    L = vectors[1] - vectors[0]
                    differences[band] = L
                    direct.append(
                        dict(
                            variable=variable,
                            method=method,
                            band=band,
                            comparison="Higher minus lower moderator",
                            **u.estimate(model, L),
                        )
                    )
                L = differences["Income 1-5"] - differences["Income 6-10"]
                direct.append(
                    dict(
                        variable=variable,
                        method=method,
                        band="Lower minus upper",
                        comparison="Direct between-band moderation contrast",
                        **u.estimate(model, L),
                    )
                )
            if DistributionAnalysis.RUN_COMMON_SAMPLE:
                shared, _ = distribution.available_country_sample(
                    data,
                    DistributionAnalysis.MODERATORS + ["log_gdp"],
                    u.study_controls(DistributionAnalysis.CONTROL_IDEOLOGY),
                    matrix_zeros=True, min_n=u.MIN_COUNTRY_N, min_categories=u.MIN_INCOME_CATEGORIES,
                )
                robust[variable + "_common_sample"] = DistributionAnalysis.macro_model(
                    shared, variable
                )[0]
        u.export_models(DistributionAnalysis.OUT, models)
        u.export_models(DistributionAnalysis.OUT / "Robustness", robust)
        u.write_csv(summaries, DistributionAnalysis.OUT / "moderator_scaling.csv")
        u.write_csv(curves, DistributionAnalysis.OUT / "conditional_curves.csv")
        u.write_csv(gradients, DistributionAnalysis.OUT / "conditional_gradients.csv")
        direct = pd.DataFrame(direct)
        primary = direct.method.eq("adjacent") & direct.band.ne("Lower minus upper")
        direct["q_fdr_primary"] = np.nan
        direct.loc[primary, "q_fdr_primary"] = u.bh(direct.loc[primary, "p"])
        u.write_csv(direct, DistributionAnalysis.OUT / "moderation_contrasts.csv")
        tests = pd.DataFrame(tests)
        tests["q_fdr"] = u.bh(tests.p)
        u.write_csv(tests, DistributionAnalysis.OUT / "joint_tests.csv")
        if DistributionAnalysis.RUN_COUNTRY_META_REGRESSION:
            national, coverage = distribution.available_country_sample(
                data, ["log_gdp"], u.study_controls(DistributionAnalysis.CONTROL_IDEOLOGY)
            )
            coverage.to_csv(DistributionAnalysis.OUT / "country_control_coverage.csv", index=False)
            stage, excluded = DistributionAnalysis.country_gradients(national)
            u.write_csv(stage, DistributionAnalysis.OUT / "country_gradients.csv")
            estimates, meta_curves, points, meta_coefs, meta_weights = ([], [], [], [], [])
            for variable in DistributionAnalysis.MODERATORS:
                for band in ["Income 1-10", *u.BANDS]:
                    q = stage.loc[stage.band.eq(band)].dropna(subset=[variable]).copy()
                    result, b, cov, coefs, weights = distribution.fit_country(q, variable)
                    meta_coefs.extend((dict(variable=variable, band=band, **r) for r in coefs))
                    meta_weights.extend(
                        weights.assign(variable=variable, band=band).to_dict("records")
                    )
                    print(
                        "REML country model:",
                        variable,
                        band,
                        "K=",
                        len(q),
                        "p=",
                        result["p"],
                        flush=True,
                    )
                    estimates.append(result)
                    g = q.log_gdp - result["log_gdp_center"]
                    adjusted = q.estimate - b[2] * g - b[3] * g**2
                    points += [
                        dict(
                            variable=variable,
                            band=band,
                            country=r.country,
                            n=r.n,
                            x=r[variable],
                            y=float(adjusted.loc[ix]),
                        )
                        for ix, r in q.iterrows()
                    ]
                    values = np.linspace(q[variable].min(), q[variable].max(), 150)
                    x = np.column_stack(
                        [
                            np.ones(len(values)),
                            (values - result["moderator_center"]) / 5,
                            np.zeros(len(values)),
                            np.zeros(len(values)),
                        ]
                    )
                    mu = x @ b
                    se = np.sqrt(np.einsum("ij,jk,ik->i", x, cov, x))
                    critical = stats.t.ppf(0.975, result["df"])
                    meta_curves += [
                        dict(
                            variable=variable,
                            band=band,
                            x=value,
                            estimate=mean,
                            se=error,
                            lo=mean - critical * error,
                            hi=mean + critical * error,
                        )
                        for value, mean, error in zip(values, mu, se)
                    ]
            estimates = pd.DataFrame(estimates)
            estimates["q_fdr_six_tests"] = u.bh(estimates.p)
            u.write_csv(estimates, DistributionAnalysis.OUT / "country_meta_regressions.csv")
            u.write_csv(meta_curves, DistributionAnalysis.OUT / "country_meta_curves.csv")
            u.write_csv(points, DistributionAnalysis.OUT / "country_meta_points.csv")
            u.write_csv(meta_coefs, DistributionAnalysis.OUT / "country_meta_coefficients.csv")
            u.write_csv(meta_weights, DistributionAnalysis.OUT / "country_meta_weights.csv")
            u.write_json(excluded, DistributionAnalysis.OUT / "country_support_exclusions.json")
        identity = data.groupby("country")[["year", "gini_mkt", "gini_disp", "abs_red"]].first()
        identity["identity_error"] = identity.gini_mkt - identity.gini_disp - identity.abs_red
        u.write_csv(identity.reset_index(), DistributionAnalysis.OUT / "gini_identity_audit.csv")
        u.write_json(
            dict(
                models="Separate disposable-Gini and absolute-redistribution RCS interactions; not entered jointly",
                market_gini_control=False,
                development="Centered log real PPP GDP per capita and its square, each interacting with every income-RCS basis",
                main_effects="Country fixed effects absorb time-invariant country main effects",
                individual_controls="Age/age squared, sex, education, marital and employment status, and linear ideology; omit wholly unavailable domains only within that country",
                uncertainty="Original-survey-weight WLS with country-clustered CR1; SWIID point estimates",
                distribution="Dispersion and redistribution are objective distributional measures, not perceived fairness",
                primary_gradient="Average adjacent-category association within income 1-5 and 6-10",
                country_check="Random-effects meta-regression adjusting log GDP; REML heterogeneity and modified Knapp-Hartung intervals",
                country_equal=DistributionAnalysis.COUNTRY_EQUAL_WEIGHT,
                country_exclusions=[],
                country_control_policy="At most two wholly unavailable domains omitted per country",
                country_check_gradient="OLS slope through all integer-position RCS predictions in each band",
            ),
            DistributionAnalysis.OUT / "design.json",
        )
        print(pd.DataFrame(summaries).to_string(index=False), flush=True)
        print(direct.loc[direct.method.eq("adjacent")].to_string(index=False), flush=True)


DistributionAnalysis.CONTROL_IDEOLOGY = True
DistributionAnalysis.COUNTRY_EQUAL_WEIGHT = False
DistributionAnalysis.RUN_COMMON_SAMPLE = True
DistributionAnalysis.RUN_COUNTRY_META_REGRESSION = True
DistributionAnalysis.CURVE_POINTS = 181
DistributionAnalysis.COUNTRY_MIN_N = 100
DistributionAnalysis.COUNTRY_MIN_INCOME_CATEGORIES = 8
DistributionAnalysis.MODERATORS = ["gini_disp", "abs_red"]
sys.path.insert(0, str(Path(__file__).resolve().parent))
DistributionAnalysis.ROOT = Path(__file__).resolve().parent
DistributionAnalysis.OUT = DistributionAnalysis.ROOT / "Results" / "Fairness"
DistributionAnalysis.LABELS = {
    "gini_disp": "Disposable-income Gini",
    "abs_red": "Absolute redistribution",
}


class CountryForest:
    """Independent country profiles and descriptive forest summaries."""

    @staticmethod
    def interval(estimate, se, df):
        result = dict(
            estimate=float(estimate),
            se=float(se),
            df=int(df),
            p=float(2 * stats.t.sf(abs(estimate / se), df)) if se > 0 else np.nan,
        )
        for level in CountryForest.CONFIDENCE_LEVELS:
            q = float(stats.t.ppf((1 + level) / 2, df))
            suffix = str(int(round(100 * level)))
            result["lo" + suffix] = float(estimate - q * se)
            result["hi" + suffix] = float(estimate + q * se)
        result["lo"], result["hi"] = (result["lo95"], result["hi95"])
        return result

    @staticmethod
    def country_model(q):
        estimate_country_model = country_model
        return estimate_country_model(q, u.study_controls(CountryForest.CONTROL_IDEOLOGY))

    @staticmethod
    def summarize(countries, gradients, selected, row_id, label, grouping, order):
        """REML pooling of country slopes with modified Knapp-Hartung intervals."""
        selected = list(selected)
        meta = countries.set_index("country").loc[selected]
        results = []
        for band in CountryForest.BANDS:
            q = gradients[gradients.country.isin(selected) & gradients.band.eq(band)]
            if len(q) != len(selected) or len(q) < 2:
                raise ValueError("A summary requires at least two matched countries.")
            fit = distribution.reml(
                q.estimate.to_numpy(), np.ones((len(q), 1)), q.variance.to_numpy()
            )
            se = float(np.sqrt(fit["covariance"][0, 0]))
            results.append(
                dict(
                    row_id=row_id,
                    label=label,
                    grouping=grouping,
                    order=order,
                    countries=len(q),
                    n=int(meta.n.sum()),
                    band=band,
                    country_weights="REML inverse total variance",
                    tau2=fit["tau2"],
                    **CountryForest.interval(float(fit["beta"][0]), se, fit["df"]),
                )
            )
        return results

    @staticmethod
    def main():
        CountryForest.OUT.mkdir(parents=True, exist_ok=True)
        (CountryForest.OUT / "models").mkdir(exist_ok=True)
        data = u.load_data()
        complete, coverage = distribution.available_country_sample(
            data, controls=u.study_controls(CountryForest.CONTROL_IDEOLOGY)
        )
        coverage.to_csv(CountryForest.OUT / "country_control_coverage.csv", index=False)
        rows, country_rows, coefs, predictions, exclusions = ([], [], [], [], [])
        for country, raw in data.groupby("country", sort=True):
            q = complete[complete.country.eq(country)]
            if (
                len(q) < CountryForest.MIN_COUNTRY_N
                or q.income.nunique() < CountryForest.MIN_INCOME_CATEGORIES
            ):
                exclusions.append(
                    dict(
                        country=country,
                        raw_n=len(raw),
                        complete_n=len(q),
                        income_categories=int(q.income.nunique()),
                        reason="Insufficient complete cases or income-category coverage",
                        ideology_valid_n=int(raw.ideology.notna().sum()),
                    )
                )
                continue
            f = CountryForest.country_model(q)
            name = CountryForest.NAMES.get(country)
            if not name:
                names = q.country_name.dropna()
                name = str(names.iloc[0]) if len(names) else country
            years = sorted(q.year.dropna().unique().tolist())
            if len(years) != 1:
                raise ValueError("Expected one WVS6 survey year per country.")
            country_rows.append(
                dict(
                    country=country,
                    country_name=name,
                    n=len(q),
                    year=int(years[0]),
                    income_categories=int(q.income.nunique()),
                    income_min=float(q.income.min()),
                    income_max=float(q.income.max()),
                    gdp=float(q.gdp.iloc[0]),
                    gini=float(q[CountryForest.GINI_VARIABLE].iloc[0]),
                    redistribution=float(q[CountryForest.REDISTRIBUTION_VARIABLE].iloc[0]),
                    r2=f["r2"],
                    adjusted_r2=f["adjusted_r2"],
                    rmse=f["rmse"],
                    parameters=len(f["terms"]),
                    kish_effective_n=f["kish_effective_n"],
                    leverage_max=f["leverage_max"],
                )
            )
            for band, grid in CountryForest.BANDS.items():
                centered = grid - grid.mean()
                L = np.zeros(len(f["terms"]))
                L[1:4] = centered @ u.spline(grid) / (centered @ centered)
                estimate = float(L @ f["beta"])
                se = float(np.sqrt(max(0.0, L @ f["covariance"] @ L)))
                rows.append(
                    dict(
                        country=country,
                        country_name=name,
                        year=int(years[0]),
                        n=len(q),
                        band=band,
                        variance=se**2,
                        extrapolated=bool(
                            grid.min() < q.income.min() or grid.max() > q.income.max()
                        ),
                        observed_categories_in_band=int(
                            q.loc[q.income.between(grid.min(), grid.max()), "income"].nunique()
                        ),
                        **CountryForest.interval(estimate, se, f["df"]),
                    )
                )
            for j, term in enumerate(f["terms"]):
                se = float(np.sqrt(max(0.0, f["covariance"][j, j])))
                coefs.append(
                    dict(
                        country=country,
                        term=term,
                        **CountryForest.interval(f["beta"][j], se, f["df"]),
                    )
                )
            for income in range(1, 11):
                profile = f["profile"].copy()
                profile[1:4] = u.spline(income)
                predictions.append(
                    dict(
                        country=country,
                        income=income,
                        estimate=float(profile @ f["beta"]),
                        se=float(np.sqrt(max(0.0, profile @ f["covariance"] @ profile))),
                    )
                )
            np.savez_compressed(
                CountryForest.OUT / "models" / f"{country}.npz",
                terms=np.array(f["terms"]),
                beta=f["beta"],
                covariance=f["covariance"],
                df=f["df"],
            )
        countries, gradients = (pd.DataFrame(country_rows), pd.DataFrame(rows))
        order = (
            gradients[gradients.band.eq("Income 1-10")]
            .sort_values(["estimate", "country"])
            .country.tolist()
        )
        rank = {country: i + 1 for i, country in enumerate(order)}
        countries["sort_rank"] = countries.country.map(rank)
        gradients["sort_rank"] = gradients.country.map(rank)
        summaries = CountryForest.summarize(
            countries, gradients, countries.country, "all", "All countries", "All countries", 0
        )
        thresholds = []
        groupings = [
            ("gdp", "GDP per capita", ["Low", "Middle", "High"], "tertile"),
            ("gini", "Disposable-income Gini", ["Low", "Middle", "High"], "tertile"),
            ("redistribution", "Absolute redistribution", ["Low", "High"], "group"),
        ]
        for variable, label, levels, suffix in groupings:
            valid = countries[variable].notna()
            if variable in ["redistribution", "gini"]:
                valid &= countries.gdp.notna()
            groups, edges = pd.qcut(
                countries.loc[valid, variable], len(levels), labels=levels, retbins=True
            )
            countries.loc[valid, variable + "_" + suffix] = groups.astype(object)
            for i, group in enumerate(levels):
                selected = countries.loc[countries[variable + "_" + suffix].eq(group), "country"]
                summaries.extend(
                    CountryForest.summarize(
                        countries,
                        gradients,
                        selected,
                        variable + "_" + group.lower(),
                        group,
                        label,
                        i + 1,
                    )
                )
                values = countries.loc[countries.country.isin(selected), variable]
                thresholds.append(
                    dict(
                        variable=variable,
                        grouping=label,
                        group=group,
                        countries=len(selected),
                        n=int(countries.loc[countries.country.isin(selected), "n"].sum()),
                        lower_cut=float(edges[i]),
                        upper_cut=float(edges[i + 1]),
                        observed_min=float(values.min()),
                        observed_max=float(values.max()),
                    )
                )
        countries.sort_values("sort_rank").to_csv(
            CountryForest.OUT / "country_samples.csv", index=False
        )
        gradients.sort_values(["sort_rank", "band"]).to_csv(
            CountryForest.OUT / "country_gradients.csv", index=False
        )
        pd.DataFrame(summaries).to_csv(CountryForest.OUT / "summary_gradients.csv", index=False)
        pd.DataFrame(thresholds).to_csv(CountryForest.OUT / "group_definitions.csv", index=False)
        pd.DataFrame(coefs).to_csv(CountryForest.OUT / "regression_coefficients.csv", index=False)
        pd.DataFrame(predictions).to_csv(CountryForest.OUT / "country_predictions.csv", index=False)
        (CountryForest.OUT / "exclusions.json").write_text(
            json.dumps(exclusions, indent=2), encoding="utf-8"
        )
        design = dict(
            data="WVS Wave 6, same prepared cache as current Study1 analyses",
            outcome="ZSM=11-V101; 1-10 scale",
            income="Reported income category 1-10; not monetary income or population deciles",
            model="Separate survey-weighted RCS per country; knots 1,4,6,8",
            controls="Age/age squared, sex, education, marital/employment status and ideology; wholly unavailable domains omitted only within the affected country",
            country_intervals="HC1 covariance; t(n-parameters), 90/95/99 percent intervals",
            gradient="OLS line through fitted RCS values at every integer category in each income range",
            summary="REML random-effects pooled country gradients; inverse sampling-plus-heterogeneity variance weights",
            summary_intervals="Modified Knapp-Hartung covariance; t(K-1) for intercept-only pooled estimates",
            summary_interpretation="Pooled adjusted country gradients; GDP/Gini/redistribution strata are not GDP-adjusted moderation regressions",
            figure_scales="Separate horizontal axes for summary and individual-country sections",
            grouping="Country-level GDP/Gini terciles and redistribution median split, using available context; Gini and redistribution additionally require GDP coverage; identical values are never separated",
            gini_variable=CountryForest.GINI_VARIABLE,
            gdp_variable="Real PPP GDP per capita from existing survey-year country linkage",
            redistribution_variable=CountryForest.REDISTRIBUTION_VARIABLE,
            redistribution_unit="Market-minus-disposable Gini difference in Gini points",
            sort="Ascending Income 1-10 slope; same order in all three columns",
            country_count=len(countries),
            n=int(countries.n.sum()),
            gdp_countries=int(countries.gdp.notna().sum()),
            gini_countries=int((countries.gini.notna() & countries.gdp.notna()).sum()),
            gini_available_countries=int(countries.gini.notna().sum()),
            redistribution_countries=int(
                (countries.redistribution.notna() & countries.gdp.notna()).sum()
            ),
            confidence_levels=CountryForest.CONFIDENCE_LEVELS,
            min_n=CountryForest.MIN_COUNTRY_N,
            min_income_categories=CountryForest.MIN_INCOME_CATEGORIES,
        )
        (CountryForest.OUT / "design.json").write_text(
            json.dumps(design, indent=2), encoding="utf-8"
        )
        print(
            f"Countries={len(countries)}, N={int(countries.n.sum()):,}, GDP={countries.gdp.notna().sum()}, Gini={countries.gini.notna().sum()}"
        )
        print(pd.DataFrame(thresholds).to_string(index=False))
        print("Excluded countries:", len(exclusions), flush=True)


CountryForest.CONTROL_IDEOLOGY = True
CountryForest.MIN_COUNTRY_N = 100
CountryForest.MIN_INCOME_CATEGORIES = 8
CountryForest.GINI_VARIABLE = "gini_disp"
CountryForest.REDISTRIBUTION_VARIABLE = "abs_red"
CountryForest.CONFIDENCE_LEVELS = [0.9, 0.95, 0.99]
for CountryForest._key in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[CountryForest._key] = "1"
sys.dont_write_bytecode = True
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent))
CountryForest.ROOT = Path(__file__).resolve().parent
CountryForest.OUT = CountryForest.ROOT / "Results/CountryForest"
CountryForest.BANDS = {
    "Income 1-10": np.arange(1.0, 11.0),
    "Income 1-5": np.arange(1.0, 6.0),
    "Income 6-10": np.arange(6.0, 11.0),
}
CountryForest.NAMES = {
    "AZE": "Azerbaijan",
    "DZA": "Algeria",
    "HTI": "Haiti",
    "LBY": "Libya",
    "TTO": "Trinidad and Tobago",
    "KOR": "South Korea",
    "PSE": "Palestinian territories",
    "TWN": "Taiwan",
    "YEM": "Yemen",
}


class TableExports:
    """Manuscript table export from saved numerical results."""

    @staticmethod
    def cell(row):
        p = row.p
        stars = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
        star = "^{" + stars + "}" if stars else ""
        return "\\shortstack{$" + f"{row.estimate:.3f}" + star + "$\\\\$(" + f"{row.se:.3f}" + ")$}"

    @staticmethod
    def regression_table(
        filename, caption, label, coefs, models, headings, fits, notes, extra_covariates=()
    ):
        n = len(models)
        layout = (
            "@{}>{\\raggedright\\arraybackslash}p{.38\\linewidth}*{"
            + str(n)
            + "}{>{\\centering\\arraybackslash}p{\\dimexpr(.62\\linewidth-"
            + str(2 * n)
            + "\\tabcolsep)/"
            + str(n)
            + "\\relax}}@{}"
        )
        header = " & " + " & ".join(headings) + " \\\\"
        lines = [
            "\\begingroup\\fontsize{7.5}{8.5}\\selectfont\\setlength{\\tabcolsep}{3pt}\\renewcommand{\\arraystretch}{1.0}\\setlength{\\LTpre}{0pt}\\setlength{\\LTpost}{3pt}",
            "\\begin{longtable}{" + layout + "}",
            "\\caption{" + caption + "}\\label{" + label + "}\\\\",
            "\\toprule",
            header,
            "\\midrule\\endfirsthead",
            "\\caption[]{" + caption + " (continued)}\\\\",
            "\\toprule",
            header,
            "\\midrule\\endhead",
            "\\midrule\\multicolumn{"
            + str(n + 1)
            + "}{r}{\\footnotesize Continued on next page}\\\\\\endfoot",
            "\\bottomrule\\endlastfoot",
        ]
        terms = list(dict.fromkeys(coefs.term))
        controls = [x for x in u.study_controls() + list(extra_covariates) if x in terms]
        for title, subset in [
            ("Covariate estimates", controls),
            ("Focal estimates", [x for x in terms if x not in controls]),
        ]:
            lines.append("\\multicolumn{" + str(n + 1) + "}{l}{\\textit{" + title + "}}\\\\")
            for term in subset:
                cells = []
                for model in models:
                    q = coefs[coefs.model.eq(model) & coefs.term.eq(term)]
                    cells.append(TableExports.cell(q.iloc[0]) if len(q) else "\\textemdash")
                lines.append(
                    TableExports.LABELS.get(term, term.replace("_", "\\_"))
                    + " & "
                    + " & ".join(cells)
                    + " \\\\"
                )
            lines.append("\\midrule")
        for key, title in [
            ("n", "Respondents"),
            ("countries", "Countries"),
            ("r2", "$R^2$"),
            ("adjusted_r2", "Adjusted $R^2$"),
            ("within_r2", "Within-country $R^2$"),
            ("rmse", "RMSE"),
        ]:
            cells = []
            for model in models:
                value = fits[fits.model.eq(model)].iloc[0][key]
                cells.append(f"{int(value):,}" if key in ["n", "countries"] else f"{value:.3f}")
            lines.append(title + " & " + " & ".join(cells) + " \\\\")
        lines.extend(
            [
                "\\end{longtable}",
                "\\noindent\\scriptsize " + notes,
                "$^{*}p<.05$; $^{**}p<.01$; $^{***}p<.001$.",
                "\\par\\endgroup\\clearpage",
            ]
        )
        (TableExports.OUT / filename).write_text("\n".join(lines) + "\n", encoding="utf-8")

    @staticmethod
    def write_country_moderator_table():
        coefs = pd.read_csv(TableExports.RESULTS / "Moderators/regression_coefficients.csv")
        contrasts = pd.read_csv(TableExports.RESULTS / "Moderators/moderator_contrasts.csv")
        fits = pd.read_csv(TableExports.RESULTS / "Moderators/country_meta_regressions.csv")
        columns = [
            (v, b)
            for v in ["ilo_union_density", "findex_saving_2014"]
            for b in ["Income 1-10", "Income 1-5", "Income 6-10"]
        ]
        lines = [
            "\\begingroup\\fontsize{7.5}{8.5}\\selectfont\\setlength{\\tabcolsep}{3pt}\\renewcommand{\\arraystretch}{1.0}",
            "\\begin{longtable}{@{}>{\\raggedright\\arraybackslash}p{.28\\linewidth}*{6}{>{\\centering\\arraybackslash}p{\\dimexpr(.72\\linewidth-12\\tabcolsep)/6\\relax}}@{}}",
            "\\caption{Selected country-gradient moderator meta-regressions}\\label{tab:screen}\\\\",
            "\\toprule",
            " & \\multicolumn{3}{c}{Trade-union density} & \\multicolumn{3}{c}{Saving participation} \\\\",
            "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
            "Income range & 1--10 & 1--5 & 6--10 & 1--10 & 1--5 & 6--10 \\\\\\midrule\\endhead",
        ]
        for term, label in [
            ("log_gdp", "Log GDP per capita"),
            ("log_gdp_squared", "Log GDP per capita squared"),
            ("Intercept", "Intercept"),
        ]:
            cells = [
                TableExports.cell(
                    coefs[
                        (coefs.family == "Country")
                        & (coefs.variable == v)
                        & (coefs.band == b)
                        & (coefs.term == term)
                    ].iloc[0]
                )
                for v, b in columns
            ]
            lines.append(label + " & " + " & ".join(cells) + " \\\\")
        cells = [
            TableExports.cell(
                contrasts[
                    (contrasts.family == "Country")
                    & (contrasts.variable == v)
                    & (contrasts.band == b)
                ].iloc[0]
            )
            for v, b in columns
        ]
        lines.append("Moderator: $+1$ versus $-1$ SD & " + " & ".join(cells) + " \\\\\\midrule")
        for key, label in [
            ("respondents", "Respondents"),
            ("countries", "Countries"),
            ("tau2", "Residual heterogeneity $\\omega^2$"),
            ("rmse", "Country-gradient RMSE"),
        ]:
            values = []
            for v, b in columns:
                value = fits[(fits.variable == v) & (fits.band == b)].iloc[0][key]
                values.append(
                    f"{int(value):,}" if key in ["respondents", "countries"] else f"{value:.4f}"
                )
            lines.append(label + " & " + " & ".join(values) + " \\\\")
        values = [
            f"{contrasts[(contrasts.family == 'Country') & (contrasts.variable == v) & (contrasts.band == b)].iloc[0].q_fdr:.3f}"
            for v, b in columns
        ]
        lines.append("168-test BH $q$ & " + " & ".join(values) + " \\\\\\bottomrule")
        lines.extend(
            [
                "\\end{longtable}",
                "\\noindent\\scriptsize Each country receives an independent survey-weighted income RCS and available individual controls; wholly unavailable domains are omitted only within that country. Income slopes use all integer-position predictions in the indicated range. Second-stage regressions control centered log GDP and its square, with REML residual heterogeneity, inverse-total-variance country weights and modified Knapp--Hartung $t_{K-4}$ inference. Parentheses give standard errors. Covariate coefficients are shown above the focal higher-minus-lower contrast; individual country coefficients are supplied in Results/Moderators/country\\_control\\_coefficients.csv. Saving participation is the 2014 Findex share reporting saving. All 168 national contrasts enter the BH correction. $^{*}p<.05$; $^{**}p<.01$; $^{***}p<.001$.\\par\\endgroup\\clearpage",
            ]
        )
        (TableExports.OUT / "moderators.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    @staticmethod
    def main():
        TableExports.OUT.mkdir(exist_ok=True)
        notes = "Country-clustered standard errors are in parentheses. Original survey weights are retained. References: male, low education, married and full-time employment. Wholly unavailable control domains are omitted only within the affected country; all measured covariates require complete responses. "
        for name, caption, label, models, headings in [
            (
                "Adversity",
                "Material hardship and savings depletion as predictors of ZSM",
                "tab:adversity",
                ["food", "medical", "cash", "savings"],
                [
                    "\\shortstack{Food\\\\shortage}",
                    "\\shortstack{Medical\\\\shortage}",
                    "\\shortstack{Cash\\\\shortage}",
                    "\\shortstack{Savings\\\\status}",
                ],
            ),
            (
                "Satisfaction",
                "Financial dissatisfaction and the income--ZSM relationship",
                "tab:satisfaction",
                ["M1_linear", "M2_quadratic", "M3_interaction", "M4_rcs_interaction"],
                [
                    "\\shortstack{Linear\\\\additive}",
                    "\\shortstack{Quadratic\\\\additive}",
                    "\\shortstack{Quadratic\\\\interaction}",
                    "\\shortstack{Spline\\\\interaction}",
                ],
            ),
            (
                "Fairness",
                "Distributional moderators of the income--ZSM curve",
                "tab:distribution",
                ["gini_disp", "abs_red"],
                [
                    "\\shortstack{Disposable-income\\\\Gini}",
                    "\\shortstack{Absolute\\\\redistribution}",
                ],
            ),
        ]:
            path = TableExports.RESULTS / name
            coefs = pd.read_csv(path / "coefficients.csv")
            fits = pd.read_csv(path / "model_fit.csv")
            specific = (
                "Shortage reference: never; savings reference: saved money. The savings model also adjusts for all three shortages. "
                if name == "Adversity"
                else (
                    "FD is standardized within country. "
                    if name == "Satisfaction"
                    else "Each distributional moderator is standardized across countries; centered log GDP and its square interact with every income-spline basis. "
                )
            )
            TableExports.regression_table(
                name.lower() + ".tex",
                caption,
                label,
                coefs,
                models,
                headings,
                fits,
                (
                    notes
                    if name != "Fairness"
                    else "Country-clustered standard errors are in parentheses. Original survey weights are retained. Wholly unavailable control domains are omitted only within the affected country. "
                )
                + specific,
                extra_covariates=(
                    [b + suffix for suffix in ["_development", "_development2"] for b in u.RB]
                    if name == "Fairness"
                    else []
                ),
            )
        TableExports.write_country_moderator_table()
        meta = pd.read_csv(TableExports.RESULTS / "Fairness/country_meta_regressions.csv")
        coefs = pd.read_csv(TableExports.RESULTS / "Fairness/country_meta_coefficients.csv")
        columns = [
            (v, b)
            for v in ["gini_disp", "abs_red"]
            for b in ["Income 1-10", "Income 1-5", "Income 6-10"]
        ]
        lines = [
            "\\begingroup\\fontsize{7.5}{8.5}\\selectfont\\setlength{\\tabcolsep}{3pt}\\renewcommand{\\arraystretch}{1.0}\\setlength{\\LTpre}{0pt}\\setlength{\\LTpost}{3pt}",
            "\\begin{longtable}{@{}>{\\raggedright\\arraybackslash}p{.28\\linewidth}*{6}{>{\\centering\\arraybackslash}p{\\dimexpr(.72\\linewidth-12\\tabcolsep)/6\\relax}}@{}}",
            "\\caption{GDP-adjusted country-gradient random-effects meta-regressions}\\label{tab:countrymeta}\\\\",
            "\\toprule",
            " & \\multicolumn{3}{c}{Disposable-income Gini} & \\multicolumn{3}{c}{Redistribution} \\\\",
            "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
            "Income range & 1--10 & 1--5 & 6--10 & 1--10 & 1--5 & 6--10 \\\\\\midrule\\endhead",
        ]
        for term in ["log_gdp", "log_gdp_squared", "Intercept", "distributional_measure_per_5"]:
            cells = [
                TableExports.cell(
                    coefs[(coefs.variable == v) & (coefs.band == b) & (coefs.term == term)].iloc[0]
                )
                for v, b in columns
            ]
            lines.append(TableExports.LABELS[term] + " & " + " & ".join(cells) + " \\\\")
        lines.append("\\midrule")
        for term, title in [
            ("countries", "Countries"),
            ("tau2", "Residual between-country variance $\\widehat\\omega^2$"),
            ("variance_reduction_pct", "Variance reduction beyond GDP (\\%)"),
            ("rmse", "RMSE"),
            ("q_fdr_six_tests", "Focal-test FDR $q$"),
        ]:
            values = [
                meta[(meta.variable == v) & (meta.band == b)].iloc[0][term] for v, b in columns
            ]
            if term == "countries":
                cells = [str(int(x)) for x in values]
            elif term == "variance_reduction_pct":
                cells = ["---" if pd.isna(x) else f"{x:.1f}" for x in values]
            else:
                digits = 4 if term == "q_fdr_six_tests" else 3
                cells = [f"{x:.{digits}f}" for x in values]
            lines.append(title + " & " + " & ".join(cells) + " \\\\")
        lines.extend(
            [
                "\\bottomrule\\end{longtable}",
                "\\noindent\\scriptsize Modified Knapp--Hartung standard errors are in parentheses. Inference uses $t_{K-4}$. Both models include centered log GDP per capita and its square. Variance reduction is the percentage decrease in REML between-country variance after adding the distributional measure to the GDP-only model for the same countries and income range. Negative values indicate higher estimated residual variance. RMSE is the unweighted root mean squared residual across country gradients. Coefficients for the distributional measures are per five points. Benjamini--Hochberg $q$ values cover the six focal tests. $^{*}p<.05$; $^{**}p<.01$; $^{***}p<.001$.",
                "\\par\\endgroup\\clearpage",
            ]
        )
        (TableExports.OUT / "countrymeta.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
        for path in TableExports.OUT.glob("*.tex"):
            lines = []
            for line in path.read_text(encoding="utf-8").splitlines():
                lines.extend(
                    textwrap.wrap(
                        line,
                        width=100,
                        break_long_words=False,
                        break_on_hyphens=False,
                        replace_whitespace=False,
                    )
                    if len(line) > 100
                    else [line]
                )
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("Wrote all five manuscript tables from saved estimates.")


TableExports.ROOT = Path(__file__).resolve().parent
TableExports.RESULTS = TableExports.ROOT / "Results"
TableExports.OUT = TableExports.RESULTS / "Tables"
TableExports.LABELS = {
    "age_c": "Age (centered, decades)",
    "age2": "Age squared",
    "female": "Female",
    "edu_mid": "Middle education",
    "edu_high": "Higher education",
    "ideology_c": "Political self-placement (centered)",
    "income_c": "Income (centered)",
    "income_c2": "Income squared",
    "fd_z": "Financial dissatisfaction (FD)",
    "fd_z2": "FD squared",
    "income_x_fd": "Income $\\times$ FD",
    "income2_x_fd": "Income squared $\\times$ FD",
    "Intercept": "Intercept",
    "log_gdp": "Log GDP per capita",
    "log_gdp_squared": "Log GDP per capita squared",
    "distributional_measure_per_5": "Distributional measure (per 5 points)",
}
for TableExports.j, TableExports.label in enumerate(
    ["Cohabiting", "Divorced", "Separated", "Widowed", "Single / never married"], 2
):
    TableExports.LABELS[f"marital_{TableExports.j}"] = "Marital: " + TableExports.label.lower()
for TableExports.j, TableExports.label in enumerate(
    ["Part-time", "Self-employed", "Retired", "Homemaker", "Student", "Unemployed", "Other"], 2
):
    TableExports.LABELS[f"employment_{TableExports.j}"] = (
        "Employment: " + TableExports.label.lower()
    )
for TableExports.j, TableExports.name in enumerate(u.RB):
    TableExports.suffix = ["linear", "nonlinear 1", "nonlinear 2"][TableExports.j]
    TableExports.LABELS[TableExports.name] = "Income spline: " + TableExports.suffix
    TableExports.LABELS[TableExports.name + "_fd_z"] = (
        "Income spline (" + TableExports.suffix + ") $\\times$ FD"
    )
    TableExports.LABELS[TableExports.name + "_moderator"] = (
        "Income spline (" + TableExports.suffix + ") $\\times$ moderator"
    )
    TableExports.LABELS[TableExports.name + "_development"] = (
        "Income spline (" + TableExports.suffix + ") $\\times$ log GDP"
    )
    TableExports.LABELS[TableExports.name + "_background_log_gdp"] = (
        "Income spline (" + TableExports.suffix + ") $\\times$ standardized log GDP"
    )
for TableExports.variable, TableExports.label in [
    ("food", "Food shortage"),
    ("medical", "Medical shortage"),
    ("cash", "Cash shortage"),
]:
    for TableExports.k, TableExports.level in enumerate(["rarely", "sometimes", "often"], 1):
        TableExports.LABELS[f"{TableExports.variable}_{TableExports.k}"] = (
            TableExports.label + ": " + TableExports.level
        )
TableExports.LABELS.update(
    savings_1="Just got by", savings_2="Spent savings", savings_3="Spent savings and borrowed"
)
TableExports.LABELS["income_hinge_moderator"] = "Income above 5.5 $\\times$ moderator"
for TableExports.j, TableExports.name in enumerate(u.RB):
    TableExports.LABELS[TableExports.name + "_development2"] = (
        "Income spline ("
        + ["linear", "nonlinear 1", "nonlinear 2"][TableExports.j]
        + ") $\\times$ log GDP squared"
    )


class SpecificationAudit:
    """Shared control, sample, weight and estimator validation."""

    @staticmethod
    def main():
        checks = []
        excluded = set(u.IDEOLOGY_UNAVAILABLE_COUNTRIES)
        folders = [
            "Adversity",
            "Adversity/Robustness",
            "Adversity/Prevalence",
            "Adversity/Robustness/Settlement_size",
            "Adversity/Robustness/Settlement_size/Matched_without_settlement",
            "Satisfaction",
            "Satisfaction/Figure_models",
            "Satisfaction/Robustness/Settlement_size",
            "Satisfaction/Robustness/Settlement_size/Matched_without_settlement",
            "Fairness",
            "Fairness/Robustness",
        ]
        for folder in folders:
            path = SpecificationAudit.OUT / folder
            coefs = pd.read_csv(path / "coefficients.csv")
            fits = pd.read_csv(path / "model_fit.csv")
            weights = pd.read_csv(path / "country_estimation_weights.csv")
            for model, rows in coefs.groupby("model"):
                assert set(u.study_controls()).issubset(rows.term), (folder, model)
                q = weights.loc[weights.model.eq(model)]
                assert np.allclose(
                    q.proportion_weight, q.original_survey_weight / q.original_survey_weight.sum()
                )
                assert fits.loc[fits.model.eq(model)].weighting.eq("Survey weights").all()
                if folder.startswith("Fairness"):
                    assert {b + "_development2" for b in u.RB}.issubset(rows.term)
                checks.append(
                    dict(analysis=folder, model=model, common_controls=True, original_weights=True)
                )
        raw = u.add_design(u.load_data())
        for folder, model, extras in [
            ("Adversity", "food", ["food"]),
            ("Adversity", "medical", ["medical"]),
            ("Adversity", "cash", ["cash"]),
            ("Adversity", "savings", ["food", "medical", "cash", "savings"]),
            ("Satisfaction", "M4_rcs_interaction", ["fd"]),
        ]:
            expected = u.expanded_complete(raw, extras)
            saved = pd.read_csv(SpecificationAudit.OUT / folder / "country_estimation_weights.csv")
            saved = saved.loc[saved.model.eq(model)]
            assert set(saved.country) == set(expected.country), (folder, model)
            actual_n = saved.set_index("country").n.sort_index()
            expected_n = expected.groupby("country").size().sort_index()
            assert actual_n.equals(expected_n.rename("n")), (folder, model)
            assert np.allclose(saved.original_survey_weight,
                               saved.country.map(expected.groupby("country").weight.sum()))
        _, coverage = distribution.available_country_sample(raw)
        omissions = {
            r.country: set(filter(None, r.omitted_terms.split(";"))) for r in coverage.itertuples()
        }
        coefs = pd.read_csv(SpecificationAudit.OUT / "Moderators/regression_coefficients.csv")
        controls = pd.read_csv(
            SpecificationAudit.OUT / "Moderators/country_control_coefficients.csv"
        )
        weights = pd.read_csv(SpecificationAudit.OUT / "Moderators/country_weight_diagnostics.csv")
        models = pd.read_csv(SpecificationAudit.OUT / "Moderators/model_summary.csv")
        for (family, var), q in coefs.groupby(["family", "variable"]):
            required = set(u.study_controls())
            if var in ["ideology", "national_ideology"]:
                required.remove("ideology_c")
            w = weights.loc[weights.family.eq(family) & weights.variable.eq(var)]
            assert np.allclose(
                w.proportion_model_weight, w.original_survey_weight / w.original_survey_weight.sum()
            )
            if family == "Country":
                local = controls.loc[controls.variable.eq(var)]
                assert set(local.country) == set(w.country)
                for country, rows in local.groupby("country"):
                    assert required.issubset(rows.term), (var, country)
                    missing = rows.loc[~rows.identified]
                    assert missing.unidentified_reason.isin(
                        ["Country-wide unavailable", "Constant among retained respondents"]
                    ).all()
                    assert set(
                        missing.loc[
                            missing.unidentified_reason.eq("Country-wide unavailable"), "term"
                        ]
                    ).issubset(omissions[country]), (var, country)
                assert {"Intercept", "moderator_per_5", "log_gdp_squared"}.issubset(q.term)
                info = models.loc[models.family.eq(family) & models.variable.eq(var)].iloc[0]
                assert (
                    info.parameter_count == (3 if var == "log_gdp" else 4) and info.gdp_degree == 2
                )
            else:
                assert required.issubset(q.term)
                assert not excluded.intersection(w.country)
            checks.append(
                dict(analysis=family, model=var, common_controls=True, original_weights=True)
            )
        assert json.loads((SpecificationAudit.OUT / "Moderators/failures.json").read_text()) == []
        contrasts = pd.read_csv(SpecificationAudit.OUT / "Moderators/moderator_contrasts.csv")
        for _, q in contrasts.groupby("family"):
            assert np.allclose(q.q_fdr, u.bh(q.p))
        assert len(models.loc[models.family.eq("Country")]) == 56
        assert len(models.loc[models.family.eq("Personal")]) == 28
        assert len(contrasts.loc[contrasts.family.eq("Country")]) == 168
        fair = pd.read_csv(
            SpecificationAudit.OUT / "Fairness/country_gradients.csv", float_precision="round_trip"
        )
        forest = pd.read_csv(
            SpecificationAudit.OUT / "CountryForest/country_gradients.csv",
            float_precision="round_trip",
        )
        joined = fair.merge(
            forest, on=["country", "band"], suffixes=("_fair", "_forest"), validate="one_to_one"
        )
        assert len(joined) == len(fair)
        for term in ["n", "estimate", "variance"]:
            assert np.allclose(
                joined[term + "_fair"], joined[term + "_forest"], rtol=1e-08, atol=1e-10
            )
        meta = pd.read_csv(
            SpecificationAudit.OUT / "Fairness/country_meta_regressions.csv",
            float_precision="round_trip",
        )
        broad = pd.read_csv(
            SpecificationAudit.OUT / "Moderators/country_meta_regressions.csv",
            float_precision="round_trip",
        )
        identity = broad.loc[broad.variable.isin(["gini_disp", "abs_red"])].merge(
            meta, on=["variable", "band"], suffixes=("_broad", "_focused"), validate="one_to_one"
        )
        assert len(identity) == 6
        for term in ["estimate", "se", "lo", "hi", "p", "tau2", "df", "countries", "respondents"]:
            assert np.allclose(
                identity[term + "_broad"], identity[term + "_focused"], rtol=1e-07, atol=1e-09
            ), term
        assert meta.loc[meta.variable.eq("gini_disp"), "countries"].eq(51).all()
        assert meta.loc[meta.variable.eq("abs_red"), "countries"].eq(33).all()
        assert np.allclose(meta.q_fdr_six_tests, u.bh(meta.p))
        bw = pd.read_csv(SpecificationAudit.OUT / "Moderators/country_meta_weights.csv")
        for row in meta.itertuples():
            q = fair.loc[fair.band.eq(row.band)].dropna(subset=[row.variable, "log_gdp"])
            result, _, _, _, w = distribution.fit_country(q, row.variable)
            assert result["df"] == len(q) - 4 and result["kh_scale"] >= 1
            assert np.isclose(w.weight_proportion.sum(), 1)
            for term in ["estimate", "se", "lo", "hi", "p", "tau2"]:
                assert np.isclose(result[term], getattr(row, term), rtol=1e-07, atol=1e-09), term
            pair = w.merge(
                bw.loc[bw.variable.eq(row.variable) & bw.band.eq(row.band)],
                on="country",
                suffixes=("_focused", "_broad"),
                validate="one_to_one",
            )
            assert len(pair) == len(q)
            assert np.allclose(
                pair.weight_proportion_focused, pair.weight_proportion_broad, rtol=1e-07, atol=1e-09
            )
        summaries = pd.read_csv(SpecificationAudit.OUT / "CountryForest/group_definitions.csv")
        assert summaries.loc[summaries.variable.eq("gini"), "countries"].sum() == 51
        assert summaries.loc[summaries.variable.eq("redistribution"), "countries"].sum() == 33
        audit = dict(
            status="VERIFIED",
            primary_and_moderator_models=len(checks),
            country_moderators=56,
            personal_moderators=28,
            country_contrasts=168,
            original_survey_weights=True,
            expanded_respondent_analyses=["Nonlinearity", "Adversity", "Satisfaction"],
            expanded_respondent_policy="Country-survey available controls, minimum N=100 and eight income categories",
            personal_moderator_excluded_countries=sorted(excluded),
            national_policy="Omit at most two wholly unavailable control domains per country",
            gini_countries=int(meta.loc[meta.variable.eq("gini_disp"), "countries"].iloc[0]),
            redistribution_countries=33,
            national_development="Centered log PPP GDP and its square",
            national_inference="REML; modified Knapp-Hartung t(K-4), t(K-3) in the focal GDP row",
            country_forest_shared_gradient_rows=len(joined),
            focused_broad_identical_models=6,
        )
        pd.DataFrame(checks).to_csv(SpecificationAudit.OUT / "unified_model_audit.csv", index=False)
        for audit_path in [SpecificationAudit.OUT / "unified_specification_audit.json",
                           SpecificationAudit.OUT / "Moderators/implementation_validation.json"]:
            audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
        lines = [
            "# Current Study 1 specification",
            "",
            json.dumps(audit, indent=2),
            "",
            "| Indicator | Income range | K | Coefficient per 5 points | 95% CI | p | Six-test BH q |",
            "|---|---|---:|---:|---|---:|---:|",
        ]
        for r in meta.itertuples():
            lines.append(
                f"| {r.variable} | {r.band} | {r.countries} | {r.estimate:.6f} | [{r.lo:.6f}, {r.hi:.6f}] | {r.p:.6f} | {r.q_fdr_six_tests:.6f} |"
            )
        (SpecificationAudit.OUT / "specification_report.md").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )
        print(json.dumps(audit, indent=2))


SpecificationAudit.ROOT = Path(__file__).resolve().parent
SpecificationAudit.OUT = SpecificationAudit.ROOT / "Results"


def main():
    if RUN_DISTRIBUTIONAL_MODELS:
        DistributionAnalysis.main()
    if RUN_COUNTRY_FOREST:
        CountryForest.main()
    if EXPORT_MANUSCRIPT_TABLES:
        TableExports.main()
    if RUN_SPECIFICATION_AUDIT:
        SpecificationAudit.main()


distribution.__dict__.update(globals())

if __name__ == "__main__":
    main()
