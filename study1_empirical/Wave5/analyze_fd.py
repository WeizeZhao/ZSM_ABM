WAVE = 5

import os, sys

for _thread in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[_thread] = "1"
sys.dont_write_bytecode = True
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path

SHARED = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SHARED))
import analyze_nonlinearity as u

extra = u


"""Income, financial dissatisfaction, and conditional income--ZSM curves."""
CONTROL_IDEOLOGY = True
COUNTRY_EQUAL_WEIGHT = False
CURVE_POINTS = 181
FD_CONDITIONS = [-1.0, 0.0, 1.0]
RUN_SETTLEMENT_SIZE = True

sys.path.insert(0, os.environ.get("ZSM_EMPIRICAL_SHARED", str(Path(__file__).resolve().parent)))
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "Results" / "Satisfaction"


def controls():
    return u.study_controls(CONTROL_IDEOLOGY)


def build_models(q, base):
    q = q.copy()
    q["fd_z"], support = u.within_z(q, "fd")
    q = q.dropna(subset=["fd_z"]).copy()
    q["fd_z2"] = q.fd_z**2
    q["income_x_fd"] = q.income_c * q.fd_z
    q["income2_x_fd"] = q.income_c2 * q.fd_z
    specs = {
        "M1_linear": ["income_c", "fd_z"],
        "M2_quadratic": ["income_c", "income_c2", "fd_z", "fd_z2"],
        "M3_interaction": ["income_c", "income_c2", "fd_z", "fd_z2", "income_x_fd", "income2_x_fd"],
    }
    fitted = {
        name: u.study_fit(q, terms + base, equal=COUNTRY_EQUAL_WEIGHT)
        for name, terms in specs.items()
    }
    interactions = []
    for term in u.RB:
        name = term + "_fd_z"
        q[name] = q[term] * q.fd_z
        interactions.append(name)
    fitted["M4_rcs_interaction"] = u.study_fit(
        q, u.RB + ["fd_z", "fd_z2"] + interactions + base, equal=COUNTRY_EQUAL_WEIGHT
    )
    return (q, support, fitted, interactions)


def settlement_sensitivity(q):
    if RUN_SETTLEMENT_SIZE:
        town = extra.restrict(q, town=True)
        _, _, tm, _ = build_models(town, controls() + extra.TOWN_TERMS)
        _, _, mm, _ = build_models(town, controls())
        u.export_models(OUT / "Robustness/Settlement_size", tm)
        u.export_models(OUT / "Robustness/Settlement_size/Matched_without_settlement", mm)


def relation(q, predictor, outcome, panel, adjust=()):
    terms = []
    basis = u.spline(q[predictor])
    for j in range(basis.shape[1]):
        term = f"{predictor}_curve{j}"
        q[term] = basis[:, j]
        terms.append(term)
    model = u.study_fit(
        q, terms + list(adjust) + controls(), outcome=outcome, equal=COUNTRY_EQUAL_WEIGHT
    )
    rows = []
    for x in np.linspace(1, 10, CURVE_POINTS):
        values = dict(zip(terms, u.spline(x)))
        rows.append(u.prediction(model, values, panel=panel, x=x))
    points = []
    cat = []
    for k in range(2, 11):
        term = f"{predictor}_category{k}"
        q[term] = q[predictor].eq(k).astype(float)
        cat.append(term)
    categorical = u.study_fit(
        q, cat + list(adjust) + controls(), outcome=outcome, equal=COUNTRY_EQUAL_WEIGHT
    )
    for k in range(1, 11):
        values = {term: float(j == k) for j, term in zip(range(2, 11), cat)}
        points.append(u.prediction(categorical, values, panel=panel, x=k))
    test = dict(panel=panel, test="Nonlinear RCS components", **u.joint(model, terms[1:]))
    return (model, categorical, rows, points, test)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = extra.add_design(u.load_wave_data(WAVE))
    extra.write_coverage(data, OUT / "additional_control_coverage.csv")
    q, coverage = u.available_country_sample(
        data, ["fd"], controls=controls(), matrix_zeros=True, min_n=u.MIN_COUNTRY_N,
        min_categories=u.MIN_INCOME_CATEGORIES)
    coverage.to_csv(OUT / "control_domain_coverage.csv", index=False)
    q, support, models, interaction = build_models(q, controls())
    tests = [
        dict(
            model="M3_interaction",
            test="Income x FD jointly",
            **u.joint(models["M3_interaction"], ["income_x_fd", "income2_x_fd"]),
        )
    ]
    rcs = models["M4_rcs_interaction"]
    tests.append(
        dict(
            model="M4_rcs_interaction", test="Income RCS x FD jointly", **u.joint(rcs, interaction)
        )
    )
    curves, points = ([], [])
    relations = [
        ("income", "fd", "A", []),
        ("income", "zsm", "B", []),
        ("fd", "zsm", "C", ["income_c", "income_c2"]),
    ]
    for predictor, outcome, panel, adjust in relations:
        a, b, rows, dots, test = relation(q.copy(), predictor, outcome, panel, adjust)
        models["panel_" + panel + "_rcs"] = a
        models["panel_" + panel + "_categories"] = b
        curves += rows
        points += dots
        tests.append(dict(model="panel_" + panel + "_rcs", **test))
    sup = pd.DataFrame(support).set_index("country")
    cw = (
        pd.Series(1.0, index=sup.index)
        if COUNTRY_EQUAL_WEIGHT
        else q.groupby("country").weight.sum().reindex(sup.index)
    )
    targets = {}
    for condition in FD_CONDITIONS:
        bounded = np.clip(
            condition,
            (sup.observed_min - sup["mean"]) / sup.sd,
            (sup.observed_max - sup["mean"]) / sup.sd,
        )
        targets[condition] = float(np.average(bounded, weights=cw))
        sup[f"target_{condition:+g}"] = bounded
    for condition in FD_CONDITIONS:
        values = sup[f"target_{condition:+g}"]
        mean = float(np.average(values, weights=cw))
        mean2 = float(np.average(values * values, weights=cw))
        for x in np.linspace(1, 10, CURVE_POINTS):
            basis = u.spline(x)
            override = dict(zip(u.RB, basis))
            override.update(fd_z=mean, fd_z2=mean2)
            override.update({term + "_fd_z": b * mean for term, b in zip(u.RB, basis)})
            curves.append(
                u.prediction(rcs, override, panel="D", x=x, condition=condition, actual_mean_z=mean)
            )
    contrasts = []
    vectors = {}
    for method in ["adjacent", "ols"]:
        for band in u.BANDS:
            for condition, target in targets.items():
                L = u.band_vector(rcs, band, "fd_z", target, method)
                vectors[method, band, condition] = L
                contrasts.append(
                    dict(
                        method=method,
                        band=band,
                        condition=condition,
                        comparison="Conditional income gradient",
                        **u.estimate(rcs, L),
                    )
                )
            L = vectors[method, band, 1.0] - vectors[method, band, -1.0]
            contrasts.append(
                dict(
                    method=method,
                    band=band,
                    condition="High minus low FD",
                    comparison="Direct moderation contrast",
                    **u.estimate(rcs, L),
                )
            )
        L = (
            vectors[method, "Income 1-5", 1.0]
            - vectors[method, "Income 1-5", -1.0]
            - vectors[method, "Income 6-10", 1.0]
            + vectors[method, "Income 6-10", -1.0]
        )
        contrasts.append(
            dict(
                method=method,
                band="Lower minus upper",
                condition="High minus low FD",
                comparison="Direct between-band moderation contrast",
                **u.estimate(rcs, L),
            )
        )
    u.export_models(
        OUT,
        {
            name: models[name]
            for name in ["M1_linear", "M2_quadratic", "M3_interaction", "M4_rcs_interaction"]
        },
    )
    u.export_models(
        OUT / "Figure_models",
        {name: value for name, value in models.items() if name.startswith("panel_")},
    )
    u.write_csv(curves, OUT / "curves.csv")
    u.write_csv(points, OUT / "category_points.csv")
    u.write_csv(tests, OUT / "joint_tests.csv")
    u.write_csv(contrasts, OUT / "income_gradients.csv")
    u.write_csv(sup.reset_index(), OUT / "fd_standardization.csv")
    settlement_sensitivity(q)
    u.write_json(
        dict(
            n=len(q),
            countries=q.country.nunique(),
            fd="11 minus harmonized C006; higher values indicate financial dissatisfaction",
            standardization="Survey-weighted within-country z score on common complete cases",
            prediction="Survey-weighted standardized levels; supported conditional targets average countries by their survey-weight totals",
            primary_gradient="Average adjacent-category change, [f(hi)-f(lo)]/(hi-lo)",
            secondary_gradient="OLS slope through predictions at every integer income position",
            conditional_targets=targets,
            rcs_knots=u.KNOTS,
            control_ideology=CONTROL_IDEOLOGY,
            ideology_mode=u.IDEOLOGY_MODE,
            additional_controls=extra.describe(),
            country_exclusions=[],
            control_policy="At most two wholly unavailable domains omitted within the affected country; complete cases on measured controls",
            minimum_country_n=u.MIN_COUNTRY_N,
            minimum_income_categories=u.MIN_INCOME_CATEGORIES,
            country_equal=COUNTRY_EQUAL_WEIGHT,
            settlement_size_sensitivity=RUN_SETTLEMENT_SIZE,
        ),
        OUT / "design.json",
    )
    print(f"Satisfaction: N={len(q):,}; G={q.country.nunique()}", flush=True)
    print(
        pd.DataFrame(contrasts)
        .query("comparison != 'Conditional income gradient'")
        .to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
