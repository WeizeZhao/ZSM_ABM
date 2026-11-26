import os, sys

for _thread in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[_thread] = "1"
sys.dont_write_bytecode = True
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path
import analyze_nonlinearity as u

extra = u


"""Material deprivation and savings status conditional on household income."""
COUNTRY_EQUAL_WEIGHT = False
RUN_RCS_ROBUSTNESS = True
RUN_PREVALENCE_MODELS = True
SAVINGS_CONTROL_OTHER_SHORTAGES = True
RUN_SETTLEMENT_SIZE = True

sys.path.insert(0, os.environ.get("ZSM_EMPIRICAL_SHARED", str(Path(__file__).resolve().parent)))
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "Results" / "Adversity"
INDICATORS = {
    "food": "Food deprivation",
    "medical": "Medical deprivation",
    "cash": "Cash-income deprivation",
    "savings": "Savings status",
}
LEVELS = ["Never", "Rarely", "Sometimes", "Often"]
SAVINGS_LEVELS = ["Saved money", "Just got by", "Spent savings", "Spent savings and borrowed"]


def categories(q, variables):
    terms = []
    for variable in variables:
        for k in range(1, 4):
            term = f"{variable}_{k}"
            q[term] = q[variable].eq(k).astype(float)
            terms.append(term)
    return terms


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = extra.add_design(u.load_data())
    extra.write_coverage(data, OUT / "additional_control_coverage.csv")
    town_models, town_matched = ({}, {})
    base_controls = u.study_controls()
    primary_controls = base_controls
    models, sensitivity, effects, tests = ({}, {}, [], [])
    coverage_rows = []
    for variable, label in INDICATORS.items():
        shortages = (
            list(INDICATORS)
            if variable == "savings" and SAVINGS_CONTROL_OTHER_SHORTAGES
            else [variable]
        )
        original, coverage = u.available_country_sample(
            data, shortages, matrix_zeros=True, min_n=u.MIN_COUNTRY_N,
            min_categories=u.MIN_INCOME_CATEGORIES)
        coverage["model"] = variable
        coverage_rows.append(coverage)
        q = original.copy()
        focal = categories(q, shortages)
        terms = focal + ["income_c", "income_c2"] + primary_controls
        model = u.study_fit(q, terms, equal=COUNTRY_EQUAL_WEIGHT)
        models[variable] = model
        if RUN_SETTLEMENT_SIZE:
            tq = extra.restrict(q, town=True)
            town_matched[variable] = u.study_fit(tq, terms, equal=COUNTRY_EQUAL_WEIGHT)
            town_models[variable] = u.study_fit(
                tq, terms + extra.TOWN_TERMS, equal=COUNTRY_EQUAL_WEIGHT
            )
        tests.append(
            dict(
                model=variable,
                test="All nonreference adversity categories",
                **u.joint(model, [f"{variable}_{k}" for k in range(1, 4)]),
            )
        )
        for k, level in enumerate(SAVINGS_LEVELS if variable == "savings" else LEVELS):
            effect = (
                u.estimate(model, {f"{variable}_{k}": 1.0})
                if k
                else dict(estimate=0.0, se=0.0, lo=0.0, hi=0.0, p=np.nan)
            )
            effects.append(
                dict(
                    variable=variable,
                    label=label,
                    level=k,
                    level_label=level,
                    n=model["n"],
                    countries=model["g"],
                    **effect,
                )
            )
        if RUN_RCS_ROBUSTNESS:
            sensitivity[variable + "_rcs_income"] = u.study_fit(
                q, focal + u.RB + primary_controls, equal=COUNTRY_EQUAL_WEIGHT
            )
    if SAVINGS_CONTROL_OTHER_SHORTAGES:
        q = u.expanded_complete(data, ["savings"])
        focal = categories(q, ["savings"])
        sensitivity["savings_separate"] = u.study_fit(
            q, focal + ["income_c", "income_c2"] + primary_controls, equal=COUNTRY_EQUAL_WEIGHT
        )
    pd.concat(coverage_rows, ignore_index=True).to_csv(OUT / "control_domain_coverage.csv", index=False)
    u.export_models(OUT, models)
    u.export_models(OUT / "Robustness", sensitivity)
    u.write_csv(effects, OUT / "category_effects.csv")
    u.write_csv(tests, OUT / "joint_tests.csv")
    if RUN_SETTLEMENT_SIZE:
        u.export_models(OUT / "Robustness/Settlement_size", town_models)
        u.export_models(OUT / "Robustness/Settlement_size/Matched_without_settlement", town_matched)
    context, context_tests, interactions, rates_out = ({}, [], [], [])
    if RUN_PREVALENCE_MODELS:
        for variable in INDICATORS:
            valid = data.dropna(subset=[variable, "weight"])
            rates = {
                country: np.average(sub[variable].ge(2), weights=sub.weight)
                for country, sub in valid.groupby("country")
            }
            q = u.expanded_complete(data, [variable, "log_gdp", "gini_disp"])
            q["prevalence"] = (q.country.map(rates) - np.mean(list(rates.values()))) / 0.1
            for source, target, divisor in [
                ("log_gdp", "development", 1.0),
                ("gini_disp", "inequality", 5.0),
            ]:
                mean = q.groupby("country")[source].first().mean()
                q[target] = (q[source] - mean) / divisor
            focal = categories(q, [variable])
            terms = focal + u.RB + primary_controls
            for base in focal + u.RB:
                for moderator in ["prevalence", "development", "inequality"]:
                    name = base + "_" + moderator
                    q[name] = q[base] * q[moderator]
                    terms.append(name)
            model = u.study_fit(q, terms, equal=COUNTRY_EQUAL_WEIGHT)
            context[variable] = model
            target = [f"{variable}_{k}_prevalence" for k in range(1, 4)]
            context_tests.append(dict(variable=variable, **u.joint(model, target)))
            for k, term in enumerate(target, 1):
                interactions.append(
                    dict(
                        variable=variable,
                        category=k,
                        unit="Per 10 percentage points higher national severity>=2 prevalence",
                        **u.estimate(model, {term: 1.0}),
                    )
                )
            rates_out += [
                dict(variable=variable, country=c, prevalence=r) for c, r in rates.items()
            ]
        u.export_models(OUT / "Prevalence", context)
        context_tests = pd.DataFrame(context_tests)
        context_tests["q_fdr"] = u.bh(context_tests.p)
        u.write_csv(context_tests, OUT / "Prevalence" / "joint_tests.csv")
        u.write_csv(interactions, OUT / "Prevalence" / "category_interactions.csv")
        u.write_csv(rates_out, OUT / "Prevalence" / "country_prevalence.csv")
    u.write_json(
        dict(
            outcome="Reversed WVS6 V101, 1-10; higher values indicate stronger ZSM",
            controls="Income and income squared, age/age squared, sex, education, linear political self-placement, categorical marital and employment status, country FE",
            additional_controls=extra.describe(),
            country_exclusions=[],
            control_policy="At most two wholly unavailable domains omitted within the affected country; complete cases on measured controls",
            minimum_country_n=u.MIN_COUNTRY_N,
            minimum_income_categories=u.MIN_INCOME_CATEGORIES,
            country_equal=COUNTRY_EQUAL_WEIGHT,
            settlement_size_sensitivity=RUN_SETTLEMENT_SIZE,
            inference="Original V258 survey weights; country-clustered CR1 covariance; t/F with G-1 df",
            savings_additional_controls=(
                list(INDICATORS)[:3] if SAVINGS_CONTROL_OTHER_SHORTAGES else []
            ),
            shortage_coding="V188/V190/V191 reversed onto 0=never to 3=often",
            savings_coding="V237: 0=saved, 1=just got by, 2=spent savings, 3=spent savings and borrowed",
            prevalence_definition="Share with severity>=2, including savings depletion or borrowing",
            interpretation="Conditional cross-sectional associations, not individual causal effects",
        ),
        OUT / "design.json",
    )
    print(pd.DataFrame(effects).query("level == 3").to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
