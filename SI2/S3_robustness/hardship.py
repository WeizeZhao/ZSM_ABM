"""Hardship at equivalent income categories, separating sample and functional form."""
from shared import *
from analyze_adversity import categories, INDICATORS, LEVELS, SAVINGS_LEVELS


def main():
    out = folder("hardship")
    raw = wvs.add_design(wvs.load_data())
    common = sample(raw, list(INDICATORS))
    match(len(common), pd.read_csv(RES / "Adversity/model_fit.csv").set_index("model").loc["savings", "n"], "joint hardship sample")
    original = pd.read_csv(RES / "Adversity/category_effects.csv")
    rows = []
    for variable in INDICATORS:
        needs = list(INDICATORS) if variable == "savings" else [variable]
        own = sample(raw, needs)
        for name, data, form in [
            ("main", own, "quadratic"), ("own_sample_rcs", own, "spline"),
            ("joint_sample_quadratic", common, "quadratic"),
            ("joint_sample_category", common, "categorical")]:
            q = data.copy()
            if form == "categorical":
                terms = [f"income_cat_{i}" for i in range(2, 11)]
                add_basis(q, indicator_basis(q.income), terms)
            else:
                terms = wvs.RB if form == "spline" else ["income_c","income_c2"]
            focal = categories(q, needs)
            f = wvs.study_fit(q, focal + terms + wvs.study_controls())
            for level in (1,2,3):
                est = wvs.estimate(f, {f"{variable}_{level}":1.})
                if name == "main":
                    ref=original.query("variable==@variable and level==@level").iloc[0]
                    match([est[t] for t in ("estimate","lo","hi")],
                          [ref[t] for t in ("estimate","lo","hi")], variable)
                labels = SAVINGS_LEVELS if variable == "savings" else LEVELS
                rows.append(dict(spec=name, indicator=variable, category=labels[level],
                    reference=labels[0], n=f["n"], countries=f["g"], **est))
    pd.DataFrame(rows).to_csv(out/"contrasts.csv",index=False)


if __name__ == "__main__":
    main()

