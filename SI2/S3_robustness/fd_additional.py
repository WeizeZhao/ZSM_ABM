"""Income gradients, nonlinear financial appraisal and adjustment for life dissatisfaction."""
from shared import CROSS, RES, add_basis, folder, indicator_basis, match, np, pd, sample, wvs


def prepare():
    raw = wvs.load_data()
    items = pd.read_csv(CROSS / "Income_outcomes/Data/life_satisfaction_items.csv.gz",
                        usecols=["country", "wave", "record", "A170", "E041", "C006", "X047_WVS"])
    q = raw.merge(items.loc[items.wave.eq(6)], on=["country", "record"],
                  how="left", validate="one_to_one", indicator=True)
    assert q._merge.eq("both").all()
    for source, expected in [("C006", 11-q.fd_harmonized), ("X047_WVS", q.income), ("E041", 11-q.zsm)]:
        observed = q[source].where(q[source].between(1, 10))
        assert np.allclose(observed, expected, equal_nan=True)
    q["life_diss"] = 11 - q.A170.where(q.A170.between(1, 10))
    return q


def build_moderator(q, moderator, income_names, flexible):
    z, support = wvs.within_z(q, moderator)
    support = pd.DataFrame(support).set_index("country")
    mass = q.groupby("country").weight.sum().reindex(support.index)
    lower = (support.observed_min-support["mean"])/support.sd
    upper = (support.observed_max-support["mean"])/support.sd
    terms = []
    if flexible:
        order = np.argsort(z.to_numpy())
        weight = q.weight.to_numpy()[order]
        ranks = np.searchsorted(weight.cumsum(), np.array([.05,.35,.65,.95])*weight.sum())
        knots = z.to_numpy()[order][ranks]
        def basis(x):
            return wvs.spline(x, knots=knots)
    else:
        knots = []
        def basis(x):
            return np.asarray(x).reshape(-1,1)
        q[moderator+"_squared"] = z**2
        terms.append(moderator+"_squared")
    values = basis(z)
    low = np.average(basis(np.clip(-1,lower,upper)), axis=0, weights=mass)
    high = np.average(basis(np.clip(1,lower,upper)), axis=0, weights=mass)
    interaction = {}
    for j, column in enumerate(values.T):
        label = f"{moderator}_basis_{j}"
        q[label] = column
        terms.append(label)
        for k, income_name in enumerate(income_names):
            key = f"{income_name}_x_{label}"
            q[key] = q[income_name]*column
            terms.append(key)
            interaction[key] = (k, high[j]-low[j])
    return terms, interaction, knots


def analyze(raw, spec):
    matched = spec in {"matched_fd_only", "joint_fd_life"}
    q = sample(raw, ["fd","life_diss"] if matched else ["fd"])
    is_category = spec=="free_income_categories"
    names = [f"income_{i}" for i in range(2,11)] if is_category else wvs.RB
    income_basis = indicator_basis if is_category else wvs.spline
    add_basis(q, income_basis(q.income), names)
    terms = list(names)
    interactions = {}
    reported_knots = ""
    for moderator in (["fd","life_diss"] if spec=="joint_fd_life" else ["fd"]):
        added, interactions[moderator], knots = build_moderator(
            q, moderator, names, flexible=spec=="flexible_fd")
        terms.extend(added)
        if len(knots):
            reported_knots = ",".join(f"{k:.8f}" for k in knots)
    f = wvs.study_fit(q, terms+wvs.study_controls())
    rows = []
    for method in ["adjacent","ols"]:
        vectors = {}
        for band,(start,stop) in wvs.BANDS.items():
            x = np.arange(start,stop+1.)
            b = income_basis(x)
            slope = ((b[-1]-b[0])/(stop-start) if method=="adjacent" else
                     (x-x.mean())@b/np.sum((x-x.mean())**2))
            for moderator, weights in interactions.items():
                mapping = {key:slope[k]*diff for key,(k,diff) in weights.items()}
                vectors[band,moderator] = np.array([mapping.get(t,0.) for t in f["terms"]])
            if matched and spec=="joint_fd_life":
                vectors[band,"fd_minus_life"] = vectors[band,"fd"]-vectors[band,"life_diss"]
        for moderator in dict(interactions, **({"fd_minus_life":None} if spec=="joint_fd_life" else {})):
            vectors["Lower minus upper",moderator] = vectors["Income 1-5",moderator]-vectors["Income 6-10",moderator]
        for (band,moderator),vector in vectors.items():
            rows.append(dict(spec=spec,method=method,band=band,moderator=moderator,n=f["n"],
                             countries=f["g"],fd_spline_knots=reported_knots,**wvs.estimate(f,vector)))
    return rows


def main():
    q = prepare()
    rows = []
    for spec in ["main","free_income_categories","flexible_fd","matched_fd_only","joint_fd_life"]:
        rows.extend(analyze(q, spec))
    results = pd.DataFrame(rows)
    ref = pd.read_csv(RES / "Satisfaction/income_gradients.csv")
    ref = ref[ref.condition.eq("High minus low FD")]
    check = results.query("spec=='main'").merge(ref,on=["method","band"],validate="one_to_one",suffixes=("","_ref"))
    assert len(check)==6 and len(results)==42
    for k in ["estimate","se","lo","hi","p"]:
        match(check[k],check[k+"_ref"],"FD "+k)
    results.to_csv(folder("financial_satisfaction")/"additional_checks.csv", index=False)


if __name__=="__main__":
    main()

