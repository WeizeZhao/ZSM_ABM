"""Household hardship, FD coding, country-specific curves, and country influence."""
from shared import RES, add_basis, folder, match, np, pd, sample, wvs
from analyze_adversity import INDICATORS, categories
from scipy.stats import t


def prepare_design(q, binary=False):
    q = q.copy()
    add_basis(q, wvs.spline(q.income), wvs.RB)
    if binary:
        # FD is 11 minus the original satisfaction rating.
        q["appraisal"] = q.fd.ge(6).astype(float)
        gap = 1.
        appraisal_terms = ["appraisal"]
    else:
        q["appraisal"], support = wvs.within_z(q, "fd")
        sup = pd.DataFrame(support).set_index("country")
        lo = (sup.observed_min - sup["mean"]) / sup.sd
        hi = (sup.observed_max - sup["mean"]) / sup.sd
        gap = np.average(np.clip(1., lo, hi) - np.clip(-1., lo, hi),
                         weights=q.groupby("country").weight.sum().reindex(sup.index))
        q["appraisal_sq"] = q.appraisal ** 2
        appraisal_terms = ["appraisal", "appraisal_sq"]
    interactions = []
    for term in wvs.RB:
        name = term + "_by_fd"
        q[name] = q[term] * q.appraisal
        interactions.append(name)
    return q, appraisal_terms, interactions, gap


def country_specific_fit(q, common, local):
    """Absorb each country's intercept and nuisance curves by weighted projection."""
    responses = ["zsm"] + common
    frame = q[["country", "weight"] + responses].copy()
    local_rank = 0
    for _, group in q.groupby("country", sort=False):
        design = np.column_stack([np.ones(len(group)), group[local]])
        weight = np.sqrt(group.weight.to_numpy())[:, None]
        data = group[responses].to_numpy()
        coef, _, rank, _ = np.linalg.lstsq(weight * design, weight * data, rcond=None)
        local_rank += rank
        frame.loc[group.index, responses] = data - design @ coef
    fit = wvs.study_fit(frame, common)
    # The shared estimator counts one intercept per country. Also count the
    # country-specific nuisance slopes absorbed above in its CR1 correction.
    n, k = fit["n"], len(fit["terms"])
    fit["V"] *= (n - k - fit["g"]) / (n - k - local_rank)
    return fit


def contrasts(fit, interactions, gap):
    vectors = {}
    for band, (start, end) in wvs.BANDS.items():
        change = gap * (wvs.spline(end) - wvs.spline(start)) / (end - start)
        effects = dict(zip(interactions, change))
        vectors[band] = np.array([effects.get(term, 0.) for term in fit["terms"]])
    vectors["Lower minus upper"] = vectors["Income 1-5"] - vectors["Income 6-10"]
    return {band: wvs.estimate(fit, vector) for band, vector in vectors.items()}


def analyze(q, spec):
    q, fd_terms, interactions, gap = prepare_design(q, binary=(spec == "scale_midpoint"))
    local = list(wvs.RB) + fd_terms
    common = interactions + wvs.study_controls()
    if spec == "country_specific":
        fit = country_specific_fit(q, common, local)
    else:
        hardship_terms = []
        if spec == "hardship_adjusted":
            indicators = categories(q, list(INDICATORS))
            # Each hardship category can have its own income gradient.
            for indicator in indicators:
                for term in wvs.RB:
                    name = indicator + "_by_" + term
                    q[name] = q[indicator] * q[term]
                    hardship_terms.append(name)
            hardship_terms.extend(indicators)
        fit = wvs.study_fit(q, local + common + hardship_terms)
    return [dict(spec=spec, band=band, n=fit["n"], countries=fit["g"], **est)
            for band, est in contrasts(fit, interactions, gap).items()]


def verify(estimates, omissions):
    baseline = estimates.query("spec=='main'")
    expected = pd.read_csv(RES / "Satisfaction/income_gradients.csv")
    expected = expected.query("method=='adjacent' and condition=='High minus low FD'")
    joined = baseline.merge(expected, on="band", validate="one_to_one", suffixes=("", "_ref"))
    assert len(joined) == 3 and len(estimates) == 18
    for key in ("estimate", "lo", "hi", "p"):
        match(joined[key], joined[key + "_ref"], "Main FD " + key)
    n = int(baseline.n.iloc[0])
    g = int(baseline.countries.iloc[0])
    assert len(omissions) == 3*g and omissions.groupby("omitted").size().eq(3).all()
    assert omissions.countries.eq(g-1).all()
    for band, rows in omissions.groupby("band"):
        assert (n-rows.n).sum() == n
        jack = estimates.query("spec=='country_jackknife' and band==@band").iloc[0]
        match(jack.se, rows.estimate.std(ddof=1) * (g-1)/np.sqrt(g), "Country jackknife SE")
    matched = estimates.query("spec in ['hardship_matched','hardship_adjusted']")
    assert matched.n.nunique() == 1 and matched.countries.nunique() == 1


def main():
    raw = wvs.add_design(wvs.load_data())
    base = sample(raw, ["fd"])
    complete = sample(raw, ["fd", *INDICATORS])
    rows = []
    for spec in ("main", "country_specific", "scale_midpoint", "hardship_matched", "hardship_adjusted"):
        q = complete if spec.startswith("hardship_") else base
        rows.extend(analyze(q, spec))
    base_results = pd.DataFrame(rows).query("spec=='main'").set_index("band")
    omitted_rows = []
    for country in sorted(base.country.unique()):
        for row in analyze(base.loc[base.country.ne(country)], "leave_one_out"):
            omitted_rows.append(dict(omitted=country, **row))
    omissions = pd.DataFrame(omitted_rows)
    for band, group in omissions.groupby("band"):
        ref = base_results.loc[band]
        g = len(group)
        se = np.sqrt((g-1)/g * ((group.estimate - group.estimate.mean())**2).sum())
        critical = t.ppf(.975, g-1)
        rows.append(dict(spec="country_jackknife", band=band, n=int(ref.n), countries=g,
                         estimate=ref.estimate, se=se, lo=ref.estimate-critical*se,
                         hi=ref.estimate+critical*se, p=2*t.sf(abs(ref.estimate/se),g-1)))
    estimates = pd.DataFrame(rows)
    verify(estimates, omissions)
    out = folder("financial_satisfaction")
    estimates.to_csv(out/"country_household_checks.csv", index=False)
    omissions.to_csv(out/"country_deletions.csv", index=False)
    print(estimates.round(4).to_string(index=False))
    print(omissions.groupby("band").estimate.agg(["min", "max"]))


if __name__ == "__main__":
    main()

