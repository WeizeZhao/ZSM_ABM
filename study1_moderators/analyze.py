"""Separate country/personal moderation of the nonlinear income--ZSM association."""
# %% Settings
RUN_EQUAL_COUNTRY = True
RUN_NO_IDEOLOGY = True
RUN_LEAVE_ONE_COUNTRY_OUT = True
MIN_COUNTRIES = 20

# %% Imports
import os
for _k in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[_k] = "1"
from pathlib import Path
import json
import sys
sys.stdout.reconfigure(encoding="utf-8")
sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
from scipy import stats
from prepare import FINDEX_SPECS

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "Results"
DEM = ["age_c", "age2", "female", "edu_mid", "edu_high"]
RB = ["income_linear", "income_rcs1", "income_rcs2"]
BANDS = {"Income 1-5": (1, 5), "Income 6-10": (6, 10)}

# Fixed candidate list; labels state the direction of higher values.
COUNTRY = [
    ("log_gdp", "Log GDP per capita", "Economy", None),
    ("gini_mkt", "Market-income Gini", "Economy", None),
    ("gini_disp", "Disposable-income Gini", "Economy", None),
    ("abs_red", "Absolute redistribution", "Economy", None),
    ("unemployment", "Unemployment rate", "Economy", None),
    ("urbanization", "Urban population share", "Economy", None),
    ("v2xcl_disc", "Freedom of political discussion", "Politics", None),
    ("v2mecenefm", "Freedom from media censorship", "Politics", None),
    ("polity2", "Democracy (Polity2)", "Politics", None),
    ("national_trust", "Interpersonal trust", "Social climate", "trust"),
    ("national_gov_confidence", "Confidence in government", "Social climate", "gov_confidence"),
    ("national_civic_active", "Active civic participation", "Social climate", "civic_active"),
    ("national_competition", "Competition endorsement", "Economic beliefs", "competition"),
    ("national_ideology", "Right-wing self-placement", "Economic beliefs", "ideology"),
    ("national_pei", "Perceived effort inefficacy", "Economic beliefs", "pei"),
    ("national_fd", "Financial dissatisfaction", "Economic beliefs", "fd"),
    ("national_religion", "Importance of religion", "Culture", "religion"),
    ("national_rich_importance", "Importance of being wealthy", "Culture", "rich_importance"),
    ("national_work_leisure", "Work relative to leisure", "Culture", "work_leisure"),
    ("national_friends_family", "Friends relative to family", "Culture", "friends_family"),
    ("national_materialism", "Materialist orientation", "Culture", "materialism"),
]
COUNTRY += [(variable, label, f"Findex {year}", None)
            for variable, label, source, year, group, group2 in FINDEX_SPECS]
PERSONAL = [
    ("fd", "Financial dissatisfaction", "Economic circumstances"),
    ("pei", "Perceived effort inefficacy", "Economic beliefs"),
    ("ideology", "Right-wing self-placement", "Economic beliefs"),
    ("competition", "Competition endorsement", "Economic beliefs"),
    ("inequality_acceptance", "Acceptance of income inequality", "Economic beliefs"),
    ("individual_responsibility", "Individual responsibility", "Economic beliefs"),
    ("agency", "Perceived freedom and control", "Social / psychological"),
    ("fairness", "Others perceived as fair", "Social / psychological"),
    ("gov_confidence", "Confidence in government", "Social / psychological"),
    ("religion", "Importance of religion", "Values"),
    ("rich_importance", "Importance of being wealthy", "Values"),
    ("security_importance", "Importance of safe surroundings", "Values"),
    ("work_leisure", "Work relative to leisure", "Values"),
    ("materialism", "Materialist orientation", "Values"),
    ("poor_health", "Poor self-rated health", "Economic circumstances"),
    ("food", "Food-shortage severity", "Economic circumstances"),
    ("medical", "Medical-shortage severity", "Economic circumstances"),
    ("cash", "Cash-shortage severity", "Economic circumstances"),
    ("savings", "Savings depletion / borrowing", "Economic circumstances"),
]
CAT = [
    ("age_group", "Age", ["15-29", "30-44", "45-59", "60+"], "Demographics"),
    ("sex_group", "Sex", ["Male", "Female"], "Demographics"),
    ("education_group", "Education", ["Low", "Middle", "High"], "Demographics"),
    ("employment_group", "Employment", ["Full-time", "Part-time", "Self-employed", "Retired",
         "Homemaker", "Student", "Unemployed", "Other"], "Demographics"),
    ("marital_group", "Marital status", ["Married / cohabiting", "Single", "Previously married"], "Demographics"),
    ("settlement_group", "Settlement size", ["Under 10,000", "10,000-99,999", "100,000+"], "Demographics"),
    ("trust_group", "Interpersonal trust", ["Need to be careful", "Most people can be trusted"], "Social attitudes"),
    ("civic_group", "Civic participation", ["No active membership", "Active membership"], "Social attitudes"),
]


def spline(x):
    x = np.asarray(x, float)
    h = lambda k: np.maximum(x-k, 0)**3
    return np.stack([x]+[(h(k)-h(6)*(8-k)/2+h(8)*(6-k)/2)/49 for k in [1, 4]], axis=-1)


def fit(q, terms, equal=False):
    q = q.dropna(subset=list(dict.fromkeys(terms+["zsm", "country", "weight"]))).copy()
    c, levels = pd.factorize(q.country, sort=True)
    g, n = len(levels), len(q)
    if g < MIN_COUNTRIES:
        raise ValueError(f"Only {g} countries")
    w = q.weight.to_numpy(float)
    if equal:
        w = w/np.bincount(c, weights=w)[c]
    w = w/w.mean()
    x = q[terms].to_numpy(float)
    y = q.zsm.to_numpy(float)
    sw = np.bincount(c, weights=w)
    ym = (np.bincount(c, weights=w*y)/sw)[c]
    yc = y-ym
    for j in range(x.shape[1]):
        x[:, j] -= (np.bincount(c, weights=w*x[:, j])/sw)[c]
    norms = np.sqrt(np.average(x*x, weights=w, axis=0))
    if np.any(norms < 1e-9):
        raise ValueError("Constant within-country term: "+str(np.array(terms)[norms < 1e-9]))
    xs = x/norms
    A = (xs.T*w)@xs
    if np.linalg.matrix_rank(A, tol=1e-8) != len(terms):
        raise ValueError("Rank deficient: "+str(terms))
    bread = np.linalg.inv(A)
    b = bread@((xs.T*w)@yc)
    e = yc-xs@b
    score = np.zeros((g, len(terms)))
    np.add.at(score, c, xs*(w*e)[:, None])
    correction = g/(g-1)*(n-1)/(n-len(terms)-g)
    V = bread@score.T@score@bread*correction
    b = b/norms
    V = V/norms[:, None]/norms[None, :]
    sse = np.dot(w, e*e)
    sst = np.dot(w, (y-np.average(y, weights=w))**2)
    within_sst = np.dot(w, yc*yc)
    return dict(b=b, V=V, terms=terms, n=n, g=g, df=g-1,
                r2=1-sse/sst, adjusted_r2=1-(sse/(n-len(terms)-g))/(sst/(n-1)),
                within_r2=1-sse/within_sst,
                adjusted_within_r2=1-(sse/(n-len(terms)-g))/(within_sst/(n-g)),
                rmse=np.sqrt(sse/w.sum()), q=q, x=xs, y=yc, w=w, c=c,
                norms=norms, A=A, rhs=(xs.T*w)@yc, countries=list(levels))


def estimate(f, L):
    est = float(L@f["b"])
    se = float(np.sqrt(max(0, L@f["V"]@L)))
    t = stats.t.ppf(.975, f["df"])
    return dict(estimate=est, se=se, lo=est-t*se, hi=est+t*se,
                p=float(2*stats.t.sf(abs(est/se), f["df"])) if se else np.nan)


def joint(f, terms):
    ii = [f["terms"].index(x) for x in terms]
    b, v = f["b"][ii], f["V"][np.ix_(ii, ii)]
    rank = np.linalg.matrix_rank(v)
    F = float(b@np.linalg.pinv(v)@b/rank)
    return dict(F=F, df1=rank, df2=f["df"], p=float(stats.f.sf(F, rank, f["df"])))


def within_z(q, var):
    z = pd.Series(np.nan, index=q.index)
    support = []
    for country, g in q.groupby("country"):
        mean = np.average(g[var], weights=g.weight)
        sd = np.sqrt(np.average((g[var]-mean)**2, weights=g.weight))
        if sd > 1e-8:
            z.loc[g.index] = (g[var]-mean)/sd
        support.append(dict(country=country, mean=mean, sd=sd, minus1=mean-sd, plus1=mean+sd,
                            observed_min=g[var].min(), observed_max=g[var].max(), n=len(g),
                            minus1_outside=mean-sd<g[var].min(), plus1_outside=mean+sd>g[var].max()))
    return z, support


def bh(p):
    p = np.asarray(p, float)
    ans = np.full(len(p), np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    order = ok[np.argsort(p[ok])]
    raw = p[order]*len(order)/np.arange(1, len(order)+1)
    ans[order] = np.minimum(1, np.minimum.accumulate(raw[::-1])[::-1])
    return ans


def run_model(d, var, label, family, section, levels=None, own=None):
    macro = family == "Country"
    base = DEM+[f"ideology_{i}" for i in range(2, 11)]
    if var == "sex_group":
        base.remove("female")
    if var == "education_group":
        base = [x for x in base if x not in ["edu_mid", "edu_high"]]
    required = ["country", "weight", "income", "zsm", "age", "female", "education", "ideology", var]
    if macro:
        required += ["log_gdp", "gini_mkt"]
    if own:
        required += [own]
    q = d.dropna(subset=list(dict.fromkeys(required))).copy()
    terms = RB+base
    scalars = {}
    if macro:
        cm = q.groupby("country")[var].first()
        mean, sd = cm.mean(), cm.std(ddof=0)
        q["moderator"] = (q[var]-mean)/sd
        scalars.update(mean=float(mean), sd=float(sd), minus1=float(mean-sd), plus1=float(mean+sd),
                       observed_min=float(cm.min()), observed_max=float(cm.max()))
        for bg in ["log_gdp", "gini_mkt"]:
            if var == bg:
                continue
            cv = q.groupby("country")[bg].first()
            q["background_"+bg] = (q[bg]-cv.mean())/cv.std(ddof=0)
            for b in RB:
                term = b+"_background_"+bg
                q[term] = q[b]*q["background_"+bg]
                terms.append(term)
        if own:
            q["own_item"], sup = within_z(q, own)
            # Full ideological factor already supplies the main effect. The extra
            # within-country standardized term allows the same contextual specification.
            terms.append("own_item")
            for b in RB:
                term = b+"_own_item"
                q[term] = q[b]*q.own_item
                terms.append(term)
    elif levels is None:
        q["moderator"], support = within_z(q, var)
        SUPPORT.extend([dict(variable=var, **x) for x in support])
        terms.append("moderator")
    interaction_terms = []
    if levels is None:
        for b in RB:
            name = b+"_moderator"
            q[name] = q[b]*q.moderator
            terms.append(name)
            interaction_terms.append(name)
        if macro:
            low_target = max(-1., (scalars["observed_min"]-mean)/sd)
            high_target = min(1., (scalars["observed_max"]-mean)/sd)
            truncated_countries = int(low_target > -1 or high_target < 1)
        else:
            supp = pd.DataFrame(support).set_index("country")
            cw = q.groupby("country").weight.sum().reindex(supp.index)
            valid = supp.sd.gt(1e-8)
            lo = np.maximum(-1., (supp.observed_min-supp["mean"])/supp.sd)
            hi = np.minimum(1., (supp.observed_max-supp["mean"])/supp.sd)
            low_target = float(np.average(lo[valid], weights=cw[valid]))
            high_target = float(np.average(hi[valid], weights=cw[valid]))
            truncated_countries = int((supp.minus1_outside | supp.plus1_outside).sum())
        scalars.update(low_target_z=float(low_target), high_target_z=float(high_target),
                       target_truncated_countries=truncated_countries)
        conditions = [("-1 SD", low_target), ("+1 SD", high_target)]
    else:
        for i, lev in enumerate(levels[1:], 1):
            name = "level_"+str(i)
            q[name] = q[var].eq(lev).astype(float)
            terms.append(name)
            for b in RB:
                term = b+"_"+name
                q[term] = q[b]*q[name]
                terms.append(term)
                interaction_terms.append(term)
        conditions = [(lev, i) for i, lev in enumerate(levels)]
    q = q.dropna(subset=terms)
    f = fit(q, terms)
    if var.startswith("findex_"):
        dates = q.groupby("country")[["year", var+"__year"]].first()
        gap = dates[var+"__year"]-dates.year
        scalars.update(source_year=int(dates[var+"__year"].iloc[0]),
                       year_gap_min=int(gap.min()), year_gap_max=int(gap.max()),
                       year_gap_mean=float(gap.mean()),
                       countries_noncontemporaneous=int(gap.ne(0).sum()),
                       countries_large_gap=int(gap.abs().ge(5).sum()),
                       observed_later_context=bool(gap.gt(0).all()))
    meta = dict(variable=var, label=label, family=family, section=section,
                n=f["n"], countries=f["g"], reference=conditions[0][0],
                r2=f["r2"], adjusted_r2=f["adjusted_r2"], within_r2=f["within_r2"],
                adjusted_within_r2=f["adjusted_within_r2"], rmse=f["rmse"], **scalars)
    MODELS.append(meta)
    for j, t in enumerate(terms):
        L = np.zeros(len(terms)); L[j] = 1
        COEFS.append(dict(variable=var, family=family, term=t, **estimate(f, L)))
    OMNI.append(dict(variable=var, label=label, family=family, **joint(f, interaction_terms)))
    LISTS.append(dict(variable=var, family=family, countries=";".join(f["countries"])))
    Ls = {}
    diff_vectors = {}
    for band, (lo, hi) in BANDS.items():
        change = (spline(hi)-spline(lo))/(hi-lo)
        for name, value in conditions:
            L = np.zeros(len(terms))
            for j, b in enumerate(RB):
                L[terms.index(b)] = change[j]
                if levels is None:
                    L[terms.index(b+"_moderator")] = change[j]*value
                elif value > 0:
                    L[terms.index(b+"_level_"+str(value))] = change[j]
            Ls[(band, name)] = L
            EFFECTS.append(dict(variable=var, label=label, family=family, section=section,
                                band=band, condition=name, condition_order=value,
                                n=f["n"], countries=f["g"], **estimate(f, L)))
        for name, value in conditions[1:]:
            L = Ls[(band, name)]-Ls[(band, conditions[0][0])]
            key = (band, name)
            diff_vectors[key] = L
            DIFFS.append(dict(variable=var, label=label, family=family, section=section, band=band,
                              comparison=name+" vs "+conditions[0][0], condition=name,
                              n=f["n"], countries=f["g"], **estimate(f, L)))
    for name, value in conditions[1:]:
        L = diff_vectors[("Income 1-5", name)]-diff_vectors[("Income 6-10", name)]
        HETER.append(dict(variable=var, label=label, family=family, condition=name,
                          comparison=name+" vs "+conditions[0][0], **estimate(f, L)))
    for variant, active in [("Equal country weight", RUN_EQUAL_COUNTRY), ("Without ideology", RUN_NO_IDEOLOGY)]:
        if not active:
            continue
        tt = terms if variant == "Equal country weight" else [x for x in terms if not x.startswith("ideology_")]
        alt = fit(q, tt, equal=variant == "Equal country weight")
        for (band, name), L in diff_vectors.items():
            lc = np.array([L[terms.index(t)] for t in tt])
            ROBUST.append(dict(variable=var, family=family, band=band, condition=name,
                               variant=variant, **estimate(alt, lc)))
    if macro and RUN_LEAVE_ONE_COUNTRY_OUT:
        # Country-demeaned sufficient statistics remain unchanged for retained countries.
        for c, country in enumerate(f["countries"]):
            mask = f["c"] == c
            x, y, w = f["x"][mask], f["y"][mask], f["w"][mask]
            Ar = f["A"]-(x.T*w)@x
            rr = f["rhs"]-(x.T*w)@y
            br = np.linalg.solve(Ar, rr)/f["norms"]
            for (band, name), L in diff_vectors.items():
                LOCO.append(dict(variable=var, family=family, band=band, condition=name,
                                 omitted=country, estimate=float(L@br)))
    # Save model covariance to allow arbitrary subsequent contrasts without rerunning.
    np.savez_compressed(OUT / "models" / (family.lower()+"_"+var+".npz"),
                        terms=np.array(terms), beta=f["b"], covariance=f["V"], df=f["df"])
    print(f"{family:8s} {var:28s} N={f['n']:6d} G={f['g']:2d}", flush=True)


MODELS, COEFS, OMNI, LISTS, EFFECTS, DIFFS, HETER, ROBUST, LOCO, SUPPORT = ([] for _ in range(10))


def main():
    (OUT / "models").mkdir(exist_ok=True)
    d = pd.read_pickle(OUT / "prepared_data.pkl")
    for j, b in enumerate(RB):
        d[b] = spline(d.income)[:, j]
    for i in range(2, 11):
        d[f"ideology_{i}"] = d.ideology.eq(i).astype(float)
    d["age_group"] = pd.cut(d.age, [14, 29, 44, 59, 111], labels=CAT[0][2]).astype(object)
    d["sex_group"] = d.female.map({0: "Male", 1: "Female"})
    d["education_group"] = d.education.map({1: "Low", 2: "Middle", 3: "High"})
    d["employment_group"] = d.employment.map(dict(enumerate(CAT[3][2], 1)))
    d["marital_group"] = d.marital.map({1: "Married / cohabiting", 2: "Married / cohabiting",
                                       3: "Previously married", 4: "Previously married", 5: "Previously married", 6: "Single"})
    d["settlement_group"] = pd.cut(d.town_size, [0, 3, 6, 8], labels=CAT[5][2]).astype(object)
    d["trust_group"] = d.trust.map({0: "Need to be careful", 1: "Most people can be trusted"})
    d["civic_group"] = d.civic_active.map({0: "No active membership", 1: "Active membership"})
    failures = []
    for v, label, section, own in COUNTRY:
        try:
            run_model(d, v, label, "Country", section, own=own)
        except Exception as e:
            failures.append(dict(variable=v, family="Country", error=str(e)))
            print("ERROR", v, e, flush=True)
    for v, label, section in PERSONAL:
        try:
            run_model(d, v, label, "Personal", section)
        except Exception as e:
            failures.append(dict(variable=v, family="Personal", error=str(e)))
            print("ERROR", v, e, flush=True)
    for v, label, levels, section in CAT:
        try:
            run_model(d, v, label, "Personal", section, levels=levels)
        except Exception as e:
            failures.append(dict(variable=v, family="Personal", error=str(e)))
            print("ERROR", v, e, flush=True)
    for rows, filename, adjust in [
        (MODELS, "model_summary", False), (COEFS, "regression_coefficients", False),
        (OMNI, "omnibus_interactions", True), (LISTS, "model_countries", False),
        (EFFECTS, "marginal_associations", False), (DIFFS, "moderator_contrasts", True),
        (HETER, "between_band_moderation", True), (ROBUST, "robustness", False),
        (LOCO, "leave_one_country_out", False), (SUPPORT, "personal_standardization", False),
    ]:
        df = pd.DataFrame(rows)
        if adjust:
            df["q_fdr"] = df.groupby("family").p.transform(bh)
        df.to_csv(OUT / (filename+".csv"), index=False)
        if "variable" in df:
            sub = df[df.variable.str.startswith("findex_")]
            if len(sub):
                sub.to_csv(OUT / ("findex_"+filename+".csv"), index=False)
    (OUT / "failures.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")
    print("Complete. Failures:", len(failures), flush=True)


if __name__ == "__main__":
    main()
