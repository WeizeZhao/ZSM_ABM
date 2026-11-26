"""Independent checks against explicit-country-dummy weighted least squares."""
import os
for k in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[k] = "1"
from pathlib import Path
import json
import sys
sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
import analyze as a

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "Results"
PAPER = Path(os.environ.get("ZSM_PAPER_ROOT", r"D:\zerosumABM_paper"))


def main():
    d = pd.read_pickle(OUT / "prepared_data.pkl")
    for j, b in enumerate(a.RB):
        d[b] = a.spline(d.income)[:, j]
    for i in range(2, 11):
        d[f"ideology_{i}"] = d.ideology.eq(i).astype(float)
    required = ["income", "zsm", "weight", "age", "female", "education", "ideology", "fd"]
    q = d.dropna(subset=required).copy()
    q["moderator"], _ = a.within_z(q, "fd")
    terms = a.RB+a.DEM+[f"ideology_{i}" for i in range(2, 11)]+["moderator"]
    for b in a.RB:
        q[b+"_moderator"] = q[b]*q.moderator
        terms.append(b+"_moderator")
    f = a.fit(q, terms)
    codes, country = pd.factorize(q.country, sort=True)
    D = np.eye(len(country))[codes]
    X = np.column_stack([q[terms].to_numpy(float), D])
    w = q.weight.to_numpy(float); w /= w.mean()
    y = q.zsm.to_numpy(float)
    scales = np.sqrt(np.average(X*X, axis=0, weights=w))
    xs = X/scales
    bs = np.linalg.lstsq(xs*np.sqrt(w)[:, None], y*np.sqrt(w), rcond=None)[0]
    bread = np.linalg.inv((xs.T*w)@xs)
    residual = y-xs@bs
    score = np.zeros((len(country), X.shape[1]))
    np.add.at(score, codes, xs*(w*residual)[:, None])
    V = bread@score.T@score@bread*(len(country)/(len(country)-1))*((len(q)-1)/(len(q)-X.shape[1]))
    V = V/scales[:, None]/scales[None, :]
    b = bs/scales
    beta_error = float(np.max(np.abs(b[:len(terms)]-f["b"])))
    covariance_error = float(np.max(np.abs(V[:len(terms), :len(terms)]-f["V"])))
    assert beta_error < 1e-8
    assert covariance_error < 1e-8
    # The reported band estimand is the exact mean of four adjacent differences.
    telescope_error = 0.
    for lo, hi in a.BANDS.values():
        adjacent = np.mean([a.spline(x+1)-a.spline(x) for x in range(lo, hi)], axis=0)
        telescope_error = max(telescope_error, float(np.max(np.abs(adjacent-(a.spline(hi)-a.spline(lo))/(hi-lo)))))
    assert telescope_error < 1e-12
    models = pd.read_csv(OUT / "model_summary.csv")
    effects = pd.read_csv(OUT / "marginal_associations.csv")
    differences = pd.read_csv(OUT / "moderator_contrasts.csv")
    assert len(models) == len(a.COUNTRY)+len(a.PERSONAL)+len(a.CAT)
    assert not effects.duplicated(["family", "variable", "band", "condition"]).any()
    assert np.isfinite(effects[["estimate", "se", "lo", "hi"]].to_numpy()).all()
    assert differences.q_fdr.between(0, 1).all()
    assert np.all(differences.q_fdr >= differences.p-1e-12)
    failures = json.loads((OUT / "failures.json").read_text())
    assert len(failures) == 0
    # Verify actual source values, country-only matching, and the later-observation label.
    macro = pd.read_csv(PAPER / "codes/datasets/Findex/GlobalFindexDatabase2025.csv",
                        usecols=["codewb", "year", "group", "group2", "fin24ba"])
    macro = macro[macro.year.eq(2024) & macro.group.eq("all") & macro.group2.eq("all")].set_index("codewb").fin24ba
    expected = d.country.map(macro)
    actual = d.findex_buffer_lt2weeks_2024
    assert np.allclose(expected, actual, equal_nan=True)
    assert d.loc[actual.notna(), "findex_buffer_lt2weeks_2024__year"].eq(2024).all()
    timing = models[models.variable.str.startswith("findex_")]
    assert len(timing) == len(a.FINDEX_SPECS)
    assert timing.source_year.notna().all()
    for _, row in timing.iterrows():
        case = d.dropna(subset=required[:-1]+["log_gdp", "gini_mkt", row.variable])
        dates = case.groupby("country").year.first()
        assert int((row.source_year-dates).min()) == row.year_gap_min
        assert int((row.source_year-dates).max()) == row.year_gap_max
    late = timing[timing.source_year.eq(2024)]
    assert len(late) == 6
    assert late.countries.eq(30).all() and late.n.eq(37247).all()
    # Adding independent moderators must leave the prior point estimates unchanged.
    previous_file = PAPER / "codes/study1_moderators/Results/marginal_associations.csv"
    previous = pd.read_csv(previous_file)
    compared = effects.merge(previous, on=["family", "variable", "band", "condition"], suffixes=("_new", "_previous"))
    baseline_error = float(np.max(abs(compared.estimate_new-compared.estimate_previous)))
    assert baseline_error < 1e-10
    audit = dict(status="VERIFIED", fd_n=f["n"], countries=f["g"],
                 max_beta_error_explicit_FE=beta_error,
                 max_covariance_error_explicit_FE=covariance_error,
                 band_telescope_error=telescope_error,
                 completed_models=len(models), marginal_associations=len(effects),
                 moderator_contrasts=len(differences), failures=failures,
                 findex_source_value_check="Observed 2024 fin24ba exactly matches the source country statistic",
                 findex_models=len(timing), later_findex_models=len(late),
                 prior_point_estimate_max_change=baseline_error,
                 scope="Algebra, covariance, coding alignment, completeness and output validity; not causal identification.")
    (OUT / "verification.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
