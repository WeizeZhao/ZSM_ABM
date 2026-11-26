"""Assess whether a one-wave financial-buffer measure supports historical backcasting.

No ZSM outcome is used in calibration. The assessment distinguishes held-out
country prediction in 2024 from untestable historical measurement stability.
"""
from pathlib import Path
import json
import os
import sys
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "Results"
OUT.mkdir(exist_ok=True)
PAPER = Path(os.environ.get("ZSM_PAPER_ROOT", r"D:\zerosumABM_paper"))
DATA = PAPER / "codes/datasets/Findex"
MODELS = {
    "Emergency capacity only": ["fin24aP"],
    "Saving and medical borrowing": ["save_any_t_d", "fin22d"],
    "Emergency, saving and medical borrowing": ["fin24aP", "save_any_t_d", "fin22d"],
    "Difficulty, saving and medical borrowing (2024 diagnostic)": ["fin24aSD_ND", "save_any_t_d", "fin22d"],
}


def fit_predict(train, test, features, target):
    x = np.column_stack([np.ones(len(train)), train[features].to_numpy(float)])
    z = np.column_stack([np.ones(len(test)), test[features].to_numpy(float)])
    b = np.linalg.lstsq(x, logit(train[target].clip(.001, .999)), rcond=None)[0]
    return expit(z@b), b


def main():
    a = pd.read_csv(DATA / "GlobalFindexDatabase2025.csv", low_memory=False)
    a = a[a.group.eq("all") & a.group2.eq("all") & a.incomegroupwb24.notna()].copy()
    # Mutually exhaustive positive/negative indicators cannot both have true zero
    # prevalence. In 2024 these pairs occur where the resilience module was not asked.
    invalid_pair = a.fin24aP.eq(0) & a.fin24aN.eq(0)
    a.loc[invalid_pair, ["fin24aP", "fin24aN"]].copy().assign(
        country=a.loc[invalid_pair, "countrynewwb"], year=a.loc[invalid_pair, "year"]
    ).to_csv(OUT / "unasked_zero_pairs.csv", index=False)
    a.loc[invalid_pair, ["fin24aP", "fin24aN"]] = np.nan
    m = pd.read_csv(DATA / "findex_microdata_2025_labelled_update112425.csv",
                    usecols=["economycode", "fin24b", "wgt"])
    rows = []
    for country, q in m.groupby("economycode"):
        valid = q.fin24b.isin([1, 2, 3, 4]) & q.wgt.gt(0)
        if valid.sum() < 100:
            continue
        v = q.loc[valid]
        rows.append(dict(codewb=country, n_valid=int(valid.sum()),
                         n_nonresponse=int(q.fin24b.isin([5, 6]).sum()),
                         buffer_lt2weeks=float(np.average(v.fin24b.eq(1), weights=v.wgt)),
                         buffer_gt2months=float(np.average(v.fin24b.eq(4), weights=v.wgt))))
    buffer = pd.DataFrame(rows)
    current = a[a.year.eq(2024)].merge(buffer, on="codewb", validate="one_to_one")
    current.to_csv(OUT / "current_country_buffer.csv", index=False)
    metrics, predictions, coefficients, historical = [], [], [], []
    for target in ["buffer_lt2weeks", "buffer_gt2months"]:
        for name, features in MODELS.items():
            q = current.dropna(subset=features+[target]).copy().reset_index(drop=True)
            y = q[target].to_numpy(float)
            yh = np.zeros(len(q))
            for i in range(len(q)):
                train = q.drop(index=i)
                yh[i] = fit_predict(train, q.iloc[[i]], features, target)[0][0]
            train_pred, b = fit_predict(q, q, features, target)
            metric = dict(target=target, model=name, countries=len(q),
                          loco_prediction_r2=float(1-np.sum((y-yh)**2)/np.sum((y-y.mean())**2)),
                          loco_mae_pp=float(100*np.mean(np.abs(y-yh))),
                          loco_rmse_pp=float(100*np.sqrt(np.mean((y-yh)**2))),
                          training_r2=float(1-np.sum((y-train_pred)**2)/np.sum((y-y.mean())**2)),
                          target_sd_pp=float(y.std()*100))
            metrics.append(metric)
            for c, true, pred in zip(q.codewb, y, yh):
                predictions.append(dict(target=target, model=name, country=c, observed=true, prediction=pred))
            for term, value in zip(["intercept"]+features, b):
                coefficients.append(dict(target=target, model=name, term=term, coefficient=value))
            # A computational backcast, saved explicitly as an unvalidated prediction.
            hist = a[a.year.eq(2014)].dropna(subset=features).copy()
            hp, _ = fit_predict(q, hist, features, target) if len(hist) else (np.array([]), None)
            for i, (_, row) in enumerate(hist.iterrows()):
                beyond = [v for v in features if row[v] < q[v].min() or row[v] > q[v].max()]
                historical.append(dict(target=target, model=name, country=row.codewb, year=2014,
                                       predicted_buffer=hp[i], outside_feature_ranges=";".join(beyond),
                                       high_income_2024_classification=row.incomegroupwb24 == "High income",
                                       observed_2024_fin24b=row.codewb in set(q.codewb),
                                       validation="No observed historical fin24b; mapping stability untested"))
    pd.DataFrame(metrics).to_csv(OUT / "country_cross_validation.csv", index=False)
    pd.DataFrame(predictions).to_csv(OUT / "held_out_country_predictions.csv", index=False)
    pd.DataFrame(coefficients).to_csv(OUT / "calibration_coefficients.csv", index=False)
    pd.DataFrame(historical).to_csv(OUT / "unvalidated_2014_backcasts.csv", index=False)
    # Compare repeated anchors on the SAME countries, avoiding sample-composition changes.
    anchors = []
    for var in ["fin24aP", "save_any_t_d", "fin22d", "fin17a"]:
        p = a.pivot(index="codewb", columns="year", values=var)
        for old in [2014, 2017, 2021]:
            q = p[[old, 2024]].dropna()
            rho, prob = spearmanr(q[old], q[2024])
            anchors.append(dict(variable=var, old_year=old, countries=len(q),
                                spearman=float(rho), p=float(prob),
                                median_old=float(q[old].median()), median_2024=float(q[2024].median()),
                                median_change_pp=float(100*(q[2024]-q[old]).median()),
                                mean_absolute_change_pp=float(100*np.mean(abs(q[2024]-q[old])))))
    pd.DataFrame(anchors).to_csv(OUT / "anchor_temporal_stability.csv", index=False)
    w = pd.read_pickle(PAPER / "codes/study1_moderators/Results/prepared_data.pkl")
    wvs = w.groupby("country", as_index=False).agg(year=("year", "first"))
    past = a[a.year.eq(2014)][["codewb", "incomegroupwb24", "fin24aP"]]
    overlap = wvs.merge(past, left_on="country", right_on="codewb", how="left")
    overlap["observed_buffer_2024"] = overlap.country.isin(current.codewb)
    overlap.to_csv(OUT / "wvs_transportability.csv", index=False)
    summary = dict(training_countries=len(current), high_income_training_countries=
                   current.loc[current.incomegroupwb24.eq("High income"), "countrynewwb"].tolist(),
                   wvs_countries=len(wvs), wvs_with_2014_emergency=int(overlap.fin24aP.notna().sum()),
                   wvs_with_observed_2024_buffer=int(overlap.observed_buffer_2024.sum()),
                   wvs_high_income_2024_classification_without_buffer=
                   overlap.loc[overlap.incomegroupwb24.eq("High income") & ~overlap.observed_buffer_2024, "country"].tolist(),
                   historical_validation_possible=False,
                   invalid_zero_pairs_excluded=int(invalid_pair.sum()),
                   reason="The duration-of-buffer item is observed in 2024 only. Country holdouts cannot establish temporal invariance.",
                   target_definition="Survey-weighted national shares among fin24b substantive responses 1-4; don't know/refused excluded.",
                   model_definition="OLS on logit national outcome share; fixed small predictor sets; equal country weights; leave-one-country-out validation.")
    (OUT / "feasibility.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(pd.DataFrame(metrics).round(3).to_string(index=False))
    print(pd.DataFrame(anchors).round(3).to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
