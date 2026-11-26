"""Country-level leave-one-out prediction using frozen behavioral parameters."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "Results"
PART2 = HERE.parents[1] / "study2_model/version5/part2/Results"


def main():
    countries = pd.read_csv(PART2 / "country_predictions.csv").query("included").copy()
    demand = pd.read_csv(PART2 / "Inputs/country_sigma_calibration.csv")
    data = countries.merge(demand[["country", "nu", "sigma"]], validate="one_to_one")
    if len(data) != len(countries) or not np.isfinite(data[["nu","sigma","gini"]]).all().all():
        raise ValueError("Incomplete country predictors.")
    y = data.observed.to_numpy()
    scale = json.loads((PART2 / "settings.json").read_text())["OBSERVATION_SCALE"]
    constant = np.ones(len(data))
    models = {
        "Training-country mean": constant[:, None],
        "Gini": np.column_stack([constant, data.gini]),
        "Gini and demand": np.column_stack([constant, data.gini, np.log(data.nu), data.sigma]),
        "Agent-based model": (data.predicted.to_numpy()/scale)[:, None],
    }
    rows, summary = [], []
    for name, x in models.items():
        pred = []
        for i, country in enumerate(data.country):
            train = np.arange(len(data)) != i
            b = np.linalg.lstsq(x[train], y[train], rcond=None)[0]
            fitted = (x[i] @ b).item()
            pred.append(fitted)
            rows.append((name, country, y[i], fitted, b[0] if name=="Agent-based model" else np.nan))
        error = np.array(pred)-y
        summary.append((name, len(y), 1-error@error/np.sum((y-y.mean())**2), np.mean(error**2)**.5))
    pd.DataFrame(rows, columns=["model","country","observed","heldout_prediction","scale"]).to_csv(
        OUT / "country_holdout_predictions.csv", index=False)
    scores = pd.DataFrame(summary, columns=["model","countries","prediction_r2","rmse"])
    scores.to_csv(OUT / "country_holdout_scores.csv", index=False)
    print(scores.to_string(index=False))


if __name__ == "__main__":
    main()
