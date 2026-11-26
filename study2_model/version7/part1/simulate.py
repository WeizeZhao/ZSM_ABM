"""Simulate demand and curvature checks. Run directly from Python or Spyder."""
# %% Shared parameters for Parts 1–3
N = 300
DEGREE = 8
ROUNDS = 1500
WINDOW = 300
A = .35
B = .10
COST = .015
NU = 1.0
ETA = 6.
SIGMA = .4
OMEGA = .6
PRIOR_MEAN = .5
PRIOR_WEIGHT = 2.
# %% Part 1 experiment
NU_VALUES = [.2, .5, .8, 1., 1.3]
ETA_VALUES = [1., 2., 4., 6., 8.]
REFERENCE_SEEDS = list(range(710001, 710021))
VALIDATION_SEEDS = list(range(820001, 820201))
THREADS = 6

import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from numba import config, set_num_threads

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "Results"


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


core = load_module("reference_game", ROOT / "model.py")


def shared_settings():
    if not 0 < WINDOW <= ROUNDS or not 0 < DEGREE < N or PRIOR_WEIGHT <= 0:
        raise ValueError("Check population, neighborhood, reporting window and prior weight.")
    return dict(N=N, DEGREE=DEGREE, ROUNDS=ROUNDS, WINDOW=WINDOW, A=A, B=B, COST=COST,
                NU=NU, ETA=ETA, SIGMA=SIGMA, OMEGA=OMEGA, PRIOR_MEAN=PRIOR_MEAN,
                PRIOR_WEIGHT=PRIOR_WEIGHT)


def main():
    cfg = shared_settings()
    if NU not in NU_VALUES or ETA not in ETA_VALUES or set(VALIDATION_SEEDS) & set(REFERENCE_SEEDS):
        raise ValueError("Include both defaults in their grids and use disjoint seed blocks.")
    set_num_threads(min(THREADS, config.NUMBA_NUM_THREADS))
    network = core.local_network(N, DEGREE)
    weights = core.reference_weights(N)
    grid = [(eta, nu) for eta in ETA_VALUES for nu in NU_VALUES]
    panels = [(eta, nu) for eta, nu in grid if eta == ETA or nu == NU]
    rows = []
    for cohort, seeds, cases in [("reference", REFERENCE_SEEDS, grid),
                                  ("validation", VALIDATION_SEEDS, panels)]:
        for seed in seeds:
            r, u = core.reference_population(N, OMEGA, seed)
            draws = core.paired_draws(seed, ROUNDS, N)
            scores = [core.contest_scores(r, core.threshold(r, u, nu, SIGMA),
                                          network, A, B, eta, COST) for eta, nu in cases]
            outputs = core.evaluate(network, scores, draws, cfg)
            for (eta, nu), agents in zip(cases, outputs):
                for income, values in enumerate(weights.T @ agents, 1):
                    rows.append(dict(cohort=cohort, seed=seed, eta=eta, nu=nu, income=income,
                                     **dict(zip(core.METRICS, values))))
    profiles = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    profiles.to_csv(OUT / "profiles_by_seed.csv.gz", index=False)
    curves, shapes = [], []
    for (cohort, eta, nu), frame in profiles.groupby(["cohort","eta","nu"]):
        keys = dict(cohort=cohort, eta=eta, nu=nu)
        wide = frame.pivot(index="seed", columns="income", values="zsm")
        levels = wide.mean()
        shape = dict(**keys, peak_category=levels.idxmax() if np.ptp(levels)>1.e-10 else None,
                     peak_zsm=levels.max(), cat1=levels[1], cat10=levels[10])
        for label, difference in [("mid_minus_1", wide[[3,4,5]].mean(axis=1)-wide[1]),
                                  ("mid_minus_10", wide[[3,4,5]].mean(axis=1)-wide[10])]:
            shape[label],shape[label+"_lo"],shape[label+"_hi"] = core.interval(difference)
        shapes.append(shape)
        for income, sub in frame.groupby("income"):
            row = dict(**keys, income=income, seeds=len(sub))
            for metric in core.METRICS:
                row[metric],row[metric+"_lo"],row[metric+"_hi"] = core.interval(sub[metric])
            curves.append(row)
    summary = pd.DataFrame(curves)
    summary.to_csv(OUT/"income_profiles.csv",index=False)
    summary.loc[summary.cohort.eq("validation")].to_csv(OUT/"validation_curves.csv",index=False)
    pd.DataFrame(shapes).to_csv(OUT/"shape_summary.csv",index=False)
    (OUT/"settings.json").write_text(json.dumps(dict(**cfg, NU_VALUES=NU_VALUES, ETA_VALUES=ETA_VALUES,
        reference_seeds=REFERENCE_SEEDS, validation_seeds=VALIDATION_SEEDS), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

