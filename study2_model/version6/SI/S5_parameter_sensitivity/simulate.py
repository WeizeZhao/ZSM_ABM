"""One-parameter sensitivity of the Version 6 income profiles plotted in Fig. 7C-D."""
from pathlib import Path
import importlib.util
import json
import sys

import numpy as np
import pandas as pd

# %% Experiment settings
# The common defaults, seed list and income shares come from the published figure.
SCANS = {
    "SIGMA": [0, .25, .4, .75, 1],
    "OMEGA": [.25, .4, .6, .75, 1],
    "ELASTICITY": [0, .25, .5, .75, 1],
    "COST": [0, .005, .015, .025, .05],
    "PAYOFF_CV": [0, .5, 1, 1.5, 2],
    "STAKE_GAIN_RATIO": [1, 2, 3.5, 5, 7],  # a/b at a fixed cooperative gain b.
}

from scipy.special import expit
from numba import set_num_threads, config
set_num_threads(min(4,config.NUMBA_NUM_THREADS))

ROOT = Path(__file__).resolve().parent
PART1 = ROOT.parents[1] / "part1"
OUT = ROOT / "Results"
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("v6_parameter_kernel", PART1 / "model.py")
model = importlib.util.module_from_spec(spec)
spec.loader.exec_module(model)



def payoff_multipliers(seed, network, cv, channel):
    if cv == 0:
        return np.ones(network.shape)
    i = np.broadcast_to(np.arange(len(network))[:,None],network.shape)
    pair = np.minimum(i,network)*len(network)+np.maximum(i,network)
    pairs, inverse = np.unique(pair.ravel(),return_inverse=True)
    variance = np.log1p(cv**2)
    rng = np.random.default_rng(np.random.SeedSequence([seed,5,channel]))
    return rng.lognormal(-variance/2,np.sqrt(variance),len(pairs))[inverse].reshape(network.shape)


def payoff_scores(r, demand, network, h, g, eta, cost, shape="threshold"):
    ri,rj = r[:,None],r[network]
    h = np.minimum(h,np.minimum(ri,rj))
    def margin(x,t):
        if shape=="threshold":
            u=lambda z: model.utility(z,t,eta)
        elif shape=="concave":
            factor=(model.utility(1.5*t,t,eta)-model.utility(.5*t,t,eta))/(1.5/2.5-.5/1.5)
            u=lambda z: factor*z/(t+z)
        elif shape=="linear":
            u=lambda z: z*(model.utility(1.5*t,t,eta)-model.utility(.5*t,t,eta))/t
        else:
            raise ValueError(shape)
        return .5*(u(x+h)+u(x-h))-u(x+g)-cost
    d=np.full_like(h,-cost)
    return np.stack((margin(ri,demand[:,None]),d,margin(rj,demand[network]),d),axis=-1)


def simulate_seed(seed, conditions, baseline, network, weights):
    n = baseline["N"]
    focal = np.arange(n)[:, None]
    pairs = {}
    scores, below_demand = [], []
    for cfg in conditions:
        cv = cfg["PAYOFF_CV"]
        if cv not in pairs:
            pairs[cv] = tuple(payoff_multipliers(seed, network, cv, channel)
                              for channel in (0, 1))
        resource, ranks = model.reference_population(n, cfg["OMEGA"], seed)
        demand = model.threshold(resource, ranks, cfg["NU"], cfg["SIGMA"], cfg["ELASTICITY"])
        scores.append(payoff_scores(resource, demand, network, cfg["A"] * pairs[cv][0],
                                  cfg["B"] * pairs[cv][1], cfg["ETA"], cfg["COST"]))
        below_demand.append(np.mean(resource < demand))
    outcomes = model.evaluate(network, scores, model.paired_draws(seed,baseline["ROUNDS"],n), baseline)
    return weights.T @ outcomes, outcomes[:, :, 0].mean(axis=1), below_demand


def summarise_shapes(data, defaults):
    rows = []
    for parameter, family in data.groupby("parameter", sort=False):
        reference = family.loc[family.value == defaults[parameter]].set_index("seed").sort_index()
        for value, group in family.groupby("value"):
            group = group.set_index("seed").sort_index()
            if not group.index.equals(reference.index):
                raise ValueError("All contrasts require the same seeds.")
            for measure in reference.columns.drop(["parameter", "value"]):
                values = group[measure].to_numpy()
                mean, lower, upper = model.interval(values)
                diff, dlo, dhi = model.interval(values - reference[measure].to_numpy())
                rows.append((parameter, value, measure, mean, lower, upper, diff, dlo, dhi))
    return pd.DataFrame(rows, columns=["parameter", "value", "measure", "mean", "lower",
                                       "upper", "change_from_default", "change_lower", "change_upper"])


def main():
    baseline = json.loads((PART1 / "Results" / "settings.json").read_text(encoding="utf-8"))
    baseline.update(SEEDS=baseline["reference_seeds"],ELASTICITY=0.,PAYOFF_CV=0.)
    baseline["STAKE_GAIN_RATIO"] = round(baseline["A"] / baseline["B"], 12)
    conditions = [baseline]
    case_ids = {}
    for parameter, values in SCANS.items():
        if baseline[parameter] not in values or len(set(values)) != len(values):
            raise ValueError(f"{parameter} requires distinct values including the Fig. 7 default.")
        for value in values:
            index = 0
            if value != baseline[parameter]:
                index = len(conditions)
                cfg = {**baseline, parameter: value}
                if parameter == "STAKE_GAIN_RATIO":
                    cfg["A"] = value * baseline["B"]
                conditions.append(cfg)
            case_ids[parameter, value] = index

    network = model.local_network(baseline["N"], baseline["DEGREE"])
    weights = model.reference_weights(baseline["N"])
    np.testing.assert_allclose(weights.sum(axis=0), 1)
    profile_rows, shape_rows = [], []
    ref=pd.read_csv(PART1/"Results/profiles_by_seed.csv.gz").query("cohort=='reference'")
    ref=ref[ref.eta.eq(baseline["ETA"]) & ref.nu.eq(baseline["NU"])].sort_values(["seed","income"])
    np.testing.assert_array_equal(ref.seed.unique(),baseline["SEEDS"])
    expected=ref[list(model.METRICS)].to_numpy().reshape(-1,10,4)
    for index, seed in enumerate(baseline["SEEDS"]):
        profiles, population, below = simulate_seed(seed, conditions, baseline, network, weights)
        np.testing.assert_allclose(profiles[0], expected[index], atol=1e-12, rtol=0)
        for (parameter, value), case in case_ids.items():
            profile = profiles[case]
            for income, outcome in enumerate(profile, 1):
                profile_rows.append((parameter, value, seed, income, *outcome))
            z = profile[:, 0]
            shape_rows.append((parameter, value, seed, population[case], below[case],
                               z[1] - z[0], z[1] - z[9], z[1:5].mean() - z[0],
                               z[1:5].mean() - z[7:10].mean()))
        if (index + 1) % 5 == 0:
            print(f"Completed {index + 1} of {len(baseline['SEEDS'])} paired seeds.", flush=True)

    raw = pd.DataFrame(profile_rows, columns=["parameter", "value", "seed", "income", *model.METRICS])
    shapes = pd.DataFrame(shape_rows, columns=["parameter", "value", "seed", "population_mean_zsm",
                          "share_below_demand", "zsm_2_minus_1", "zsm_2_minus_10",
                          "zsm_2to5_minus_1", "zsm_2to5_minus_8to10"])
    curves = raw.groupby(["parameter", "value", "income"], sort=False).zsm.apply(
        lambda z: pd.Series(model.interval(z.to_numpy()), index=["mean", "lower", "upper"])
    ).unstack().reset_index()
    peaks = curves.loc[curves.groupby(["parameter", "value"]).idxmax(numeric_only=True)["mean"],
                       ["parameter", "value", "income", "mean"]].rename(
                           columns={"income": "peak_category", "mean": "peak_zsm"})
    ranges = curves.groupby(["parameter", "value"])["mean"].agg(lambda v: v.max()-v.min())
    flat = pd.MultiIndex.from_frame(peaks[["parameter","value"]]).isin(ranges[ranges<1.e-10].index)
    peaks.loc[flat,"peak_category"] = np.nan
    OUT.mkdir(exist_ok=True)
    raw.to_csv(OUT / "profiles_by_seed.csv", index=False)
    curves.to_csv(OUT / "income_profiles.csv", index=False)
    shapes.to_csv(OUT / "shape_by_seed.csv", index=False)
    summarise_shapes(shapes, baseline).to_csv(OUT / "shape_contrasts.csv", index=False)
    peaks.to_csv(OUT / "profile_peaks.csv", index=False)
    settings = {"baseline": baseline, "scans": SCANS, "unique_conditions": len(conditions),
                "stake_gain_ratio": "Mean nominal competitive stake a divided by mean cooperative gain per partner b. The scan fixes b and sets a=(a/b)*b before applying pair multipliers and balance caps.",
                "peak_category": "Highest of the ten across-seed means; omitted for flat curves (range below 1e-10).",
                "contrasts": "Category-band contrasts average categories equally. Population means average all agents.",
                "intervals": "Pointwise 95% t intervals across seeds. Changes from default are paired within seed.",
                "reference_check": "All four default category profiles checked against Fig. 7 inputs in every seed (absolute tolerance 1e-12)."}
    (OUT / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    print(f"{len(conditions)} distinct conditions, {len(baseline['SEEDS'])} replications each.")


if __name__ == "__main__":
    main()
