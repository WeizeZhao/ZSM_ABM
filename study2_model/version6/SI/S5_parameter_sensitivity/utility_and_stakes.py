"""Paired valuation and competitive-stake controls for the reference population."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import runpy
import sys
sys.dont_write_bytecode = True
local=runpy.run_path(str(Path(__file__).with_name("simulate.py")))
model, PART1, OUT, payoff_scores = [local[k] for k in ("model","PART1","OUT","payoff_scores")]


def main():
    cfg = json.loads((PART1 / "Results/settings.json").read_text())
    n = cfg["N"]
    network = model.local_network(n, cfg["DEGREE"])
    weights = model.reference_weights(n)
    focal = np.arange(n)[:, None]
    endpoints = np.array([.5, 1.5])
    reference_rise = np.diff(model.utility(endpoints, 1., cfg["ETA"])).item()
    cases = [(shape, cap) for shape in ("threshold", "concave","linear")
             for cap in ("pair_balance", "common_balance")]
    rows = []
    reference=pd.read_csv(PART1/"Results/profiles_by_seed.csv.gz").query("cohort=='reference'")
    reference=reference[reference.eta.eq(cfg["ETA"]) & reference.nu.eq(cfg["NU"])].sort_values(["seed","income"])
    expected=reference[list(model.METRICS)].to_numpy().reshape(-1,10,4)
    for s, seed in enumerate(cfg["reference_seeds"]):
        r, ranks = model.reference_population(n, cfg["OMEGA"], seed)
        tau = model.threshold(r, ranks, cfg["NU"], cfg["SIGMA"], 0.)
        nominal = np.full(network.shape,cfg["A"])
        g = cfg["B"]
        scores, actual = [], []
        for shape, cap in cases:
            ceiling = np.minimum(r[:, None], r[network]) if cap == "pair_balance" else r.min()
            h = np.minimum(nominal, ceiling)
            scores.append(payoff_scores(r,tau,network,h,g,cfg["ETA"],cfg["COST"],shape))
            actual.append(h)
        outcomes = model.evaluate(network,scores,model.paired_draws(seed,cfg["ROUNDS"],n),cfg)
        np.testing.assert_allclose(weights.T @ outcomes[0], expected[s], rtol=0, atol=1e-12)
        for (shape, cap), out, score, h in zip(cases, outcomes, scores, actual):
            p = out[:, 3]
            advantage = (1-p)*score[:, :, 0].mean(1) + p*score[:, :, 1].mean(1)
            measures = np.column_stack([(nominal > h).mean(1), h.mean(1), advantage,
                                        out[:, 1], out[:, 0]])
            for income, values in enumerate(weights.T @ measures, 1):
                rows.append((seed, shape, cap, income, *values))
    data = pd.DataFrame(rows, columns=["seed", "utility", "cap", "income", "capped_share",
                                       "mean_stake", "advantage", "competition", "zsm"])
    data.to_csv(OUT / "valuation_stake_profiles_by_seed.csv", index=False)
    keys = ["utility", "cap"]
    metrics = list(data.columns[4:])
    data.groupby(keys+["income"])[metrics].mean().to_csv(OUT / "valuation_stake_profiles.csv")
    bands = data.query("2 <= income <= 5").groupby(keys+["seed"])[metrics].mean()
    base = data.query("income == 1").set_index(keys+["seed"])[metrics]
    gap = (bands-base).reset_index()
    contrasts = []
    for cap, group in gap.groupby("cap"):
        pair = group.pivot(index="seed", columns="utility", values="zsm")
        for name, values in [("threshold", pair.threshold), ("concave", pair.concave),
                             ("linear", pair.linear), ("threshold_minus_concave", pair.threshold-pair.concave)]:
            contrasts.append((cap, name, *model.interval(values)))
    outputs = pd.DataFrame(contrasts, columns=["cap", "utility", "estimate", "lo", "hi"])
    outputs.to_csv(OUT / "valuation_stake_contrasts.csv", index=False)
    print(outputs.to_string(index=False))


if __name__ == "__main__":
    main()
