"""Paired valuation and competitive-stake controls for the reference population."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from simulate import model, PART1, OUT


def main():
    cfg = json.loads((PART1 / "Results/settings.json").read_text())
    n = cfg["N"]
    network = model.local_network(n, cfg["DEGREE"])
    weights = model.reference_weights(n)
    focal = np.arange(n)[:, None]
    endpoints = np.array([.5, 1.5])
    reference_rise = np.diff(model.utility(endpoints, 1., cfg["ETA"])).item()
    cases = [(shape, cap) for shape in ("threshold", "concave")
             for cap in ("pair_balance", "common_balance")]
    rows = []
    with np.load(PART1 / "Results/reference_agents.npz") as ref:
        expected = ref["means"]
        np.testing.assert_array_equal(ref["seeds"], cfg["SEEDS"])
    for s, seed in enumerate(cfg["SEEDS"]):
        r, ranks = model.reference_population(n, cfg["OMEGA"], seed)
        tau = model.threshold(r, ranks, cfg["NU"], cfg["SIGMA"], cfg["ELASTICITY"])
        nominal = cfg["A"] * model.pair_matrix(seed, network, cfg["PAYOFF_CV"], 0)[focal, network]
        g = cfg["B"] * model.pair_matrix(seed, network, cfg["PAYOFF_CV"], 1)[focal, network]
        scores, actual = [], []
        for shape, cap in cases:
            ceiling = np.minimum(r[:, None], r[network]) if cap == "pair_balance" else r.min()
            h = np.minimum(nominal, ceiling)
            eta = cfg["ETA"] if shape == "threshold" else 1.
            factor = reference_rise / np.diff(model.utility(endpoints, 1., eta)).item()
            # An affine change in utility units scales every utility increment;
            # the competition cost stays fixed in the reference utility units.
            scores.append(factor * model.scores(r, tau, network, h, g, eta, cfg["KAPPA"]/factor))
            actual.append(h)
        outcomes, _ = model.simulate_population_fast(
            network, np.stack(scores), seed, cfg["ROUNDS"], cfg["WINDOW"],
            cfg["PRIOR_MEAN"], cfg["PRIOR_WEIGHT"])
        np.testing.assert_allclose(outcomes[0], expected[s], rtol=0, atol=1e-12)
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
                             ("threshold_minus_concave", pair.threshold-pair.concave)]:
            contrasts.append((cap, name, *model.interval(values)))
    outputs = pd.DataFrame(contrasts, columns=["cap", "utility", "estimate", "lo", "hi"])
    outputs.to_csv(OUT / "valuation_stake_contrasts.csv", index=False)
    print(outputs.to_string(index=False))
    print(f"Common affordable ceiling {r.min():.6f}; concave utility multiplier "
          f"{reference_rise / np.diff(model.utility(endpoints,1.,1.)).item():.6f}.")


if __name__ == "__main__":
    main()
