"""ZSM-dependent valuation of a partner's gains in the Version 5 reference game."""
# %% Experiment settings
REFERENCE_ETA = 10.
WEAK_CURVATURE = 1.
DEMAND = 1.
PRIMARY_WIDTH = .10
WIDTHS = (PRIMARY_WIDTH, .20, .30)
MODES = ("private", "replay", "feedback")
METRICS = ("zsm", "competition", "partner_competition", "competitive_context", "induced_competition")

import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from numba import njit

ROOT = Path(__file__).resolve().parent
FORMAL = ROOT.parents[1] / "study2_model/version5/part1"
RESULTS = ROOT / "Results"
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("v5_feedback_reference", FORMAL / "model.py")
game = importlib.util.module_from_spec(spec)
spec.loader.exec_module(game)
best_response = game.best_response


def partner_gains(resource, tau, network, prize, benefit, eta):
    """Terms added to the private advantages against cooperation and competition."""
    r, s = resource[:, None], tau[:, None]
    rj, sj = resource[network], tau[network]
    stake = np.minimum(prize, np.minimum(r, rj))
    def gains(x, t):
        initial = game.utility(x, t, eta)
        return game.utility(x + benefit, t, eta) - initial, .5 * (game.utility(x + stake, t, eta) - initial)
    # The initiating player values the sampled partner's gain, and conversely.
    return np.stack((*gains(rj, sj), *gains(r, s)), axis=-1)


@njit
def simulate(network, scores, gains, draws, prior, weight, window):
    rounds, n, _ = draws.shape
    degree = network.shape[1]
    last = np.zeros((3, n, 5))
    trace = np.empty((3, rounds, n))
    opponents = np.full((3, n), prior * weight)
    contexts = opponents.copy()
    for t in range(rounds):
        p = opponents / (weight + t)
        z = contexts / (weight + t)
        for i in range(n):
            edge = min(int(draws[t, i, 0] * degree), degree - 1)
            j = network[i, edge]
            ac, ad, jc, jd = scores[i, edge]
            bc, bd, kc, kd = gains[i, edge]
            for m in range(3):
                zi, zj = 0., 0.
                if m == 1:
                    zi, zj = z[0, i], z[0, j]
                elif m == 2:
                    zi, zj = z[m, i], z[m, j]
                own = draws[t, i, 1] < best_response(ac + zi * bc, ad + zi * bd, p[m, i])
                partner = draws[t, i, 2] < best_response(jc + zj * kc, jd + zj * kd, p[m, j])
                opponents[m, i] += partner
                contexts[m, i] += own or partner
                updated = contexts[m, i] / (weight + t + 1.)
                trace[m, t, i] = updated
                if t >= rounds - window:
                    private_action = draws[t, i, 1] < best_response(ac, ad, p[m, i])
                    assert own or not private_action
                    last[m, i, 0] += updated / window
                    last[m, i, 1] += own / window
                    last[m, i, 2] += partner / window
                    last[m, i, 3] += (own or partner) / window
                    last[m, i, 4] += (own and not private_action) / window
    return last, trace


def main():
    cfg = json.loads((FORMAL / "Results/settings.json").read_text())
    n, rounds, window = (cfg[k] for k in ("N", "ROUNDS", "WINDOW"))
    network = game.local_network(n, cfg["DEGREE"])
    endpoints = np.unique(np.r_[1, 5, 10, 25, 50, 100, np.arange(200, rounds, 100), rounds])
    ref = pd.read_csv(FORMAL / "Results/profiles_by_seed.csv").set_index(["seed","eta","nu","income"]).sort_index()
    weights = game.reference_weights(n)
    records, trajectories = [], []
    max_error = 0.
    for seed in cfg["SEEDS"]:
        r, uniform = game.reference_population(n, cfg["OMEGA"], seed)
        tau = game.threshold(r, uniform, DEMAND, cfg["SIGMA"], cfg["ELASTICITY"])
        dist = np.log(r / tau)
        near = np.abs(dist) <= PRIMARY_WIDTH
        zones = (dist < -PRIMARY_WIDTH, near, dist > PRIMARY_WIDTH)
        prize, benefit = [cfg[param] * game.pair_matrix(seed, network, cfg["PAYOFF_CV"], channel)[np.arange(n)[:,None], network]
                          for channel, param in enumerate(("A", "B"))]
        draws = game.paired_draws(seed, rounds, n)
        for eta in (REFERENCE_ETA, WEAK_CURVATURE):
            scores = game.scores(r, tau, network, prize, benefit, eta, cfg["KAPPA"])
            gains = partner_gains(r, tau, network, prize, benefit, eta)
            values, trace = simulate(network, scores, gains, draws, cfg["PRIOR_MEAN"], cfg["PRIOR_WEIGHT"], window)
            assert np.all((values >= 0.) & (values <= 1. + 1.e-12))
            assert np.array_equal(trace[1, 0], trace[2, 0])
            projected = weights.T @ values[0][:, [0, 1, 3]]
            expected = ref.loc[(seed, eta, DEMAND), ["zsm","competition","competitive_context"]].to_numpy()
            error = np.max(np.abs(projected - expected))
            assert error < 1.e-10
            max_error = max(max_error, error)
            for m, mode in enumerate(MODES):
                records.append(pd.DataFrame(dict(seed=seed, eta=eta, mode=mode, agent=np.arange(n),
                               resources=r, threshold=tau, distance=dist, **dict(zip(METRICS, values[m].T)))))
                for mask, name in zip(zones, ("below", "near", "above")):
                    group_z = trace[m][:, mask].mean(axis=1)
                    for t in np.r_[0, endpoints]:
                        trajectories.append(dict(seed=seed, eta=eta, mode=mode, zone=name,
                            round=t, zsm=cfg["PRIOR_MEAN"] if t == 0 else group_z[t - 1]))
    RESULTS.mkdir(exist_ok=True)
    pd.concat(records, ignore_index=True).to_csv(RESULTS / "agent_outcomes.csv.gz", index=False)
    pd.DataFrame(trajectories).to_csv(RESULTS / "trajectories.csv", index=False)
    (RESULTS / "design.json").write_text(json.dumps(dict(reference=cfg, eta=[REFERENCE_ETA, WEAK_CURVATURE],
        nu=DEMAND, widths=WIDTHS, primary_width=PRIMARY_WIDTH, modes=MODES,
        maximum_private_replication_error=float(max_error)), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
