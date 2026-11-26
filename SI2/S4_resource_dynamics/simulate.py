"""Study 2 SI. Bilateral settlement with temporary or permanent resource balances."""
# %% Experiment settings
HALF_LIVES = (0., 1., 5., float("inf"))  # Measured in rounds.
CASES = ((10., 1.), (10., .2), (1., 1.))  # (eta, nu), as in the main figure.
TRACE_STEP = 25
TRANSFER_CHECK = (10., 1.)
LOG_BAND = .10
RETURN_HORIZON = 50  # Complete follow-up for each recorded departure.

from pathlib import Path
import importlib.util
import json
import sys

import numpy as np
import pandas as pd
from numba import njit
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parent
FORMAL = ROOT.parents[1] / "study2_model/version5/part1"
RESULTS = ROOT / "Results"
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("study2_reference_game", FORMAL / "model.py")
game = importlib.util.module_from_spec(spec)
spec.loader.exec_module(game)
best_response = game.best_response


@njit
def utility(x, threshold, eta):
    if x <= 0.:
        return 0.
    if x >= threshold:
        return 1. / (1. + (threshold / x) ** eta)
    power = (x / threshold) ** eta
    return power / (1. + power)


@njit
def choice(x, threshold, stake, benefit, eta, cost, expectation):
    up = utility(x + stake, threshold, eta)
    ac = up - utility(x + benefit, threshold, eta) - cost
    ad = .5 * (up - utility(x - stake, threshold, eta)) - cost
    return best_response(ac, ad, expectation)


@njit
def run_game(base, threshold, network, prizes, benefits, eta, cost, draws, order,
             decay, prior_mean, prior_weight, save_production, normalize):
    rounds, n = order.shape
    degree = network.shape[1]
    balances = np.empty((rounds, n))
    beliefs = np.empty_like(balances)
    competition = np.zeros(rounds)
    gross_production = np.zeros(rounds)
    cash = base.copy()
    opponents = np.full(n, prior_mean * prior_weight)
    contexts = opponents.copy()
    largest_budget_error = 0.
    original_total = base.sum()
    competition_by_zone = np.zeros((rounds, 3, 2), dtype=np.int64)
    near_transfers = np.zeros((rounds, 2, 2), dtype=np.int64)
    lower, upper = threshold * np.exp(-LOG_BAND), threshold * np.exp(LOG_BAND)
    for t0 in range(rounds):
        p = opponents / (prior_weight + t0)
        last = np.zeros(n, dtype=np.int64)
        expected_total = base.sum() + (cash.sum() - base.sum()) * decay[n]
        for tick in range(n):
            i = order[t0, tick]
            edge = min(int(draws[t0, i, 0] * degree), degree - 1)
            j = network[i, edge]
            fi = decay[tick - last[i]]
            fj = decay[tick - last[j]]
            xi = (1. - fi) * base[i] + fi * cash[i]
            xj = (1. - fj) * base[j] + fj * cash[j]
            stake = min(prizes[i, edge], xi, xj)
            benefit = benefits[i, edge]
            di = choice(xi, threshold[i], stake, benefit, eta, cost, p[i])
            dj = choice(xj, threshold[j], stake, benefit, eta, cost, p[j])
            own = draws[t0, i, 1] < di
            partner = draws[t0, i, 2] < dj
            zone = 0 if xi < lower[i] else (2 if xi > upper[i] else 1)
            competition_by_zone[t0, zone, 0] += 1
            competition_by_zone[t0, zone, 1] += own
            if own or partner:
                i_wins = own and (not partner or draws[t0, i, 3] < .5)
                transfer = stake if i_wins else -stake
                cash[i], cash[j] = xi + transfer, xj - transfer
                if stake > 0.:
                    for who, before, change in ((i, xi, transfer), (j, xj, -transfer)):
                        if lower[who] <= before <= upper[who]:
                            side = int(change > 0.)
                            near_transfers[t0, side, 0] += 1
                            near_transfers[t0, side, 1] += (cash[who] < lower[who] or cash[who] > upper[who])
            else:
                saved = benefit if save_production else 0.
                cash[i], cash[j] = xi + saved, xj + saved
                gross_production[t0] += 2. * benefit
                expected_total += 2. * saved * decay[n - tick]
            last[i] = last[j] = tick
            competition[t0] += own / n
            opponents[i] += partner
            contexts[i] += own or partner
        for i in range(n):
            f = decay[n - last[i]]
            cash[i] = (1. - f) * base[i] + f * cash[i]
        error = abs(cash.sum() - expected_total) / max(1., expected_total)
        largest_budget_error = max(largest_budget_error, error)
        assert cash.min() >= 0. and error < 1.e-10
        if normalize:
            cash *= original_total / cash.sum()
            assert abs(cash.sum() / original_total - 1.) < 1.e-12
        balances[t0] = cash
        beliefs[t0] = contexts / (prior_weight + t0 + 1.)
    return (balances, beliefs, competition, gross_production, largest_budget_error,
            competition_by_zone, near_transfers)


def describe(base, tau, cash):
    n = len(base)
    sorted_cash = np.sort(cash, axis=1)
    total = sorted_cash.sum(axis=1)
    return pd.DataFrame(dict(
        mean_resource=cash.mean(axis=1),
        gini=sorted_cash @ (2. * np.arange(1, n + 1) - n - 1.) / (n * total),
        top10_share=sorted_cash[:, -n // 10:].sum(axis=1) / total,
        below=(cash < tau).mean(axis=1),
        zero_balance=(cash == 0.).mean(axis=1),
        opposite_side=((cash < tau) != (base < tau)).mean(axis=1),
        near=((cash >= tau * np.exp(-LOG_BAND)) & (cash <= tau * np.exp(LOG_BAND))).mean(axis=1)))


def threshold_passages(base, tau, cash, choices, settlements, window):
    """Classify round-end exits and follow each exit for the same number of rounds."""
    horizon = RETURN_HORIZON
    assert horizon < window
    series = np.vstack((base, cash))
    zone = np.where(series < tau * np.exp(-LOG_BAND), -1,
                    np.where(series > tau * np.exp(LOG_BAND), 1, 0))
    rounds = len(cash)
    next_visit = np.full(zone.shape[1], rounds + horizon + 1, dtype=int)
    return_delay = np.empty_like(zone, dtype=int)
    for t in range(rounds, -1, -1):
        return_delay[t] = next_visit - t
        next_visit[zone[t] == 0] = t
    for name, first, last in (("early", 1, window), ("late", rounds - window + 1, rounds)):
        follow = slice(first, last - horizon + 1)
        previous = zone[first - 1:last - horizon]
        for index, side in enumerate((-1, 0, 1)):
            exposure, competed = choices[first - 1:last, index].sum(axis=0)
            departed = (previous == 0) & (zone[follow] == side) & (side != 0)
            returned = departed & (return_delay[follow] <= horizon)
            settled = settlements[first - 1:last].sum(axis=0)
            yield dict(window=name, zone=("below", "near", "above")[index],
                       focal_encounters=exposure, focal_competitions=competed,
                       departures=departed.sum(), returned=returned.sum(),
                       near_competitive_settlements=0 if side == 0 else settled[int(side > 0), 0],
                       immediate_zone_exits=0 if side == 0 else settled[int(side > 0), 1],
                       occupants=(zone[first:last + 1] == side).sum(),
                       agent_rounds=(last - first + 1) * len(base))


def profiles_by_current_balance(cash, beliefs, weights):
    order = np.argsort(cash, axis=1, kind="stable")
    ranked = np.take_along_axis(beliefs, order, axis=1)
    values = np.take_along_axis(cash, order, axis=1)
    for t0 in np.flatnonzero(np.any(np.diff(values, axis=1) == 0., axis=1)):
        starts = np.r_[0, 1 + np.flatnonzero(np.diff(values[t0]) != 0.), values.shape[1]]
        for a, b in zip(starts[:-1], starts[1:]):
            if b - a > 1:
                ranked[t0, a:b] = ranked[t0, a:b].mean()
    return ranked.mean(axis=0) @ weights


def main():
    cfg = json.loads((FORMAL / "Results/settings.json").read_text())
    n, rounds, window = (cfg[k] for k in ("N", "ROUNDS", "WINDOW"))
    network = game.local_network(n, cfg["DEGREE"])
    weights = game.reference_weights(n)
    ref = pd.read_csv(FORMAL / "Results/profiles_by_seed.csv").set_index(["seed", "eta", "nu", "income"]).sort_index()
    profiles, windows, traces, density, passages = [], [], [], [], []
    worst_error = worst_replication = 0.
    for seed in cfg["SEEDS"]:
        base, u = game.reference_population(n, cfg["OMEGA"], seed)
        prizes, benefits = [cfg[k] * game.pair_matrix(seed, network, cfg["PAYOFF_CV"], channel)[np.arange(n)[:, None], network]
                            for channel, k in enumerate(("A", "B"))]
        draws = game.paired_draws(seed, rounds, n)
        rng = np.random.default_rng(np.random.SeedSequence([seed, 61]))
        order = np.array([rng.permutation(n) for _ in range(rounds)])
        for eta, nu in CASES:
            tau = game.threshold(base, u, nu, cfg["SIGMA"], cfg["ELASTICITY"])
            scenarios = [("all", h, False) for h in HALF_LIVES] + [("all", np.inf, True)]
            if (eta, nu) == TRANSFER_CHECK:
                scenarios += [("transfers", h, False) for h in HALF_LIVES if h > 0.]
            for carry, h, normalize in scenarios:
                # All events have separate timestamps; the fixed-resource limit resets immediately.
                decay = np.zeros(n + 1) if h == 0 else np.exp2(-np.arange(n + 1) / (h * n))
                mode = "normalized" if normalize else ("permanent" if np.isinf(h) else ("fixed" if h == 0 else f"h{h:g}"))
                key = dict(seed=seed, eta=eta, nu=nu, carry=carry, persistence=mode)
                cash, z, comp, surplus, error, zone_choices, settlements = run_game(
                    base, tau, network, prizes, benefits, eta, cfg["KAPPA"], draws, order, decay,
                    cfg["PRIOR_MEAN"], cfg["PRIOR_WEIGHT"], carry == "all", normalize)
                if carry == "transfers" or normalize:
                    assert np.max(np.abs(cash.mean(axis=1) - base.mean())) < 1.e-10
                worst_error = max(worst_error, error)
                late = slice(-window, None)
                fixed_rank = z[late].mean(axis=0) @ weights
                current_rank = profiles_by_current_balance(cash[late], z[late], weights)
                if h == 0:
                    expected = ref.loc[(seed, eta, nu), "zsm"].sort_index().to_numpy()
                    delta = np.max(np.abs(fixed_rank - expected))
                    assert delta < 1.e-10 and np.array_equal(cash[-1], base)
                    worst_replication = max(worst_replication, delta)
                for i, (initial, current) in enumerate(zip(fixed_rank, current_rank), 1):
                    profiles.append(dict(**key, income=i, initial=initial, current=current))
                stats = describe(base, tau, cash)
                stats["zsm"] = z.mean(axis=1)
                stats["competition"] = comp
                stats["cooperative_output_per_person"] = surplus / n
                for name, period in [("preceding", slice(-2 * window, -window)), ("final", late)]:
                    ranks = rankdata(cash[period], axis=1)
                    corr = ((ranks - (n + 1) / 2) @ (np.arange(1, n+1) - (n + 1) / 2)
                            / (n * ranks.std(axis=1) * np.arange(n).std()))
                    windows.append(dict(**key, window=name, mean_rank_correlation=corr.mean(),
                                        **stats.iloc[period].mean().to_dict()))
                if (eta, nu) == CASES[0]:
                    passages.extend(dict(**key, **row) for row in threshold_passages(
                        base, tau, cash, zone_choices, settlements, window))
                    start = describe(base, tau, base[None, :]).iloc[0].to_dict()
                    traces.append(dict(**key, period=0, **start))
                    for tick in range(TRACE_STEP - 1, rounds, TRACE_STEP):
                        traces.append(dict(**key, period=tick + 1, **stats.iloc[tick].to_dict()))
                    relative = cash[late] / cash[late].mean(axis=1, keepdims=True)
                    edges = np.r_[np.arange(41) / 10., np.inf]
                    counts, _ = np.histogram(relative, bins=edges)
                    for edge, count in zip(edges[:-1], counts):
                        density.append(dict(**key, lower_edge=edge, share=count / relative.size))
        print(f"Completed seed {seed}", flush=True)
    RESULTS.mkdir(exist_ok=True)
    for name, data in [("income_profiles", profiles), ("window_diagnostics", windows),
                       ("resource_trajectories", traces), ("resource_distribution", density),
                       ("threshold_passages", passages)]:
        pd.DataFrame(data).to_csv(RESULTS / (name + ".csv"), index=False)
    (RESULTS / "design.json").write_text(json.dumps(dict(
        reference=cfg, cases=CASES, transfer_check=TRANSFER_CHECK, half_lives_rounds=["permanent" if np.isinf(h) else h for h in HALF_LIVES],
        normalization="All balances multiplied at each round end by the initial total divided by the post-settlement total; thresholds fixed.",
        log_threshold_band=LOG_BAND, return_horizon_rounds=RETURN_HORIZON,
        validation=dict(max_relative_round_budget_error=worst_error,
                        max_fixed_profile_error=worst_replication)),
        indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

