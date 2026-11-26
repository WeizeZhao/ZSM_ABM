"""Round-by-round convergence of the Version 6 reference population."""
from pathlib import Path
import importlib.util
import json
import sys

import numpy as np
import pandas as pd
from numba import njit
from scipy.stats import t

# %% Simulation settings
ROUNDS = 5000
LATE_BLOCK = 1000
PRACTICAL_MARGIN = .01  # Absolute change on the 0-1 scale.

ROOT = Path(__file__).resolve().parent
PART1 = ROOT.parents[1] / "part1"
OUT = ROOT / "Results"
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("v6_convergence_game", PART1 / "model.py")
game = importlib.util.module_from_spec(spec)
spec.loader.exec_module(game)
best_response = game.best_response


@njit
def record_encounters(network, scores, draws, prior, prior_weight):
    """Record whether either party competed in each initiator's sampled encounter."""
    rounds, agents, _ = draws.shape
    degree = network.shape[1]
    partner_count = np.full(agents, prior * prior_weight)
    events = np.empty((rounds, agents), dtype=np.bool_)
    for step in range(rounds):
        expected = partner_count / (prior_weight + step)
        for i in range(agents):
            edge = min(int(draws[step, i, 0] * degree), degree - 1)
            j = network[i, edge]
            ac, ad, jc, jd = scores[i, edge]
            own = draws[step, i, 1] < best_response(ac, ad, expected[i])
            partner = draws[step, i, 2] < best_response(jc, jd, expected[j])
            partner_count[i] += partner
            events[step, i] = own or partner
    return events


def category_history(cfg, seed, network, weights, reference):
    n, prior, mass = cfg["N"], cfg["PRIOR_MEAN"], cfg["PRIOR_WEIGHT"]
    resource, ranks = game.reference_population(n, cfg["OMEGA"], seed)
    demand = game.threshold(resource, ranks, cfg["NU"], cfg["SIGMA"], 0.)
    scores = game.contest_scores(resource, demand, network, cfg["A"], cfg["B"], cfg["ETA"], cfg["COST"])
    events = record_encounters(network, scores, game.paired_draws(seed, ROUNDS, n), prior, mass)
    rounds = np.arange(1, ROUNDS + 1)[:, None]
    beliefs = (prior * mass + np.cumsum(events, axis=0)) / (mass + rounds)
    window = slice(cfg["ROUNDS"] - cfg["WINDOW"], cfg["ROUNDS"])
    np.testing.assert_allclose(beliefs[window].mean(axis=0) @ weights, reference[:, 0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(events[window].mean(axis=0) @ weights, reference[:, 1], rtol=0, atol=1e-12)
    initial = np.full((1, weights.shape[1]), prior)
    return np.vstack((initial, beliefs @ weights)), events @ weights


def window_comparisons(zsm, event_rate, cfg):
    main_end, w = cfg["ROUNDS"], cfg["WINDOW"]
    periods = {
        "main_vs_terminal": ((main_end - w + 1, main_end), (ROUNDS - w + 1, ROUNDS)),
        "last_two_reporting_windows": ((ROUNDS - 2*w + 1, ROUNDS - w), (ROUNDS - w + 1, ROUNDS)),
        "last_two_long_blocks": ((ROUNDS - 2*LATE_BLOCK + 1, ROUNDS - LATE_BLOCK),
                                 (ROUNDS - LATE_BLOCK + 1, ROUNDS)),
    }
    records = []
    for label, ((start1, end1), (start2, end2)) in periods.items():
        for metric, series in (("zsm", zsm[:, 1:]), ("zero_sum_encounter_rate", event_rate)):
            early = series[:, start1-1:end1].mean(axis=1)
            late = series[:, start2-1:end2].mean(axis=1)
            difference = late - early
            mean, lo, hi = game.interval(difference)
            n, categories = difference.shape
            simultaneous_half = t.ppf(1 - .05 / (2 * categories), n-1) * difference.std(axis=0, ddof=1) / np.sqrt(n)
            for i in range(categories):
                lower_all, upper_all = mean[i] - simultaneous_half[i], mean[i] + simultaneous_half[i]
                records.append(dict(comparison=label, metric=metric, income=i+1,
                                    earlier_start=start1, earlier_end=end1, later_start=start2, later_end=end2,
                                    earlier_mean=early[:, i].mean(), later_mean=late[:, i].mean(),
                                    change=mean[i], lower95=lo[i], upper95=hi[i],
                                    simultaneous_lower95=lower_all, simultaneous_upper95=upper_all,
                                    within_margin=lower_all > -PRACTICAL_MARGIN and upper_all < PRACTICAL_MARGIN,
                                    mean_abs_change_across_seeds=np.abs(difference[:, i]).mean(),
                                    max_abs_change_across_seeds=np.abs(difference[:, i]).max()))
    return pd.DataFrame(records)


def main():
    cfg = json.loads((PART1 / "Results/settings.json").read_text(encoding="utf-8"))
    if ROUNDS < max(cfg["ROUNDS"] + cfg["WINDOW"], 2 * LATE_BLOCK, 2 * cfg["WINDOW"]):
        raise ValueError("The extended run must contain the reference and late comparison windows.")
    network = game.local_network(cfg["N"], cfg["DEGREE"])
    weights = game.reference_weights(cfg["N"])
    np.testing.assert_allclose(weights.sum(axis=0), 1.)
    base = pd.read_csv(PART1/"Results/profiles_by_seed.csv.gz").query("cohort=='reference'")
    base = base[base.eta.eq(cfg["ETA"]) & base.nu.eq(cfg["NU"])].sort_values(["seed","income"])
    np.testing.assert_array_equal(base.seed.unique(), cfg["reference_seeds"])
    reference = base[["zsm","competitive_context"]].to_numpy().reshape(-1,10,2)
    histories, observed = [], []
    for ix, seed in enumerate(cfg["reference_seeds"]):
        zsm, event_rate = category_history(cfg, seed, network, weights, reference[ix])
        histories.append(zsm)
        observed.append(event_rate)
    zsm, events = np.stack(histories), np.stack(observed)
    round_id = np.arange(ROUNDS + 1)
    group_ids = np.arange(1, weights.shape[1] + 1)
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT / "trajectories_by_seed.npz", seed=cfg["reference_seeds"], income=group_ids,
                        zsm_round=round_id, event_round=round_id[1:], zsm=zsm, event_rate=events)
    mean, lower, upper = game.interval(zsm)
    trajectory = pd.DataFrame(dict(
        round=np.repeat(round_id, len(group_ids)), income=np.tile(group_ids, len(round_id)),
        zsm=mean.ravel(), lower95=lower.ravel(), upper95=upper.ravel(),
        event_rate=np.vstack((np.full(len(group_ids), np.nan), events.mean(axis=0))).ravel()))
    trajectory.to_csv(OUT / "trajectories.csv", index=False)
    window_comparisons(zsm, events, cfg).to_csv(OUT / "window_comparisons.csv", index=False)
    terminal_mean = mean[-cfg["WINDOW"]:].mean(axis=0)
    outside = np.abs(mean - terminal_mean) > PRACTICAL_MARGIN
    last_exit = np.where(outside, round_id[:, None], -1).max(axis=0)
    pd.DataFrame(dict(income=group_ids, terminal_window_mean=terminal_mean,
                      first_round_remaining_within_margin=np.where(last_exit == ROUNDS, np.nan, last_exit + 1)
                      )).to_csv(OUT / "stabilization_by_income.csv", index=False)
    settings = {"reference_settings": cfg, "extended_rounds": ROUNDS, "late_block_rounds": LATE_BLOCK,
                "practical_margin": PRACTICAL_MARGIN, "seeds_paired_across_windows": True,
                "reference_check": "Each seed, each income category: verify ZSM and competitive encounter frequency in the original reporting window (absolute tolerance 1e-12).",
                "intervals": "Paired Student-t intervals across independent seeds. Simultaneous intervals use Bonferroni across the ten categories within each comparison and outcome.",
                "stabilization": "First round from which the across-seed category mean stays within the practical margin of its final reporting-window mean through the end of the observed run.",
                "event_rate": "Share of newly observed focal encounters in that round in which one or both partners compete. Round zero has no observations."}
    (OUT / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    print(f"Verified {len(zsm)} reference prefixes; recorded {ROUNDS} rounds for {len(group_ids)} income categories.")


if __name__ == "__main__":
    main()
