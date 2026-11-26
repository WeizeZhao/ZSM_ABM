"""Rewired rank neighborhoods with a rank-dependent cost for downward competition."""
from pathlib import Path
import importlib.util
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

import numpy as np
from numba import njit
core = load_module('v5_network_core',ROOT.parent/'part1/model.py')
best_response = core.best_response

# Encounter contributions are recorded from each focal agent's perspective.
EVENT_NAMES = ('higher_partner_only', 'higher_focal_only', 'lower_partner_only',
               'lower_focal_only', 'both_higher_partner', 'both_lower_partner')


def evidence_weights(rounds,window,prior_weight):
    """Weight one encounter's contribution to mean ZSM over the reporting window."""
    increments = np.zeros(rounds)
    t = np.arange(rounds-window,rounds)
    increments[t] = 1./(window*(prior_weight+t+1.))
    return np.cumsum(increments[::-1])[::-1].copy()


@njit
def event_contributions(network,score,draws,weights,prior_mean,prior_weight):
    """Replay the baseline action draws and partition the competitive evidence by event type."""
    n,degree = network.shape
    observations = np.full(n,prior_mean*prior_weight)
    contributions = np.zeros((n,len(EVENT_NAMES)))
    for t in range(len(weights)):
        expected = observations/(prior_weight+t)
        for i in range(n):
            edge = min(int(draws[t,i,0]*degree),degree-1)
            j = network[i,edge]
            focal = draws[t,i,1] < best_response(score[i,edge,0],score[i,edge,1],expected[i])
            partner = draws[t,i,2] < best_response(score[i,edge,2],score[i,edge,3],expected[j])
            observations[i] += partner
            if not focal and not partner:
                continue
            # Reference resources are sorted in increasing rank. Ties cannot occur on this grid.
            if focal and partner:
                event = 4 if j>i else 5
            elif partner:
                event = 0 if j>i else 2
            else:
                event = 1 if i>j else 3
            contributions[i,event] += weights[t]
    return contributions


def network(n, degree, rho, seed):
    """Replace balanced neighbor-slot counts with uniform eligible partners."""
    local = core.local_network(n, degree)
    pools = local.copy()
    counts = np.full(n, int(np.floor(rho*degree)), dtype=int)
    extra = int(round(rho*degree*n))-int(counts.sum())
    counts[np.random.default_rng(np.random.SeedSequence([seed, 41])).permutation(n)[:extra]] += 1
    rng = np.random.default_rng(np.random.SeedSequence([seed, 40]))
    for i, count in enumerate(counts):
        slots = rng.permutation(degree)
        candidates = rng.permutation(np.delete(np.arange(n), i))
        retained = pools[i, slots[count:]]
        choices = candidates[~np.isin(candidates, retained)][:count]
        pools[i, slots[:count]] = choices
    if any(i in row or len(set(row)) != degree for i, row in enumerate(pools)):
        raise ArithmeticError('Invalid neighborhood.')
    return pools, dict(replaced_slots=int(counts.sum()),
        nonlocal_fraction=float(np.mean([j not in local[i] for i,row in enumerate(pools) for j in row])),
        mean_rank_distance=float(np.abs(np.arange(n)[:,None]-pools).mean()/n))
