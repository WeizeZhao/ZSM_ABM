"""Country projections and empirical trend for the Version 5 prediction check."""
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
from scipy.stats import t as student_t
core = load_module('v5_country_core', ROOT.parent/'part1/model.py')


def rank_profiles(seed, data, calibration, cfg, cross_countries=False):
    """Simulate rank-specific ZSM for matched countries or all resource and demand pairs."""
    resources = data["resource"]
    count, n = resources.shape
    network = core.local_network(n, cfg["DEGREE"])
    agent = np.arange(n)[:, None]
    comp = cfg["A"] * core.pair_matrix(seed, network, cfg["PAYOFF_CV"], 0)[agent, network]
    coop = cfg["B"] * core.pair_matrix(seed, network, cfg["PAYOFF_CV"], 1)[agent, network]
    draws = core.paired_draws(seed, cfg["ROUNDS"], n)
    quantiles = (np.arange(n) + .5) / n
    rng = np.random.default_rng(seed)
    stream_ids = calibration["demand_rng_index"].to_numpy(int) if "demand_rng_index" in calibration else np.arange(count)
    draws_by_id = [rng.permutation(quantiles) for _ in range(stream_ids.max()+1)]
    demand_ranks = [draws_by_id[j] for j in stream_ids]
    median = calibration.nu.to_numpy()
    dispersion = calibration.sigma.to_numpy()
    indices = np.arange(count)
    if cross_countries:
        pairs = np.indices((count, count)).reshape(2, -1).T
    else:
        pairs = np.column_stack((indices, indices))
    result = np.empty((len(pairs), n))
    for start in range(0, len(pairs), 104):
        batch = pairs[start:start + 104]
        scores = []
        for resource_id, demand_id in batch:
            r = resources[resource_id]
            tau = core.threshold(r, demand_ranks[demand_id], median[demand_id],
                                 dispersion[demand_id], cfg["ELASTICITY"])
            scores.append(core.scores(r, tau, network, comp, coop, cfg["ETA"], cfg["KAPPA"]))
        means, _ = core._population_parallel(network, np.stack(scores), draws, cfg["WINDOW"],
                                              cfg["PRIOR_MEAN"], cfg["PRIOR_WEIGHT"])
        result[start:start + len(batch)] = means[:, :, 0]
    if cross_countries:
        return result.reshape(count, count, n)
    return result


def category_means(values, data):
    total = np.einsum("cik,ci->ck", data["overlap"], values)
    return np.divide(total, data["mass"], out=np.zeros_like(total), where=data["mass"] > 0)


def country_profiles(seed, data, calibration, cfg):
    return category_means(rank_profiles(seed, data, calibration, cfg), data)


def metrics(observed,model):
    errors=model-observed
    return dict(r2=1-np.mean(errors**2)/np.var(observed),rmse=np.sqrt(np.mean(errors**2)),
                correlation=np.corrcoef(observed,model)[0,1],bias=errors.mean())


def redistribution_trend(slopes, countries, grid):
    """Equal-country OLS with centered macro controls and HC3 confidence intervals."""
    r = countries.abs_red.to_numpy()
    controls = countries[['gini_mkt', 'log_gdp']].to_numpy()
    controls = controls-controls.mean(0)
    x = np.c_[np.ones(len(r)), r-r.mean(), controls]
    inverse = np.linalg.pinv(x.T@x)
    beta = inverse@x.T@slopes
    residual = slopes-x@beta
    leverage = np.einsum('ij,jk,ik->i', x, inverse, x)
    scores = x*(residual/(1-leverage))[:, None]
    covariance = inverse@(scores.T@scores)@inverse
    se = np.sqrt(np.maximum(0, np.diag(covariance)))
    df = len(r)-x.shape[1]
    critical = student_t.ppf(.975, df)
    target = np.c_[np.ones(len(grid)), grid-r.mean(), np.zeros((len(grid), 2))]
    fitted = target@beta
    half = critical*np.sqrt(np.maximum(0, np.einsum('ij,jk,ik->i', target, covariance, target)))
    adjusted = slopes-controls@beta[2:]
    p = 2*student_t.sf(np.abs(np.divide(beta, se, out=np.zeros_like(beta), where=se>0)), df)
    r2 = 1-np.sum(residual**2)/np.sum((slopes-slopes.mean())**2)
    return dict(beta=beta, se=se, lower=beta-critical*se, upper=beta+critical*se,
                p=p, covariance=covariance, adjusted=adjusted, fitted=fitted,
                curve_lower=fitted-half, curve_upper=fitted+half, df=df, r2=float(r2))
