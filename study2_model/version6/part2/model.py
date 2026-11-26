"""Generate country-specific demands and project simulated choices to the WVS rank scale."""
import importlib.util
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import expit, ndtri

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("v6_part1_settings", ROOT.parent / "part1/simulate.py")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
core = base.core


def national_resources(market, disposable, n):
    """Match the midpoint and disposable SWIID Ginis on the finite population."""
    rank = (np.arange(n) + .5) / n
    z = ndtri(rank)
    weights = (2 * np.arange(n) + 1 - n) / n
    midpoint = (market + disposable) / 2
    def population(width):
        x = np.exp(width * z)
        return x / x.mean()
    def gini(x):
        return weights @ x / x.sum()
    omega = np.array([brentq(lambda width: gini(population(width)) - target, 0., 4.)
                      for target in midpoint])
    rate = 1 - disposable / midpoint
    r = np.stack([population(width) for width in omega]) * (1-rate[:, None]) + rate[:, None]
    np.testing.assert_allclose(r.mean(axis=1), 1., atol=1e-12)
    np.testing.assert_allclose(np.apply_along_axis(gini, 1, r), disposable, atol=1e-12)
    if np.any(r <= 0) or np.any(np.diff(r, axis=1) <= 0):
        raise ValueError("Country resource grids must be strictly positive and ordered.")
    return r, omega, rate


def fit_national_demand(counts, log_resources):
    """Survey-weighted grouped Bernoulli fit using 15 rank points per income band."""
    mass = counts.sum(axis=2)
    share = counts[:, :, :5].sum(axis=2) / np.maximum(mass, 1e-10)
    weight = mass / mass.sum(axis=1, keepdims=True)
    countries = len(mass)
    def loss(params):
        scale = np.exp(params[countries:, None, None])
        z = (log_resources - params[:countries, None, None]) / scale
        p = expit(-z)
        fitted = p.mean(axis=2).clip(1e-10, 1-1e-10)
        value = -np.sum(weight*(share*np.log(fitted)+(1-share)*np.log1p(-fitted))) / countries
        residual = weight*(fitted-share)/(fitted*(1-fitted))/countries
        link = p*(1-p)
        grad = np.r_[(residual*(link/scale).mean(axis=2)).sum(axis=1),
                     (residual*(link*z).mean(axis=2)).sum(axis=1)]
        return value, grad
    fit = minimize(loss, np.zeros(2*countries), jac=True, method="L-BFGS-B",
                   bounds=[(-15,15)]*countries + [(np.log(.1), np.log(6.))]*countries,
                   options=dict(maxiter=1500, gtol=1e-8, ftol=1e-12))
    if not fit.success:
        raise RuntimeError(fit.message)
    nu, sigma = np.split(np.exp(fit.x), 2)
    fitted = expit((np.log(nu[:,None,None])-log_resources)/sigma[:,None,None]).mean(axis=2)
    return nu, sigma, np.sqrt(np.sum(weight*(fitted-share)**2, axis=1))


def country_run(seed, resources, calibration, network, cfg):
    n = resources.shape[1]
    quantiles = (np.arange(n) + .5)/n
    stream = calibration.demand_rng_index.to_numpy(int)
    rng = np.random.default_rng(seed)
    demand_ranks = [rng.permutation(quantiles) for _ in range(stream.max()+1)]
    scores = []
    for r, i, nu, sigma in zip(resources, stream, calibration.nu, calibration.sigma):
        demand = core.threshold(r, demand_ranks[i], nu, sigma, 0.)
        scores.append(core.contest_scores(r, demand, network, cfg["A"], cfg["B"],
                                          cfg["ETA"], cfg["COST"]))
    draws = core.paired_draws(seed, cfg["ROUNDS"], n)
    return core.evaluate(network, scores, draws, cfg)



def category_means(values, data):
    total = np.einsum("cik,ci->ck", data["overlap"], values)
    return np.divide(total, data["mass"], out=np.zeros_like(total), where=data["mass"] > 0)


def metrics(observed,model):
    errors=model-observed
    return dict(r2=1-np.mean(errors**2)/np.var(observed),rmse=np.sqrt(np.mean(errors**2)),
                correlation=np.corrcoef(observed,model)[0,1],bias=errors.mean())
