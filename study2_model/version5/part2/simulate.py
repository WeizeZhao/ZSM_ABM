"""Study 2.2. Frozen WVS/SWIID calibration and country-gradient prediction."""
# %% Simulation and evaluation settings
N = 300                           # Must match the archived rank-integration grid.
ROUNDS, WINDOW, DEGREE = 1500,300,8
SEED_BLOCKS = {'original':list(range(872101,872131)), 'replication':list(range(876001,876031))}
ETA, ELASTICITY = 10.,.5
A, B, PAYOFF_CV, KAPPA = .5,.25,1.,.25
PRIOR_MEAN, PRIOR_WEIGHT = .5,2.
OBSERVATION_SCALE = 2.4247805160357707
EXCLUDED_FROM_GRADIENT = ['MAR']
PERMUTATIONS = 20_000
PERMUTATION_SEED = 20261121
FIGURE_DPI = 300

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

import json
import numpy as np
import pandas as pd
from numba import config, set_num_threads
from scipy.special import expit
from scipy.optimize import minimize
model=load_module('v5_prediction',ROOT/'model.py')
OUT=ROOT/'Results'
INCOME_RANGE = '1-10'

def calibrate_demand(countries):
    """Fit household demand to the country-documented Wave 6 financial ratings."""
    empirical = ROOT.parents[2] / 'study1_empirical'
    survey = load_module('v5_wvs_design', empirical / 'analyze_nonlinearity.py')
    data = survey.load_data()
    data['ideology_c'] = data.ideology - 5.5
    sample, _ = survey.available_country_sample(
        data.loc[data.country.isin(countries.country)], extras=['gini_disp','log_gdp'],
        outcomes=(), min_n=survey.MIN_COUNTRY_N, min_categories=survey.MIN_INCOME_CATEGORIES)
    file = OUT / 'Inputs/ordinal_economic_arrays.npz'
    with np.load(file) as inputs:
        logr = inputs['logr']
    counts = np.zeros((5, len(countries), 10, 10))
    folds = np.random.default_rng(20261118)
    calibration = countries[['country','year','gini_disp','log_gdp','country_name','demand_rng_index']].copy()
    for i, country in enumerate(countries.country):
        respondents = sample.loc[sample.country == country]
        fold = folds.permutation(len(respondents)) % 5
        valid = respondents.fd.between(1, 10)
        respondents = respondents.loc[valid]
        # Study 1 FD is 11 minus satisfaction. Index 0 is the least satisfied response.
        rating = 10 - respondents.fd.to_numpy(int)
        np.add.at(counts, (fold[valid], i, respondents.income.to_numpy(int)-1, rating),
                  respondents.weight.to_numpy())
        cells = counts[:, i].sum(axis=0)
        low = cells[:, :5].sum(axis=1)
        total = cells.sum(axis=1)

        def loss(params):
            location, log_dispersion = params
            z = (location-logr[i]) / np.exp(log_dispersion)
            cdf = expit(z)
            p = np.clip(cdf.mean(axis=1), 1.e-12, 1-1.e-12)
            value = -np.sum(low*np.log(p)+(total-low)*np.log1p(-p)) / total.sum()
            link = cdf*(1-cdf)
            residual = (total*p-low)/(p*(1-p)*total.sum())
            gradient = [residual @ (link/np.exp(log_dispersion)).mean(axis=1),
                        residual @ (-z*link).mean(axis=1)]
            return value, gradient

        fit = minimize(loss, [0., 0.], jac=True, method='L-BFGS-B',
                       bounds=[(-15., 15.), (np.log(.1), np.log(6.))],
                       options={'ftol':1.e-14, 'gtol':1.e-10, 'maxiter':1000})
        if not fit.success:
            raise RuntimeError(f'{country}: {fit.message}')
        calibration.loc[i, ['nu','sigma']] = np.exp(fit.x)
        nu, sigma = np.exp(fit.x)
        predicted = expit((fit.x[0]-logr[i])/sigma).mean(axis=1)
        observed = np.divide(low, total, out=np.zeros_like(low), where=total > 0)
        category = np.arange(1, 11) - np.average(np.arange(1, 11), weights=total)
        countries.loc[i, ['fd_n','low_satisfaction','fd_income_gradient']] = [
            len(respondents), low.sum()/total.sum(), (category@low)/(category**2@total)]
        countries.loc[i, ['nu','sigma','rmse']] = [
            nu, sigma, np.sqrt(np.average((predicted-observed)**2, weights=total))]
        countries.loc[i, 'boundary'] = np.isclose(sigma, .1) or np.isclose(sigma, 6.)
    np.savez_compressed(file, counts=counts, logr=logr)
    calibration.to_csv(OUT/'Inputs/country_sigma_calibration.csv', index=False)
    countries.to_csv(OUT/'Inputs/countries52.csv', index=False)
    return calibration


def calibration_check(countries,calibration):
    with np.load(OUT/'Inputs/ordinal_economic_arrays.npz') as econ:
        counts=econ['counts'].sum(0)
        # Fifteen integration points per country and income category in the locked FD calibration.
        predicted=expit((np.log(calibration.nu.to_numpy()[:,None,None])-econ['logr'])/
                        calibration.sigma.to_numpy()[:,None,None]).mean(2)
    mass=counts.sum(2)
    observed=np.divide(counts[:,:,:5].sum(2),mass,out=np.full_like(mass,np.nan),where=mass>0)
    rows=[]
    for c,iso in enumerate(countries.country):
        for k in range(10):
            rows.append(dict(country=iso,income=k+1,weight=mass[c,k],observed=observed[c,k],
                             predicted=predicted[c,k] if mass[c,k]>0 else np.nan))
    pd.DataFrame(rows).to_csv(OUT/'financial_calibration.csv',index=False)


def empirical_trend(z,countries):
    ids=z['redistribution_indices']
    sample=countries.iloc[ids]
    grid=np.linspace(sample.abs_red.min(),sample.abs_red.max(),160)
    fit=model.redistribution_trend(z['observed'][ids],sample,grid)
    pd.DataFrame(dict(country=sample.country,redistribution=sample.abs_red,
                      adjusted=fit['adjusted'])).to_csv(OUT/'empirical_trend_points.csv',index=False)
    pd.DataFrame(dict(redistribution=grid,estimate=fit['fitted'],lower=fit['curve_lower'],
                      upper=fit['curve_upper'])).to_csv(OUT/'empirical_trend_line.csv',index=False)


def survey_projection(inputs, cfg):
    weights = np.divide(inputs["gradient_map"], inputs["mass"],
                        out=np.zeros_like(inputs["mass"]), where=inputs["mass"] > 0)
    return cfg["OBSERVATION_SCALE"] * np.einsum("ck,cik->ci", weights, inputs["overlap"])


def score_permutations(library, observed, ids, repetitions, seed):
    """Recipient-specific WVS projections, outcomes and scale stay in place."""
    rng = np.random.default_rng(seed)
    k = len(ids)
    y = observed[ids]
    sst = np.sum((y - y.mean())**2)
    identity = library[ids, ids, ids]
    calibrated = 1 - np.sum((y - identity)**2) / sst
    rows, distribution = [], []
    for start in range(0, repetitions, 500):
        size = min(500, repetitions - start)
        gp = ids[np.argsort(rng.random((size, k)), axis=1)]
        hp = ids[np.argsort(rng.random((size, k)), axis=1)]
        for label, g, h in [("random_gini", gp, ids), ("random_demand", ids, hp),
                            ("independent", gp, hp), ("joint", gp, gp)]:
            pred = library[g, h, ids]
            mse = ((pred - y)**2).mean(1)
            r2 = 1 - k*mse/sst
            distribution.append(pd.DataFrame(dict(draw=np.arange(start+1, start+size+1),
                                                   scenario=label, r2=r2, rmse=np.sqrt(mse))))
    dist = pd.concat(distribution)
    for name, group in dist.groupby("scenario", sort=False):
        vals = group.r2.to_numpy()
        beat = int((vals >= calibrated).sum())
        lo, median, hi = np.quantile(vals,[.025,.5,.975])
        rows.append(dict(countries=k, seeds="pooled", scenario=name, calibrated_r2=calibrated,
                         calibrated_rmse=np.sqrt(np.mean((identity-y)**2)),
                         null_mean=vals.mean(), lower=lo, median=median, upper=hi,
                         mean_rmse=group.rmse.mean(), equal_or_better=beat, draws=len(vals),
                         tail_probability=(beat+1)/(len(vals)+1)))
    dist.insert(0,"countries",k)
    return pd.DataFrame(rows), dist


def save_permutations(library, data, countries, primary, cfg, baseline):
    folder = OUT / "country_permutations"
    folder.mkdir(exist_ok=True)
    ids = np.arange(len(countries))
    np.testing.assert_allclose(library[ids, ids, ids], baseline, rtol=0, atol=1.e-11)
    check = dict(calibration_countries=len(ids), gradient_countries=int(primary.sum()),
                 redistribution_countries=len(data['redistribution_indices']),
                 seed_blocks={key: len(value) for key,value in SEED_BLOCKS.items()},
                 max_diagonal_gradient_error=float(np.max(np.abs(library[ids, ids, ids] - baseline))))
    common = primary & ~countries.country.isin(['KGZ','UZB']).to_numpy()
    check['without_countries_with_discordant_satisfaction_exports'] = dict(
        countries=int(common.sum()), **model.metrics(data['observed'][common], baseline[common]))
    common = primary & ~countries.country.isin(['KAZ','UZB']).to_numpy()
    check['without_countries_with_reversed_wave6_satisfaction'] = dict(
        countries=int(common.sum()), **model.metrics(data['observed'][common], baseline[common]))
    (OUT/'replication_check.json').write_text(json.dumps(check,indent=2),encoding='utf-8')
    np.savez_compressed(folder/"country_gradient_library.npz", countries=countries.country.to_numpy(str),
                        predictions=library, observed=data["observed"])
    summaries, draws = [], []
    samples = [ids[primary], ids] if not np.all(primary) else [ids]
    for sample in samples:
        summary, distribution = score_permutations(library, data["observed"], sample,
                                                    cfg["PERMUTATIONS"], cfg["PERMUTATION_SEED"])
        summaries.append(summary)
        draws.append(distribution)
    pd.concat(summaries).to_csv(folder/"permutation_summary.csv", index=False)
    pd.concat(draws).to_csv(folder/"permutation_draws.csv.gz", index=False)


def main():
    with np.load(OUT/'Inputs/model_inputs52.npz') as f:
        z=dict(f)
    countries=pd.read_csv(OUT/'Inputs/countries52.csv')
    calibration=calibrate_demand(countries)
    if countries.country.tolist()!=calibration.country.tolist() or z['resource'].shape!=(len(countries),N):
        raise ValueError('The country order or resource grid differs from the locked calibration.')
    cfg={k:v for k,v in globals().items() if k.isupper() and k not in ('ROOT','OUT')}
    seeds=[seed for block in SEED_BLOCKS.values() for seed in block]
    if len(set(seeds))!=len(seeds):
        raise ValueError('Seed blocks overlap.')
    set_num_threads(min(8, config.NUMBA_NUM_THREADS))
    ids = np.arange(len(countries))
    rank_totals = np.zeros((len(ids), len(ids), N))
    profiles=[]
    for i,seed in enumerate(seeds,1):
        crossed = model.rank_profiles(seed, z, calibration, cfg, cross_countries=True)
        rank_totals += crossed
        profiles.append(model.category_means(crossed[ids, ids], z))
        if i%10==0:
            print(f'Country simulations: {i}/{len(seeds)} seeds',flush=True)
    profiles=np.array(profiles)
    gradients=OBSERVATION_SCALE*np.einsum('ck,sck->sc',z['gradient_map'],profiles)
    beta=OBSERVATION_SCALE*np.einsum('cpk,sck->sp',z['macro_projection'],profiles)
    curves=np.einsum('hip,sp->shi',z['curve_L'],beta)
    np.savez_compressed(OUT/'replications.npz',seeds=seeds,countries=countries.country.to_numpy(dtype=str),
                        profiles=profiles,gradients=gradients,curves=curves)
    use=~countries.country.isin(EXCLUDED_FROM_GRADIENT).to_numpy()
    summaries=[]
    points=np.isclose(z['curve_grid'],np.round(z['curve_grid']))&(z['curve_grid']>1)
    for name,block in dict(SEED_BLOCKS,pooled=seeds).items():
        take=np.isin(seeds,block)
        pred=gradients[take].mean(0)
        error=curves[take].mean(0)-z['curve_empirical']
        summaries.append(dict(block=name,seeds=sum(take),band=INCOME_RANGE,countries=sum(use),
                              **model.metrics(z['observed'][use],pred[use]),
                              curve_rmse=np.sqrt(np.mean(error[:,points]**2))))
    pd.DataFrame(summaries).to_csv(OUT/'fit_summary.csv',index=False)
    mean,lower,upper=model.core.interval(gradients)
    rows=[]
    for c,row in enumerate(countries.itertuples()):
        rows.append(dict(country=row.country,band=INCOME_RANGE,n=row.n,gini=row.gini_disp,included=use[c],
                         observed=z['observed'][c],observed_se=z['observed_se'][c],
                         predicted=mean[c],mc_lower=lower[c],mc_upper=upper[c]))
    pd.DataFrame(rows).to_csv(OUT/'country_predictions.csv',index=False)
    cm,cl,cu=model.core.interval(curves)
    rows=[]
    for h,group in enumerate(['Lower','Higher']):
        for k,x in enumerate(z['curve_grid']):
            rows.append(dict(group=group,redistribution=z['redistribution_levels'][h],income=x,
                             observed=z['curve_empirical'][h,k],survey_lower=z['curve_lower'][h,k],
                             survey_upper=z['curve_upper'][h,k],predicted=cm[h,k],mc_lower=cl[h,k],mc_upper=cu[h,k]))
    pd.DataFrame(rows).to_csv(OUT/'redistribution_curves.csv',index=False)
    calibration_check(countries,calibration)
    empirical_trend(z,countries)
    survey_weights = survey_projection(z, cfg)
    library = np.einsum("ghr,cr->ghc", rank_totals / len(seeds), survey_weights, optimize=True)
    save_permutations(library, z, countries, use, cfg, gradients.mean(0))
    cfg.update(payoff_sampling=model.core.PAYOFF_DRAWS,
               permutation="Reassign calibrated resource grids, demand schedules (median, dispersion and latent ranks together), or both across countries without replacement. Preserve recipient WVS projections and the common observation scale. The joint diagnostic transfers both inputs from the same donor.",
               calibration='Study 1 financial satisfaction of 1-5, with V59 reversed for the retained Kazakh-language interviews in Kazakhstan. Demand is fitted without ZSM.',
               scale='Previously fitted common observation loading, held fixed. Repeated seeds test Monte Carlo variability; internal empirical fit.',
               gradient='OLS slope through the ten adjusted WVS income-category predictions, using the locked survey projection.',
               trend='33-country empirical OLS; HC3 with centered market Gini and log GDP, as in Version 4 panel C.',
               curve='33-country projection; contrasts relative to category 1. RMSE at categories 2 through 10.',
               intervals='Country/model curve bands are 95% pointwise Monte Carlo intervals across paired seeds.')
    (OUT/'settings.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
