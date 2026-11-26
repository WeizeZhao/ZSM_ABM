"""Predict WVS gradients using calibrated demand and disposable-resource distributions."""
# %% Experiment settings (shared game parameters are read from Part 1)
SEED_BLOCKS = {
    "official": [*range(872101, 872131), *range(876001, 876031)],
    "independent": list(range(982401, 982461)),
}
OBSERVATION_SCALE = 2.4247805160357707
EXCLUDE_FROM_GRADIENT = ("MAR",)
THREADS = 6
FIGURE_DPI = 300

import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from numba import config, set_num_threads
from scipy.special import expit

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "Results"
spec = importlib.util.spec_from_file_location("v6_country_model", ROOT/"model.py")
model = importlib.util.module_from_spec(spec)
spec.loader.exec_module(model)


def main():
    cfg = model.base.shared_settings()
    set_num_threads(min(THREADS, config.NUMBA_NUM_THREADS))
    inputs = OUT/"Inputs"
    with np.load(inputs/"survey_projections.npz") as archive:
        data = dict(archive)
    countries = pd.read_csv(inputs/"survey_countries.csv", float_precision="round_trip")
    calibration = calibrate(inputs, countries, data, cfg["N"])
    np.testing.assert_allclose(data["observed"], countries.estimate.to_numpy())
    use = ~countries.country.isin(EXCLUDE_FROM_GRADIENT).to_numpy()
    if data["resource"].shape != (len(countries),cfg["N"]):
        raise ValueError("The population size must match the empirical rank projection.")
    network = model.core.local_network(cfg["N"], cfg["DEGREE"])
    category_weights = model.core.reference_weights(cfg["N"])
    grid = data["curve_grid"]
    eval_grid = np.isclose(grid, np.rint(grid)) & (grid > 1)
    records = []
    for block, seeds in SEED_BLOCKS.items():
        gradients, curves, category_profiles, competition = [], [], [], []
        for seed in seeds:
            agents = model.country_run(seed, data["resource"], calibration, network, cfg)
            profile = model.category_means(agents[:,:,0], data)
            gradients.append(OBSERVATION_SCALE*np.einsum("ck,ck->c",data["gradient_map"],profile))
            beta = OBSERVATION_SCALE*np.einsum("cpk,ck->p",data["macro_projection"],profile)
            curves.append(np.einsum("hip,p->hi",data["curve_L"],beta))
            competition.append(agents[use,:,1].mean())
            category_profiles.append(agents[use,:,0]@category_weights)
        curves, gradients = np.asarray(curves), np.asarray(gradients)
        errors = (curves.mean(axis=0)-data["curve_empirical"])[:,eval_grid]
        metrics = model.metrics(data["observed"][use], gradients.mean(axis=0)[use])
        records.append(dict(block=block,countries=use.sum(),replications=len(seeds),**metrics,
            curve_rmse=np.sqrt(np.mean(errors**2)),low_rmse=np.sqrt(np.mean(errors[0]**2)),
            high_rmse=np.sqrt(np.mean(errors[1]**2)), mean_competition=np.mean(competition)))
        np.savez_compressed(OUT/f"{block}.npz",countries=countries.country.to_numpy(dtype=str),
                            gradients=gradients, curves=curves, seeds=seeds)
        if block == "official":
            pred, lo, hi = model.core.interval(gradients)
            pd.DataFrame(dict(country=countries.country, n=countries.n, gini=countries.gini_disp,
                included=use, observed=countries.estimate, observed_se=countries.se,
                predicted=pred,mc_lower=lo,mc_upper=hi)).to_csv(OUT/"country_predictions.csv",index=False)
            row, lo, hi = model.core.interval(curves)
            fitted = [pd.DataFrame(dict(group=name,income=grid,observed=data["curve_empirical"][i],
                predicted=row[i],survey_lower=data["curve_lower"][i],survey_upper=data["curve_upper"][i],
                mc_lower=lo[i],mc_upper=hi[i])) for i,name in enumerate(["Lower","Higher"])]
            pd.concat(fitted).to_csv(OUT/"redistribution_curves.csv",index=False)
            profiles = pd.DataFrame(np.mean(category_profiles,axis=0),columns=[f"cat{i}" for i in range(1,11)])
            profiles.insert(0,"country",countries.loc[use,"country"].to_numpy())
            profiles.to_csv(OUT/"country_reference_profiles.csv",index=False)
    pd.DataFrame(records).to_csv(OUT/"fit_summary.csv",index=False)
    identity = []
    for seed in model.base.REFERENCE_SEEDS:
        r,_ = model.core.reference_population(cfg["N"],cfg["OMEGA"],seed)
        ref = pd.DataFrame([dict(nu=cfg["NU"],sigma=cfg["SIGMA"],demand_rng_index=0)])
        out = model.country_run(seed,r[None],ref,network,cfg)
        for i,row in enumerate(category_weights.T @ out[0],1):
            identity.append(dict(seed=seed,income=i,**dict(zip(model.core.METRICS,row))))
    pd.DataFrame(identity).to_csv(OUT/"reference_by_seed.csv",index=False)
    (OUT/"settings.json").write_text(json.dumps(dict(**cfg,SEED_BLOCKS=SEED_BLOCKS,
        OBSERVATION_SCALE=OBSERVATION_SCALE, EXCLUDE_FROM_GRADIENT=EXCLUDE_FROM_GRADIENT,
        demand="Country-specific FD calibration replaces reference NU and SIGMA.",
        resource="Mean-one midpoint-Gini lognormal with a proportional levy and an equal dividend matching the disposable Gini.",
        redistribution_countries=len(data["redistribution_indices"]),gradient_countries=int(use.sum()),
        FIGURE_DPI=FIGURE_DPI),indent=2), encoding="utf-8")



def calibrate(inputs, countries, design, n):
    market = countries.gini_mkt.to_numpy() / 100
    disposable = countries.gini_disp.to_numpy() / 100
    resources, omega, levy = model.national_resources(market, disposable, n)
    with np.load(inputs / "financial_satisfaction_cells.npz") as archive:
        np.testing.assert_array_equal(archive["countries"], countries.country)
        counts, ranks = archive["counts"], archive["rank"]
    grid = (np.arange(n)+.5)/n
    log_resources = np.stack([np.interp(q,grid,np.log(row)) for row,q in zip(resources,ranks)])
    nu, sigma, rmse = model.fit_national_demand(counts.sum(axis=0), log_resources)
    countries["omega"], countries["levy"] = omega, levy
    countries["nu"], countries["sigma"], countries["rmse"] = nu, sigma, rmse
    countries["boundary"] = np.isclose(sigma,.1) | np.isclose(sigma,6.)
    countries.to_csv(OUT/"country_calibration.csv", index=False)
    design["resource"] = resources
    np.savez_compressed(OUT/"national_resources.npz", countries=countries.country.to_numpy(str),
                        resource=resources)
    calibration_check(countries, counts.sum(axis=0), log_resources)
    return countries


def calibration_check(countries,counts,log_resources):
    predicted=expit((np.log(countries.nu.to_numpy()[:,None,None])-log_resources)/
                    countries.sigma.to_numpy()[:,None,None]).mean(2)
    mass=counts.sum(2)
    observed=np.divide(counts[:,:,:5].sum(2),mass,out=np.full_like(mass,np.nan),where=mass>0)
    rows=[]
    for c,iso in enumerate(countries.country):
        for k in range(10):
            rows.append(dict(country=iso,income=k+1,weight=mass[c,k],observed=observed[c,k],
                             predicted=predicted[c,k] if mass[c,k]>0 else np.nan))
    pd.DataFrame(rows).to_csv(OUT/'financial_calibration.csv',index=False)


if __name__ == "__main__":
    main()
