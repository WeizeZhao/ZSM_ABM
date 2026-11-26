"""Network mixing and resource-based odds in all contested encounters."""
# %% Network experiment (shared game parameters are read from Part 1)
RHO_VALUES = [0., .2, .4, .6, .8, 1.]
ADVANTAGE_VALUES = [0., .5, 1., 2.]
FOCAL_ADVANTAGE = 1.
VALIDATION_SEEDS = list(range(832001, 832101))
THREADS = 4

import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from numba import config, set_num_threads

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
OUT = ROOT/"Results"
spec = importlib.util.spec_from_file_location("v6_network_model", ROOT/"model.py")
model = importlib.util.module_from_spec(spec)
spec.loader.exec_module(model)
core = model.core


def summarize(groups):
    rows = []
    for (cohort, group), frame in groups.groupby(["cohort","group"]):
        for metric in core.METRICS:
            pivot = frame.pivot(index="seed",columns=["strength","rho"],values=metric)
            for strength, rho in pivot.columns:
                local = pivot[strength,0.]
                level = pivot[strength,rho]
                change = level-local
                contrast = change - (pivot[0.,rho]-pivot[0.,0.])
                m,lo,hi = core.interval(change)
                dd,dl,du = core.interval(contrast)
                rows.append(dict(cohort=cohort,group=group,metric=metric,strength=strength,rho=rho,
                    local=local.mean(),level=level.mean(),change=m,lo=lo,hi=hi,interaction=dd,
                    interaction_lo=dl,interaction_hi=du,seeds=len(change)))
    return pd.DataFrame(rows)


def main():
    cfg = model.base.shared_settings()
    if (not {0.,1.}.issubset(RHO_VALUES) or min(RHO_VALUES)<0 or max(RHO_VALUES)>1
            or 0. not in ADVANTAGE_VALUES or FOCAL_ADVANTAGE not in ADVANTAGE_VALUES
            or set(VALIDATION_SEEDS) & set(model.base.REFERENCE_SEEDS)):
        raise ValueError("Check endpoint, baseline, focal advantage, and seed settings.")
    n,degree,rounds = cfg["N"],cfg["DEGREE"],cfg["ROUNDS"]
    set_num_threads(min(THREADS,config.NUMBA_NUM_THREADS))
    weights = core.reference_weights(n)
    evidence_weights = model.evidence_weights(rounds,cfg["WINDOW"],cfg["PRIOR_WEIGHT"])
    prior = cfg["PRIOR_MEAN"]*cfg["PRIOR_WEIGHT"]*evidence_weights[0]
    profiles, groups, events, diagnostics, examples = [], [], [], [], []
    for cohort,seeds in [("reference",model.base.REFERENCE_SEEDS),("validation",VALIDATION_SEEDS)]:
        for seed in seeds:
            r,u = core.reference_population(n,cfg["OMEGA"],seed)
            tau = core.threshold(r,u,cfg["NU"],cfg["SIGMA"],0.)
            gap = tau-r
            masks = dict(near_below=(gap>0)&(gap<=cfg["A"]),far_below=gap>cfg["A"],
                         below=gap>0, secure=gap<=0, all=np.ones(n,dtype=bool))
            draws = core.paired_draws(seed,rounds,n)
            for rho in RHO_VALUES:
                network,diag = model.network(n,degree,rho,seed)
                diagnostics.append(dict(cohort=cohort,seed=seed,rho=rho,**diag))
                if cohort=="validation" and seed==VALIDATION_SEEDS[0]:
                    examples.append(network)
                scores = [core.contest_scores(r,tau,network,cfg["A"],cfg["B"],cfg["ETA"],
                                              cfg["COST"],strength) for strength in ADVANTAGE_VALUES]
                outputs = core.evaluate(network,scores,draws,cfg)
                for strength,agents,score in zip(ADVANTAGE_VALUES,outputs,scores):
                    keys = dict(cohort=cohort,seed=seed,rho=rho,strength=strength)
                    for group,mask in masks.items():
                        if mask.any():
                            groups.append(dict(**keys,group=group,n=mask.sum(),
                                               **dict(zip(core.METRICS,agents[mask].mean(axis=0)))))
                    for i,row in enumerate(weights.T @ agents,1):
                        profiles.append(dict(**keys,income=i,**dict(zip(core.METRICS,row))))
                    if rho in (0.,1.) and strength in (0.,FOCAL_ADVANTAGE):
                        evidence = model.event_contributions(network,score,draws,evidence_weights,
                                                             cfg["PRIOR_MEAN"],cfg["PRIOR_WEIGHT"])
                        np.testing.assert_allclose(prior+evidence.sum(axis=1),agents[:,0],atol=1.e-10,rtol=0)
                        for group,mask in masks.items():
                            if mask.any():
                                events.append(dict(**keys,group=group,zsm=agents[mask,0].mean(),
                                          **dict(zip(model.EVENT_NAMES,evidence[mask].mean(axis=0)))))
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT/"network_examples.npz",networks=np.stack(examples),rho=RHO_VALUES)
    groups = pd.DataFrame(groups)
    groups.to_csv(OUT/"groups_by_seed.csv.gz",index=False)
    pd.DataFrame(profiles).to_csv(OUT/"income_by_seed.csv.gz",index=False)
    pd.DataFrame(events).to_csv(OUT/"encounter_evidence_by_seed.csv.gz",index=False)
    pd.DataFrame(diagnostics).to_csv(OUT/"network_diagnostics.csv",index=False)
    summarize(groups).to_csv(OUT/"mixing_contrasts.csv",index=False)
    (OUT/"settings.json").write_text(json.dumps(dict(**cfg, RHO_VALUES=RHO_VALUES,
        ADVANTAGE_VALUES=ADVANTAGE_VALUES, FOCAL_ADVANTAGE=FOCAL_ADVANTAGE,
        reference_seeds=model.base.REFERENCE_SEEDS,validation_seeds=VALIDATION_SEEDS,
        contest="Once either party competes, win odds for i versus j are (r_i/r_j)^strength.",
        near_below="0 < individual demand minus resources <= nominal stake A",
        interval="Pointwise 95% Monte Carlo t intervals for paired seed differences."),indent=2),encoding="utf-8")


if __name__ == "__main__":
    main()

