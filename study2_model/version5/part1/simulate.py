"""Study 2.1. Effects of the distribution of needs and threshold sensitivity."""
# %% Simulation settings
N = 300
ROUNDS = 1500
WINDOW = 300
SEEDS = list(range(710001,710021))
DEGREE = 8
ETA = 10.
NU = 1.
NU_VALUES = [.2,.4,.6,.8,1.]
ETA_VALUES = [1.,4.,6.,8.,10.]
SIGMA = .5                        # Logistic scale of log latent requirements.
OMEGA = .5                        # SD of log resources in the reference population.
ELASTICITY = .5                   # Income elasticity of the individual threshold.
A, B = .5,.25
PAYOFF_CV = 1.                    # Population CV of each independent lognormal payoff multiplier.
KAPPA = .25
PRIOR_MEAN, PRIOR_WEIGHT = .5,2.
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
model = load_module('v5_general', ROOT/'model.py')
OUT = ROOT/'Results'


def main():
    cases = list(dict.fromkeys([(ETA,nu) for nu in NU_VALUES]+[(eta,NU) for eta in ETA_VALUES]+[(ETA,NU)]))
    network = model.local_network(N,DEGREE)
    i = np.arange(N)[:,None]
    weights = model.reference_weights(N)
    rows,reference = [],[]
    for seed in SEEDS:
        r,u = model.reference_population(N,OMEGA,seed)
        comp = A*model.pair_matrix(seed,network,PAYOFF_CV,0)[i,network]
        coop = B*model.pair_matrix(seed,network,PAYOFF_CV,1)[i,network]
        scores = [model.scores(r,model.threshold(r,u,nu,SIGMA,ELASTICITY),network,comp,coop,eta,KAPPA)
                  for eta,nu in cases]
        means,_ = model.simulate_population_fast(network,np.stack(scores),seed,ROUNDS,WINDOW,PRIOR_MEAN,PRIOR_WEIGHT)
        reference.append(means[cases.index((ETA,NU))])
        for (eta,nu),out in zip(cases,means):
            for rank,profile in enumerate(weights.T@out,1):
                rows.append(dict(seed=seed,eta=eta,nu=nu,income=rank,**dict(zip(model.METRICS,profile))))
    df=pd.DataFrame(rows)
    df.to_csv(OUT/'profiles_by_seed.csv',index=False)
    group=['eta','nu','income']
    summary=df.groupby(group).zsm.agg(['mean','std','count']).reset_index()
    from scipy.stats import t
    half=t.ppf(.975,summary['count']-1)*summary['std']/np.sqrt(summary['count'])
    summary.assign(lower=summary['mean']-half,upper=summary['mean']+half).to_csv(OUT/'income_profiles.csv',index=False)
    np.savez_compressed(OUT/'reference_agents.npz',seeds=SEEDS,means=reference)
    cfg={k:v for k,v in globals().items() if k.isupper() and k not in ('ROOT','OUT')}
    cfg.update(payoff_sampling=model.PAYOFF_DRAWS,
               income_categories='Fractional rank overlap with equal-country mean WVS category shares across the eligible calibration countries.',
               reference_population='Mean-one lognormal reference resources and log-logistic latent requirements; generic mechanisms, no redistribution.',
               utility_plot='For a person with baseline resources of one and median latent needs, the threshold stays fixed as available resources vary.',
               intervals='Pointwise 95% Student-t Monte Carlo intervals across paired seeds.')
    (OUT/'settings.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    print(f'{len(cases)} parameter settings, {len(SEEDS)} paired seeds',flush=True)


if __name__=='__main__':
    main()
