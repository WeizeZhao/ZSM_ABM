"""Study 2.3. Network mixing and protection against downward competition."""
# %% Simulation and figure settings (common defaults match part 1)
N, DEGREE = 300,8
ROUNDS, WINDOW = 1500,300
SEEDS = list(range(710001,710021))
ETA, NU, SIGMA, OMEGA, ELASTICITY = 10.,1.,.5,.5,.5
A, B, PAYOFF_CV, KAPPA = .5,.25,1.,.25
PRIOR_MEAN, PRIOR_WEIGHT = .5,2.
RHO_VALUES = [0.,.2,.4,.6,.8,1.]
CHI_VALUES = [.5,.6,.7,.8,.9,1.]
FIGURE_DPI = 300
SHOW_FIGURE = True
PLOT_MODEL = 'version5'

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
model=load_module('v5_network',ROOT/'model.py')
core=model.core
OUT=ROOT/'Results'


def settings():
    return dict(N=N,ROUNDS=ROUNDS,WINDOW=WINDOW,SEEDS=SEEDS,DEGREE=DEGREE,ETA=ETA,NU=NU,SIGMA=SIGMA,
                OMEGA=OMEGA,ELASTICITY=ELASTICITY,A=A,B=B,PAYOFF_CV=PAYOFF_CV,KAPPA=KAPPA,
                PRIOR_MEAN=PRIOR_MEAN,PRIOR_WEIGHT=PRIOR_WEIGHT,RHO_VALUES=RHO_VALUES,CHI_VALUES=CHI_VALUES,
                MODELS=[dict(name=PLOT_MODEL,eta=ETA,information='known')],payoff_sampling=core.PAYOFF_DRAWS)


def check_local_baseline(reference):
    folder = ROOT.parent / 'part1/Results'
    common = ('N','DEGREE','ROUNDS','WINDOW','ETA','NU','SIGMA','OMEGA','ELASTICITY',
              'A','B','PAYOFF_CV','KAPPA','PRIOR_MEAN','PRIOR_WEIGHT','SEEDS','payoff_sampling')
    cfg = settings()
    info = dict(reference='Part 1 reference population and Part 3 local network with equal costs')
    if (folder/'reference_agents.npz').is_file() and (folder/'settings.json').is_file():
        other = json.loads((folder/'settings.json').read_text(encoding='utf-8'))
        if all(other.get(key) == cfg[key] for key in common):
            with np.load(folder/'reference_agents.npz') as saved:
                np.testing.assert_array_equal(saved['seeds'],SEEDS)
                np.testing.assert_allclose(saved['means'],reference,rtol=0,atol=1e-10)
                info.update(paired_seeds=len(SEEDS), agents=N, metrics=core.METRICS,
                            maximum_absolute_error=float(np.max(np.abs(saved['means']-reference))))
    info['compared'] = 'maximum_absolute_error' in info
    (OUT/'baseline_check.json').write_text(json.dumps(info,indent=2),encoding='utf-8')


def main():
    local=core.local_network(N,DEGREE)
    weights=core.reference_weights(N)
    income,groups,netdiag,reference=[],[],[],[]
    event_weights=model.evidence_weights(ROUNDS,WINDOW,PRIOR_WEIGHT)
    prior_contribution=PRIOR_MEAN*PRIOR_WEIGHT*event_weights[0]
    evidence=[]
    for seed in SEEDS:
        r,u=core.reference_population(N,OMEGA,seed)
        tau=core.threshold(r,u,NU,SIGMA,ELASTICITY)
        prize=A*core.pair_matrix(seed,local,PAYOFF_CV,0,True)
        benefit=B*core.pair_matrix(seed,local,PAYOFF_CV,1,True)
        example=[]
        draws=core.paired_draws(seed,ROUNDS,N)
        for rho in RHO_VALUES:
            pools,stats=model.network(N,DEGREE,rho,seed)
            netdiag.append(dict(seed=seed,rho=rho,**stats))
            example.append(pools)
            index=(np.arange(N)[:,None],pools)
            score=np.stack([core.scores(r,tau,pools,prize[index],benefit[index],ETA,KAPPA,chi)
                            for chi in CHI_VALUES])
            means,_=core.simulate_population_fast(pools,score,seed,ROUNDS,WINDOW,PRIOR_MEAN,PRIOR_WEIGHT)
            for chi,condition,out in zip(CHI_VALUES,score,means):
                keys=dict(model=PLOT_MODEL,seed=seed,rho=rho,chi=chi)
                if rho==0 and chi==1:
                    reference.append(out)
                # Panel D uses the two network and two protection endpoints in Panel C.
                if rho in (0.,1.) and chi in (min(CHI_VALUES),max(CHI_VALUES)):
                    components=model.event_contributions(pools,condition,draws,event_weights,PRIOR_MEAN,PRIOR_WEIGHT)
                    reconstructed=components.sum(axis=1)+prior_contribution
                    np.testing.assert_allclose(reconstructed,out[:,0],rtol=0.,atol=1e-10)
                    mask=r<tau
                    evidence.append(dict(**keys,group='below',n=mask.sum(),zsm=out[mask,0].mean(),
                        prior=prior_contribution,max_agent_error=np.abs(reconstructed-out[:,0]).max(),
                        **dict(zip(model.EVENT_NAMES,components[mask].mean(axis=0)))))
                for k,profile in enumerate(weights.T@out,1):
                    income.append(dict(**keys,income=k,**dict(zip(core.METRICS,profile))))
                for group,mask in [('below',r<tau),('secure',r>=tau)]:
                    if not mask.any():
                        raise ValueError(f'No agents in group {group} for seed {seed}.')
                    groups.append(dict(**keys,group=group,n=mask.sum(),**dict(zip(core.METRICS,out[mask].mean(0)))))
        if seed==SEEDS[0]:
            np.savez_compressed(OUT/'network_examples.npz',networks=example)
    if reference:
        np.savez_compressed(OUT/'reference_agents.npz',seeds=SEEDS,means=reference)
        check_local_baseline(np.asarray(reference))
    pd.DataFrame(income).to_csv(OUT/'income_by_seed.csv',index=False)
    df=pd.DataFrame(groups)
    df.to_csv(OUT/'groups_by_seed.csv',index=False)
    pd.DataFrame(evidence).to_csv(OUT/'encounter_evidence_by_seed.csv',index=False)
    pd.DataFrame(netdiag).to_csv(OUT/'network_diagnostics.csv',index=False)
    diffs=[]
    for group,sub in df.groupby('group'):
        wide=sub.pivot(index='seed',columns=['chi','rho'],values='zsm')
        def contrast(chi):
            return wide[chi,1.]-wide[chi,0.]
        statistic=contrast(max(CHI_VALUES))-contrast(min(CHI_VALUES))
        m,lo,hi=core.interval(statistic)
        diffs.append(dict(group=group,contrast='strong minus weak protection, random minus local',estimate=m,lower=lo,upper=hi))
    pd.DataFrame(diffs).to_csv(OUT/'protection_interaction.csv',index=False)
    (OUT/'settings.json').write_text(json.dumps(settings(),indent=2),encoding='utf-8')
    print(f'{len(RHO_VALUES)*len(CHI_VALUES)} network conditions, {len(SEEDS)} seeds',flush=True)


if __name__=='__main__':
    main()
