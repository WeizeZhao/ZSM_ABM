"""Paired S5.3 controls. Supply --part1 when running outside the version6 SI tree."""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit, prange, set_num_threads, config
from scipy.special import expit

ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True


@njit(parallel=True, cache=False)
def encounters(net, scores, draws, window, prior_mean, prior_weight):
    # Track the two actors separately, including encounters in which both compete.
    k, n, degree, _ = scores.shape
    rounds = len(draws)
    out = np.zeros((k, n, 6))
    for case in prange(k):
        seen = np.full(n, prior_mean * prior_weight)
        contested = seen.copy()
        for t in range(rounds):
            beliefs = seen / (prior_weight + t)
            for i in range(n):
                edge = min(int(draws[t, i, 0] * degree), degree-1)
                j = net[i, edge]
                ac, ad, bc, bd = scores[case, i, edge]
                own_prob = best_response(ac, ad, beliefs[i])
                other_prob = best_response(bc, bd, beliefs[j])
                own = draws[t, i, 1] < own_prob
                partner = draws[t, i, 2] < other_prob
                seen[i] += partner
                contested[i] += own or partner
                if t >= rounds-window:
                    out[case,i,0] += contested[i]/(prior_weight+t+1.)/window
                    out[case,i,1] += own_prob/window
                    out[case,i,2] += (own or partner)/window
                    out[case,i,3] += beliefs[i]/window
                    out[case,i,4] += partner/window
                    out[case,i,5] += (partner and not own)/window
    return out


def settings():
    # First block isolates only the threshold model's stake ceiling.
    cases = [("threshold", cap, "fair", 0.) for cap in ("pair", "half_shift", "full", "placebo")]
    for cap in ("pair", "full"):
        cases.extend(("threshold", cap, q, 0.) for q in ("effort", "varying"))
        for shape in ("log1p", "tangent"):
            cases.extend((shape, cap, q, 0.) for q in ("fair", "effort", "varying"))
    for shape in ("concave", "linear"):
        for cap in ("pair", "full"):
            cases.extend((shape, cap, odds, 0.) for odds in ("fair", "effort", "certain", "varying"))
            cases.extend((shape, cap, odds, rate) for odds in ("effort", "varying") for rate in (.05, .10))
    return cases


def payoff(r, tau, net, cfg, spec, pair_q):
    shape, cap, odds, rate = spec
    a, b, eta = cfg["A"], cfg["B"], cfg["ETA"]
    shift = (a-r.min()) * {"pair":0., "half_shift":.5,"full":1., "placebo":1.}[cap]
    x, t = r+shift, tau+shift
    funding = r if cap=="placebo" else x
    h = np.minimum(a, np.minimum(funding[:, None], funding[net]))
    if cap=="full":
        np.testing.assert_allclose(h,a,atol=1e-14,rtol=0)
    q = {"fair":.5,"effort":2/3,"certain":1.,"varying":pair_q}[odds]
    def actor(z,t):
        rise = expit(.5*eta*t)-expit(-.5*eta*t)
        if shape=="threshold":
            def u(v): return expit(eta*(v-t))
        elif shape=="linear":
            def u(v): return rise*v/t
        elif shape=="concave":
            def u(v): return rise*v/(t+v)/(1.5/2.5-.5/1.5)
        else:
            # Common curvature and its local linearisation at the balance
            # before play. Match the benchmark utility span at unit demand.
            scale=(expit(eta*.5)-expit(-eta*.5))/np.log(2.5/1.5)
            if shape=="log1p":
                def u(v): return scale*np.log1p(v)
            elif shape=="tangent":
                def u(v): return scale*(v-z)/(1+z)
            else:
                raise ValueError(shape)
        # Utility cost of effort, plus (only in labelled extensions) an outside
        # earning opportunity valued at a fixed fraction of the initial balance.
        fee = cfg["COST"] + (u(z)-u(z*(1-rate)))
        up, down = u(z+h), u(z-h)
        ac = q*up+(1-q)*down-u(z+b)-fee
        ad = (q-.5)*(up-down)-fee
        return ac, np.broadcast_to(ad,h.shape)
    return np.stack((*actor(x[:,None],t[:,None]),*actor(x[net],t[net])),axis=-1),h


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--part1",type=Path,default=ROOT.parents[1]/"part1")
    ap.add_argument("--out",type=Path,default=ROOT/"Results"/"solvency_and_curvature")
    args=ap.parse_args()
    cfg=json.loads((args.part1/"Results/settings.json").read_text())
    spec=importlib.util.spec_from_file_location("reference_model",args.part1/"model.py")
    model=importlib.util.module_from_spec(spec); spec.loader.exec_module(model)
    global best_response
    best_response=model.best_response
    set_num_threads(min(6,config.NUMBA_NUM_THREADS))
    ref=pd.read_csv(args.part1/"Results/profiles_by_seed.csv.gz").query("cohort=='reference'")
    ref=ref[ref.eta.eq(cfg["ETA"]) & ref.nu.eq(cfg["NU"])].set_index(["seed","income"]).sort_index()
    net=model.local_network(cfg["N"],cfg["DEGREE"])
    weights=model.reference_weights(cfg["N"])
    cases=settings()
    rows=[]
    metrics=[*model.METRICS,"partner_competes","partner_only","cap_share","stake"]
    for cohort,seeds in [("reference",cfg["reference_seeds"]),("validation",cfg["validation_seeds"][:60])]:
        for seed in seeds:
            r,rank=model.reference_population(cfg["N"],cfg["OMEGA"],seed)
            tau=model.threshold(r,rank,cfg["NU"],cfg["SIGMA"],0.)
            ids=np.arange(len(r))[:,None]
            edges=np.minimum(ids,net)*len(r)+np.maximum(ids,net)
            keys,inv=np.unique(edges.ravel(),return_inverse=True)
            pair_q=np.random.default_rng([seed,93]).uniform(.5,5/6,len(keys))[inv].reshape(net.shape)
            pairs=[payoff(r,tau,net,cfg,case,pair_q) for case in cases]
            scores=np.array([v[0] for v in pairs])
            np.testing.assert_allclose(scores[0],scores[3],atol=1e-14,rtol=0)
            raw=encounters(net,scores,model.paired_draws(seed,cfg["ROUNDS"],len(r)),cfg["WINDOW"],cfg["PRIOR_MEAN"],cfg["PRIOR_WEIGHT"])
            profiles=weights.T @ raw
            np.testing.assert_allclose(profiles[0],profiles[3],atol=1e-12,rtol=0)
            if cohort=="reference":
                np.testing.assert_allclose(profiles[0,:,:4],ref.loc[seed,list(model.METRICS)],atol=1e-12,rtol=0)
            for (shape,cap,odds,rate),out,(_,h) in zip(cases,profiles,pairs):
                if shape!="threshold" and odds=="fair": assert (out[:,1:3]==0).all()
                data=np.column_stack([out,weights.T@(h<cfg["A"]-1e-14).mean(1),weights.T@h.mean(1)])
                for cat,v in enumerate(data,1):
                    rows.append((cohort,seed,shape,cap,odds,rate,cat,*v))
        print(cohort,len(seeds),"complete",flush=True)
    out=args.out;out.mkdir(exist_ok=True,parents=True)
    keys=["cohort","utility","cap","odds","earnings_fraction"]
    df=pd.DataFrame(rows,columns=["cohort","seed","utility","cap","odds","earnings_fraction","income",*metrics])
    df.to_csv(out/"profiles_by_seed.csv.gz",index=False)
    df.groupby(keys+["income"])[metrics].mean().to_csv(out/"profiles.csv")
    W=df.pivot(index=keys+["seed"],columns="income",values="zsm")
    contrast=pd.DataFrame({"middle_minus_1": W.loc[:,2:5].mean(axis=1)-W[1],"cat2_minus_1":W[2]-W[1],"low_minus_high":W[1]-W[10]})
    contrasts=[]
    for idx,g in contrast.groupby(level=keys):
        for m in g: contrasts.append((*idx,m,*model.interval(g[m])))
    pd.DataFrame(contrasts,columns=keys+["metric","estimate","lo","hi"]).to_csv(out/"contrasts.csv",index=False)
    effects=[]
    T=df.query("utility=='threshold' and odds=='fair'").set_index(["cohort","cap","seed","income"]).sort_index()
    for cohort in df.cohort.unique():
        diff=T.loc[(cohort,"full"),metrics]-T.loc[(cohort,"pair"),metrics]
        for m in metrics:
            w=diff[m].unstack("income")
            for label,s in [("category_1",w[1]),("category_2",w[2]),("middle_minus_1",w.loc[:,2:5].mean(axis=1)-w[1])]:
                effects.append((cohort,m,label,*model.interval(s)))
    pd.DataFrame(effects,columns=["cohort","metric","contrast","estimate","lo","hi"]).to_csv(out/"paired_cap_effects.csv",index=False)
    print("Lowest resource:",r.min(),"full shift:",cfg["A"]-r.min())


if __name__=="__main__": main()
