"""Identify threshold-distance and affordability effects without refitting WVS outcomes."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from numba import config, set_num_threads
from scipy.optimize import brentq, minimize_scalar
from scipy.special import expit


def load(path):
    spec = importlib.util.spec_from_file_location("threshold_audit_country_model", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def interval(core, values):
    return [float(x) for x in core.interval(np.asarray(values))]


def scores(core, r, tau, net, cfg, full, hard=False):
    d = max(0., cfg["A"] - min(r)) if full else 0.
    if full:
        assert min(r + d) >= cfg["A"] - 1e-14
    if hard:
        h = np.minimum(cfg["A"],np.minimum(r[:,None]+d,r[net]+d))
        def payoff(g):
            return .5*(h>=g)+.5*(-h>=g)-1.*(cfg["B"]>=g)-cfg["COST"]
        against_d=np.full_like(h,-cfg["COST"])
        return np.stack([payoff((tau-r)[:,None]),against_d,payoff((tau-r)[net]),against_d],axis=-1)
    return core.contest_scores(r+d, tau+d, net, cfg["A"], cfg["B"], cfg["ETA"], cfg["COST"])


def reference(root, out, model, cfg, net, hard):
    core = model.core
    with (root/"part1/Results/settings.json").open() as f:
        settings = json.load(f)
    # Cross the demand grid in Part 1 with the dispersion grid in S5.3.
    cases = [(nu, s) for nu in settings["NU_VALUES"] for s in [0., .25, .4, .75, 1.]]
    weights = core.reference_weights(cfg["N"])
    original = pd.read_csv(root/"part1/Results/profiles_by_seed.csv.gz")
    seeds = settings["validation_seeds"][60:120]
    eta, a, b, cost = (cfg[x] for x in ("ETA","A","B","COST"))
    def margin(g):
        return .5*(expit(eta*(a-g))+expit(eta*(-a-g)))-expit(eta*(b-g))-cost
    best = minimize_scalar(lambda g: -margin(g), bounds=(0, 4.), method="bounded").x
    limits = [brentq(margin, 0., best), brentq(margin, best, 10.)]
    if hard:
        limits=[b,a]
    rows = []
    for seed in seeds:
        r, u = core.reference_population(cfg["N"], cfg["OMEGA"], seed)
        draws = core.paired_draws(seed,cfg["ROUNDS"],cfg["N"])
        taus = [core.threshold(r,u,nu,s,0.) for nu,s in cases]
        margins = [scores(core,r,t,net,cfg,True,hard) for t in taus]
        ref = cases.index((cfg["NU"],cfg["SIGMA"]))
        outputs = core.evaluate(net, margins+[scores(core,r,taus[ref],net,cfg,False)],draws,cfg)
        expected = original.query("seed==@seed and eta==@eta and nu==1").sort_values("income")
        np.testing.assert_allclose(weights.T @ outputs[-1],expected[list(core.METRICS)], atol=1e-12,rtol=0.)
        for (nu,s), tau, score, agents in zip(cases,taus,margins,outputs):
            g = tau-r
            in_band = (g>limits[0]) & ((g<=limits[1]) if hard else (g<limits[1]))
            np.testing.assert_array_equal(in_band,score[:,0,0]>0.)
            assert np.all(agents[~in_band,1]==0.)
            vals = weights.T @ np.column_stack([agents[:,0],agents[:,1],in_band])
            for cat, (z,action,band) in enumerate(vals,1):
                rows.append((seed,nu,s,cat,z,action,band))
    data = pd.DataFrame(rows,columns=["seed","nu","sigma","income","zsm","own_competition","in_band"])
    data.to_csv(out/"reference_full_by_seed.csv.gz",index=False)
    data.groupby(["nu","sigma","income"]).mean(numeric_only=True).drop(columns="seed").to_csv(out/"reference_profiles.csv")
    shapes=[]
    for (nu,s),g in data.groupby(["nu","sigma"]):
        z=g.pivot(index="seed",columns="income",values="zsm")
        m=z.mean()
        shapes.append((nu,s,int(m.idxmax()) if m.max()-m.min()>1e-10 else None,m.max(),m[1],m[10],
                       *interval(core,z[[2,3,4,5]].mean(axis=1)-z[1]),*interval(core,z[[2,3,4,5]].mean(axis=1)-z[10])))
    pd.DataFrame(shapes,columns=["nu","sigma","peak","peak_zsm","cat1","cat10","mid_minus_low","lo","hi","mid_minus_high","high_lo","high_hi"]).to_csv(out/"reference_shapes.csv",index=False)
    (out/"shortfall_band.json").write_text(json.dumps(dict(shortfall_lower=limits[0],shortfall_upper=limits[1],maximum_at=None if hard else best,maximum_net_advantage=.5-cost if hard else margin(best),seeds=seeds),indent=2))


def countries(root, out, model, cfg, net, hard, additive=None):
    core = model.core
    src = root/"part2/Results"
    cal = pd.read_csv(src/"country_calibration.csv",float_precision="round_trip")
    with np.load(src/"Inputs/survey_projections.npz") as f:
        data = dict(f)
    with np.load(src/"national_resources.npz") as f:
        np.testing.assert_array_equal(f["countries"],cal.country)
        resources=f["resource"]
    cfg2=json.loads((src/"settings.json").read_text())
    with np.load(src/"official.npz") as f:
        np.testing.assert_array_equal(f["countries"],cal.country)
        seeds=f["seeds"]
        base_curves,base_slopes=f["curves"],f["gradients"]
    scale=cfg2["OBSERVATION_SCALE"]
    use=~cal.country.isin(cfg2["EXCLUDE_FROM_GRADIENT"]).to_numpy()
    q=(np.arange(cfg["N"])+.5)/cfg["N"]
    indices=cal.demand_rng_index.to_numpy(int)
    curves,grads,capped_curves,capped_grads=[],[],[],[]
    def project(agents):
        profile=model.category_means(agents[:,:,0],data)
        beta=scale*np.einsum("cpk,ck->p",data["macro_projection"],profile)
        return np.einsum("hip,p->hi",data["curve_L"],beta),scale*np.einsum("ck,ck->c",data["gradient_map"],profile)
    for j,seed in enumerate(seeds):
        rng=np.random.default_rng(seed)
        ranks=[rng.permutation(q) for _ in range(max(indices)+1)]
        tau=[core.threshold(r,ranks[i],nu,s,0.) for r,i,nu,s in zip(resources,indices,cal.nu,cal.sigma)]
        draws=core.paired_draws(int(seed),cfg["ROUNDS"],cfg["N"])
        if j==0:
            base=core.evaluate(net,[scores(core,r,t,net,cfg,False) for r,t in zip(resources,tau)],draws,cfg)
            bc,bg=project(base)
            np.testing.assert_allclose(bc,base_curves[j],atol=1e-12,rtol=0)
            np.testing.assert_allclose(bg,base_slopes[j],atol=1e-12,rtol=0)
        if additive is not None:
            tau=[np.maximum(0.,mu+sd*np.log(ranks[i]/(1-ranks[i]))) for i,(mu,sd) in zip(indices,additive)]
        if hard or additive is not None:
            capped=core.evaluate(net,[scores(core,r,t,net,cfg,False,hard) for r,t in zip(resources,tau)],draws,cfg)
            hc,hg=project(capped)
            capped_curves.append(hc)
            capped_grads.append(hg)
        full=core.evaluate(net,[scores(core,r,t,net,cfg,True,hard) for r,t in zip(resources,tau)],draws,cfg)
        c,g=project(full)
        curves.append(c)
        grads.append(g)
        if (j+1)%10==0:
            print(f"Country populations: {j+1}/{len(seeds)}",flush=True)
    curves,grads=np.asarray(curves),np.asarray(grads)
    if hard or additive is not None:
        base_curves,base_slopes=np.asarray(capped_curves),np.asarray(capped_grads)
    np.savez_compressed(out/"country_draws.npz",seeds=seeds,countries=cal.country.to_numpy(str),full_curves=curves,full_gradients=grads,capped_curves=base_curves,capped_gradients=base_slopes,grid=data["curve_grid"])
    summary=[]
    grid=data["curve_grid"]
    for name,cc,gg in [("original",base_curves,base_slopes),("full",curves,grads)]:
        for h,label in enumerate(["lower","higher"]):
            for k,x in enumerate(grid):
                if np.isclose(x,round(x)):
                    summary.append((name,label,round(x),data["curve_empirical"][h,k],*interval(core,cc[:,h,k]),
                                    *interval(core,cc[:,h,k]-base_curves[:,h,k])))
    pd.DataFrame(summary,columns=["condition","redistribution","income","survey","prediction","lo","hi","change","change_lo","change_hi"]).to_csv(out/"country_curves.csv",index=False)
    met=[dict(condition=name,**model.metrics(data["observed"][use],g.mean(axis=0)[use])) for name,g in [("original",base_slopes),("full",grads)]]
    pd.DataFrame(met).to_csv(out/"country_fit.csv",index=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[2])
    parser.add_argument("--out",type=Path,default=Path(__file__).resolve().parent/"Results"/"threshold_identification")
    parser.add_argument("--mode",choices=["both","smooth","hard"],default="both")
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    sys.dont_write_bytecode=True
    model=load(args.root/"part2/model.py")
    cfg=model.base.shared_settings()
    set_num_threads(min(6,config.NUMBA_NUM_THREADS))
    net=model.core.local_network(cfg["N"],cfg["DEGREE"])
    for hard in [False,True]:
        if args.mode!="both" and (args.mode=="hard")!=hard:
            continue
        target=args.out/"discrete_need" if hard else args.out
        target.mkdir(exist_ok=True)
        reference(args.root,target,model,cfg,net,hard)
        print("Full-stake reference grid and baseline checks complete.",flush=True)
        countries(args.root,target,model,cfg,net,hard)


if __name__=="__main__":
    main()
