"""Four country-label permutations and four leave-one-country-out prediction rules."""
from pathlib import Path
import argparse
import hashlib
import json
import runpy
import sys

import numpy as np
import pandas as pd
from numba import config, set_num_threads, njit, prange

ROOT = Path(__file__).resolve().parent
PART2 = ROOT.parents[1]/"part2"
OUT = ROOT/"Results"
DRAWS = 20000
SEED = 20261121
sys.dont_write_bytecode = True


def projections(data,cfg,indices):
    w=np.divide(data["gradient_map"],data["mass"],out=np.zeros_like(data["mass"]),where=data["mass"]>0)
    return cfg["OBSERVATION_SCALE"]*np.einsum("ck,cik->ci",w,data["overlap"])[indices]


@njit(parallel=True)
def belief_means(scores, network, edges, uniforms, window, mean_prior, prior_weight, best_response):
    """Evaluate the original best responses only where a contest is possible."""
    m, n, degree, _ = scores.shape
    rounds = edges.shape[0]
    initial = mean_prior * prior_weight
    inactive_mean = sum([initial/(t+prior_weight+1)/window for t in range(rounds-window,rounds)])
    result = np.full((m,n),inactive_mean)
    for c in prange(m):
        active = np.zeros(n, np.int64)
        count = 0
        for i in range(n):
            if np.any(scores[c,i,:,0]>=-1e-12) or np.any(scores[c,i,:,2]>=-1e-12):
                active[count] = i
                count += 1
                result[c,i] = 0.
        seen = np.full(n,initial)
        contests = np.full(n,initial)
        increments = np.zeros(n,np.uint8)
        for t in range(rounds):
            denominator = t+prior_weight
            for pos in range(count):
                i = active[pos]
                e = edges[t,i]
                j = network[i,e]
                own = seen[i]/denominator
                other = seen[j]/denominator
                a,b,u,v = scores[c,i,e]
                di = uniforms[t,i,0] < best_response(a,b,own)
                dj = uniforms[t,i,1] < best_response(u,v,other)
                increments[i]=dj
                contests[i]+=di or dj
                if t>=rounds-window:
                    result[c,i]+=contests[i]/(denominator+1)/window
            for pos in range(count):
                i=active[pos]
                seen[i]+=increments[i]
    return result


def donor_predictions(model,cfg,data,cal,indices,rids,dids,full_kernel=False):
    n=cfg["N"]
    projection=projections(data,cfg,indices)
    network=model["core"].local_network(n,cfg["DEGREE"])
    total=np.zeros((len(rids),n))
    game=model["core"]
    quantiles=(np.arange(n)+.5)/n
    for seed in cfg["SEED_BLOCKS"]["official"]:
        rng=np.random.default_rng(seed)
        streams=np.stack([rng.permutation(quantiles) for _ in range(cal.demand_rng_index.max()+1)])
        needs=cal.nu.to_numpy()[:,None]*np.exp(cal.sigma.to_numpy()[:,None]*
              np.log(streams[cal.demand_rng_index]/(1-streams[cal.demand_rng_index])))
        draws=game.paired_draws(seed,cfg["ROUNDS"],n)
        edges=np.ascontiguousarray((draws[:,:,0]*network.shape[1]).astype(np.uint8))
        uniforms=np.ascontiguousarray(draws[:,:,1:3])
        for start in range(0,len(rids),100):
            subset=slice(start,start+100)
            resources=data["resource"][indices[rids[subset]]]
            donors=indices[dids[subset]]
            if full_kernel:
                total[subset]+=model["country_run"](seed,resources,cal.iloc[donors],network,cfg)[:,:,0]
            else:
                scores=np.stack([game.contest_scores(r,r*np.exp((1.+11./(1.+(r/.2)**6))*np.log(t/r)),network,cfg["A"],cfg["B"],cfg["ETA"],cfg["COST"])
                                 for r,t in zip(resources, needs[donors])])
                total[subset]+=belief_means(scores,network,edges,uniforms,cfg["WINDOW"],
                                            cfg["PRIOR_MEAN"],cfg["PRIOR_WEIGHT"],game.best_response)
    return (total/len(cfg["SEED_BLOCKS"]["official"]))@projection.T


def holdouts(frame,scale):
    y=frame.observed.to_numpy()
    intercept=np.ones(len(y))
    designs={"Training-country mean":intercept[:,None],
             "Disposable-income Gini":np.c_[intercept,frame.gini],
             "Market and disposable Ginis":np.c_[intercept,frame.gini_mkt,frame.gini],
             "Ginis and demand":np.c_[intercept,frame.gini_mkt,frame.gini,np.log(frame.nu),frame.sigma],
             "Agent-based model":frame.predicted.to_numpy()[:,None]/scale}
    results,forecasts=[],[]
    for name,x in designs.items():
        yhat=np.empty_like(y)
        for i,iso in enumerate(frame.country):
            training=np.arange(len(y))!=i
            beta=np.linalg.lstsq(x[training],y[training],rcond=None)[0]
            yhat[i]=x[i]@beta
            forecasts.append((name,iso,y[i],yhat[i]))
        results.append((name,len(y),1-np.sum((yhat-y)**2)/np.sum((y-y.mean())**2),np.mean((yhat-y)**2)**.5))
    pd.DataFrame(forecasts,columns=["model","country","observed","predicted"]).to_csv(OUT/"holdout_predictions.csv",index=False)
    pd.DataFrame(results,columns=["model","countries","prediction_r2","rmse"]).to_csv(OUT/"holdout_scores.csv",index=False)


def main(rebuild=False):
    cfg=json.loads((PART2/"Results/settings.json").read_text())
    cal=pd.read_csv(PART2/"Results/country_calibration.csv")
    frame=pd.read_csv(PART2/"Results/country_predictions.csv").query("included").merge(
        cal[["country","gini_mkt","nu","sigma"]],on="country",validate="one_to_one").reset_index(drop=True)
    with np.load(PART2/"Results/Inputs/survey_projections.npz") as f:
        data=dict(f)
    with np.load(PART2/"Results/national_resources.npz") as f:
        np.testing.assert_array_equal(f["countries"], cal.country)
        data["resource"]=f["resource"]
    ix=pd.Index(cal.country).get_indexer(frame.country)
    assert np.all(ix>=0)
    np.testing.assert_allclose(frame.observed,data["observed"][ix],atol=1e-12,rtol=0)
    OUT.mkdir(exist_ok=True)
    set_num_threads(min(6,config.NUMBA_NUM_THREADS))
    model=runpy.run_path(str(PART2/"model.py"))
    file=OUT/"country_gradient_library.npz"
    k=len(frame)
    diag=np.arange(k)
    signature=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()+data["resource"].tobytes()+
        projections(data,cfg,ix).tobytes()+cal[["nu","sigma","demand_rng_index"]].to_numpy().tobytes()).hexdigest()
    if file.exists() and not rebuild:
        with np.load(file) as f:
            rebuild="signature" not in f or str(f["signature"])!=signature
    if rebuild or not file.exists():
        r,d=np.indices((k,k)).reshape(2,-1)
        lib=donor_predictions(model,cfg,data,cal,ix,r,d).reshape(k,k,k)
        np.savez_compressed(file,countries=frame.country.to_numpy(str),predictions=lib,observed=frame.observed,signature=signature)
    else:
        with np.load(file) as f:
            lib=f["predictions"]
            np.testing.assert_array_equal(f["countries"],frame.country)
            np.testing.assert_allclose(f["observed"],frame.observed,atol=1e-12,rtol=0)
    np.testing.assert_allclose(lib[diag,diag,diag],frame.predicted,rtol=0,atol=1.e-11)
    # Independently replay one off-diagonal demand assignment for every resource donor
    # on all 60 official seeds, under all recipient-specific survey projections.
    shifted=np.roll(diag,1)
    checked=donor_predictions(model,cfg,data,cal,ix,diag,shifted,full_kernel=True)
    np.testing.assert_allclose(checked,lib[diag,shifted],rtol=0,atol=1.e-11)
    compact=donor_predictions(model,cfg,data,cal,ix,diag,shifted)
    np.testing.assert_allclose(compact,checked,rtol=0,atol=1.e-11)
    result,dist=score_permutations(lib,frame.observed.to_numpy(),diag,DRAWS,SEED)
    result["median_r2_loss"]=result.calibrated_r2-result["median"]
    result["median_rmse"]=result.scenario.map(dist.groupby("scenario").rmse.median())
    dist.to_csv(OUT/"permutation_draws.csv.gz",index=False)
    result.to_csv(OUT/"permutation_summary.csv",index=False)
    holdouts(frame,cfg["OBSERVATION_SCALE"])
    (OUT/"permutation_check.json").write_text(json.dumps(dict(countries=k,seeds=cfg["SEED_BLOCKS"]["official"],
        draws=DRAWS, seed=SEED, maximum_diagonal_error=float(np.max(abs(lib[diag,diag,diag]-frame.predicted))),
        maximum_crossed_error=float(np.max(abs(checked-lib[diag,shifted])))),indent=2))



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


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", action="store_true", help="Rebuild all 2500 donor combinations before scoring.")
    main(parser.parse_args().rebuild)
