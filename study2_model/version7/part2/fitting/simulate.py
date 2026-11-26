"""A single financial threshold: country calibration, matched simulations and ablations."""
import argparse
import itertools
import json
import sys
from pathlib import Path
sys.dont_write_bytecode=True
import numpy as np
import pandas as pd
from numba import config,set_num_threads
from scipy.special import expit
from scipy.stats import t
import model
import survey

ROOT=Path(__file__).resolve().parent
CUTOFFS=[4,5,6,7]
SHARPNESS=[1.,2.,3.]
UNITS=[("money",1.),("log",.4),("log",.8),("log",1.2),("standardised",.2),("standardised",.4),("standardised",.8)]
BETAS=[0.,float(np.log(2.))]
SEARCH_SEEDS=range(3412001,3412009)
TEST_SEEDS=range(3512001,3512061)
REFINE_SEEDS=range(3462001,3462033)
CURVE_TARGET=.15
GRAD_TARGET=.095


def params(p):return dict(zip(["satisfaction_cutoff","odds_sharpness","gap_measure","gap_unit","stake_beta"],p))

def pilot_grid():
    first=[(k,a,d,u,b) for k,a,(d,u),b in itertools.product(CUTOFFS,SHARPNESS,UNITS,BETAS)]
    tail=[(k,o,mode,h,0.) for k,o,mode,h in itertools.product(CUTOFFS,[2.,4.,8.],["tail_money","tail_log"],[.30,.45,.60])]
    measured=[(k,1.,mode,u,0.) for k in CUTOFFS for mode,units in [("survey_ordinal",[.15,.25,.40,.65]),("survey_log",[.4,.8,1.2])] for u in units]
    disp=[(k,f,"dispersion",h,0.) for k,f,h in itertools.product(CUTOFFS,[2.,5.,12.],[.20,.30,.40,.50])]
    return first+tail+measured,disp


def position(r,nu,sig,alpha):
    logmed=np.log(np.median(r,axis=1,keepdims=True))
    return np.exp(logmed+(np.log(nu)-logmed)/alpha),sig/alpha


def draw_gaps(p,r,needs,z):
    k,alpha,mode,unit,_=p
    nu,sig,_=needs[k]
    if mode=="dispersion":
        power=1.+(alpha-1.)/(1.+(r/unit)**6)
        return r*np.expm1(power*(np.log(nu/r)+sig*z))
    if mode=="survey_ordinal":return unit*(k+.5-model.satisfaction_quantile(needs["cdf"],expit(-z)))
    if mode=="survey_log":
        prob=np.clip(needs["cdf"][:,:,k],1e-8,1-1e-8)
        return unit*sig*(np.log(prob/(1-prob))+z)
    if mode.startswith("tail_"):
        tilt=np.log(alpha)/(1+(r/unit)**4)
        return model.shortfall(r,nu*np.exp(sig*tilt),sig,z,1. if mode=="tail_money" else .8,"money" if mode=="tail_money" else "log")
    loc,spread=position(r,nu,sig,alpha)
    return model.shortfall(r,loc,spread,z,unit,mode)


def run(grid,seeds,inputs,ctrl="linked",shift=0.,verbose=False):
    r,needs,stream,design,net,cfg,data=inputs
    q=(np.arange(cfg["N"])+.5)/cfg["N"]
    stakes={p[-1]:model.transfer(q,net,cfg["A"],p[-1]) for p in grid}
    out=np.empty((len(seeds),len(grid),len(r),10))
    for m,seed in enumerate(seeds):
        rng=np.random.default_rng(seed);u=np.stack([rng.permutation(q) for _ in range(max(stream)+1)])[stream]
        z=np.log(u/(1-u)); draws=design.core.paired_draws(seed,cfg["ROUNDS"],cfg["N"])
        edges=np.ascontiguousarray((draws[:,:,0]*net.shape[1]).astype(np.int32))
        if ctrl=="shuffled":perm=np.stack([rng.permutation(cfg["N"]) for _ in r])
        for j,p in enumerate(grid):
            gap=draw_gaps(p,r,needs,z)+shift
            if ctrl=="shuffled":gap=np.take_along_axis(gap,perm,axis=1)
            ac,bc=model.margins(gap,net,stakes[p[-1]],cfg["B"],cfg["ETA"],cfg["COST"],linear=ctrl=="linear")
            agents=model.evaluate(ac,bc,net,edges,draws,cfg["COST"],cfg["WINDOW"],cfg["PRIOR_MEAN"],cfg["PRIOR_WEIGHT"])
            out[m,j]=design.category_means(agents,data)
        if verbose and (m+1)%4==0:print(f"{ctrl} ({len(grid)} cases): {m+1}/{len(seeds)}",flush=True)
    return out


def slope(x):return x[...,:5]@np.arange(-2.,3.)/10.


def metrics(x,g,y,o,valid):
    er=g[valid]-o[valid]
    return dict(curve_rmse=np.sqrt(np.mean((x[:,1:]-y[:,1:])**2)),gradient_rmse=np.sqrt(np.mean(er**2)),r2=1-np.mean(er**2)/np.var(o[valid]),
                r=np.corrcoef(g[valid],o[valid])[0,1] if np.ptp(g[valid])>1e-11 else np.nan,low_slope=slope(x)[0],high_slope=slope(x)[1])


def select(grid,profiles,data,keep,y,P):
    g=np.einsum("ck,jck->jc",data["gradient_map"],profiles)
    cv=np.einsum("hick,jck->jhi",P,profiles,optimize=True)
    obs=data["observed"]
    X=np.column_stack([g[:,keep]/(GRAD_TARGET*np.sqrt(keep.sum())),cv[:,:,1:].reshape(len(g),-1)/(CURVE_TARGET*np.sqrt(18))])
    target=np.r_[obs[keep]/(GRAD_TARGET*np.sqrt(keep.sum())),y[:,1:].ravel()/(CURVE_TARGET*np.sqrt(18))]
    scale=np.clip((X@target)/np.maximum(np.sum(X*X,axis=1),1e-16),0,9)
    loss=np.sum((scale[:,None]*X-target)**2,axis=1)
    mm=[metrics(scale[j]*cv[j],scale[j]*g[j],y,obs,keep) for j in range(len(g))]
    lookup={p:j for j,p in enumerate(grid)};rows=[]
    for j,p in enumerate(grid):
        fix=lookup[(*p[:-1],0.)]
        fixed=cv[fix]*scale[j]
        slopes=slope(fixed)
        # Require the fixed-stake counterpart to retain a low-end peak or flat low segment.
        pk=1+int(np.argmax(fixed[0]))
        shape=(2<=pk<=5 or abs(slopes[0])<=.025) and slopes[0]>slopes[1]
        rows.append(dict(candidate=j,**params(p),scale=scale[j],loss=loss[j],fixed_shape=shape,**mm[j]))
    tbl=pd.DataFrame(rows).sort_values("loss")
    pool=tbl[tbl.fixed_shape]
    if pool.empty:pool=tbl
    # Prefer a constant transfer if its joint loss is within five percent of the best eligible fit.
    fixed=pool[pool.stake_beta==0]
    top=fixed.iloc[0] if len(fixed) and fixed.iloc[0].loss<=1.05*pool.iloc[0].loss else pool.iloc[0]
    return tbl,int(top.candidate),float(top.scale)


def main():
    import os
    project=ROOT.parents[1]
    src=project/"part2/Results"
    out=src/"fitting";out.mkdir(exist_ok=True)
    design=model.load_design(project);cfg=design.base.shared_settings()
    set_num_threads(min(6,config.NUMBA_NUM_THREADS));net=design.core.local_network(cfg["N"],cfg["DEGREE"])
    with np.load(src/"national_resources.npz") as f:r=f["resource"];names=f["countries"]
    with np.load(src/"Inputs/survey_projections.npz") as f:data=dict(f)
    cal=pd.read_csv(src/"country_calibration.csv");np.testing.assert_array_equal(names,cal.country)
    needs=model.fit_needs(project,r,names,design,CUTOFFS)
    needs["cdf"]=model.satisfaction_distribution(project,r,names)
    grid=sum(pilot_grid(),[]);inp=(r,needs,cal.demand_rng_index.to_numpy(int),design,net,cfg,data)
    fold=survey.folds(cal);valid=names!="MAR";lookup={p:i for i,p in enumerate(grid)}
    designs=survey.targets(Path(os.environ.get("ZSM_CODES",project.parents[1])),names,data,fold)
    pilot=run(grid,SEARCH_SEEDS,inp,verbose=True).mean(0)
    np.savez_compressed(out/"candidate_profiles.npz",profiles=pilot,countries=names)
    tabs=[];short={}
    for f,(y,P) in designs.items():
        tab,j,_=select(grid,pilot,data,valid&(fold!=f),y,P)
        pool=tab[tab.fixed_shape];pool=tab if pool.empty else pool
        idx=set(pool.head(8).candidate.astype(int))|{j}
        short[f]=sorted(idx|{lookup[(*grid[i][:-1],0.)] for i in idx})
        tabs.append(tab.assign(omit=f))
    pd.concat(tabs).to_csv(out/"parameter_grid.csv",index=False)
    ix=sorted(set().union(*short.values()))
    profiles=run([grid[i] for i in ix],REFINE_SEEDS,inp,verbose=True).mean(0)
    rows=[];fits=[]
    for f,(y,P) in designs.items():
        cand=short[f]
        tab,j,z=select([grid[i] for i in cand],profiles[[ix.index(i) for i in cand]],data,valid&(fold!=f),y,P)
        rows.append(tab.assign(omit=f,original_id=tab.candidate.map(dict(enumerate(cand)))))
        fits.append(dict(fold=f,**params(grid[cand[j]]),scale=z))
    pd.concat(rows).to_csv(out/"refinement_grid.csv",index=False)
    pd.DataFrame(fits).to_csv(out/"selected.csv",index=False)
    cases=sorted({tuple(row[k] for k in params(grid[0])) for row in fits})
    evaluate=run(cases,TEST_SEEDS,inp,verbose=True).mean(0)
    predictions=[]
    for row in fits:
        f=row["fold"]
        if f<0:continue
        spec=tuple(row[k] for k in params(grid[0]))
        estimates=row["scale"]*np.einsum("ck,ck->c",data["gradient_map"],evaluate[cases.index(spec)])
        for j in np.flatnonzero(fold==f):
            predictions.append((names[j],f,bool(valid[j]),data["observed"][j],estimates[j]))
    pd.DataFrame(predictions,columns=["country","fold","included","observed","predicted"]).to_csv(out/"fold_predictions.csv",index=False)
    print(pd.DataFrame(fits).to_string(index=False))


if __name__=="__main__":main()
