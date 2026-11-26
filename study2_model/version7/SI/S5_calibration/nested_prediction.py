"""Leave one country out of the gradient, curve fit, shortlisting and scale estimation."""
import argparse
import sys
from pathlib import Path
sys.dont_write_bytecode=True
import numpy as np
import pandas as pd
from numba import set_num_threads,config
import os
import json
PROJECT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(PROJECT/"part2/fitting"))
import simulate as sim


def curve_operators(codes,names,data,eligible):
    sys.path.insert(0,str(codes/"study1_empirical"))
    import analyze_nonlinearity as u
    from analyze_distribution import DistributionAnalysis
    d=u.add_design(pd.read_csv(codes/"study1_empirical/Results/Data/prepared_data.csv.gz",low_memory=False))
    d["ideology_c"]=d.ideology-5.5
    for j,key in enumerate(u.RB):d[key]=u.spline(d.income)[:,j]
    q,_=u.available_country_sample(d[d.country.isin(names)],extras=["gini_disp","log_gdp"],matrix_zeros=True,
                                   min_n=u.MIN_COUNTRY_N,min_categories=u.MIN_INCOME_CATEGORIES)
    red=np.asarray(data["redistribution_indices"]);ix=np.flatnonzero(np.isclose(data["curve_grid"],np.rint(data["curve_grid"])))
    full=(data["curve_empirical"][:,ix],np.einsum("hip,cpk->hick",data["curve_L"][:,ix],data["macro_projection"]))
    ops={-1:full};basis=u.spline(np.arange(1,11))-u.spline(1.)
    for c in np.flatnonzero(eligible):
        if c not in red:
            assert not np.any(full[1][:,:,c]);ops[c]=full;continue
        fit,_=DistributionAnalysis.macro_model(q[q.country.isin(names[red[red!=c]])],"abs_red")
        terms=fit["terms"];L=np.zeros((2,10,len(terms)))
        for h,sign in enumerate([-1,1]):
            for j,key in enumerate(u.RB):
                L[h,:,terms.index(key)]=basis[:,j];L[h,:,terms.index(key+"_moderator")]=sign*basis[:,j]
        H=np.zeros((len(names),10,len(terms)))
        np.add.at(H,(pd.Index(names).get_indexer(fit["q"].country),fit["q"].income.to_numpy(int)-1),
                  fit["w"][:,None]*fit["x"]*fit["norms"])
        op=np.einsum("hip,pq,ckq->hick",L,fit["bread"],H,optimize=True)
        assert not np.any(op[:,:,c]);ops[c]=(L@fit["b"],op)
    return ops


def main(project,out):
    src=project/"part2/Results";cfg=sim.model.load_design(project).base.shared_settings()
    with np.load(src/"national_resources.npz") as f:names=f["countries"];r=f["resource"]
    with np.load(src/"Inputs/survey_projections.npz") as f:data=dict(f)
    with np.load(src/"fitting/candidate_profiles.npz") as f:
        pilot=f["profiles"];np.testing.assert_array_equal(f["countries"],names)
    grid=sum(sim.pilot_grid(),[]);lookup={p:i for i,p in enumerate(grid)}
    assert len(grid)==len(pilot)
    cal=pd.read_csv(src/"country_calibration.csv");np.testing.assert_array_equal(names,cal.country)
    design=sim.model.load_design(project);needs=sim.model.fit_needs(project,r,names,design,sim.CUTOFFS)
    needs["cdf"]=sim.model.satisfaction_distribution(project,r,names)
    inp=(r,needs,cal.demand_rng_index.to_numpy(int),design,design.core.local_network(cfg["N"],cfg["DEGREE"]),cfg,data)
    valid=names!="MAR";ops=curve_operators(Path(os.environ.get("ZSM_CODES",project.parents[1])),names,data,valid)
    ids=np.arange(len(names));sub={}
    for idx,(y,P) in ops.items():
        tbl,j,_=sim.select(grid,pilot,data,valid&(ids!=idx),y,P)
        good=tbl[tbl.fixed_shape];good=tbl if good.empty else good
        chosen=set(good.head(8).candidate.astype(int))|{j}
        sub[idx]=sorted(chosen|{lookup[(*grid[i][:-1],0.)] for i in chosen})
    union=sorted(set().union(*sub.values()));print("Refining",len(union),"candidate models",flush=True)
    refine=sim.run([grid[i] for i in union],sim.REFINE_SEEDS,inp,verbose=True).mean(0)
    winners={}
    for idx,(y,P) in ops.items():
        cand=sub[idx]
        _,j,s=sim.select([grid[i] for i in cand],refine[[union.index(i) for i in cand]],data,valid&(ids!=idx),y,P)
        winners[idx]=(cand[j],s)
    i,sca=winners[-1];assert grid[i]==(5,12.,"dispersion",.2,0.);np.testing.assert_allclose(sca,json.loads((src/"settings.json").read_text())["OBSERVATION_SCALE"],atol=1e-10,rtol=0)
    win=sorted({i for i,_ in winners.values()})
    ev=sim.run([grid[i] for i in win],sim.TEST_SEEDS,inp,verbose=True).mean(0)
    raw=np.einsum("ick,ck->ic",ev,data["gradient_map"])
    target=data["observed"];rows=[]
    for idx in np.flatnonzero(valid):
        i,s=winners[idx];rows.append(dict(country=names[idx],observed=target[idx],predicted=s*raw[win.index(i),idx],
                                          scale=s,**sim.params(grid[i])))
    d=pd.DataFrame(rows);d.to_csv(out/"nested_loo_predictions.csv",index=False)
    prior=pd.read_csv(out/"holdout_predictions.csv")
    forecasts=[prior.rename(columns={"model":"rule"}).assign(protocol="LOOCV")]
    def add(label,protocol,cs,obs,pred):
        forecasts.append(pd.DataFrame(dict(rule=label,protocol=protocol,country=cs,observed=obs,predicted=pred)))
    add("ABM, full selection", "LOOCV",d.country,d.observed,d.predicted)
    allpred=pd.concat(forecasts,ignore_index=True)
    allpred.loc[allpred.rule=="Agent-based model","rule"]="ABM, fixed specification"
    allpred.to_csv(out/"predictor_comparison_by_country.csv",index=False)
    rows=[]
    for (p,n),g in allpred.groupby(["protocol","rule"],sort=False):
        e=g.predicted-g.observed
        assert len(g)==50 and g.country.nunique()==50
        rows.append(dict(protocol=p,rule=n,countries=len(e),r2=1-np.mean(e**2)/np.var(g.observed),rmse=np.sqrt(np.mean(e**2))))
    result=pd.DataFrame(rows);result.to_csv(out/"predictor_comparison.csv",index=False)
    print(result.round(4).to_string(index=False))


if __name__=="__main__":
    set_num_threads(min(6,config.NUMBA_NUM_THREADS))
    main(PROJECT,Path(__file__).resolve().parent/"Results")
