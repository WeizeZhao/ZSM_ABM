"""Single persistent competitor in local and rewired income-rank networks."""
from pathlib import Path
import importlib.util
import sys
import json
import numpy as np
import pandas as pd
from numba import njit
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"Results"
sys.dont_write_bytecode=True
spec=importlib.util.spec_from_file_location("network_model",ROOT.parents[1]/"part3/model.py")
net=importlib.util.module_from_spec(spec)
spec.loader.exec_module(net)
core=net.core
br=core.best_response
N,K,WARM,POST=300,8,100,1500
HALF=200
SKETCH=918001
ARMS=[("near","local",0.),("near","random",1.),("far","local",0.),("far","random",1.)]

def introductions(local, gap, seed):
    counts=np.bincount(local.ravel(),minlength=N)
    def tally(mask):
        return np.bincount(local.ravel(),weights=np.repeat(mask.astype(float),K),minlength=N)
    near=tally(abs(gap)<=.15); far=tally(abs(gap)>.35)
    good=(counts==K)
    rng=np.random.default_rng(np.random.SeedSequence([seed,916]))
    # Choose sites by the threshold distances of their observers, before observing any decisions.
    n=np.flatnonzero(good & (near>=3))
    f=np.flatnonzero(good & (far==K))
    if not len(n) or not len(f):
        raise ValueError(f"No eligible matched placement in population {seed}: {len(n)}, {len(f)}")
    return int(rng.choice(n)),int(rng.choice(f))


def anchor_slots(local, mixed, sites, seed):
    graph=mixed.copy()
    rng=np.random.default_rng(np.random.SeedSequence([seed,917]))
    for i in range(N):
        fixed=np.isin(local[i],sites)
        graph[i,fixed]=local[i,fixed]
        bad=np.flatnonzero((~fixed) & np.isin(graph[i],sites))
        if len(bad):
            occupied=np.r_[i,sites,graph[i]]
            allowed=np.setdiff1d(np.arange(N),occupied)
            graph[i,bad]=rng.choice(allowed,len(bad),replace=False)
    for s in sites:
        np.testing.assert_array_equal(np.where(graph==s),np.where(local==s))
    assert (graph!=np.arange(N)[:,None]).all() and (np.diff(np.sort(graph,axis=1),axis=1)>0).all()
    return graph


def distance(nb, source):
    graph=csr_matrix((np.ones(N*K),(nb.ravel(),np.repeat(np.arange(N),K))),shape=(N,N))
    return shortest_path(graph,directed=True,indices=source,unweighted=True)



@njit
def decisions(partners,draws,ac,ad,source,decay):
    h=np.ones(N); denom=50.; rates=np.zeros(N)
    states=np.zeros((POST+1,N),np.bool_)
    if source>=0:states[0,source]=True
    for t in range(WARM+POST):
        for i in range(N):rates[i]=br(ac[i],ad[i],h[i]/denom)
        if t>=WARM and source>=0:rates[source]=1.
        for i in range(N):
            h[i]=decay*h[i]+(draws[t,i,2]<rates[partners[t,i]])
            own=draws[t,i,1]<rates[i]
            if t>=WARM:states[t-WARM+1,i]=own
            elif own:raise ValueError("Competition during peaceful initialization")
        denom=decay*denom+1.
    return states


def main():
    OUT.mkdir(exist_ok=True)
    settings=net.base.shared_settings()
    assert N==settings["N"] and K==settings["DEGREE"] and POST==settings["ROUNDS"]
    local=core.local_network(N,K);stats=[]; paths=[];examples={}; q,a=.98,.11
    for batch,start in (("design",917001),("validation",918001)):
        for seed in range(start,start+80):
            r,u=core.reference_population(N,settings["OMEGA"],seed)
            tau=core.threshold(r,u,settings["NU"],settings["SIGMA"]);gap=tau-r
            sites=introductions(local,gap,seed)
            draws=core.paired_draws(seed,WARM+POST,N); slots=(draws[:,:,0]*K).astype(np.int16)
            U=lambda dx:core.utility(r+dx,tau,settings["ETA"])
            up,lo=U(a),U(-a)
            ac=q*up+(1-q)*lo-U(settings["B"])-settings["COST"]
            ad=(q-.5)*(up-lo)-settings["COST"]
            assert (ac<0).all() and (.98*ac+.02*ad<0).all()
            for rho in (0.,1.):
                raw,_=net.network(N,K,rho,seed); graph=anchor_slots(local,raw,sites,seed)
                partners=np.ascontiguousarray(graph[np.arange(N)[None,:],slots],dtype=np.int16)
                for rule,decay in (("discounted",2**(-1./HALF)),("cumulative",1.)):
                    control=decisions(partners,draws,ac,ad,-1,decay)
                    assert not control.any()
                    for arm,site in zip(("near","far"),sites):
                        state=decisions(partners,draws,ac,ad,site,decay)
                        if seed==SKETCH and rule=="discounted":
                            examples[(arm,rho)]=(state,graph,site)
                        z=state[1:].copy(); z[:,site]=False
                        dist=distance(graph,site); assert (dist==1).sum()==K
                        totals=z.sum(0); recruited=totals>=5; late=z[-100:].sum(0)>=50
                        assert np.isfinite(dist[recruited]).all()
                        stats.append((batch,seed,rule,rho,arm,int((totals>0).sum()),int(recruited.sum()),
                            int((recruited&(dist>=2)).sum()),int(late.sum()),int(z[-1].sum()),int(control.sum())))
                        for j,v in enumerate(z.sum(1).reshape(-1,25).mean(1)):
                            paths.append((batch,seed,rule,rho,arm,25*(j+1),v))
            if seed==SKETCH:
                sample=[examples[(arm,rho)] for arm,_,rho in ARMS]
                states,graphs,entrants=map(np.array,zip(*sample))
                np.savez_compressed(OUT/"example_networks.npz",decisions=states,graphs=graphs,
                    entrants=entrants,resources=r,thresholds=tau,seed=seed)
                counts=pd.DataFrame((arm,network,t,entrants[i],int(states[i,t].sum()-1))
                    for i,(arm,network,_) in enumerate(ARMS) for t in range(POST+1))
                counts.columns=["entry","network","round","entrant_id","other_competitors"]
                counts.to_csv(OUT/"example_round_counts.csv",index=False)
    df=pd.DataFrame(stats,columns="batch seed rule rho arm ever recruits indirect sustained final_active control_choices".split())
    df.to_csv(OUT/"replications.csv.gz",index=False)
    df.groupby(["batch","rule","rho","arm"]).agg(populations=("seed","size"),
        mean_recruits=("recruits","mean"),mean_indirect=("indirect","mean"),mean_sustained=("sustained","mean"),
        populations_with_response=("ever",lambda x:int((x>0).sum())),max_recruits=("recruits","max"),
        max_control_choices=("control_choices","max")).to_csv(OUT/"summary.csv")
    pd.DataFrame(paths,columns="batch seed rule rho arm round active".split()).to_csv(OUT/"trajectories.csv.gz",index=False)
    (OUT/"settings.json").write_text(json.dumps(dict(reference=settings,stake=a,unilateral_win=q,
        mutual_win=.5,half_life=HALF,warm_up=WARM,cooperative_initial_observations=48,example_seed=SKETCH,
        design_seeds=[917001,917080],validation_seeds=[918001,918080]),indent=2)+"\n")


if __name__=="__main__":main()
