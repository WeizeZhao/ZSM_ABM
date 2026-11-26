"""Compare additive and proportional variation in household needs using financial satisfaction."""
import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from numba import set_num_threads, config
from threshold_identification import countries, load


def fit(x, cells):
    mass=cells.sum(axis=2)
    events=cells[:,:,:5].sum(axis=2)
    pars=[]
    for xx,n,y in zip(x,mass,events):
        keep=n>0
        xx,n,y=xx[keep],n[keep],y[keep]
        def loss(par):
            scale=np.exp(par[1])
            z=(par[0]-xx)/scale
            p=expit(z)
            m=p.mean(axis=1).clip(1e-12,1-1e-12)
            ll=-(y@np.log(m)+(n-y)@np.log1p(-m))/n.sum()
            v=(n*m-y)/(m*(1-m)*n.sum())
            dp=p*(1-p)
            return ll,np.array([v@(dp/scale).mean(axis=1),v@(-dp*z).mean(axis=1)])
        res=minimize(loss,[np.median(xx),0.],bounds=[(-30,30),(np.log(.02),np.log(20.))],
                     method="L-BFGS-B",jac=True,options={"ftol":1e-11,"gtol":1e-8,"maxiter":500,"maxls":80})
        if not res.success:
            raise RuntimeError(res.message)
        pars.append([res.x[0],np.exp(res.x[1])])
    return np.array(pars)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[2])
    parser.add_argument("--out",type=Path,default=Path(__file__).resolve().parent/"Results"/"threshold_identification")
    args=parser.parse_args()
    sys.dont_write_bytecode=True
    model=load(args.root/"part2/model.py")
    cfg=model.base.shared_settings()
    set_num_threads(min(6,config.NUMBA_NUM_THREADS))
    src=args.root/"part2/Results"
    with np.load(src/"Inputs/financial_satisfaction_cells.npz") as f:
        cc,counts,ranks=(f[k] for k in ["countries","counts","rank"])
    with np.load(src/"national_resources.npz") as f:
        np.testing.assert_array_equal(cc,f["countries"])
        rr=f["resource"]
    q=(np.arange(cfg["N"])+.5)/cfg["N"]
    logx=np.stack([np.interp(rank,q,np.log(r)) for rank,r in zip(ranks,rr)])
    absx=np.exp(logx)
    out=args.out/"absolute_demand"
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for j,held in enumerate(counts):
        train=counts.sum(axis=0)-held
        for name,x in [("proportional",logx),("absolute",absx)]:
            if name=="proportional":
                nu,s,_=model.fit_national_demand(train,x)
                m=np.log(nu)
            else:
                m,s=fit(x,train).T
            p=expit((m[:,None,None]-x)/s[:,None,None]).mean(axis=2).clip(1e-12,1-1e-12)
            total=held.sum(axis=2)
            ev=held[:,:,:5].sum(axis=2)
            for country,n,y,pred in zip(cc,total,ev,p):
                loss=-(y@np.log(pred)+(n-y)@np.log1p(-pred))/n.sum()
                mse=np.sum(n*(pred-np.divide(y,n,out=np.zeros_like(y),where=n>0))**2)/n.sum()
                rows.append((name,j+1,country,loss,mse))
    pd.DataFrame(rows,columns=["demand_law","fold","country","log_loss","mse"]).to_csv(out/"satisfaction_holdout.csv",index=False)
    params=fit(absx,counts.sum(axis=0))
    pd.DataFrame(dict(country=cc,location=params[:,0],scale=params[:,1])).to_csv(out/"country_parameters.csv",index=False)
    net=model.core.local_network(cfg["N"],cfg["DEGREE"])
    for hard in [False,True]:
        dest=out/"discrete_need" if hard else out
        dest.mkdir(exist_ok=True)
        countries(args.root,dest,model,cfg,net,hard,params)


if __name__=="__main__":
    main()
