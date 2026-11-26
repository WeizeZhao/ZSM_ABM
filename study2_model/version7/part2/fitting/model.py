"""One fixed household threshold, symmetric unlimited transfers, and learning from partner choices."""
from pathlib import Path
import importlib.util
import sys
import numpy as np
from scipy.special import expit
from numba import njit,prange


def load_design(project):
    sys.dont_write_bytecode=True
    spec=importlib.util.spec_from_file_location("country_design",Path(project)/"part2/model.py")
    design=importlib.util.module_from_spec(spec);spec.loader.exec_module(design)
    return design


def shortfall(resources, nu, sigma, rank_logit, unit, distance):
    log_ratio=np.log(nu)-np.log(resources)+sigma*rank_logit
    if distance=="money":
        return unit*resources*np.expm1(log_ratio)
    if distance=="log":
        return unit*log_ratio
    if distance=="standardised":
        return unit*log_ratio/sigma
    raise ValueError(distance)


def transfer(rank,net,a,beta):
    return a*np.exp(beta*((rank[:,None]+rank[net])*.5-.5))


def margins(g,net,stake,b,eta,cost,linear=False):
    def against_cooperation(gap):
        up=eta*(stake-gap); down=eta*(-stake-gap); sure=eta*(b-gap)
        if linear:return np.full(np.broadcast_shapes(up.shape,gap.shape),-b-cost)
        return np.where(sure>0,expit(-sure)-.5*(expit(-up)+expit(-down)),
                        .5*(expit(up)+expit(down))-expit(sure))-cost
    return against_cooperation(g[:,:,None]),against_cooperation(g[:,net])


@njit
def choose(ac,cost,p,draw):
    value=(1.-p)*ac-p*cost
    tol=1.e-12*(abs(ac)+cost)
    return value>tol or (value>=-tol and draw<.5)


@njit(parallel=True)
def evaluate(own,other,net,edges,draws,cost,win,prior,weight):
    nc,n,_=own.shape
    rounds=len(edges)
    result=np.zeros((nc,n))
    for c in prange(nc):
        partners=np.full(n,weight*prior);contexts=partners.copy();previous=np.empty(n)
        for t in range(rounds):
            for i in range(n):previous[i]=partners[i]/(t+weight)
            for i in range(n):
                e=edges[t,i];j=net[i,e]
                a=choose(own[c,i,e],cost,previous[i],draws[t,i,1])
                b=choose(other[c,i,e],cost,previous[j],draws[t,i,2])
                partners[i]+=b;contexts[i]+=a or b
                if t>=rounds-win:result[c,i]+=contexts[i]/(weight+t+1)/win
    return result


def fit_needs(project,resources,countries,design,cutoffs):
    with np.load(project/"part2/Results/Inputs/financial_satisfaction_cells.npz") as f:
        np.testing.assert_array_equal(f["countries"],countries)
        counts=f["counts"].sum(axis=0);rank=f["rank"]
    q=(np.arange(resources.shape[1])+.5)/resources.shape[1]
    logr=np.stack([np.interp(qs,q,np.log(r)) for qs,r in zip(rank,resources)])
    result={}
    for k in cutoffs:
        # Existing calibration helper takes the first five bins as the event.
        # Collapsing to one event and one nonevent bin gives the same Bernoulli likelihood.
        arr=np.zeros_like(counts)
        arr[:,:,0]=counts[:,:,:k].sum(2);arr[:,:,5]=counts[:,:,k:].sum(2)
        nu,sigma,err=design.fit_national_demand(arr,logr)
        result[k]=(nu[:,None],sigma[:,None],err)
    return result


def satisfaction_distribution(project,resources,countries):
    """Income-conditional ordinal proportions, partially pooled across adjacent income bands."""
    with np.load(project/"part2/Results/Inputs/financial_satisfaction_cells.npz") as f:
        np.testing.assert_array_equal(f["countries"],countries)
        counts=f["counts"].sum(0);centres=f["rank"].mean(2)
    bands=np.arange(10)
    w=np.exp(-.5*((bands[:,None]-bands)/1.)**2)
    neighbor=np.einsum("ij,cjk->cik",w,counts)
    prob=counts+20.*neighbor/neighbor.sum(2,keepdims=True)
    prob/=prob.sum(2,keepdims=True)
    q=(np.arange(resources.shape[1])+.5)/resources.shape[1]
    cdf=np.zeros((*resources.shape,11))
    for c in range(len(countries)):
        ux,rev=np.unique(centres[c],return_inverse=True)
        for j in range(9):
            weights=counts[c].sum(1)+20.
            v=np.bincount(rev,prob[c,:,:j+1].sum(1)*weights)/np.bincount(rev,weights)
            cdf[c,:,j+1]=np.interp(q,ux,v)
    cdf[:,:,-1]=1.
    return cdf


def satisfaction_quantile(cdf,u):
    # Each ordinal category occupies its own unit-wide interval around the integer score.
    j=np.minimum((u[:,:,None]>=cdf[:,:,1:]).sum(2),9)
    l=np.take_along_axis(cdf,j[:,:,None],2)[:,:,0]
    h=np.take_along_axis(cdf,(j+1)[:,:,None],2)[:,:,0]
    return .5+j+(u-l)/np.maximum(h-l,1.e-15)


def satisfaction_cdf(cdf,x):
    v=np.clip(x-.5,0.,10.)
    j=min(int(np.floor(v)),9)
    return cdf[:,:,j]+(v-j)*(cdf[:,:,j+1]-cdf[:,:,j])
