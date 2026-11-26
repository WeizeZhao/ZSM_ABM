"""Shared Version 5 game, resource requirements, survey categories and learning kernel."""
from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit, prange, set_num_threads, config
from scipy.special import expit, ndtri
from scipy.stats import t

set_num_threads(min(4, config.NUMBA_NUM_THREADS))
METRICS = ('zsm','competition','competitive_context','expected_competition')
PAYOFF_DRAWS = ('At initialization each unordered pair receives independent mean-one lognormal '
                'cooperation and competition multipliers, fixed across rounds and shared by both partners.')


def utility(resource, threshold, eta):
    ratio = np.maximum(np.asarray(resource) / threshold, 1.e-300)
    return np.where(resource <= 0., 0., expit(eta*np.log(ratio)))


def multipliers(count, seed, cv, channel, extra=False):
    """Draw one fixed positive multiplier per unordered pair in this payoff channel."""
    if cv < 0:
        raise ValueError('Payoff CV must be nonnegative.')
    variance_log = np.log1p(cv*cv)
    streams = [seed,5,channel] + ([81] if extra else [])
    rng = np.random.default_rng(np.random.SeedSequence(streams))
    return rng.lognormal(-variance_log / 2, np.sqrt(variance_log), count)


def pair_matrix(seed, local, cv, channel, include_nonlocal=False):
    n = len(local)
    matrix = np.zeros((n,n))
    pairs = sorted({(min(i,int(j)),max(i,int(j))) for i,row in enumerate(local) for j in row})
    i,j = np.array(pairs).T
    matrix[i,j] = matrix[j,i] = multipliers(len(pairs),seed,cv,channel)
    if include_nonlocal:
        i,j = np.where(np.triu(matrix==0,1))
        if len(i):
            matrix[i,j] = matrix[j,i] = multipliers(len(i),seed,cv,channel,True)
    return matrix


def scores(resource, threshold, network, competitive, cooperative, eta, cost, protection=1.):
    r, other = resource[:,None], resource[network]
    tau, other_tau = threshold[:,None],threshold[network]
    stake = np.minimum(competitive,np.minimum(r,other))
    up, down = utility(r+stake,tau,eta),utility(r-stake,tau,eta)
    coop = utility(r+cooperative,tau,eta)
    other_up,other_down = utility(other+stake,other_tau,eta),utility(other-stake,other_tau,eta)
    other_coop = utility(other+cooperative,other_tau,eta)
    ratio = (network+1.)/(np.arange(len(r))[:,None]+1.)
    focal_cost = cost*(protection+(1-protection)*np.minimum(ratio,1.))
    other_cost = cost*(protection+(1-protection)*np.minimum(1/ratio,1.))
    return np.stack((up-coop-focal_cost,.5*(up-down)-focal_cost,
                     other_up-other_coop-other_cost,.5*(other_up-other_down)-other_cost),axis=-1)


def threshold(resource, uniforms, nu, sigma, elasticity):
    latent = nu*np.exp(sigma*np.log(uniforms/(1-uniforms)))
    return resource**elasticity * latent**(1-elasticity)


def reference_population(n, omega, seed):
    q=(np.arange(n)+.5)/n
    resource = np.exp(omega*ndtri(q))
    resource /= resource.mean()
    return resource, np.random.default_rng(seed).permutation(q)


def reference_weights(n):
    file = Path(__file__).resolve().parent/'Results/reference_income_shares.csv'
    mass = pd.read_csv(file).share.to_numpy()
    edges = np.r_[0,np.cumsum(mass/mass.sum())]
    overlap = np.maximum(0,np.minimum((np.arange(n)+1)[:,None]/n,edges[1:])
                         -np.maximum(np.arange(n)[:,None]/n,edges[:-1]))
    return overlap/overlap.sum(axis=0)


def interval(values,axis=0):
    values=np.asarray(values)
    mean=values.mean(axis=axis)
    count=values.shape[axis]
    half=t.ppf(.975,count-1)*values.std(axis=axis,ddof=1)/np.sqrt(count) if count>1 else np.full_like(mean,np.nan)
    return mean,mean-half,mean+half


def local_network(n, degree):
    if not 0 < degree < n:
        raise ValueError('NEIGHBORS must be positive and smaller than N.')
    ids = np.arange(n)
    return np.asarray([ids[ids != i][np.argsort(abs(ids[ids != i]-i), kind='stable')[:degree]]
                       for i in ids], dtype=np.int64)


@njit(cache=False)
def best_response(ac, ad, p):
    value = (1.-p)*ac+p*ad
    tolerance = 1.e-12*(abs(ac)+abs(ad))
    if value > tolerance:
        return 1.
    if value < -tolerance:
        return 0.
    return .5


@njit(cache=False)
def paired_draws(seed,rounds,n):
    np.random.seed(seed)
    return np.random.random((rounds,n,4))


@njit(cache=False,parallel=True)
def _population_parallel(network,scores,draws,window,prior_mean,prior_weight):
    conditions,n,degree,_=scores.shape
    rounds=draws.shape[0]
    means=np.zeros((conditions,n,4));before=np.zeros((conditions,n))
    for c in prange(conditions):
        partners=np.full(n,prior_mean*prior_weight)
        contexts=partners.copy()
        for t in range(rounds):
            expected=partners/(prior_weight+t)
            following=partners.copy()
            for i in range(n):
                edge=min(int(draws[t,i,0]*degree),degree-1)
                j=network[i,edge]
                pi,pj=expected[i],expected[j]
                di=best_response(scores[c,i,edge,0],scores[c,i,edge,1],pi)
                dj=best_response(scores[c,i,edge,2],scores[c,i,edge,3],pj)
                own,partner=draws[t,i,1]<di,draws[t,i,2]<dj
                context=own or partner
                following[i]+=1.*partner;contexts[i]+=1.*context
                zsm=contexts[i]/(prior_weight+t+1.)
                if rounds-2*window<=t<rounds-window:before[c,i]+=zsm/window
                if t>=rounds-window:
                    means[c,i,0]+=zsm/window
                    means[c,i,1]+=di/window
                    means[c,i,2]+=1.*context/window
                    means[c,i,3]+=pi/window
            partners=following
    return means,before


def simulate_population_fast(network,scores,seed,rounds,window,prior_mean=.5,prior_weight=2.):
    """Run synchronous best responses; accumulate partner competition and any competitive encounter separately."""
    if not 0 < window <= rounds or prior_weight <= 0 or not 0 <= prior_mean <= 1:
        raise ValueError('Require 0 < window <= rounds, a positive prior weight and a prior mean in [0,1].')
    return _population_parallel(network,np.asarray(scores),paired_draws(seed,rounds,len(network)),window,prior_mean,prior_weight)
