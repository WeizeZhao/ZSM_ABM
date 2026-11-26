"""Household decisions and belief updating, shared by all three experiments."""
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit, prange
from scipy.special import expit, ndtri
from scipy.stats import t

METRICS = ("zsm", "competition", "competitive_context", "expected_competition")


def utility(resource, demand, eta):
    return expit(eta * (resource - demand))


def contest_scores(r, tau, network, a, b, eta, cost, strength=0.):
    """Net D-minus-C utility against a cooperator and a competitor, for both parties.

    Any contested encounter transfers +h/-h, of the common stake.
    Winning odds depend on relative resources when strength is positive.
    Initiating and joining a contest have the same lottery, so the marginal
    benefit of competing against a competitor is exactly minus the action cost.
    """
    if strength < 0 or np.any(r <= 0) or eta <= 0 or min(a, b, cost) < 0:
        raise ValueError("Invalid utility, contest, or resource setting.")
    own, partner = r[:, None], r[network]
    h = np.full(network.shape, a)
    shift = expit(strength * (np.log(own) - np.log(partner))) - .5
    def net_advantage(resources, demand, advantage):
        up = eta * (resources + h - demand)
        down = eta * (resources - h - demand)
        sure = eta * (resources + b - demand)
        # Use the opposite sigmoid tail to avoid cancellation at high resources.
        fair = np.where(sure > 0, expit(-sure) - .5*(expit(-up) + expit(-down)),
                        .5*(expit(up) + expit(down)) - expit(sure))
        return fair + advantage * (expit(up) - expit(down)) - cost
    own_c = net_advantage(own, tau[:, None], shift)
    partner_c = net_advantage(partner, tau[network], -shift)
    against_d = np.full_like(h, -cost)
    return np.stack((own_c, against_d, partner_c, against_d), axis=-1)


def evaluate(network, score_stack, draws, settings):
    return _population_parallel(network, np.asarray(score_stack), draws, settings["WINDOW"],
                                settings["PRIOR_MEAN"], settings["PRIOR_WEIGHT"])[0]



def threshold(resource, uniforms, nu, sigma):
    latent = nu*np.exp(sigma*np.log(uniforms/(1-uniforms)))
    stretch = 1. + 11. / (1. + (resource / .2)**6)
    return resource * np.exp(stretch * np.log(latent / resource))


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
