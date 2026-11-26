"""Weighted country-fixed-effects estimators for the WVS survey analyses."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

PAPER = Path(__file__).resolve().parents[2]
RAW = PAPER/'codes/datasets/WVSdataset/wave6/F00011887-WV6_Data_csv_v20201117/WV6_Data_csv_v20201117.csv'
MACRO = PAPER/'codes/study1_extensions_common/inputs/wvs6_external_coverage.csv'
DEM = ['age_c','age2','female','edu_mid','edu_high']
RB = ['i0','i1','i2']
HARDS = ['food','medical','cash','savings']
BOOTSTRAP_REPS = 1999
BOOTSTRAP_SEED = 20261109

def load_raw():
    cols = ['B_COUNTRY_ALPHA','V95','V101','V59','V100','V188','V190','V191',
            'V237','V239','V240','V242','V248','V258','V262']
    a = pd.read_csv(RAW, sep=';', decimal=',', usecols=cols, low_memory=False)
    for c in cols[1:]:
        a[c] = pd.to_numeric(a[c], errors='coerce')
    d = pd.DataFrame(dict(country=a.B_COUNTRY_ALPHA, year=a.V262,
        weight=a.V258.where(a.V258>0), zsm=11-a.V101.where(a.V101.between(1,10)),
        income=a.V239.where(a.V239.between(1,10)),
        fd=11-a.V59.where(a.V59.between(1,10)),
        pei=a.V100.where(a.V100.between(1,10)),
        ideology=a.V95.where(a.V95.between(1,10))))
    d['age_c'] = a.V242.where(a.V242.between(15,110))-45
    d['age2'] = d.age_c**2
    d['female'] = (a.V240-1).where(a.V240.isin([1,2]))
    ed = a.V248.where(a.V248.between(1,9))
    d['education9'] = ed
    d['edu_mid'] = ed.between(4,7).astype(float).where(ed.notna())
    d['edu_high'] = ed.ge(8).astype(float).where(ed.notna())
    for src,dst in [('V188','food'),('V190','medical'),('V191','cash')]:
        d[dst] = 4-a[src].where(a[src].between(1,4))
    d['savings'] = a.V237.where(a.V237.between(1,4))-1
    d['income_c'] = d.income-5.5
    d['income2'] = d.income_c**2
    for j,b in enumerate(RB):
        d[b] = spline(d.income)[:,j]
    return d

def load_macro():
    c = pd.read_csv(MACRO).rename(columns={'iso3':'country',
        'country':'country_name','NY.GDP.PCAP.PP.KD':'gdp'})
    c['log_gdp'] = np.log(c.gdp)
    for src,dst in [('log_gdp','gdp_z'),('gini_disp','disp_z')]:
        c[dst] = (c[src]-c[src].mean())/c[src].std(ddof=0)
    return c

def bh(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    q = np.minimum.accumulate((p[order]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1]
    result = np.empty_like(q)
    result[order] = np.minimum(q,1)
    return result

def coefficient_rows(f, **labels):
    return [dict(**labels, term=t, **contrast(f,{t:1})) for t in f['terms']]

def fit_row(f, **labels):
    q,w = f['q'],f['w']
    y = q.zsm.to_numpy(float)
    sse = float(np.sum(w*f['e']**2))
    tss = float(np.sum(w*(y-np.average(y,weights=w))**2))
    n,g,k = f['n'],f['g'],len(f['terms'])+f['g']
    r2 = 1-sse/tss
    within = f['within_r2']
    return dict(**labels,n=n,countries=g,parameters=k,weighted_r2=r2,
        adjusted_weighted_r2=1-(1-r2)*(n-1)/(n-k),within_r2=within,
        adjusted_within_r2=1-(1-within)*(n-g)/(n-k),root_mse=f['rmse'],
        aic=n*np.log(sse/n)+2*k,bic=n*np.log(sse/n)+np.log(n)*k)

def spline(x):
    x = np.asarray(x,dtype=float)
    h = lambda k:np.maximum(x-k,0.)**3
    return np.stack([x]+[(h(k)-h(6.)*(8.-k)/2.+h(8.)*(6.-k)/2.)/49. for k in [1.,4.]],axis=-1)

def standardize(q,variable):
    result = pd.Series(np.nan,index=q.index)
    for _,g in q.groupby('country'):
        mean = np.average(g[variable],weights=g.weight)
        sd = np.sqrt(np.average((g[variable]-mean)**2,weights=g.weight))
        result.loc[g.index] = (g[variable]-mean)/sd
    return result

def fit(q,terms,equal=False,y='zsm',fe=True):
    required=list(dict.fromkeys(terms+[y,'country','weight']))
    q=q.dropna(subset=required).copy()
    w=q.weight.to_numpy(float)
    c,levels=pd.factorize(q.country,sort=True)
    g=len(levels)
    if equal:
        w=w/np.bincount(c,weights=w,minlength=g)[c]
    w=w/w.mean()
    x=q[terms].to_numpy(float).copy()
    yy=q[y].to_numpy(float).copy()
    if fe:
        sw=np.bincount(c,weights=w,minlength=g)
        for j in range(x.shape[1]):
            x[:,j]-=(np.bincount(c,weights=w*x[:,j],minlength=g)/sw)[c]
        yy-= (np.bincount(c,weights=w*yy,minlength=g)/sw)[c]
    else:
        x=np.column_stack([np.ones(len(q)),x]);terms=['intercept']+terms
    norms=np.sqrt(np.average(x*x,axis=0,weights=w))
    keep=norms>1e-10
    x=x[:,keep];terms=list(np.array(terms)[keep]);norms=norms[keep]
    xs=x/norms
    A=(xs.T*w)@xs
    if np.linalg.matrix_rank(A,tol=1e-9)!=len(terms):
        raise ValueError('Rank-deficient design: '+str(terms))
    bread=np.linalg.inv(A)
    b=bread@((xs.T*w)@yy)
    e=yy-xs@b
    if fe:
        score=np.zeros((g,len(terms)))
        np.add.at(score,c,xs*(w*e)[:,None])
        correction=g/(g-1)*(len(q)-1)/(len(q)-len(terms)-g)
        V=bread@score.T@score@bread*correction
        df=g-1
    else:
        hat=w*np.einsum('ij,jk,ik->i',xs,bread,xs)
        score=xs*(w*e/(1-hat))[:,None]
        V=bread@score.T@score@bread
        df=len(q)-len(terms)
        correction=1.
    b=b/norms;V=V/norms[:,None]/norms[None,:]
    sse=np.sum(w*e*e);sst=np.sum(w*(yy-np.average(yy,weights=w))**2)
    return dict(q=q,b=b,V=V,terms=terms,n=len(q),g=g,df=df,x=x,y=yy,w=w,c=c,e=e,
        correction=correction,within_r2=1-sse/sst,rmse=np.sqrt(sse/w.sum()),
        bread=bread/norms[:,None]/norms[None,:])

def contrast(f,weights):
    L=np.array([weights.get(t,0.) for t in f['terms']])
    b=float(L@f['b']);se=float(np.sqrt(max(0.,L@f['V']@L)))
    critical=stats.t.ppf(.975,f['df'])
    return dict(estimate=b,se=se,lo=b-critical*se,hi=b+critical*se,
        p=float(2*stats.t.sf(abs(b/se),f['df'])) if se else np.nan,n=f['n'],countries=f['g'])

def joint(f,terms):
    ix=[f['terms'].index(t) for t in terms if t in f['terms']]
    if not ix:
        return dict(F=np.nan,df1=0,df2=f['df'],p=np.nan,n=f['n'],countries=f['g'])
    v=f['V'][np.ix_(ix,ix)];b=f['b'][ix]
    rank=np.linalg.matrix_rank(v)
    F=float(b@np.linalg.pinv(v)@b/rank)
    return dict(F=F,df1=rank,df2=f['df'],p=float(stats.f.sf(F,rank,f['df'])),n=f['n'],countries=f['g'])

def wild(f,terms):
    ix=[f['terms'].index(t) for t in terms];keep=[j for j in range(len(f['terms'])) if j not in ix]
    x,y,w,c=f['x'],f['y'],f['w'],f['c'];g=f['g'];k=x.shape[1]
    xr=x[:,keep];br=np.linalg.lstsq(xr*np.sqrt(w)[:,None],y*np.sqrt(w),rcond=None)[0]
    res=y-xr@br
    S=np.zeros((g,k));np.add.at(S,c,x*(w*res)[:,None])
    Ag=np.array([(x[c==j].T*w[c==j])@x[c==j] for j in range(g)])
    z=f['bread'][ix];projected=np.einsum('ak,gkl->gal',z,Ag)
    observed=joint(f,terms)['F'];rng=np.random.default_rng(BOOTSTRAP_SEED);exceed=0
    for _ in range(BOOTSTRAP_REPS):
        signs=rng.choice([-1.,1.],g);bstar=f['bread']@(signs@S)
        scores=(S*signs[:,None])@z.T-np.einsum('gal,l->ga',projected,bstar)
        vc=scores.T@scores*f['correction'];b=bstar[ix]
        F=float(b@np.linalg.pinv(vc)@b/len(ix));exceed+=F>=observed
    return (exceed+1)/(BOOTSTRAP_REPS+1)

def political_terms(q,variant):
    q=q.copy();terms=[]
    if variant in ['ideology_factor','ideology_income','missing_category']:
        levels=range(2,11) if variant!='missing_category' else range(1,11)
        for k in levels:
            name='ideology'+str(k);q[name]=q.ideology.eq(k).astype(float);terms.append(name)
    if variant=='ideology_income':
        centered=q.ideology-5.5
        for b in RB:
            for power in [1,2]:
                name=b+'_ideology'+str(power);q[name]=q[b]*centered**power;terms.append(name)
    return q,terms

def category_terms(q,variables,interact=None):
    terms=[]
    for var in variables:
        for k in [1,2,3]:
            name=var+str(k);q[name]=q[var].eq(k).astype(float);terms.append(name)
            if interact:
                name2=name+'_'+interact;q[name2]=q[name]*q[interact];terms.append(name2)
    return terms
