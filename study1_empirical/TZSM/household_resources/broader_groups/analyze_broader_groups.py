"""Audit TZSM sample sizes and test two wider household-group definitions."""
from pathlib import Path
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import sys
sys.dont_write_bytecode=True
import importlib.util
ROOT=Path(__file__).resolve().parent
_spec=importlib.util.spec_from_file_location('tzsm_family_confounders',ROOT.parent/'confounder_checks'/'analyze_confounders.py')
cf=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(cf)
hh=cf.hh;core=cf.core
import numpy as np
import pandas as pd
from scipy import stats
import json,hashlib

RESULTS=ROOT/'Results'
SEED=20261117
BOOTSTRAPS=500
CUTOFFS=[3,4]
SETTINGS=['baseline','joint_income_demographics']
TESTS,COEFFICIENTS,CURVES=[],[],[]


def demographic_design(d,age_knots,setting,rich_ps=False):
    X=hh.demographic_controls(d)
    F=cf.demographic_factors(d,age_knots)
    flex=setting=='joint_income_demographics' or rich_ps
    if flex:
        X=X.drop(columns=['age_decades','age_decades_squared'],errors='ignore')
        for col in F.columns[:3]:X[col]=F[col]
    basis=core.spline(d.income_rank)
    for j in range(3):X['income_'+str(j)]=basis[:,j]
    nuis={}
    if setting=='joint_income_demographics':
        for col in F:
            for j in range(3):
                name='income_'+str(j)+'_by_control_'+col
                X[name]=basis[:,j]*F[col];nuis[name]=(j,col)
    return X,F,nuis


def joint_wald(m,R):
    R=np.asarray(R,float);b=R@m['beta'];cov=R@m['cov']@R.T
    k=np.linalg.matrix_rank(cov);value=float(b@np.linalg.pinv(cov)@b/k)
    return {'estimate':value,'se':np.nan,'lo':np.nan,'hi':np.nan,
            'p':float(stats.f.sf(value,k,m['df'])),'test_df':int(k)}


def stratum_vector(m,b,stratum,reference=None):
    val={} if reference is None else dict(reference)
    for j in range(3):val['income_'+str(j)]=b[j]
    for name in m['names']:
        if name.startswith('stratum_'):
            val[name]=float(name=='stratum_'+stratum)
        if '_by_stratum_' in name:
            j=int(name.split('_')[1]);label=name.split('_by_stratum_')[1]
            val[name]=b[j]*float(label==stratum)
    return core.vector(m,val)


def fit_full(d,outcome,cutoff,setting,age_knots):
    X,F,nuis=demographic_design(d,age_knots,setting)
    d=d.copy();d['large']=d.H.ge(cutoff)
    provider=np.where(d.E.eq(1),'1',np.where(d.E.eq(2),'2','3plus'))
    d['stratum']=np.where(d.large,'large_','small_')+provider
    dummy=pd.get_dummies(d.stratum,prefix='stratum',drop_first=True,dtype=float)
    X=pd.concat([X,dummy],axis=1)
    b=core.spline(d.income_rank)
    for col in dummy:
        for j in range(3):X['income_'+str(j)+'_by_'+col]=b[:,j]*dummy[col]
    m=core.fit(d[outcome],X)
    common=dict(cutoff=cutoff,setting=setting,outcome=outcome,n=m['n'],r2=m['r2'])
    def put(term,result,target='two_providers'):
        TESTS.append({**common,'target':target,'term':term,**result})
    def contrast_v(g,e='2'):
        # Stratum intercepts have zero gradient and must cancel independently.
        low=stratum_vector(m,g,'small_'+e);high=stratum_vector(m,g,'large_'+e)
        for j,name in enumerate(m['names']):
            if name.startswith('stratum_'):low[j]=0.;high[j]=0.
        return high-low,low,high
    R=[contrast_v(np.eye(3)[j])[0] for j in range(3)]
    put('joint_curve_difference',joint_wald(m,R))
    grads={};fmean=F.loc[m['mask']].mean().to_dict()
    supported=[e for e in ['1','2','3plus'] if all(g+'_'+e in set(d.stratum) for g in ['small','large'])]
    mass={e:int(np.sum(provider==e)) for e in supported};total=sum(mass.values())
    for region,grid in hh.GRIDS.items():
        g=(grid-grid.mean())@core.spline(grid)/np.sum((grid-grid.mean())**2)
        v,low,high=contrast_v(g)
        controls=core.vector(m,{col:g[j]*fmean[factor] for col,(j,factor) in nuis.items()})
        put(region+'_difference',core.contrast(m,v));grads[region]=v
        put(region+'_small',core.contrast(m,low+controls))
        put(region+'_large',core.contrast(m,high+controls))
        avg=sum((mass[e]/total)*contrast_v(g,e)[0] for e in supported)
        put(region+'_difference',core.contrast(m,avg),'common_provider_average')
    put('upper_minus_lower',core.contrast(m,grads['upper']-grads['lower']))
    for j,name in enumerate(m['names']):
        COEFFICIENTS.append({**common,'term':name,**core.contrast(m,np.eye(len(m['names']))[j])})
    ref=m['X'].mean().to_dict()
    for group in ['small','large']:
        for x,b in zip(np.linspace(1,10,181),core.spline(np.linspace(1,10,181))):
            val=ref.copy()
            for col,(j,factor) in nuis.items():val[col]=b[j]*fmean[factor]
            v=stratum_vector(m,b,group+'_2',val)
            CURVES.append({**common,'group':group,'income_rank':x,**core.contrast(m,v)})


def direct(d,age_knots,cutoff):
    z=d[d.E.eq(2)].copy().reset_index(drop=True)
    g=z.H.ge(cutoff).astype(float).to_numpy()
    tables=[];balances=[];boots=[];diagnostics=[]
    for method in ['unweighted','overlap_main','overlap_income_moments']:
        # The outcome retains flexible age and demographic main effects.
        X,F,_=demographic_design(z,age_knots,'baseline',rich_ps=True)
        ps=X.copy()
        if method=='overlap_income_moments':
            for col in F:
                for j in range(3):ps['income_'+str(j)+'_by_'+col]=X['income_'+str(j)]*F[col]
        X['large_household']=g
        for j in range(3):X['income_'+str(j)+'_by_large']=X['income_'+str(j)]*g
        if method=='unweighted':w=np.ones(len(z));diag={}
        else:
            prob,diag=cf.propensity(ps,g);w=np.where(g==1,1-prob,prob)
            balances.extend([{**r,'cutoff':cutoff} for r in cf.balance_table(ps,g,w,method)])
        diagnostics.append(dict(cutoff=cutoff,method=method,n=len(z),small_n=int((g==0).sum()),
                                large_n=int((g==1).sum()),effective_n=float(w.sum()**2/(w@w)),**diag))
        for outcome in ['economic','general']:
            m=core.fit(z[outcome],X,w)
            for region,grid in hh.GRIDS.items():
                b=(grid-grid.mean())@core.spline(grid)/np.sum((grid-grid.mean())**2)
                v=core.vector(m,dict(zip(['income_'+str(j)+'_by_large' for j in range(3)],b)))
                tables.append(dict(cutoff=cutoff,method=method,outcome=outcome,region=region,n=m['n'],**core.contrast(m,v)))
        if method=='unweighted':continue
        rng=np.random.default_rng(SEED);i0=np.flatnonzero(g==0);i1=np.flatnonzero(g==1)
        for rep in range(BOOTSTRAPS):
            ids=np.r_[rng.choice(i0,len(i0),replace=True),rng.choice(i1,len(i1),replace=True)]
            xb=X.iloc[ids].reset_index(drop=True);pb=ps.iloc[ids].reset_index(drop=True);gb=g[ids]
            prob,diag=cf.propensity(pb,gb);wb=np.where(gb==1,1-prob,prob)
            for outcome in ['economic','general']:
                m=core.fit(z[outcome].to_numpy()[ids],xb,wb)
                for region,grid in hh.GRIDS.items():
                    b=(grid-grid.mean())@core.spline(grid)/np.sum((grid-grid.mean())**2)
                    v=core.vector(m,dict(zip(['income_'+str(j)+'_by_large' for j in range(3)],b)))
                    boots.append(dict(cutoff=cutoff,method=method,outcome=outcome,region=region,
                                      repetition=rep,estimate=float(v@m['beta']),ps_max_score=diag['max_score']))
            if (rep+1)%100==0:print('cutoff',cutoff,method,'bootstrap',rep+1,flush=True)
    tab=pd.DataFrame(tables);boot=pd.DataFrame(boots)
    for keys,v in boot.groupby(['cutoff','method','outcome','region']):
        sel=tab.cutoff.eq(keys[0])&tab.method.eq(keys[1])&tab.outcome.eq(keys[2])&tab.region.eq(keys[3])
        tab.loc[sel,'bootstrap_lo']=v.estimate.quantile(.025)
        tab.loc[sel,'bootstrap_hi']=v.estimate.quantile(.975)
    return tab,boot,pd.DataFrame(balances),pd.DataFrame(diagnostics)


def main():
    RESULTS.mkdir(parents=True,exist_ok=True)
    raw,d=hh.prepare();d=d[d.valid_household].copy()
    X=hh.demographic_controls(d)
    keep=np.isfinite(X).all(axis=1)&d[['economic','general','income_rank']].notna().all(axis=1)
    d=d.loc[keep].copy();age_knots=np.quantile(d.age,[.05,.35,.65,.95])
    coverage=[]
    for cutoff in CUTOFFS:
        for e in ['all','1','2','3plus']:
            v=d if e=='all' else d[d.E.eq(int(e)) if e!='3plus' else d.E.ge(3)]
            coverage.append(dict(cutoff=cutoff,providers=e,n=len(v),small_n=int(v.H.lt(cutoff).sum()),large_n=int(v.H.ge(cutoff).sum())))
        for setting in SETTINGS:
            for outcome in ['economic','general']:fit_full(d,outcome,cutoff,setting,age_knots)
    tests=pd.DataFrame(TESTS);tests['q_lower_eight_tests']=np.nan
    sel=tests.target.eq('two_providers')&tests.term.eq('lower_difference')
    tests.loc[sel,'q_lower_eight_tests']=cf.fdr(tests.loc[sel,'p'])
    tests.to_csv(RESULTS/'full_sample_tests.csv',index=False)
    pd.DataFrame(COEFFICIENTS).to_csv(RESULTS/'full_sample_coefficients.csv',index=False)
    pd.DataFrame(CURVES).to_csv(RESULTS/'full_sample_curves.csv',index=False)
    pd.DataFrame(coverage).to_csv(RESULTS/'group_coverage.csv',index=False)
    outputs=[direct(d,age_knots,c) for c in CUTOFFS]
    for j,name in enumerate(['direct_comparisons','direct_bootstrap','direct_balance','direct_diagnostics']):
        pd.concat([x[j] for x in outputs],ignore_index=True).to_csv(RESULTS/(name+'.csv'),index=False)
    survey13=pd.read_csv(core.DATA_DIR/'s13.csv')
    invalid=int((core.numeric(raw['wage.earners'])>core.numeric(raw.household)).sum())
    audit={'samples':{
        's13':{'raw_n':len(survey13),'household_fields':[c for c in survey13 if any(k in c.lower() for k in ['household','earner','wage','parents'])], 'use':'personality and competition moderators; household analysis unavailable'},
        's1a':{'raw_n':len(raw),'invalid_household_records':invalid,'remaining_incomplete':len(raw)-invalid-len(d),'main_n':len(d)},
        'parent_education_check':{'n':len(cf.parent_sample(d)),'use':'linked parent-complete subset, not the main household sample'},
        'exact_two_four_two_providers':{'n':int((d.E.eq(2)&d.H.isin([2,4])).sum())},'broad_two_providers':{'n':int(d.E.eq(2).sum())}},
        'raw_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in core.DATA_DIR.glob('*.csv')}}
    (RESULTS/'sample_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    print(tests[sel][['cutoff','setting','outcome','n','estimate','lo','hi','p','q_lower_eight_tests']].to_string(index=False))


if __name__=='__main__':main()
