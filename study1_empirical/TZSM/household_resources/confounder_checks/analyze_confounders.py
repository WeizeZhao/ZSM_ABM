"""Check demographic and family-background explanations of household moderation."""
from pathlib import Path
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import sys
sys.dont_write_bytecode=True
import importlib.util
ROOT=Path(__file__).resolve().parent
_spec=importlib.util.spec_from_file_location('tzsm_household_analysis',ROOT.parent/'analyze_household.py')
hh=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(hh)
core=hh.core
import numpy as np
import pandas as pd
import json, hashlib, re
from scipy.special import expit

RESULTS=ROOT/'Results'
BOOTSTRAPS=500
SEED=20261117
SPECS=['baseline','age_spline','age_income','education_income','sex_income',
       'joint_income_demographics','cognitive_main','cognitive_income']
MODELS=['three_way','earners_categories_threeway']
TESTS,COEFS,CURVES=[],[],[]


def fdr(values):
    p=np.asarray(values,float);q=np.full(len(p),np.nan);good=np.isfinite(p)
    if good.any():q[good]=core.fdr(p[good])
    return q


def age_basis(d,knots):
    # Express the same spline in decades for stable interaction calculations.
    return pd.DataFrame(core.spline(d.age,knots)/10.,index=d.index,
                        columns=['age_spline_'+str(i) for i in range(3)])


def demographic_factors(d,knots,parent=False):
    out=age_basis(d,knots)
    ed=core.numeric(d['parents_education_clean'] if parent else d.education)
    prefix='parent_education_' if parent else 'education_group_'
    for label,mask in [('3',ed.eq(3)),('4',ed.eq(4)),('5',ed.eq(5)),('6plus',ed.ge(6))]:
        out[prefix+label]=mask.astype(float).where(ed.notna())
    out['male_indicator']=d.sex.astype('string').eq('Male').astype(float).where(d.sex.notna())
    return out


def build(d,model,setting,age_knots,parent_setting=None):
    X,knots,names,main,inter=hh.design(d,model)
    F=demographic_factors(d,age_knots)
    nuisance={}
    age_flex=setting in ['age_spline','age_income','joint_income_demographics','cognitive_main','cognitive_income']
    if age_flex:
        X=X.drop(columns=['age_decades','age_decades_squared'],errors='ignore')
        for col in F.columns[:3]:X[col]=F[col]
    factors=[]
    if setting in ['age_income','joint_income_demographics','cognitive_main','cognitive_income']:
        factors+=list(F.columns[:3])
    if setting in ['education_income','joint_income_demographics','cognitive_main','cognitive_income']:
        factors+=[c for c in F if c.startswith('education_group_')]
    if setting in ['sex_income','joint_income_demographics','cognitive_main','cognitive_income']:
        factors+=['male_indicator']
    if setting in ['cognitive_main','cognitive_income']:
        for col in ['sdo_mean','need_for_closure_mean']:
            F[col]=core.numeric(d[col]);X[col]=F[col]
            if setting=='cognitive_income':factors.append(col)
    if parent_setting is not None:
        pe=core.numeric(d.parents_education_clean)
        dummy=pd.get_dummies(pe.astype('string'),prefix='parent_education_main',drop_first=True,dtype=float)
        dummy.loc[pe.isna(),:]=np.nan
        if parent_setting in ['main','income']:X=pd.concat([X,dummy],axis=1)
        if parent_setting=='income':
            pf=demographic_factors(d,age_knots,parent=True)
            for c in pf:
                if c.startswith('parent_education_'):F[c]=pf[c];factors.append(c)
    basis=core.spline(d.income_rank,knots)
    for col in factors:
        for j,n in enumerate(names):
            name=n+'_by_control_'+col;X[name]=basis[:,j]*F[col]
            nuisance[name]=(j,col)
    return X,knots,names,main,inter,F,nuisance


def family_model(d,outcome,model,setting,age_knots,sample='full',parent_setting=None):
    X,knots,names,main,inter,F,nuisance=build(d,model,setting,age_knots,parent_setting)
    m=core.fit(d[outcome],X)
    common=dict(sample=sample,outcome=outcome,model=model,setting=setting,
                parent_setting=parent_setting or '',n=m['n'],r2=m['r2'],max_leverage=m['max_leverage'])
    def put(term,res):TESTS.append({**common,'term':term,**res})
    block=['HE'] if model=='three_way' else ['HE2','HE3']
    put('omnibus_threeway',core.wald(m,[n+'_by_'+c for c in block for n in names]))
    grad={};fmean=F.loc[m['mask']].mean().to_dict()
    for region,grid in hh.GRIDS.items():
        g=(grid-grid.mean())@core.spline(grid,knots)/np.sum((grid-grid.mean())**2)
        low=hh.condition_vector(m,g,names,[],inter,2,2)
        high=hh.condition_vector(m,g,names,[],inter,4,2)
        common_gradient={col:g[j]*fmean[factor] for col,(j,factor) in nuisance.items()}
        cv=core.vector(m,common_gradient)
        put(region+'_two_members',core.contrast(m,low+cv))
        put(region+'_four_members',core.contrast(m,high+cv))
        put(region+'_difference',core.contrast(m,high-low));grad[region]=high-low
    put('upper_minus_lower',core.contrast(m,grad['upper']-grad['lower']))
    for j,name in enumerate(m['names']):
        COEFS.append({**common,'term':name,**core.contrast(m,np.eye(len(m['names']))[j])})
    if sample=='full':
        ref=m['X'].mean().to_dict()
        for H in [2,4]:
            for x,b in zip(np.linspace(1,10,181),core.spline(np.linspace(1,10,181),knots)):
                val=ref.copy()
                for col,(j,factor) in nuisance.items():val[col]=b[j]*fmean[factor]
                v=hh.condition_vector(m,b,names,main,inter,H,2,val)
                CURVES.append({**common,'H':H,'income_rank':x,**core.contrast(m,v)})
    return m


def propensity(X,g):
    a=np.asarray(X,float);y=np.asarray(g,float)
    sd=a.std(axis=0);keep=(sd>1e-9)|(np.arange(a.shape[1])==0)
    a=a[:,keep];scale=np.where(sd[keep]>1e-9,sd[keep],1.);a=a/scale
    pen=np.full(a.shape[1],1e-6);pen[0]=0.
    beta=np.zeros(a.shape[1])
    def loss(b):
        v=a@b
        return np.logaddexp(0,v).sum()-y@v+.5*np.dot(pen*b,b)
    for step in range(150):
        p=expit(a@beta);score=a.T@(p-y)+pen*beta
        if np.max(abs(score))<1e-8:break
        h=(a.T*(p*(1-p)))@a+np.diag(pen)
        delta=np.linalg.solve(h,score)
        before=loss(beta);rate=1.
        while rate>1e-7 and loss(beta-rate*delta)>before:rate*=.5
        beta-=rate*delta
        if np.max(abs(rate*delta))<1e-9:break
    p=expit(a@beta)
    return p,{'iterations':step+1,'max_score':float(np.max(abs(a.T@(p-y)+pen*beta))),
              'propensity_min':float(p.min()),'propensity_max':float(p.max())}


def direct_design(d,age_knots,rich=False):
    X=hh.demographic_controls(d)
    X=X.drop(columns=['age_decades','age_decades_squared'],errors='ignore')
    F=demographic_factors(d,age_knots)
    for col in F.columns[:3]:X[col]=F[col]
    basis=core.spline(d.income_rank)
    for j in range(3):X['income_'+str(j)]=basis[:,j]
    ps=X.copy()
    if rich:
        for col in F:
            for j in range(3):ps['income_'+str(j)+'_by_'+col]=basis[:,j]*F[col]
    yX=X.copy();yX['four_members']=d.H.eq(4).astype(float)
    for j in range(3):yX['income_'+str(j)+'_by_four_members']=basis[:,j]*yX.four_members
    return yX,ps


def balance_table(ps,g,w,method):
    rows=[]
    for col in ps:
        if col=='intercept':continue
        a=ps[col].to_numpy();v0=np.var(a[g==0]);v1=np.var(a[g==1]);den=np.sqrt((v0+v1)/2)
        if den<1e-10:continue
        diff0=a[g==1].mean()-a[g==0].mean()
        diff1=np.average(a[g==1],weights=w[g==1])-np.average(a[g==0],weights=w[g==0])
        rows.append(dict(method=method,covariate=col,smd_unweighted=diff0/den,smd_weighted=diff1/den))
    return rows


def direct_comparison(d,age_knots):
    dd=d[d.E.eq(2)&d.H.isin([2,4])].copy()
    baseline=hh.demographic_controls(dd)
    complete=dd[['economic','general','age','income_rank']].notna().all(axis=1)&np.isfinite(baseline).all(axis=1)
    dd=dd.loc[complete].reset_index(drop=True)
    g=dd.H.eq(4).astype(float).to_numpy()
    results=[];balances=[];boots=[];diagnostics=[]
    for method,rich in [('unweighted',False),('overlap_main',False),('overlap_income_moments',True)]:
        X,ps=direct_design(dd,age_knots,rich)
        if method=='unweighted':w=np.ones(len(dd));diag={}
        else:
            prob,diag=propensity(ps,g);w=np.where(g==1,1-prob,prob)
            balances+=balance_table(ps,g,w,method)
        diagnostics.append({'method':method,'n':len(dd),'two_members_n':int((g==0).sum()),
                            'four_members_n':int((g==1).sum()),'effective_n':float(w.sum()**2/(w@w)),**diag})
        for outcome in ['economic','general']:
            m=core.fit(dd[outcome],X,w)
            for region,grid in hh.GRIDS.items():
                b=(grid-grid.mean())@core.spline(grid)/np.sum((grid-grid.mean())**2)
                v=core.vector(m,dict(zip(['income_'+str(j)+'_by_four_members' for j in range(3)],b)))
                results.append(dict(method=method,outcome=outcome,region=region,n=m['n'],
                                    **core.contrast(m,v)))
        if method=='unweighted':continue
        rng=np.random.default_rng(SEED);idx0=np.flatnonzero(g==0);idx1=np.flatnonzero(g==1)
        for rep in range(BOOTSTRAPS):
            ids=np.r_[rng.choice(idx0,len(idx0),replace=True),rng.choice(idx1,len(idx1),replace=True)]
            xb=X.iloc[ids].reset_index(drop=True);pb=ps.iloc[ids].reset_index(drop=True);gb=g[ids]
            prob,diag=propensity(pb,gb);wb=np.where(gb==1,1-prob,prob)
            for outcome in ['economic','general']:
                m=core.fit(dd[outcome].to_numpy()[ids],xb,wb)
                for region,grid in hh.GRIDS.items():
                    b=(grid-grid.mean())@core.spline(grid)/np.sum((grid-grid.mean())**2)
                    v=core.vector(m,dict(zip(['income_'+str(j)+'_by_four_members' for j in range(3)],b)))
                    boots.append(dict(method=method,outcome=outcome,region=region,repetition=rep,
                                      estimate=float(v@m['beta']),ps_max_score=diag['max_score']))
            if (rep+1)%100==0:print(method,'bootstrap',rep+1,flush=True)
    result=pd.DataFrame(results);boot=pd.DataFrame(boots)
    for (method,outcome,region),v in boot.groupby(['method','outcome','region']):
        sel=result.method.eq(method)&result.outcome.eq(outcome)&result.region.eq(region)
        result.loc[sel,'bootstrap_lo']=v.estimate.quantile(.025)
        result.loc[sel,'bootstrap_hi']=v.estimate.quantile(.975)
    result.to_csv(RESULTS/'direct_household_comparison.csv',index=False)
    boot.to_csv(RESULTS/'overlap_bootstrap.csv',index=False)
    pd.DataFrame(balances).to_csv(RESULTS/'overlap_balance.csv',index=False)
    pd.DataFrame(diagnostics).to_csv(RESULTS/'overlap_diagnostics.csv',index=False)


def parent_sample(d):
    b=pd.read_csv(core.DATA_DIR/'s1b.csv');a=d.copy()
    for frame in [a,b]:frame['link_id']=frame.MTurkCode.astype('string').str.strip().replace('',pd.NA)
    a=a[a.link_id.notna()&~a.link_id.duplicated(False)]
    b=b[b.link_id.notna()&~b.link_id.duplicated(False)]
    z=a.merge(b[['link_id','parents_education_clean']],on='link_id',validate='1:1')
    return z[z.parents_education_clean.notna()].copy()


def main():
    RESULTS.mkdir(parents=True,exist_ok=True)
    raw,d=hh.prepare();d=d[d.valid_household].copy()
    control=hh.demographic_controls(d)
    keep=np.isfinite(control).all(axis=1)&d[['economic','general','income_rank']].notna().all(axis=1)
    d=d.loc[keep].copy()
    knots=np.quantile(d.age,[.05,.35,.65,.95])
    for outcome in ['economic','general']:
        for model in MODELS:
            for setting in SPECS:family_model(d,outcome,model,setting,knots)
    parent=parent_sample(d)
    for outcome in ['economic','general']:
        for model in MODELS:
            for psetting in ['none','main','income']:
                family_model(parent,outcome,model,'baseline',knots,'parent_complete',psetting)
    tests=pd.DataFrame(TESTS);tests['q_lower_robustness_family']=np.nan
    sel=tests['sample'].eq('full')&tests.term.eq('lower_difference')
    tests.loc[sel,'q_lower_robustness_family']=fdr(tests.loc[sel,'p'])
    tests.to_csv(RESULTS/'confounder_tests.csv',index=False)
    pd.DataFrame(COEFS).to_csv(RESULTS/'confounder_coefficients.csv',index=False)
    pd.DataFrame(CURVES).to_csv(RESULTS/'confounder_curves.csv',index=False)
    direct_comparison(d,knots)
    rows=[]
    for p in sorted(core.DATA_DIR.glob('*.csv')):
        columns=list(pd.read_csv(p,nrows=0))
        rows.append({'file':p.name,'family_related_fields':[c for c in columns if re.search('marri|marit|child|parent|depend|fertil|birth|care|household|wage|earner',c,re.I)]})
    audit={'main_sample_n':len(d),'parent_complete_n':len(parent),'age_knots':knots.tolist(),
           'already_adjusted':['age','age squared','education categories','sex','race','political orientation'],
           'not_available_for_household_sample':['marital status','children','fertility intentions','caregiving obligations'],
           'file_inventory':rows,'bootstrap_repetitions_per_weighting_method':BOOTSTRAPS,
           'raw_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in core.DATA_DIR.glob('*.csv')}}
    (RESULTS/'covariate_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    print(tests[tests['sample'].eq('full')&tests.term.eq('lower_difference')][
        ['outcome','model','setting','n','estimate','lo','hi','p','q_lower_robustness_family']].to_string(index=False))


if __name__=='__main__':main()
