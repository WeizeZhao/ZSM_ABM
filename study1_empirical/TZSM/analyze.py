"""Explore the public 2024 TZSM data without changing the manuscript.

Run directly in Spyder. Requires numpy, pandas, scipy; no statsmodels dependency.
"""
from pathlib import Path
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys
import json
import hashlib
import numpy as np
import pandas as pd
from scipy import stats
from scipy.linalg import qr

DATA_DIR = Path(r'D:\zerosumABM_paper\codes\datasets\TZSM')
OUTPUT_DIR = Path(__file__).resolve().parent / 'Results'
KNOTS = np.array([1., 4., 6., 8.])
SEED = 20261116

COEFFICIENTS = []
TESTS = []
PREDICTIONS = []
DESCRIPTIVES = []
AUDIT = []

def numeric(x):
    return pd.to_numeric(x, errors='coerce')

def rank_income(x, weight=None):
    x = numeric(x)
    w = pd.Series(np.ones(len(x)), index=x.index) if weight is None else numeric(weight)
    good = x.notna() & w.gt(0)
    mass = w[good].groupby(x[good]).sum().sort_index()
    mapping = 1 + 9 * (mass.cumsum() - .5 * mass) / mass.sum()
    return x.map(mapping)

def spline(x, knots=KNOTS):
    x = np.asarray(x, dtype=float)
    a, b = knots[-2:]
    cols = [x]
    for k in knots[:-2]:
        z = np.maximum(x-k, 0)**3
        z -= np.maximum(x-a, 0)**3 * (b-k)/(b-a)
        z += np.maximum(x-b, 0)**3 * (a-k)/(b-a)
        cols.append(z/(knots[-1]-knots[0])**2)
    return np.column_stack(cols)

def controls(d, names=None):
    out = pd.DataFrame({'intercept': np.ones(len(d))}, index=d.index)
    if 'age' in d:
        a = numeric(d['age'])
        if a.dropna().nunique() <= 10 and a.max() <= 10:
            cat = pd.get_dummies(a.astype('string'), prefix='age_group', drop_first=True, dtype=float)
            cat.loc[a.isna(), :] = np.nan
            out = pd.concat([out, cat], axis=1)
        else:
            out['age_decades'] = (a-40)/10
            out['age_decades_squared'] = out['age_decades']**2
    for name in ['sex', 'education', 'race', 'ideology', 'condition']:
        if name in d and (names is None or name in names):
            s = d[name].astype('string')
            cat = pd.get_dummies(s, prefix=name, drop_first=True, dtype=float)
            cat.loc[d[name].isna(), :] = np.nan
            out = pd.concat([out, cat], axis=1)
    return out

def fit(y, X, w=None):
    if not isinstance(X, pd.DataFrame):
        X = pd.DataFrame(X)
    y = pd.Series(np.asarray(y, dtype=float), index=X.index)
    w = pd.Series(np.ones(len(X)), index=X.index) if w is None else pd.Series(np.asarray(w, dtype=float), index=X.index)
    mask = y.notna() & np.isfinite(X).all(axis=1) & w.gt(0) & np.isfinite(w)
    x, yy, ww = X.loc[mask].copy(), y[mask].to_numpy(), w[mask].to_numpy()
    ww /= ww.mean()
    a = x.to_numpy() * np.sqrt(ww[:, None])
    _, rr, pivot = qr(a, mode='economic', pivoting=True)
    tol = np.max(np.abs(np.diag(rr))) * max(a.shape) * np.finfo(float).eps
    rank = int((np.abs(np.diag(rr)) > tol).sum())
    keep = np.sort(pivot[:rank])
    x = x.iloc[:, keep]
    a = x.to_numpy() * np.sqrt(ww[:, None])
    bread = np.linalg.inv(a.T @ a)
    beta = bread @ (a.T @ (yy*np.sqrt(ww)))
    resid = yy - x.to_numpy() @ beta
    h = np.sum((a @ bread)*a, axis=1)
    adjusted = ww*resid/np.maximum(1-h, 1e-6)
    score = x.to_numpy()*adjusted[:, None]
    cov = bread @ (score.T @ score) @ bread
    mean = np.average(yy, weights=ww)
    tss = np.sum(ww*(yy-mean)**2)
    return {'beta': beta, 'cov': cov, 'names': list(x.columns), 'df': len(yy)-rank,
            'n': len(yy), 'r2': 1-np.sum(ww*resid**2)/tss,
            'neff': ww.sum()**2/(ww@ww), 'X':x, 'w':ww,
            'y':yy, 'resid':resid, 'mask':mask, 'max_leverage':float(h.max())}

def vector(model, values):
    return np.array([values.get(name, 0.) for name in model['names']], dtype=float)

def contrast(model, v):
    v = np.asarray(v)
    b = float(v@model['beta'])
    se = float(np.sqrt(max(v@model['cov']@v, 0)))
    cv = stats.t.ppf(.975, model['df'])
    p = float(2*stats.t.sf(abs(b/se), model['df'])) if se>0 else np.nan
    return {'estimate':b, 'se':se, 'lo':b-cv*se, 'hi':b+cv*se, 'p':p}

def wald(model, columns):
    idx = [model['names'].index(c) for c in columns if c in model['names']]
    if not idx:
        return {'estimate':np.nan, 'se':np.nan, 'lo':np.nan, 'hi':np.nan, 'p':np.nan}
    b = model['beta'][idx]
    cov = model['cov'][np.ix_(idx,idx)]
    df = np.linalg.matrix_rank(cov)
    val = float(b@np.linalg.pinv(cov)@b/df)
    return {'estimate':val, 'se':np.nan, 'lo':np.nan, 'hi':np.nan,
            'p':float(stats.f.sf(val,df,model['df'])), 'test_df':df}

def record(model, sample, outcome, specification, family, term, result):
    TESTS.append({'sample':sample,'outcome':outcome,'specification':specification,
                  'family':family,'term':term,'n':model['n'],'kish_n':model['neff'],
                  'r2':model['r2'], **result})

def save_coefficients(model, sample, outcome, specification):
    for j, name in enumerate(model['names']):
        v = np.eye(len(model['names']))[j]
        COEFFICIENTS.append({'sample':sample,'outcome':outcome,'specification':specification,
                             'term':name,'n':model['n'],**contrast(model,v)})

def canonical(name):
    raw = pd.read_csv(DATA_DIR/(name+'.csv'))
    d = raw.copy()
    d['weight'] = numeric(raw['weight']) if 'weight' in raw else 1.
    for new, alternatives in {
        'ideology':['political_orientation','political_lean','political_leaning','political_orientatio'],
        'race':['race','ethnicity_t1'],
        'sex':['sex','sex_t1']}.items():
        for col in alternatives:
            if col in raw:
                d[new] = raw[col]
                break
    if name=='s2':
        d['general'] = numeric(d['zsm_mean_T1'])
        d['income'] = numeric(d['income_T1'])
        d['education'] = numeric(d['education_T1'])
        d['sex'] = raw['sex_T2'].combine_first(raw['sex'])
        # Baseline sex is missing for non-returners; the baseline curve is marked secondary.
    elif name in ['s4','s5']:
        d['income'] = numeric(raw['income'])
        d['general'] = numeric(raw['zsm_mean_T1'])
    elif name=='s14':
        d['income'] = numeric(raw['income_numeric'])
        d.loc[raw['income'].eq('Rather not say'),'income'] = np.nan
        d['general'] = numeric(raw['zsm_mean'])
    else:
        d['income'] = numeric(raw['income'])
        d['general'] = numeric(raw['zsm_mean']) if 'zsm_mean' in raw else np.nan
    for col in ['age','income','education']:
        if col in d:
            d[col] = numeric(d[col])
            d.loc[d[col]<0,col] = np.nan
    if 'age' in d and d['age'].max()>10:
        d.loc[~d['age'].between(18,100),'age'] = np.nan
    econ = ['zsb_econ_'+str(i) for i in range(1,4)] if name=='s13' else ['zs_econ_'+str(i) for i in range(1,4)]
    if all(c in d for c in econ):
        d['economic'] = d[econ].apply(numeric).mean(axis=1).where(d[econ].notna().all(axis=1))
        z = d[econ].dropna()
        alpha = 1.5*(1-z.var(ddof=1).sum()/z.sum(axis=1).var(ddof=1))
        DESCRIPTIVES.append({'sample':name,'measure':'economic_alpha','estimate':alpha,'n':len(z)})
    d['income_rank'] = rank_income(d['income'], d['weight'])
    return raw,d

def curve(name,d,outcome,spec='primary',family='economic_shape',knots=KNOTS,weight=True,xcol='income_rank'):
    X = controls(d)
    b = spline(d[xcol],knots)
    bnames = ['income_linear']+['income_nonlinear_'+str(i) for i in range(1,b.shape[1])]
    for j,col in enumerate(bnames):X[col] = b[:,j]
    model=fit(d[outcome],X,d['weight'] if weight else None)
    save_coefficients(model,name,outcome,spec)
    record(model,name,outcome,spec,family,'nonlinearity',wald(model,bnames[1:]))
    grad={}
    for label,grid in [('full',np.arange(1.,11.)),('lower',np.arange(1.,6.)),('upper',np.arange(6.,11.))]:
        z=grid-grid.mean()
        c=z@spline(grid,knots)/(z@z)
        v=vector(model,dict(zip(bnames,c)))
        grad[label]=v
        record(model,name,outcome,spec,family,'gradient_'+label,contrast(model,v))
    record(model,name,outcome,spec,family,'upper_minus_lower',contrast(model,grad['upper']-grad['lower']))
    ref=np.average(model['X'],axis=0,weights=model['w'])
    xx=np.linspace(1,10,181)
    for value,bs in zip(xx,spline(xx,knots)):
        vals=dict(zip(model['names'],ref));vals.update(dict(zip(bnames,bs)))
        result=contrast(model,vector(model,vals))
        PREDICTIONS.append({'sample':name,'outcome':outcome,'specification':spec,'income_rank':value,
                            'within_support':bool(d.loc[model['mask'],xcol].min()<=value<=d.loc[model['mask'],xcol].max()),
                            'n':model['n'],**result})
    mask=model['mask']
    for level,g in d.loc[mask].groupby('income'):
        w=g['weight'] if weight else np.ones(len(g))
        DESCRIPTIVES.append({'sample':name,'measure':outcome,'income_code':level,
                             'income_rank':np.average(g[xcol],weights=w),'n':len(g),
                             'estimate':np.average(g[outcome],weights=w)})
    return model

def fdr(p):
    p=np.asarray(p,float);order=np.argsort(p);out=np.empty(len(p))
    out[order]=np.minimum(1,np.minimum.accumulate((p[order]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1])
    return out

def main():
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    metadata=[]
    for f in sorted(DATA_DIR.glob('*.csv')):
        d=pd.read_csv(f)
        metadata.append({'file':f.name,'n_rows':len(d),'n_columns':len(d.columns),
                         'sha256':hashlib.sha256(f.read_bytes()).hexdigest(),'columns':list(d.columns)})
    (OUTPUT_DIR/'data_inventory.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    primary=['s1a','s7','s13']
    secondary=['s2','s4','s5','s6','s10','s12','s14','s15']
    datasets={}
    for name in primary+secondary:
        _,d=canonical(name);datasets[name]=d
        if name in primary:
            curve(name,d,'economic')
            curve(name,d,'general',family='general_shape')
            curve(name,d,'economic',spec='unweighted',family='economic_sensitivity',weight=False)
            curve(name,d,'economic',spec='three_knots',family='economic_sensitivity',knots=np.array([1.,5.5,10.]))
            dc=d.copy();dc['code_scaled']=1+9*(dc.income-dc.income.min())/(dc.income.max()-dc.income.min())
            curve(name,dc,'economic',spec='category_spacing',family='economic_sensitivity',xcol='code_scaled')
            if name=='s13':
                dc=d[d.income<20].copy();dc['income_rank']=rank_income(dc.income,dc.weight)
                curve(name,dc,'economic',spec='omit_unverified_highest_code',family='economic_sensitivity')
            if name=='s1a':
                mapper={i+1:v for i,v in enumerate([5000,15000,25000,35000,45000,55000,65000,75000,85000,95000,125000,175000,225000])}
                dc=d.copy();lc=np.log(dc.income.map(mapper))
                dc['log_income_scaled']=1+9*(lc-lc.min())/(lc.max()-lc.min())
                knots=np.quantile(dc.log_income_scaled.dropna(),[.05,.35,.65,.95])
                curve(name,dc,'economic',spec='log_income_midpoints',family='economic_sensitivity',xcol='log_income_scaled',knots=knots)
        else:
            curve(name,d,'general',family='general_shape')
        print('Curves complete:',name,flush=True)
    # Further mechanism and longitudinal modules append to the same transparent test ledger.
    mechanism_models(datasets)
    pooled_economic(datasets)
    longitudinal_models()
    validation_checks(datasets)
    out=pd.DataFrame(TESTS)
    out['q_family']=np.nan
    for _,idx in out.groupby('family').groups.items():
        valid=out.loc[idx,'p'].dropna().index
        out.loc[valid,'q_family']=fdr(out.loc[valid,'p'])
    out.to_csv(OUTPUT_DIR/'tests.csv',index=False)
    pd.DataFrame(COEFFICIENTS).to_csv(OUTPUT_DIR/'coefficients.csv',index=False)
    pd.DataFrame(PREDICTIONS).to_csv(OUTPUT_DIR/'curve_predictions.csv',index=False)
    pd.DataFrame(DESCRIPTIVES).to_csv(OUTPUT_DIR/'descriptives.csv',index=False)
    pd.DataFrame(AUDIT).to_csv(OUTPUT_DIR/'encoding_audit.csv',index=False)
    make_coverage_audit(datasets)
    print(out.loc[out.specification.eq('primary'),['sample','outcome','specification','term','n','estimate','p','q_family']].to_string(index=False))

def mechanism_models(datasets):
    tasks=[('s1a','economic','household','Household size'),
           ('s1a','economic','wage.earners','Number of earners'),
           ('s2','general','Socioeconomic Status','Subjective social status'),
           ('s6','general','p_abundant','Perceived world abundance'),
           ('s10','general','SWL','Life satisfaction'),
           ('s13','economic','comp_anx_mean','Anxiety-driven competition avoidance'),
           ('s13','economic','comp_dev_mean','Self-development competition'),
           ('s13','economic','comp_hyper_mean','Hypercompetitive orientation'),
           ('s13','economic','comp_lack_mean','Lack of interest in competition')]
    for sample,outcome,column,label in tasks:
        d=datasets[sample].copy()
        z=numeric(d[column]);w=d['weight']
        valid=z.notna() & w.gt(0)
        mean=np.average(z[valid],weights=w[valid])
        sd=np.sqrt(np.average((z[valid]-mean)**2,weights=w[valid]))
        d['moderator']=(z-mean)/sd
        X=controls(d);basis=spline(d.income_rank)
        cols=['income_linear','income_nonlinear_1','income_nonlinear_2']
        X['moderator']=d.moderator
        for j,c in enumerate(cols):
            X[c]=basis[:,j];X[c+'_by_moderator']=basis[:,j]*d.moderator
        m=fit(d[outcome],X,w)
        spec='moderator_'+column
        save_coefficients(m,sample,outcome,spec)
        record(m,sample,outcome,spec,'context_moderators','joint_interaction',
               wald(m,[c+'_by_moderator' for c in cols]))
        grads={}
        for region,grid in [('full',np.arange(1.,11.)),('lower',np.arange(1.,6.)),('upper',np.arange(6.,11.))]:
            c=(grid-grid.mean())@spline(grid)/np.sum((grid-grid.mean())**2)
            base=vector(m,dict(zip(cols,c)))
            interaction=vector(m,dict(zip([a+'_by_moderator' for a in cols],c)))
            for level in [-1,1]:
                record(m,sample,outcome,spec,'context_levels',region+('_minus_sd' if level==-1 else '_plus_sd'),contrast(m,base+level*interaction))
            record(m,sample,outcome,spec,'context_moderators',region+'_plus_minus_sd',contrast(m,2*interaction))
            grads[region]=interaction
        record(m,sample,outcome,spec,'context_moderators','moderation_upper_minus_lower',
               contrast(m,2*(grads['upper']-grads['lower'])))
        ref=np.average(m['X'],axis=0,weights=m['w'])
        for level in [-1,1]:
            for x,bs in zip(np.linspace(1,10,91),spline(np.linspace(1,10,91))):
                vals=dict(zip(m['names'],ref));vals['moderator']=level
                vals.update(dict(zip(cols,bs)))
                vals.update(dict(zip([a+'_by_moderator' for a in cols],bs*level)))
                PREDICTIONS.append({'sample':sample,'outcome':outcome,'specification':spec,
                                    'moderator_label':label,'moderator_sd':level,'income_rank':x,
                                    'within_support':d.loc[m['mask'],'income_rank'].min()<=x<=d.loc[m['mask'],'income_rank'].max(),
                                    'n':m['n'],**contrast(m,vector(m,vals))})
        if sample=='s1a':
            # Add the other household quantity: pressure is not equated with child dependency.
            other='wage.earners' if column=='household' else 'household'
            X['other_household_quantity']=numeric(d[other])
            m2=fit(d[outcome],X,w)
            save_coefficients(m2,sample,outcome,spec+'_mutual_adjustment')
            record(m2,sample,outcome,spec+'_mutual_adjustment','context_sensitivity','joint_interaction',
                   wald(m2,[c+'_by_moderator' for c in cols]))
        if sample=='s13' and column=='comp_anx_mean':
            # Robustness is evaluated for every specification below, not selected by p-value.
            for extra in ['unweighted','personality','other_competition','general_zsm','omit_highest_income_code','category_spacing','other_competition_interactions']:
                xx=X.copy();y=d[outcome];ww=w
                if extra=='unweighted':ww=None
                if extra=='personality':
                    for c in ['O','C','E','A','N']:xx['personality_'+c]=numeric(d[c])
                if extra=='other_competition':
                    for c in ['comp_hyper_mean','comp_dev_mean','comp_lack_mean']:
                        xx[c]=numeric(d[c])
                if extra=='other_competition_interactions':
                    for cc in ['comp_hyper_mean','comp_dev_mean','comp_lack_mean']:
                        zz=numeric(d[cc])
                        zz=(zz-np.average(zz,weights=w))/np.sqrt(np.average((zz-np.average(zz,weights=w))**2,weights=w))
                        xx[cc]=zz
                        for j,c in enumerate(cols):
                            xx[c+'_by_'+cc]=basis[:,j]*zz
                if extra=='general_zsm':xx['general_zsm']=d.general
                if extra=='omit_highest_income_code':y=y.where(d.income<20)
                if extra=='category_spacing':
                    b2=spline(1+9*(d.income-1)/(d.income.max()-1))
                    for j,c in enumerate(cols):
                        xx[c]=b2[:,j];xx[c+'_by_moderator']=b2[:,j]*d.moderator
                mm=fit(y,xx,ww)
                ss=spec+'_'+extra
                save_coefficients(mm,sample,outcome,ss)
                record(mm,sample,outcome,ss,'anxiety_sensitivity','joint_interaction',wald(mm,[c+'_by_moderator' for c in cols]))
                for region,grid in [('full',np.arange(1.,11.)),('lower',np.arange(1.,6.)),('upper',np.arange(6.,11.))]:
                    c=(grid-grid.mean())@spline(grid)/np.sum((grid-grid.mean())**2)
                    v=vector(mm,dict(zip([a+'_by_moderator' for a in cols],2*c)))
                    record(mm,sample,outcome,ss,'anxiety_sensitivity',region+'_plus_minus_sd',contrast(mm,v))
    # Unemployment is observed status, not a verified transition into joblessness.
    raw=pd.read_csv(DATA_DIR/'s2.csv')
    d=datasets['s2'].copy()
    d['general']=raw.zsm_mean_T2;d['income']=raw.income_T2
    d['income_rank']=rank_income(d.income)
    X=controls(d);bs=spline(d.income_rank)
    for j,c in enumerate(['income_linear','income_nonlinear_1','income_nonlinear_2']):X[c]=bs[:,j]
    X['unemployed']=raw.unemployed
    m=fit(d.general,X)
    save_coefficients(m,'s2','general','unemployment_current_income')
    record(m,'s2','general','unemployment_current_income','employment','unemployed',contrast(m,vector(m,{'unemployed':1})))
    X['baseline_zsm']=raw.zsm_mean_T1
    m=fit(d.general,X)
    save_coefficients(m,'s2','general','unemployment_with_baseline_zsm')
    record(m,'s2','general','unemployment_with_baseline_zsm','employment','unemployed',contrast(m,vector(m,{'unemployed':1})))

    # Replication robustness for the strongest direct economic-ZSM dataset.
    d=datasets['s1a'].copy();bs=spline(d.income_rank)
    for spec,extra in [('demographic_controls',[]),('household_controls',['household','wage.earners']),
                       ('social_dominance_control',['sdo_mean']),('closure_control',['need_for_closure_mean'])]:
        X=controls(d, names=['sex','education','race'] if spec=='demographic_controls' else None)
        for j,c in enumerate(['income_linear','income_nonlinear_1','income_nonlinear_2']):X[c]=bs[:,j]
        for c in extra:X[c]=numeric(d[c])
        mm=fit(d.economic,X)
        save_coefficients(mm,'s1a','economic',spec)
        record(mm,'s1a','economic',spec,'economic_control_sensitivity','nonlinearity',wald(mm,['income_nonlinear_1','income_nonlinear_2']))
        def vgrad(grid):
            grid=np.asarray(grid);a=(grid-grid.mean())@spline(grid)/np.sum((grid-grid.mean())**2)
            return vector(mm,dict(zip(['income_linear','income_nonlinear_1','income_nonlinear_2'],a)))
        record(mm,'s1a','economic',spec,'economic_control_sensitivity','upper_minus_lower',contrast(mm,vgrad(np.arange(6,11))-vgrad(np.arange(1,6))))

def panel_standard(sample):
    r=pd.read_csv(DATA_DIR/(sample+'.csv'))
    d=pd.DataFrame(index=r.index)
    if sample=='s1b':
        d['age']=r.age_t1;d['sex']=r.sex;d['education']=r.education_clean_T1
    else:
        d['age']=r.age;d['sex']=r.sex_T2.combine_first(r.sex);d['education']=r.education_T1
        d['race']=r.race;d['ideology']=r.political_orientation
    d['income1']=r.income_T1;d['income2']=r.income_T2
    d['z1']=r.zsm_mean_T1;d['z2']=r.zsm_mean_T2
    d['change']=d.income2-d.income1
    d['gain']=d.change.clip(lower=0);d['loss']=(-d.change).clip(lower=0)
    d['down']=(d.change<0).astype(float).where(d.change.notna())
    d['up']=(d.change>0).astype(float).where(d.change.notna())
    # Age is measured in years here.
    d.loc[~numeric(d.age).between(18,100),'age']=np.nan
    return r,d

def logit_propensity(y,X):
    x=X.to_numpy();yy=np.asarray(y,float);b=np.zeros(x.shape[1])
    penalty=np.eye(x.shape[1])*1e-6;penalty[0,0]=0
    for _ in range(100):
        p=1/(1+np.exp(-np.clip(x@b,-30,30)))
        v=np.maximum(p*(1-p),1e-7)
        step=np.linalg.solve(x.T@(v[:,None]*x)+penalty,x.T@(yy-p)-penalty@b)
        b+=step
        if np.max(np.abs(step))<1e-7:break
    return 1/(1+np.exp(-np.clip(x@b,-30,30)))

def attrition_weight(sample):
    if sample!='s1b':return None
    base=pd.read_csv(DATA_DIR/'s1a.csv');follow=pd.read_csv(DATA_DIR/'s1b.csv')
    # Null identifiers are not linked to one another.
    ids=set(follow.MTurkCode.dropna())
    d=base[['age','sex','education','race','political_orientation']].rename(columns={'political_orientation':'ideology'})
    X=controls(d)
    X['income']=base.income;X['baseline_zsm']=base.zsm_mean
    valid=X.notna().all(axis=1)&base.MTurkCode.notna()
    X=X[valid];retained=base.loc[valid,'MTurkCode'].isin(ids).astype(float)
    prop=logit_propensity(retained,X)
    mapping=dict(zip(base.loc[valid,'MTurkCode'],1/np.clip(prop,.05,.95)))
    result=follow.MTurkCode.map(mapping)
    AUDIT.append({'sample':sample,'issue':'attrition','detail':json.dumps({
        'baseline_rows':len(base),'followup_rows':len(follow),'baseline_eligible_for_retention_model':int(valid.sum()),
        'retained_eligible':int(retained.sum()),'ipw_followup_n':int(result.notna().sum()),
        'propensity_min':float(prop.min()),'propensity_max':float(prop.max())})})
    rows=[]
    for col in ['income','zsm_mean','age','education']:
        a=numeric(base.loc[base.MTurkCode.isin(ids),col]).dropna()
        b=numeric(base.loc[~base.MTurkCode.isin(ids)&base.MTurkCode.notna(),col]).dropna()
        t=stats.ttest_ind(a,b,equal_var=False)
        rows.append({'variable':col,'retained_mean':a.mean(),'not_retained_mean':b.mean(),
                     'retained_n':len(a),'not_retained_n':len(b),'p':t.pvalue})
    pd.DataFrame(rows).to_csv(OUTPUT_DIR/'attrition_baseline_comparison.csv',index=False)
    return result

def longitudinal_models():
    summaries=[]
    for sample in ['s1b','s2']:
        raw,d=panel_standard(sample)
        ipw=attrition_weight(sample)
        for spec,w in [('unweighted',None)]+([('attrition_ipw',ipw)] if ipw is not None else []):
            for model_type in ['income_change','asymmetric_change','history_current_income','history_current_income_baseline_zsm','change_by_initial_income','log_income_change','reverse_direction']:
                X=controls(d)
                X['income1']=d.income1
                X['baseline_zsm']=d.z1
                if model_type=='income_change':X['income_change']=d.change
                elif model_type=='asymmetric_change':
                    X['income_gain']=d.gain;X['income_loss']=d.loss
                elif model_type.startswith('history_'):
                    X=X.drop(columns='income1')
                    bs=spline(1+9*(d.income2-1)/12)
                    for j,c in enumerate(['current_income_linear','current_income_nonlinear_1','current_income_nonlinear_2']):X[c]=bs[:,j]
                    X['downward_history']=d.down;X['upward_history']=d.up
                    if model_type=='history_current_income':X=X.drop(columns='baseline_zsm')
                elif model_type=='change_by_initial_income':
                    X['income_change']=d.change
                    X['change_by_initial_income']=d.change*(d.income1-7)
                elif model_type=='log_income_change':
                    money=np.array([5000,15000,25000,35000,45000,55000,65000,75000,85000,95000,125000,175000,225000])
                    mapper={i+1:v for i,v in enumerate(money)}
                    a=np.log(d.income1.map(mapper));b=np.log(d.income2.map(mapper))
                    X['income1']=a;X['log_income_change']=b-a
                elif model_type=='reverse_direction':
                    X['income1']=d.income1
                y=d.income2 if model_type=='reverse_direction' else d.z2
                m=fit(y,X,w)
                label=model_type+'_'+spec
                save_coefficients(m,sample,'general',label)
                if model_type.startswith('history_'):
                    terms=['downward_history','upward_history']
                elif model_type=='asymmetric_change':terms=['income_gain','income_loss']
                elif model_type=='reverse_direction':terms=['baseline_zsm']
                elif model_type=='change_by_initial_income':terms=['income_change','change_by_initial_income']
                elif model_type=='log_income_change':terms=['log_income_change']
                else:terms=['income_change']
                for term in terms:
                    family='longitudinal_primary' if model_type=='income_change' and spec=='unweighted' else 'longitudinal_secondary'
                    record(m,sample,'general',label,family,term,contrast(m,vector(m,{term:1})))
                if model_type=='income_change':
                    record(m,sample,'general',label,'belief_stability','baseline_zsm',contrast(m,vector(m,{'baseline_zsm':1})))
                if model_type=='asymmetric_change':
                    record(m,sample,'general',label,'longitudinal_secondary','loss_plus_gain',contrast(m,vector(m,{'income_loss':1,'income_gain':1})))
        complete=d[['z1','z2','income1','income2']].dropna().index
        for group,g in d.loc[complete].groupby(np.sign(d.loc[complete,'change'])):
            for t in [1,2]:
                vals=g['z'+str(t)].dropna()
                summaries.append({'sample':sample,'group':int(group),'time':t,'n':len(g),
                                  'mean_zsm':vals.mean(),'se':vals.std(ddof=1)/np.sqrt(len(vals)),
                                  'mean_income':g['income'+str(t)].mean()})
        z=d[['z1','z2']].dropna()
        DESCRIPTIVES.append({'sample':sample,'measure':'test_retest_r','n':len(z),'estimate':z.z1.corr(z.z2)})
    pd.DataFrame(summaries).to_csv(OUTPUT_DIR/'longitudinal_group_means.csv',index=False)

def pooled_economic(datasets):
    for members,label,equal in [(['s1a','s13'],'US_samples',False),
                                (['s1a','s13','s7'],'all_three_samples',False),
                                (['s1a','s13','s7'],'all_three_equal_samples',True)]:
        xs=[];ys=[];ws=[]
        for sample in members:
            d=datasets[sample]
            c=controls(d)
            mask=c.notna().all(axis=1)&d.economic.notna()&d.income_rank.notna()&d.weight.gt(0)
            c=c[mask].add_prefix(sample+'__')
            b=spline(d.loc[mask,'income_rank'])
            for j,col in enumerate(['income_linear','income_nonlinear_1','income_nonlinear_2']):c[col]=b[:,j]
            xs.append(c.reset_index(drop=True));ys.append(d.loc[mask,'economic'].to_numpy())
            w=d.loc[mask,'weight'].to_numpy();w=w/w.mean()
            if equal:w=w/len(w)
            ws.append(w)
        X=pd.concat(xs,ignore_index=True).fillna(0)
        m=fit(np.concatenate(ys),X,np.concatenate(ws))
        save_coefficients(m,label,'economic','pooled')
        record(m,label,'economic','pooled','economic_pooled','nonlinearity',wald(m,['income_nonlinear_1','income_nonlinear_2']))
        grad={}
        for reg,grid in [('full',np.arange(1.,11.)),('lower',np.arange(1.,6.)),('upper',np.arange(6.,11.))]:
            z=grid-grid.mean();c=z@spline(grid)/(z@z)
            grad[reg]=vector(m,dict(zip(['income_linear','income_nonlinear_1','income_nonlinear_2'],c)))
            record(m,label,'economic','pooled','economic_pooled','gradient_'+reg,contrast(m,grad[reg]))
        record(m,label,'economic','pooled','economic_pooled','upper_minus_lower',contrast(m,grad['upper']-grad['lower']))

def make_coverage_audit(datasets):
    rows=[]
    for sample,d in datasets.items():
        for outcome in ['economic','general']:
            if outcome not in d:continue
            x=controls(d)
            valid=x.notna().all(axis=1)&d[outcome].notna()&d.income.notna()&d.weight.gt(0)
            rows.append({'sample':sample,'outcome':outcome,'rows':len(d),'outcome_observed':int(d[outcome].notna().sum()),
                         'income_observed':int(d.income.notna().sum()),'complete_model_n':int(valid.sum()),
                         'income_min':float(d.income.min()),'income_max':float(d.income.max()),
                         'income_unique':int(d.income.nunique()),'age_grouped':bool(d.age.max()<=10),
                         'controls':'; '.join(x.columns),'income_scale':'within-sample weighted mid-rank (1-10)'})
    pd.DataFrame(rows).to_csv(OUTPUT_DIR/'sample_coverage.csv',index=False)
    AUDIT.extend([
        {'sample':'s13','issue':'age_grouped','detail':'Age values 1-4 are categories, modeled categorically; not years.'},
        {'sample':'s10','issue':'age_grouped','detail':'Age values 1-6 are categories, modeled categorically; not years.'},
        {'sample':'s3b','issue':'income_not_harmonized','detail':'T2 includes codes 15-17 absent at T1; no income-change model fitted.'},
        {'sample':'s8_s9','issue':'income_unverified','detail':'Open numerical Indian income contains implausibly small entries; Pakistani income has shifted codes. Not used for income-shape tests.'},
        {'sample':'s1b','issue':'legacy_scale_means','detail':'Use explicitly paired zsm_mean_T1/T2; zsm_mean and zsm_econ_mean do not reproduce the specific five-item and three-item means.'},
        {'sample':'s13','issue':'income_labels_unavailable','detail':'Income 1-20 follows public author ordinal use. Dollar cutoffs unavailable. Excluding highest code is reported separately.'},
        {'sample':'s2','issue':'sex_at_followup','detail':'Sex is supplied primarily for follow-up participants; baseline cross-sectional model loses non-returners. Longitudinal N falls from 335 to 320 after covariates.'},
        {'sample':'all','issue':'person_overlap','detail':'s1b is a follow-up of s1a; s3 and s3b overlap; short retest files used once at T1 only. No row-level pooling of these follow-ups.'}
    ])
    pd.DataFrame(AUDIT).to_csv(OUTPUT_DIR/'encoding_audit.csv',index=False)

def validation_checks(datasets):
    checks={}
    # Cross-check WLS coefficients against an independent least-squares solver.
    d=datasets['s1a'];X=controls(d);bs=spline(d.income_rank)
    for j,c in enumerate(['income_linear','income_nonlinear_1','income_nonlinear_2']):X[c]=bs[:,j]
    m=fit(d.economic,X)
    a=m['X'].to_numpy()*np.sqrt(m['w'][:,None]);y=m['y']*np.sqrt(m['w'])
    alt=np.linalg.lstsq(a,y,rcond=None)[0]
    checks['coefficient_max_abs_error']=float(np.max(abs(m['beta']-alt)))
    checks['covariance_symmetry_error']=float(np.max(abs(m['cov']-m['cov'].T)))
    checks['covariance_min_eigenvalue']=float(np.linalg.eigvalsh(m['cov']).min())
    grid=np.array([8.,9.,10.,11.]);z=spline(grid)
    checks['rcs_upper_tail_second_difference_max']=float(np.max(abs(np.diff(z,n=2,axis=0))))
    checks['economic_means_verified']={}
    for name in ['s1a','s7','s13']:
        raw= pd.read_csv(DATA_DIR/(name+'.csv'))
        cols=['zsb_econ_'+str(i) for i in range(1,4)] if name=='s13' else ['zs_econ_'+str(i) for i in range(1,4)]
        ref='econ_zsb_mean' if name=='s13' else 'zs_econ_mean'
        checks['economic_means_verified'][name]=float((raw[cols].mean(axis=1)-raw[ref]).abs().max())
    assert checks['coefficient_max_abs_error']<1e-8
    assert checks['covariance_symmetry_error']<1e-8
    assert checks['rcs_upper_tail_second_difference_max']<1e-10
    assert max(checks['economic_means_verified'].values())<1e-8
    checks['checks_passed']=True
    checks['limitations']='No causal identification; two-wave panels cannot measure a three-stage shock/recovery scar.'
    (OUTPUT_DIR/'validation.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')

if __name__=='__main__':
    main()
