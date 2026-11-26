"""Household size, income providers and the income--ZSM curve.

Run directly in Spyder. Requires numpy, pandas, scipy and ../analyze.py.
All household specifications are exported, regardless of statistical significance.
"""
from pathlib import Path
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
import importlib.util
_core_spec=importlib.util.spec_from_file_location('tzsm_household_core',ROOT.parent/'analyze.py')
core=importlib.util.module_from_spec(_core_spec)
_core_spec.loader.exec_module(core)
import json
import hashlib
import numpy as np
import pandas as pd

RESULTS = ROOT / 'Results'
SEED = 20261117
CV_REPETITIONS = 20
GRIDS = {'full':np.arange(1.,11.), 'lower':np.arange(1.,6.), 'upper':np.arange(6.,11.)}
SPECIFICATIONS = ['additive','earners_given_size','size_given_earners','both_gradients',
                  'three_way','earner_share','members_per_earner','single_vs_multiple']
SENSITIVITIES = ['unpooled_controls','categorical_counterpart','include_inconsistent',
                 'three_knots','ideology_curves','category_spacing','common_households']
TESTS, CURVES, COEFFICIENTS = [], [], []
MIDPOINTS = {1:5000.,2:15000.,3:25000.,4:35000.,5:45000.,6:55000.,
             7:65000.,8:75000.,9:85000.,10:95000.,11:125000.,12:175000.,13:225000.}


def prepare():
    raw,d=core.canonical('s1a')
    d['H']=core.numeric(d.household)
    d['E']=core.numeric(d['wage.earners'])
    d['valid_household']=d.H.ge(1)&d.E.ge(1)&d.E.le(d.H)
    return raw,d


def demographic_controls(d, pool=True):
    d=d.copy()
    if pool:
        for c in ['sex','education','race','ideology']:
            if c in d:
                count=d[c].value_counts()
                small=count.index[count<10]
                d[c]=d[c].astype('string').where(~d[c].isin(small),'Pooled sparse categories')
    return core.controls(d)


def design(d, spec, sensitivity='primary', xcol='income_rank'):
    base=demographic_controls(d,pool=sensitivity!='unpooled_controls')
    x=d[xcol].copy()
    if sensitivity=='category_spacing':x=1+9*(d.income-1)/12
    knots=np.array([1.,5.,10.]) if sensitivity=='three_knots' else core.KNOTS
    b=core.spline(x,knots)
    names=['income_linear','income_nonlinear_1','income_nonlinear_2'][:b.shape[1]]
    for j,c in enumerate(names):base[c]=b[:,j]
    z={'H':d.H-3.,'E':d.E-2.,'HE':(d.H-3.)*(d.E-2.),
       'share':d.E/d.H-.5,'burden':d.H/d.E-2.,'multi':d.E.ge(2).astype(float)}
    z.update({'E2':d.E.eq(2).astype(float),'E3':d.E.ge(3).astype(float),
              'HE2':(d.H-3.)*d.E.eq(2),'HE3':(d.H-3.)*d.E.ge(3)})
    z.update({'S':np.sqrt(d.H)-np.sqrt(3.),
              'SE':(np.sqrt(d.H)-np.sqrt(3.))*(d.E-2.)})
    main,inter={
        'additive':(['H','E'],[]),
        'earners_given_size':(['H','E'],['E']),
        'size_given_earners':(['H','E'],['H']),
        'both_gradients':(['H','E'],['H','E']),
        'three_way':(['H','E','HE'],['H','E','HE']),
        'earners_categories_threeway':(['H','E2','E3','HE2','HE3'],['H','E2','E3','HE2','HE3']),
        'equivalence_threeway':(['S','E','SE'],['S','E','SE']),
        'earner_share':(['H','share'],['share']),
        'members_per_earner':(['H','burden'],['burden']),
        'single_vs_multiple':(['H','multi'],['multi'])}[spec]
    for c in main:base[c]=z[c]
    for c in inter:
        for j,n in enumerate(names):base[n+'_by_'+c]=b[:,j]*z[c]
    if sensitivity=='categorical_counterpart':
        # Flexible additive adjustment; slope interactions remain count-based.
        for c in ['H','E']:
            if c not in main:continue
            cat=d[c].clip(upper=5 if c=='H' else 3).astype('string')
            dum=pd.get_dummies(cat,prefix=c+'_category',drop_first=True,dtype=float)
            dum.loc[d[c].isna(),:]=np.nan
            base=pd.concat([base,dum],axis=1)
    if sensitivity=='ideology_curves':
        for c in list(base):
            if c.startswith('ideology_'):
                for j,n in enumerate(names):base[n+'_by_'+c]=b[:,j]*base[c]
    return base,knots,names,main,inter


def values(H,E):
    return {'H':H-3.,'E':E-2.,'HE':(H-3.)*(E-2.),
            'share':E/H-.5,'burden':H/E-2.,'multi':float(E>=2),
            'E2':float(E==2),'E3':float(E>=3),
            'HE2':(H-3.)*float(E==2),'HE3':(H-3.)*float(E>=3),
            'S':np.sqrt(H)-np.sqrt(3.),'SE':(np.sqrt(H)-np.sqrt(3.))*(E-2.)}


def condition_vector(m, basis, names, main, inter, H,E,reference=None):
    val={} if reference is None else dict(reference)
    zz=values(H,E)
    for c in main:
        val[c]=zz[c]
        if c in ['H','E']:
            level=min(H,5) if c=='H' else min(E,3)
            for name in m['names']:
                if name.startswith(c+'_category_'):
                    val[name]=float(float(name.split('_')[-1])==level)
    val.update(dict(zip(names,basis)))
    for c in inter:
        val.update(dict(zip([n+'_by_'+c for n in names],basis*zz[c])))
    return core.vector(m,val)


def contrasts(spec):
    earn=('earners_2_minus_1_at_H3',(3,1),(3,2))
    size=('members_4_minus_2_at_E2',(2,2),(4,2))
    if spec=='earners_given_size' or spec=='single_vs_multiple':return [earn]
    if spec=='size_given_earners':return [size]
    if spec=='both_gradients' or spec=='additive':return [earn,size]
    if spec in ['three_way','earners_categories_threeway','equivalence_threeway']:
        return [(f'earners_2_minus_1_at_H{h}',(h,1),(h,2)) for h in [2,3,4]]+[
            (f'members_4_minus_2_at_E{e}',(2,e),(4,e)) for e in [1,2]]
    if spec in ['earner_share','members_per_earner']:
        return [(f'earners_2_minus_1_at_H{h}',(h,1),(h,2)) for h in [2,4]]
    return []


def fit_model(d,outcome,spec,sensitivity='primary',sample='s1a',extra=None):
    dd=d.copy()
    if sensitivity!='include_inconsistent':dd=dd.loc[dd.valid_household].copy()
    if sensitivity=='common_households':dd=dd.loc[dd.H.le(5)&dd.E.le(2)].copy()
    if sensitivity=='small_households':dd=dd.loc[dd.H.le(5)].copy()
    if sensitivity=='one_or_two_earners':dd=dd.loc[dd.E.le(2)].copy()
    X,knots,names,main,inter=design(dd,spec,sensitivity)
    if extra:
        for c in extra:X[c]=dd[c]
    m=core.fit(dd[outcome],X)
    common={'sample':sample,'outcome':outcome,'model':spec,'sensitivity':sensitivity,
            'n':m['n'],'r2':m['r2'],'adjusted_r2':1-(1-m['r2'])*(m['n']-1)/m['df'],
            'max_leverage':m['max_leverage']}
    def put(term,result,family):TESTS.append({**common,'term':term,'family':family,**result})
    if inter:
        blocks=['HE'] if spec=='three_way' else (['HE2','HE3'] if spec=='earners_categories_threeway' else (['SE'] if spec=='equivalence_threeway' else inter))
        put('joint_interaction',core.wald(m,[n+'_by_'+c for c in blocks for n in names]),'omnibus')
        if spec=='both_gradients':
            for c in inter:put('joint_'+c,core.wald(m,[n+'_by_'+c for n in names]),'omnibus')
    comparisons=contrasts(spec)
    if sample=='s2_T2':
        comparisons=[('members_4_minus_2',(2,1),(4,1))]
    for label,low,high in comparisons:
        grad_vectors={}
        for region,grid in GRIDS.items():
            g=(grid-grid.mean())@core.spline(grid,knots)/np.sum((grid-grid.mean())**2)
            # A gradient changes only the income basis and its interactions.
            def vg(he):
                v=condition_vector(m,g,names,[],inter,*he)
                return v
            vlow,vhigh=vg(low),vg(high)
            grad_vectors[region]=vhigh-vlow
            for name,v in [('low',vlow),('high',vhigh),('difference',vhigh-vlow)]:
                put(label+'__'+region+'__'+name,core.contrast(m,v),'gradient' if name=='difference' else 'slope_level')
        put(label+'__upper_minus_lower',core.contrast(m,grad_vectors['upper']-grad_vectors['lower']),'regional_difference')
        # Average level contrast over the observed income distribution.
        bmean=m['X'][names].mean(axis=0).to_numpy()
        vl=condition_vector(m,bmean,names,main,inter,*low)
        vh=condition_vector(m,bmean,names,main,inter,*high)
        put(label+'__adjusted_ZSM_difference',core.contrast(m,vh-vl),'level_difference')
    if sensitivity in ['primary','posthoc_categorical_earners','posthoc_equivalence_scale']:
        ref=dict(zip(m['names'],m['X'].mean(axis=0)))
        scenarios=[(2,1),(3,1),(4,1)] if sample=='s2_T2' else [(2,1),(2,2),(3,1),(3,2),(4,1),(4,2)]
        for H,E in scenarios:
            for x,b in zip(np.linspace(1.,10.,181),core.spline(np.linspace(1.,10.,181),knots)):
                v=condition_vector(m,b,names,main,inter,H,E,ref)
                CURVES.append({**common,'H':H,'E':np.nan if sample=='s2_T2' else E,
                               'income_rank':x,**core.contrast(m,v)})
    for j,c in enumerate(m['names']):
        COEFFICIENTS.append({**common,'term':c,**core.contrast(m,np.eye(len(m['names']))[j])})
    return m,dd


def needs_adjusted_income(d):
    dd=d.loc[d.valid_household].copy()
    dd['midpoint_income']=dd.income.map(MIDPOINTS)
    dd['equivalized_income']=dd.midpoint_income/np.sqrt(dd.H)
    dd['equivalized_rank']=core.rank_income(dd.equivalized_income)
    result=[];designs={};models={}
    for outcome in ['economic','general']:
        for label,xcol in [('total_income','income_rank'),('needs_adjusted_income','equivalized_rank')]:
            X,knots,names,main,inter=design(dd,'additive',xcol=xcol)
            m=core.fit(dd[outcome],X);designs[(outcome,label)]=X;models[(outcome,label)]=m
            result.append({'outcome':outcome,'income_measure':label,'n':m['n'],'r2':m['r2'],
                           'adjusted_r2':1-(1-m['r2'])*(m['n']-1)/m['df'],
                           'aic_gaussian':m['n']*np.log(np.mean(m['resid']**2))+2*len(m['names'])})
    cv=[]
    for outcome in ['economic','general']:
        masks=[models[(outcome,l)]['mask'] for l in ['total_income','needs_adjusted_income']]
        keep=masks[0]&masks[1];y=dd.loc[keep,outcome].to_numpy()
        rng=np.random.default_rng(SEED)
        for rep in range(CV_REPETITIONS):
            folds=np.empty(len(y),int);folds[rng.permutation(len(y))]=np.arange(len(y))%5
            losses={label:np.zeros(len(y)) for label in ['total_income','needs_adjusted_income']}
            for label in losses:
                X=designs[(outcome,label)].loc[keep].to_numpy()
                for fold in range(5):
                    train=folds!=fold;test=~train
                    beta=np.linalg.lstsq(X[train],y[train],rcond=None)[0]
                    losses[label][test]=(y[test]-X[test]@beta)**2
                cv.append({'outcome':outcome,'repetition':rep,'income_measure':label,
                           'mse':losses[label].mean(),'n':len(y)})
    pd.DataFrame(result).to_csv(RESULTS/'income_equivalence_fit.csv',index=False)
    pd.DataFrame(cv).to_csv(RESULTS/'income_equivalence_crossvalidation.csv',index=False)


def followup_checks(raw,d):
    b=pd.read_csv(core.DATA_DIR/'s1b.csv')
    a=d.copy()
    # Empty or duplicated identifiers do not establish a person-level link.
    for frame in [a,b]:frame['link_id']=frame.MTurkCode.astype('string').str.strip().replace('',pd.NA)
    a=a[a.link_id.notna() & ~a.link_id.duplicated(False)]
    b=b[b.link_id.notna() & ~b.link_id.duplicated(False)]
    joined=b.merge(a[['link_id','H','E','valid_household','general','ideology','race']],on='link_id',validate='1:1')
    joined['income']=core.numeric(joined.income_T2)
    joined['income_rank']=core.rank_income(joined.income)
    joined['age']=core.numeric(joined.age_t2)
    joined['education']=core.numeric(joined.education_clean_T1)
    joined['baseline_zsm']=joined['general']
    joined['general']=core.numeric(joined.zsm_mean_T2)
    for spec in ['additive','earners_given_size','size_given_earners','both_gradients','three_way']:
        fit_model(joined,'general',spec,sample='s1b_linked',extra=['baseline_zsm'])
    raw2,d2=core.canonical('s2')
    d2['general']=core.numeric(raw2.zsm_mean_T2)
    d2['income']=core.numeric(raw2.income_T2)
    d2['income_rank']=core.rank_income(d2.income)
    d2['age']=core.numeric(raw2.age_T2)
    d2['education']=core.numeric(raw2.education_T2)
    d2['sex']=raw2.sex_T2.combine_first(raw2.sex)
    d2['H']=core.numeric(raw2.household_number_T2)
    # E is unobserved: a constant placeholder is never interpreted or tested.
    d2['E']=1.;d2['valid_household']=d2.H.ge(1)
    fit_model(d2,'general','size_given_earners',sample='s2_T2')
    return {'unique_linked_followup':len(joined),
            'earners_identical_in_followup':bool((joined.E==joined['wage.earners']).all())}


def main():
    RESULTS.mkdir(parents=True,exist_ok=True)
    raw,d=prepare()
    tab=d.groupby(['H','E']).agg(n=('income','size'),mean_income=('income','mean'),
                               mean_economic_zsm=('economic','mean'),mean_general_zsm=('general','mean')).reset_index()
    tab.to_csv(RESULTS/'household_cell_coverage.csv',index=False)
    for outcome in ['economic','general']:
        for spec in SPECIFICATIONS:
            fit_model(d,outcome,spec)
            for sensitivity in SENSITIVITIES:fit_model(d,outcome,spec,sensitivity)
        # Post-scan diagnostics identify which tail drove the count-model change.
        for sensitivity in ['small_households','one_or_two_earners']:
            fit_model(d,outcome,'three_way',sensitivity)
        # The full sample is retained; the effect of 1->2 providers need not equal
        # the effect of 2->3 or 3->4. This was added after seeing tail sensitivity.
        for sensitivity in ['posthoc_categorical_earners','unpooled_controls','three_knots',
                            'ideology_curves','category_spacing','categorical_counterpart']:
            fit_model(d,outcome,'earners_categories_threeway',sensitivity)
        # A fixed square-root size scale allows conventional household economies
        # of scale without fitting an additional shape parameter.
        for sensitivity in ['posthoc_equivalence_scale','unpooled_controls','three_knots',
                            'ideology_curves','category_spacing']:
            fit_model(d,outcome,'equivalence_threeway',sensitivity)
    needs_adjusted_income(d)
    followup=followup_checks(raw,d)
    tests=pd.DataFrame(TESTS)
    tests['q_family']=np.nan;tests['q_expanded_outcomes']=np.nan
    for outcome in ['economic','general']:
        for family in ['omnibus','gradient','level_difference','regional_difference']:
            sel=tests['sample'].eq('s1a')&tests.outcome.eq(outcome)&tests.sensitivity.eq('primary')&tests.family.eq(family)
            sel=sel & np.isfinite(tests.p)
            tests.loc[sel,'q_family']=core.fdr(tests.loc[sel,'p'])
    for family in ['omnibus','gradient','level_difference','regional_difference']:
        sel=tests['sample'].eq('s1a')&tests.sensitivity.eq('primary')&tests.family.eq(family)
        sel=sel & np.isfinite(tests.p)
        tests.loc[sel,'q_expanded_outcomes']=core.fdr(tests.loc[sel,'p'])
    tests.to_csv(RESULTS/'household_tests.csv',index=False)
    primary=tests[tests['sample'].eq('s1a')&tests.sensitivity.eq('primary')]
    primary[primary.family.eq('omnibus')].to_csv(RESULTS/'primary_omnibus.csv',index=False)
    primary[primary.family.eq('gradient')&np.isfinite(primary.p)].to_csv(RESULTS/'primary_gradient_contrasts.csv',index=False)
    pd.DataFrame(CURVES).to_csv(RESULTS/'household_curves.csv',index=False)
    pd.DataFrame(COEFFICIENTS).to_csv(RESULTS/'household_coefficients.csv',index=False)
    validation={'raw_rows':len(raw),'inconsistent_household_records':int((~d.valid_household).sum()),
                'primary_omnibus_tests_per_outcome':int((tests['sample'].eq('s1a')&tests.outcome.eq('economic')&tests.sensitivity.eq('primary')&tests.family.eq('omnibus')).sum()),
                'test_rows':len(tests),**followup,
                'raw_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in core.DATA_DIR.glob('*.csv')}}
    (RESULTS/'validation.json').write_text(json.dumps(validation,indent=2),encoding='utf-8')
    print(tests[tests['sample'].eq('s1a')&tests.sensitivity.eq('primary')&tests.family.isin(['omnibus','level_difference'])][
        ['outcome','model','term','n','estimate','p','q_family']].to_string(index=False))
    print(json.dumps(validation,indent=2))


if __name__=='__main__':
    main()
