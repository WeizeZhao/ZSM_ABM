"""Compare lower/upper income slopes in TZSM's weighted US sample (s13)."""
from pathlib import Path
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import sys
sys.dont_write_bytecode=True
import importlib.util
ROOT=Path(__file__).resolve().parent
_spec=importlib.util.spec_from_file_location('tzsm_income_core',ROOT.parent/'analyze.py')
core=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(core)
import numpy as np
import pandas as pd
import hashlib,json

RESULTS=ROOT/'Results'
SPLIT=5.5
MODELS=['rcs','continuous_segmented','separate_intercepts']
TESTS,COEFFICIENTS,CURVES=[],[],[]


def income_basis(x,model,knots):
    x=np.asarray(x,float)
    if model=='rcs':return core.spline(x,knots)
    if model=='continuous_segmented':return np.column_stack([x,np.maximum(x-SPLIT,0)])
    high=(x>SPLIT).astype(float)
    return np.column_stack([x,high,(x-SPLIT)*high])


def run(d,outcome,model,setting,knots=None):
    knots=core.KNOTS if knots is None else knots
    X=core.controls(d)
    bs=income_basis(d.income_rank,model,knots)
    names=['income_basis_'+str(j) for j in range(bs.shape[1])]
    for j,c in enumerate(names):X[c]=bs[:,j]
    y=d[outcome].copy();w=d.weight.copy()
    if setting=='unweighted':w[:]=1.
    if setting=='omit_highest_code':y=y.where(d.income<d.income.max())
    m=core.fit(y,X,w)
    common={'outcome':outcome,'model':model,'setting':setting,'n':m['n'],
            'kish_n':m['neff'],'r2':m['r2'],'weighted':setting!='unweighted'}
    grads={}
    for region,grid in [('lower',np.arange(1.,6.)),('upper',np.arange(6.,11.)),('full',np.arange(1.,11.))]:
        c=(grid-grid.mean())@income_basis(grid,model,knots)/np.sum((grid-grid.mean())**2)
        v=core.vector(m,dict(zip(names,c)));grads[region]=v
        TESTS.append({**common,'term':region+'_slope',**core.contrast(m,v)})
    TESTS.append({**common,'term':'upper_minus_lower',**core.contrast(m,grads['upper']-grads['lower'])})
    if model=='rcs':
        TESTS.append({**common,'term':'nonlinearity',**core.wald(m,names[1:])})
    for j,name in enumerate(m['names']):
        COEFFICIENTS.append({**common,'term':name,**core.contrast(m,np.eye(len(m['names']))[j])})
    ref=m['X'].mul(m['w'],axis=0).sum()/m['w'].sum()
    for x,b in zip(np.linspace(1,10,181),income_basis(np.linspace(1,10,181),model,knots)):
        vals=ref.to_dict();vals.update(dict(zip(names,b)))
        CURVES.append({**common,'income_rank':x,**core.contrast(m,core.vector(m,vals))})
    return m


def main():
    RESULTS.mkdir(parents=True,exist_ok=True)
    raw,d=core.canonical('s13')
    for outcome in ['economic','general']:
        for setting in ['weighted','unweighted','omit_highest_code']:
            for model in MODELS:run(d,outcome,model,setting)
        run(d,outcome,'rcs','three_knots',np.array([1.,5.,10.]))
    tests=pd.DataFrame(TESTS);tests['q_primary_six']=np.nan
    sel=tests.setting.eq('weighted')&tests.term.eq('upper_minus_lower')
    tests.loc[sel,'q_primary_six']=core.fdr(tests.loc[sel,'p'])
    tests.to_csv(RESULTS/'segment_tests.csv',index=False)
    pd.DataFrame(COEFFICIENTS).to_csv(RESULTS/'coefficients.csv',index=False)
    pd.DataFrame(CURVES).to_csv(RESULTS/'curve_predictions.csv',index=False)
    summary=tests[tests.term.eq('upper_minus_lower')].copy()
    for term in ['lower_slope','upper_slope']:
        z=tests[tests.term.eq(term)][['outcome','model','setting','estimate','lo','hi','p']].copy()
        z=z.rename(columns={c:term+'_'+c for c in ['estimate','lo','hi','p']})
        summary=summary.merge(z,on=['outcome','model','setting'],validate='1:1')
    summary.to_csv(RESULTS/'summary.csv',index=False)
    pd.DataFrame({'income_code':d.income,'income_rank':d.income_rank,'weight':d.weight}).groupby('income_code').agg(
        n=('income_rank','size'),rank=('income_rank','first'),weight_sum=('weight','sum')).to_csv(RESULTS/'income_coding.csv')
    audit={'sample':'s13','raw_n':len(raw),'raw_sha256':hashlib.sha256((core.DATA_DIR/'s13.csv').read_bytes()).hexdigest(),
           'split':SPLIT,'interpretation':'upper-minus-lower < 0 means a steeper negative upper-income association',
           'rank_definition':'same weighted mid-distribution rank as previous TZSM analysis, scaled 1-10',
           'controls':['categorical age group','sex','education','race','political orientation'],
           'inference':'HC3 covariance, residual t/F reference, two-sided tests'}
    (RESULTS/'audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    print(summary[['outcome','model','setting','n','lower_slope_estimate','upper_slope_estimate','estimate','lo','hi','p']].to_string(index=False))


if __name__=='__main__':main()
