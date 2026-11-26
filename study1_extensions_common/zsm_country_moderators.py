"""Country levels and contextual moderation, WVS6. Raw data are read-only.
Exploratory protocol fixed before inspecting results; see analysis_protocol.md.
Python 3.12; numpy, pandas, scipy, matplotlib. No statsmodels required.
"""
from pathlib import Path
import json, hashlib, platform
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize_scalar
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]
OUT=Path('output/zsm_country_moderators'); OUT.mkdir(parents=True,exist_ok=True)
DEM=['age_c','age2','female','edu_mid','edu_high']
RB=['rank','rank_s1','rank_s2']
FOCAL=['deprivation','fs','effort']
LABEL={'deprivation':'Material hardship','fs':'Financial satisfaction','effort':'Belief in effort returns'}
RNG=np.random.default_rng(20260919)
COEF=[]; TEST=[]; EFFECT=[]; DIAG=[]; PRIMARY=[]; MODELS={}

def spline(x,knots=(.1,.35,.65,.9)):
    x=np.asarray(x); k=np.asarray(knots); h=lambda t:np.maximum(x-t,0)**3
    return np.column_stack([x]+[(h(t)-h(k[-2])*(k[-1]-t)/(k[-1]-k[-2])+h(k[-1])*(k[-2]-t)/(k[-1]-k[-2]))/(k[-1]-k[0])**2 for t in k[:-2]])

def bh(p):
    p=np.asarray(p); ix=np.argsort(p); q=np.empty(len(p)); q[ix]=np.minimum(1,np.minimum.accumulate((p[ix]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1]); return q

def wm(g,col):
    q=g.dropna(subset=[col,'weight']); return float(np.average(q[col],weights=q.weight)) if len(q) else np.nan

def fit(q,terms,y='zsm',country_fe=False,equal=True,name=None):
    q=q.dropna(subset=terms+[y]+(['weight'] if country_fe else [])).copy()
    if country_fe:
        w=q.weight.to_numpy(float); c,lev=pd.factorize(q.country,sort=True); g=len(lev)
        if equal:w=w/q.groupby('country').weight.transform('sum').to_numpy()
        w=w/w.mean(); x=q[terms].to_numpy(float); yy=q[y].to_numpy(float)
        sw=np.bincount(c,weights=w,minlength=g)
        av=lambda a:np.column_stack([np.bincount(c,weights=w*a[:,i],minlength=g)/sw for i in range(a.shape[1])])
        x=x-av(x)[c]; yy=yy-av(yy[:,None])[c,0]; names=terms
    else:
        w=q.weight.to_numpy(float) if 'weight' in q else np.ones(len(q)); w=w/w.mean()
        x=np.column_stack([np.ones(len(q)),q[terms].to_numpy(float)]); yy=q[y].to_numpy(float); names=['intercept']+terms; g=len(q); c=np.arange(g); lev=q.country.to_numpy() if 'country' in q else c
    a=(x.T*w)@x; rank=np.linalg.matrix_rank(a); assert rank==x.shape[1], (name,rank,x.shape[1])
    bread=np.linalg.inv(a); b=bread@((x.T*w)@yy); e=yy-x@b
    if country_fe:
        s=np.zeros((g,len(b))); np.add.at(s,c,x*(w*e)[:,None]); correction=g/(g-1)*(len(q)-1)/(len(q)-len(b)-g)
        v=bread@(s.T@s)@bread*correction; df=g-1
    else:
        h=w*np.einsum('ij,jk,ik->i',x,bread,x); s=x*(w*e/(1-h))[:,None]; correction=1
        v=bread@(s.T@s)@bread; df=len(q)-len(b)
    f=dict(q=q,x=x,y=yy,w=w,b=b,v=v,terms=names,n=len(q),g=g,df=df,bread=bread,e=e,c=c,levels=lev,score=s,correction=correction,country_fe=country_fe)
    if name:
        MODELS[name]=f
        for t in names:COEF.append(dict(model=name,term=t,**contrast(f,{t:1})))
        norm=a/np.sqrt(np.outer(np.diag(a),np.diag(a)))
        DIAG.append(dict(model=name,n=len(q),countries=g,k=len(b),design_rank=rank,condition=float(np.linalg.cond(norm)),r2=1-np.sum(w*e*e)/np.sum(w*(yy-np.average(yy,weights=w))**2)))
    return f

def contrast(f,terms):
    z=np.array([terms.get(t,0) for t in f['terms']]); b=float(z@f['b']); se=float(np.sqrt(max(0,z@f['v']@z))); cv=stats.t.ppf(.975,f['df'])
    return dict(estimate=b,se=se,lo=b-cv*se,hi=b+cv*se,p=float(2*stats.t.sf(abs(b/se),f['df'])) if se else np.nan,n=f['n'],countries=f['g'])

def joint(f,terms):
    ix=[f['terms'].index(t) for t in terms]; b=f['b'][ix]; v=f['v'][np.ix_(ix,ix)]; k=np.linalg.matrix_rank(v)
    z=float(b@np.linalg.pinv(v)@b/k); return dict(F=z,df1=k,df2=f['df'],p=float(stats.f.sf(z,k,f['df'])),n=f['n'],countries=f['g'])

def load():
    path=next((ROOT/'codes/datasets/WVSdataset').rglob('WV6*.csv'))
    a=pd.read_csv(path,sep=';',decimal=',',usecols=['B_COUNTRY_ALPHA','V262','V101','V59','V100','V239','V258','V240','V242','V248','V188','V190','V191','V237'],low_memory=False)
    d=pd.DataFrame(dict(country=a.B_COUNTRY_ALPHA,year=a.V262,weight=a.V258))
    d.loc[d.weight<=0,'weight']=np.nan
    for src,dst in [('V101','zsm'),('V59','fs'),('V100','effort'),('V239','income')]:d[dst]=a[src].where(a[src].between(1,10))
    d.zsm=11-d.zsm;d.effort=11-d.effort
    for src,dst in [('V188','food'),('V190','medical'),('V191','cash')]:d[dst]=4-a[src].where(a[src].between(1,4))
    d['deprivation']=d[['food','medical','cash']].mean(axis=1).where(d[['food','medical','cash']].notna().all(axis=1))
    d['dissaving']=a.V237.ge(3).astype(float).where(a.V237.between(1,4))
    d['age']=a.V242.where(a.V242.between(15,110));d['age_c']=(d.age-45)/10;d['age2']=d.age_c**2
    d['female']=(a.V240-1).where(a.V240.isin([1,2]));ed=a.V248.where(a.V248.between(1,9))
    d['edu_mid']=ed.between(4,7).astype(float).where(ed.notna());d['edu_high']=ed.ge(8).astype(float).where(ed.notna())
    tab=d.dropna(subset=['income','weight']).groupby(['country','income']).weight.sum().rename('mass').reset_index()
    tab['share']=tab.mass/tab.groupby('country').mass.transform('sum');tab['rank']=tab.groupby('country').share.cumsum()-tab.share/2
    d=d.merge(tab[['country','income','rank']],on=['country','income'],how='left',validate='many_to_one')
    for i,t in enumerate(RB):d[t]=spline(d['rank'])[:,i]
    tab.to_csv(OUT/'income_rank_lookup.csv',index=False)
    macro=pd.read_csv((Path(__file__).resolve().parent/'inputs'/'wvs6_external_coverage.csv')).rename(columns={'country':'country_name','iso3':'country','NY.GDP.PCAP.PP.KD':'gdp','SL.UEM.TOTL.ZS':'unemployment','SP.URB.TOTL.IN.ZS':'urban'})
    country=[]
    for c,g in d.groupby('country'):
        r=dict(country=c,year=int(g.year.iloc[0]),n_total=len(g))
        for var in ['zsm']+FOCAL+['food','medical','cash','dissaving']:
            q=g.dropna(subset=[var,'weight']);m=wm(q,var);w=q.weight.to_numpy();sw=w.sum()
            se=np.sqrt(np.sum(w*w*(q[var].to_numpy()-m)**2)/sw**2*len(q)/(len(q)-1)) if len(q)>1 else np.nan
            r.update({var:m,var+'_n':len(q),var+'_se':se,var+'_neff':sw**2/np.sum(w*w) if len(q) else np.nan})
        country.append(r)
    ct=pd.DataFrame(country).merge(macro[['country','country_name','gdp','gini_disp','gini_mkt','abs_red','unemployment','urban']],on='country',validate='one_to_one')
    ct['country_name']=ct.country_name.fillna(ct.country);ct['log_gdp']=np.log(ct.gdp)
    for t in FOCAL+['food','medical','cash','dissaving','log_gdp','gini_disp','gini_mkt','abs_red','unemployment','urban']:
        ct[t+'_z']=(ct[t]-ct[t].mean())/ct[t].std(ddof=0)
    metadata=dict(source=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),raw_n=len(d),countries=d.country.nunique(),seed=20260919,python=platform.python_version(),country_context_scaling=ct[FOCAL+['log_gdp','gini_disp']].agg(['mean','std']).to_dict(),scaling_ddof=0)
    # Explicit population SD, unlike pandas std default in descriptive metadata above.
    metadata['country_context_scaling']={t:dict(mean=float(ct[t].mean()),sd=float(ct[t].std(ddof=0))) for t in FOCAL+['log_gdp','gini_disp']}
    (OUT/'metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    return d,ct

def country_levels(d,ct):
    q=d.dropna(subset=['zsm','rank','weight']+DEM).copy()
    pooled=fit(q,RB+DEM,country_fe=True,equal=True,name='standardization_common_slopes')
    means=q.groupby('country').apply(lambda g:pd.Series(np.average(g[RB+DEM],axis=0,weights=g.weight),index=RB+DEM),include_groups=False)
    ref=means.mean().to_numpy(); rows=[]
    for c,g in q.groupby('country'):
        f=fit(g,RB+DEM); terms=dict(zip(['intercept']+RB+DEM,np.r_[1,ref])); v=contrast(f,terms)
        r=dict(country=c,zsm_adjusted=v['estimate'],zsm_adjusted_se=v['se'],zsm_adjusted_lo=v['lo'],zsm_adjusted_hi=v['hi'],adjusted_n=len(g))
        delta=spline([.9])[0]-spline([.1])[0]; co=contrast(f,dict(zip(RB,delta)))
        r.update({('rank_gap_'+k):val for k,val in co.items() if k not in ['n','countries']})
        f_lin=fit(g,['rank']+DEM);co=contrast(f_lin,{'rank':.8});r.update({('linear_gap_'+k):val for k,val in co.items() if k not in ['n','countries']})
        r['zsm_adjusted_common']=wm(g,'zsm')-(means.loc[c].to_numpy()-ref)@pooled['b']
        rows.append(r)
    ct=ct.merge(pd.DataFrame(rows),on='country',validate='one_to_one')
    ct['zsm_raw_lo']=ct.zsm-1.96*ct.zsm_se;ct['zsm_raw_hi']=ct.zsm+1.96*ct.zsm_se
    ct.to_csv(OUT/'country_summary.csv',index=False)
    overall=float(ct.zsm.mean());between=float(np.mean((ct.zsm-overall)**2));within=np.mean([wm(g.assign(sq=(g.zsm-wm(g,'zsm'))**2),'sq') for c,g in d.dropna(subset=['zsm','weight']).groupby('country')])
    desc=dict(equal_country_mean=overall,between_country_sd=float(np.sqrt(between)),between_variance_fraction=float(between/(between+within)),adjusted_sd=float(ct.zsm_adjusted.std(ddof=0)),raw_adjusted_spearman=stats.spearmanr(ct.zsm,ct.zsm_adjusted).statistic)
    for target,se in [('zsm','zsm_se'),('rank_gap_estimate','rank_gap_se')]:
        y=ct[target].to_numpy();v=ct[se].to_numpy()**2;w=1/v;mu=np.average(y,weights=w);Q=np.sum(w*(y-mu)**2);df=len(y)-1
        desc[target+'_heterogeneity']=dict(Q=float(Q),df=df,p=float(stats.chi2.sf(Q,df)),I2=float(max(0,(Q-df)/Q)))
    (OUT/'descriptives.json').write_text(json.dumps(desc,indent=2),encoding='utf-8')
    # Equal-country HC3 models: level differences, not individual effects.
    for focal in FOCAL:
        for variant,extra,target in [('unadjusted',[],'zsm_adjusted'),('primary',['log_gdp_z','gini_disp_z'],'zsm_adjusted'),('raw',['log_gdp_z','gini_disp_z'],'zsm'),('joint',['log_gdp_z','gini_disp_z']+[t+'_z' for t in FOCAL if t!=focal],'zsm_adjusted'),('common_slopes',['log_gdp_z','gini_disp_z'],'zsm_adjusted_common')]:
            name=f'level_{focal}_{variant}';f=fit(ct,[focal+'_z']+extra,y=target,name=name)
            co=contrast(f,{focal+'_z':1})
            if variant=='primary':PRIMARY.append(dict(family='country_level',focal=focal,test=name,**co))
    for var in ['log_gdp','gini_disp','unemployment','urban','abs_red']:
        controls=[t for t in ['log_gdp_z','gini_disp_z'] if t!=var+'_z']
        fit(ct,[var+'_z']+controls,y='zsm_adjusted',name=f'level_external_{var}')
    return ct

def prepare_context(d,ct):
    cols=FOCAL+['food','medical','cash','dissaving','log_gdp','gini_disp','unemployment','urban','abs_red']
    ctx=ct[['country']+cols+[t+'_z' for t in cols]].rename(columns={t:'ctx_'+t for t in cols+[t+'_z' for t in cols]})
    d=d.merge(ctx,on='country',validate='many_to_one')
    for t in FOCAL+['food','medical','cash','dissaving']:
        # A common reference holds the person's own score fixed across contexts.
        # With group-mean centering, the contextual contrast instead needs
        # gamma_context - theta_personal * SD(country mean), when all relevant
        # country-mean interactions are included. Use the common reference here.
        d[t+'_p']=d[t]-float(ct[t].mean())
        for r in RB:d[r+'_individual_'+t]=d[r]*d[t+'_p']
    for t in cols:
        for r in RB:d[r+'_context_'+t]=d[r]*d['ctx_'+t+'_z']
    return d

def context_terms(focal,adjust_person=True,macro=True,joint_context=False):
    t=RB+DEM
    if adjust_person:t=t+[v+'_p' for v in FOCAL]+[r+'_individual_'+v for v in FOCAL for r in RB]
    else:t=t+[v+'_p' for v in FOCAL]
    ctx=FOCAL if joint_context else [focal]
    t=t+[r+'_context_'+v for v in ctx for r in RB]
    if macro:t=t+[r+'_context_'+v for v in ['log_gdp','gini_disp'] for r in RB]
    return t

def record_context(f,focal,name,primary=False):
    jt=joint(f,[r+'_context_'+focal for r in RB]);TEST.append(dict(model=name,focal=focal,**jt))
    if primary:PRIMARY.append(dict(family='context_moderation',focal=focal,test=name,**jt))
    delta=spline([.9])[0]-spline([.1])[0]
    for v in [-1,0,1]:
        con=dict(zip(RB,delta));con.update({r+'_context_'+focal:a*v for r,a in zip(RB,delta)})
        EFFECT.append(dict(model=name,focal=focal,contrast='p90-p10',context_sd=v,**contrast(f,con)))
    EFFECT.append(dict(model=name,focal=focal,contrast='high_minus_low',context_sd=np.nan,**contrast(f,{r+'_context_'+focal:a*2 for r,a in zip(RB,delta)})))

def wild_joint(f,terms,B=1999):
    # Restricted wild cluster bootstrap, Rademacher multipliers; CR1 studentization.
    ix=[f['terms'].index(t) for t in terms]; keep=[i for i in range(len(f['terms'])) if i not in ix]
    x,y,w,c=f['x'],f['y'],f['w'],f['c'];g=f['g'];k=x.shape[1];bread=f['bread']
    xr=x[:,keep];br=np.linalg.solve((xr.T*w)@xr,(xr.T*w)@y);res=y-xr@br
    S=np.zeros((g,k));np.add.at(S,c,x*(w*res)[:,None])
    Ag=np.array([(x[c==j].T*w[c==j])@x[c==j] for j in range(g)])
    obs=joint(f,terms)['F'];z=bread[ix,:]; projected=np.einsum('ak,gkl->gal',z,Ag)
    exceed=0
    for _ in range(B):
        mult=RNG.choice([-1.,1.],g);bstar=bread@(mult@S);u=(S*mult[:,None])@z.T-np.einsum('gal,l->ga',projected,bstar)
        cov=u.T@u*f['correction'];b=bstar[ix];stat=b@np.linalg.pinv(cov)@b/len(ix);exceed+=stat>=obs
    return dict(wild_p=(exceed+1)/(B+1),bootstrap_reps=B)

def context_models(d):
    q=d.dropna(subset=['zsm','weight']+RB+DEM+[v+'_p' for v in FOCAL]+['ctx_log_gdp_z','ctx_gini_disp_z']).copy()
    q.groupby('country').size().rename('n').to_csv(OUT/'primary_context_sample.csv')
    loco=[];wild=[]
    for focal in FOCAL:
        for variant,equal,individual,macro,age_restrict in [('primary',True,True,True,False),('survey_weighted',False,True,True,False),('without_individual_interactions',True,False,True,False),('without_macro',True,True,False,False),('age25_80',True,True,True,True),('joint_context',True,True,True,False),('extra_macro',True,True,True,False),('quadratic_personal_fs',True,True,True,False)]:
            qq=q[q.age.between(25,80)] if age_restrict else q
            terms=context_terms(focal,individual,macro,variant=='joint_context')
            if variant=='extra_macro':terms=terms+[r+'_context_'+v for v in ['unemployment','urban'] for r in RB]
            if variant=='quadratic_personal_fs':
                qq=qq.copy();qq['fs_p2']=qq.fs_p**2
                for r in RB:qq[r+'_fs_p2']=qq[r]*qq.fs_p2
                terms=terms+['fs_p2']+[r+'_fs_p2' for r in RB]
            name=f'context_{focal}_{variant}';f=fit(qq,terms,country_fe=True,equal=equal,name=name)
            record_context(f,focal,name,variant=='primary')
            if variant=='primary':
                wild.append(dict(focal=focal,**wild_joint(f,[r+'_context_'+focal for r in RB])))
                # Efficient leave-one-country-out estimates using country crossproducts.
                x,y,w,c=f['x'],f['y'],f['w'],f['c'];A=(x.T*w)@x;b=(x.T*w)@y;ix=[f['terms'].index(r+'_context_'+focal) for r in RB];delta=spline([.9])[0]-spline([.1])[0]
                for j,cc in enumerate(f['levels']):
                    take=c==j;aa=(x[take].T*w[take])@x[take];bb=(x[take].T*w[take])@y[take];beta=np.linalg.solve(A-aa,b-bb)
                    loco.append(dict(focal=focal,omitted=cc,high_minus_low=float(2*delta@beta[ix])))
        print('Context models complete:',focal,flush=True)
    # Material hardship components and spending savings/borrowing: secondary checks only.
    for focal in ['food','medical','cash','dissaving']:
        name=f'context_{focal}_secondary';f=fit(q,context_terms(focal),country_fe=True,equal=True,name=name);record_context(f,focal,name)
    pd.DataFrame(wild).to_csv(OUT/'wild_cluster_bootstrap.csv',index=False);pd.DataFrame(loco).to_csv(OUT/'leave_one_country_out.csv',index=False)
    return q

def country_individual_interactions(d):
    # Secondary analysis: how the individual-level modifiers differ across countries.
    rows=[]
    for c,q in d.groupby('country'):
        terms=RB+DEM+[v+'_p' for v in FOCAL]+[r+'_individual_'+v for v in FOCAL for r in RB]
        q=q.dropna(subset=['zsm','weight']+terms)
        if len(q)<100:continue
        f=fit(q,terms)
        for focal in FOCAL:
            jt=joint(f,[r+'_individual_'+focal for r in RB]);delta=spline([.9])[0]-spline([.1])[0]
            # A fixed 1-unit personal change, not a country-specific SD change.
            co=contrast(f,{r+'_individual_'+focal:a for r,a in zip(RB,delta)})
            rows.append(dict(country=c,focal=focal,joint_p=jt['p'],**co))
    a=pd.DataFrame(rows);a['q_BH_all']=bh(a.joint_p);a.to_csv(OUT/'individual_moderation_by_country.csv',index=False)
    # REML heterogeneity of the difference in income gradient per 1-unit moderator.
    rows=[]
    for focal,q in a.groupby('focal'):
        y=q.estimate.to_numpy();v=q.se.to_numpy()**2
        def obj(tau):
            w=1/(v+tau);mu=np.average(y,weights=w)
            return np.sum(np.log(v+tau))+np.log(w.sum())+np.sum(w*(y-mu)**2)
        opt=minimize_scalar(obj,bounds=(0,max(1,float(np.var(y))*3)),method='bounded');tau=opt.x if opt.fun<obj(0) else 0.
        w=1/(v+tau);mu=np.average(y,weights=w);scale=np.sum(w*(y-mu)**2)/(len(y)-1);se=np.sqrt(max(1,scale)/w.sum());cv=stats.t.ppf(.975,len(y)-1)
        wf=1/v;Q=np.sum(wf*(y-np.average(y,weights=wf))**2)
        rows.append(dict(focal=focal,countries=len(y),pooled=mu,lo=mu-cv*se,hi=mu+cv*se,tau2=tau,Q=Q,heterogeneity_p=stats.chi2.sf(Q,len(y)-1),I2=max(0,(Q-len(y)+1)/Q)))
    pd.DataFrame(rows).to_csv(OUT/'individual_moderation_heterogeneity.csv',index=False)

def historical():
    path=ROOT/'empirical connection/WVS_Time_Series_1981-2022_csv_v5_0.csv';chunks=[]
    for q in pd.read_csv(path,usecols=['S002VS','S020','COUNTRY_ALPHA','E041','S017'],chunksize=100000,low_memory=False):
        for v in ['E041','S017','S020','S002VS']:q[v]=pd.to_numeric(q[v],errors='coerce')
        q=q[q.E041.between(1,10)&q.S017.gt(0)].copy();q['zsm']=11-q.E041;chunks.append(q)
    d=pd.concat(chunks);rows=[]
    for (wave,country),g in d.groupby(['S002VS','COUNTRY_ALPHA']):
        rows.append(dict(wave=int(wave),country=country,year=float(np.average(g.S020,weights=g.S017)),n=len(g),zsm=float(np.average(g.zsm,weights=g.S017))))
    a=pd.DataFrame(rows);a.to_csv(OUT/'historical_country_means.csv',index=False);r=[]
    for w1,w2 in [(2,3),(3,5),(5,6),(2,6)]:
        m=a[a.wave==w1].merge(a[a.wave==w2],on='country',suffixes=('_earlier','_later'));s=stats.spearmanr(m.zsm_earlier,m.zsm_later)
        r.append(dict(wave_earlier=w1,wave_later=w2,countries=len(m),spearman=s.statistic,p=s.pvalue))
    pd.DataFrame(r).to_csv(OUT/'historical_stability.csv',index=False)

def verify(d,ct,q):
    result={}
    a=pd.read_csv(OUT/'income_rank_lookup.csv');means=(a['rank']*a.share).groupby(a.country).sum();result['rank_mean_max_deviation']=float(abs(means-.5).max())
    f=MODELS['context_fs_primary'];c=f['c'];dummy=np.eye(f['g'])[c];x=np.column_stack([dummy,f['q'][f['terms']].to_numpy()]);w=f['w'];yy=f['q'].zsm.to_numpy();b=np.linalg.lstsq(x*np.sqrt(w)[:,None],yy*np.sqrt(w),rcond=None)[0]
    result['FE_vs_full_dummy_max_coefficient_difference']=float(np.max(abs(b[f['g']:]-f['b'])))
    result['raw_zsm_valid']=int(d.zsm.notna().sum());result['primary_n']=len(q);result['primary_countries']=int(q.country.nunique())
    result['primary_country_codes']=sorted(q.country.unique());result['rank_p10_p90_supported_countries']=int(sum(g['rank'].min()<=.1 and g['rank'].max()>=.9 for c,g in d.dropna(subset=['rank']).groupby('country')))
    result['weights_noninteger_count']=int((d.weight%1!=0).sum());result['equal_country_weights_sum_spread']=float(np.ptp(np.bincount(c,weights=w)))
    assert result['FE_vs_full_dummy_max_coefficient_difference']<1e-7
    assert result['rank_mean_max_deviation']<1e-10
    (OUT/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')

def output(ct):
    pd.DataFrame(COEF).to_csv(OUT/'coefficients.csv',index=False);pd.DataFrame(TEST).to_csv(OUT/'context_joint_tests.csv',index=False);pd.DataFrame(EFFECT).to_csv(OUT/'context_rank_contrasts.csv',index=False);pd.DataFrame(DIAG).to_csv(OUT/'model_diagnostics.csv',index=False)
    p=pd.DataFrame(PRIMARY);p['q_BH_six_tests']=bh(p.p);p.to_csv(OUT/'primary_tests.csv',index=False)
    corr=ct[FOCAL+['log_gdp','gini_disp','unemployment','urban','abs_red','zsm','zsm_adjusted']].corr();corr.to_csv(OUT/'country_correlations.csv')
    fig,ax=plt.subplots(1,2,figsize=(12,11),layout='constrained');a=ct.sort_values('zsm');y=np.arange(len(a))
    ax[0].errorbar(a.zsm,y,xerr=1.96*a.zsm_se,fmt='o',ms=3,color='#386cb0',elinewidth=.7);ax[0].set_yticks(y,a.country,fontsize=7);ax[0].set(xlabel='Survey-weighted ZSM (1–10)',title='A. Country means (95% CI)');ax[0].axvline(ct.zsm.mean(),color='gray',ls=':',lw=1)
    ax[1].errorbar(a.rank_gap_estimate,y,xerr=stats.t.ppf(.975,a.adjusted_n-9)*a.rank_gap_se,fmt='o',ms=3,color='#dd8452',elinewidth=.7);ax[1].set_yticks(y,a.country,fontsize=7);ax[1].axvline(0,color='gray',lw=1);ax[1].set(xlabel='ZSM difference: income percentile 90 minus 10',title='B. Within-country income gradients')
    fig.savefig(OUT/'country_levels_and_gradients.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(12,4.8),layout='constrained');colors=['#4477aa','#ee7733']
    e=pd.DataFrame(EFFECT)
    for j,t in enumerate(FOCAL):
        for s,col,offset in [(-1,colors[0],-.10),(1,colors[1],.10)]:
            a=e[(e.model==f'context_{t}_primary')&(e.context_sd==s)].iloc[0]
            ax[0].errorbar(a.estimate,j+offset,xerr=[[a.estimate-a.lo],[a.hi-a.estimate]],fmt='o',color=col,capsize=3,label=('Low context (−1 SD)' if s==-1 else 'High context (+1 SD)') if j==0 else None)
        a=e[(e.model==f'context_{t}_primary')&(e.contrast=='high_minus_low')].iloc[0]
        ax[1].errorbar(a.estimate,j,xerr=[[a.estimate-a.lo],[a.hi-a.estimate]],fmt='o',color='#228833',capsize=3)
    for a in ax:a.set_yticks(range(3),[LABEL[t] for t in FOCAL]);a.invert_yaxis();a.axvline(0,color='gray',lw=.7)
    ax[0].set(title='Income gradients by national context',xlabel='ZSM difference: percentile 90 minus 10')
    handles,labels=ax[0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncol=2,fontsize=8)
    ax[1].set(title='Difference between high and low contexts',xlabel='Change in the income gradient (ZSM points)')
    fig.savefig(OUT/'country_context_moderators.png',dpi=180);fig.savefig(OUT/'country_context_moderators.svg');plt.close(fig)
    print('PRIMARY RESULTS\n'+p.to_string(index=False),flush=True)

def main():
    d,ct=load();print('Loaded',len(d),'respondents',len(ct),'countries',flush=True)
    ct=country_levels(d,ct);print('Country-level analyses complete',flush=True)
    d=prepare_context(d,ct);q=context_models(d);country_individual_interactions(d);print('Individual interaction heterogeneity complete',flush=True)
    historical();print('Historical stability complete',flush=True)
    verify(d,ct,q);output(ct)

if __name__=='__main__':main()
