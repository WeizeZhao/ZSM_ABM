"""Wave 5 influence diagnostics and fixed-method robustness comparisons."""

# %% Parameters
BOOTSTRAP_REPETITIONS = 2000
RANDOM_SEED = 20261116
HUBER_TUNING = 1.345
LEVERAGE_MULTIPLIER = 3.0
PREDICTIVE_RESIDUAL_LIMIT = 3.0

import os
import sys
from pathlib import Path
import importlib.util
import hashlib
import json
import warnings

for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ[key]='1'
sys.dont_write_bytecode=True
if hasattr(sys.stdout,'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm

HERE=Path(__file__).resolve().parent
candidate=HERE.parents[1]
WAVE_ROOT=candidate if (candidate/'analyze_distribution.py').exists() else Path(r'D:\zerosumABM_paper\codes\study1_empirical\Wave5')
OUT=HERE/'Results'
OUT.mkdir(exist_ok=True)
spec=importlib.util.spec_from_file_location('wave5_influence_country_model',WAVE_ROOT/'analyze_distribution.py')
model=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=model
spec.loader.exec_module(model)
VARIABLES=['gini_disp','abs_red']
BANDS=['Income 1-10','Income 1-5','Income 6-10']


def interval(beta,se,df):
    critical=stats.t.ppf(.975,df)
    return dict(estimate=float(beta),se=float(se),lo=float(beta-critical*se),
                hi=float(beta+critical*se),p=float(2*stats.t.sf(abs(beta/se),df)),df=int(df))


def huber(y,x,variance):
    initial=model.reml(y,x,variance)
    sd=np.sqrt(variance+initial['tau2'])
    result=sm.RLM(y/sd,x/sd[:,None],M=sm.robust.norms.HuberT(t=HUBER_TUNING)).fit(
        scale_est='mad',cov='H2',maxiter=300,tol=1e-9)
    if not np.isfinite(result.params).all() or result.scale<=0:
        raise ValueError('Invalid robust fit.')
    return result,initial


def write_country_audit(influence):
    raw=pd.read_csv(WAVE_ROOT/'Results/Data/prepared_wave.csv.gz',low_memory=False)
    chosen=set(influence.loc[influence.high_leverage|influence.residual_outlier,'country'])
    for _,q in influence.groupby(['variable','band']):
        chosen.update(q.loc[q.standardized_residual.abs().nlargest(3).index,'country'])
    pooled=OUT/'pooled_rcs_country_deletions.csv'
    if pooled.exists():
        checks=pd.read_csv(pooled)
        chosen.update(checks.loc[checks.method.eq('Leave one country out')&checks.p.lt(.05),
                                 'omitted_country'].dropna())
    rows=[]
    for country,q in raw.loc[raw.country.isin(chosen)].groupby('country'):
        rows.append(dict(country=country,raw_n=len(q),year_min=int(q.year.min()),
                         year_max=int(q.year.max()),gdp=q.gdp.iloc[0],
                         gini=q.gini_disp.iloc[0],redistribution=q.abs_red.iloc[0],
                         observed_income_categories=q.income.nunique(),
                         valid_zsm_n=q.zsm.notna().sum(),
                         valid_ideology_n=q.ideology.notna().sum(),
                         valid_weights_n=q.weight.gt(0).sum()))
    pd.DataFrame(rows).to_csv(OUT/'country_metadata_audit.csv',index=False)


def pooled_audit():
    """Check the individual-level RCS interactions with country-clustered inference."""
    data=model.u.load_wave_data(5)
    influence=pd.read_csv(OUT/'country_influence.csv')
    saved=pd.read_csv(WAVE_ROOT/'Results/Fairness/joint_tests.csv')
    rows=[]
    for variable in VARIABLES:
        q,_=model.available_country_sample(data,[variable,'log_gdp'],matrix_zeros=True)
        flags=set(influence.loc[influence.variable.eq(variable)&
                                (influence.high_leverage|influence.residual_outlier),'country'])
        cases=[('Baseline','',q),('Diagnostic-flag exclusion',';'.join(sorted(flags)),
                                 q.loc[~q.country.isin(flags)])]
        cases += [('Leave one country out',c,q.loc[q.country.ne(c)]) for c in sorted(q.country.unique())]
        for index,(method,omitted,sample) in enumerate(cases):
            fit,scalar=model.DistributionAnalysis.macro_model(sample,variable)
            joint=model.u.joint(fit,[b+'_moderator' for b in model.u.RB])
            if method=='Baseline':
                assert np.isclose(joint['p'],saved.loc[saved.variable.eq(variable),'p'].iloc[0],rtol=1e-8)
            common=dict(variable=variable,method=method,omitted_country=omitted,
                        n=fit['n'],countries=fit['g'])
            rows.append(dict(**common,test='Joint RCS interaction',band='All incomes',**joint))
            low=max(-1.,(scalar['min']-scalar['mean'])/scalar['sd'])
            high=min(1.,(scalar['max']-scalar['mean'])/scalar['sd'])
            for band in model.u.BANDS:
                L=model.u.band_vector(fit,band,'moderator',high,'adjacent')
                L-=model.u.band_vector(fit,band,'moderator',low,'adjacent')
                rows.append(dict(**common,test='Higher-minus-lower moderation',band=band,
                                 **model.u.estimate(fit,L)))
            if index%10==0:
                print('Individual RCS',variable,index,'of',len(cases),flush=True)
    output=pd.DataFrame(rows)
    output['q_deletion_family']=np.nan
    selected=output.method.eq('Leave one country out')
    output.loc[selected,'q_deletion_family']=output.loc[selected].groupby(
        ['variable','test','band']).p.transform(model.u.bh)
    output.to_csv(OUT/'pooled_rcs_country_deletions.csv',index=False)
    write_country_audit(influence)
    summaries=output.loc[output.method.eq('Leave one country out')].groupby(
        ['variable','test','band']).agg(p_min=('p','min'),p_max=('p','max'),
                                       significant_deletions=('p',lambda x:int((x<.05).sum())))
    summaries.to_csv(OUT/'pooled_rcs_deletion_ranges.csv')
    with (OUT/'report.md').open('a',encoding='utf-8') as report:
        report.write('\n## Individual-level RCS checks\n\n')
        report.write('Every country was deleted in turn from the original-survey-weight pooled RCS model, retaining GDP and GDP-squared interactions. All results are saved; deletion-family q values are diagnostic safeguards against selecting a favorable omission.\n\n')
        report.write('| Measure | Test | Income range | Omitted country | p | Deletion-family q |\n|---|---|---|---|---:|---:|\n')
        for row in output.loc[selected&output.p.lt(.05)].itertuples():
            report.write(f'| {row.variable} | {row.test} | {row.band} | {row.omitted_country} | {row.p:.5f} | {row.q_deletion_family:.5f} |\n')
        report.write('\nThese omissions do not establish data errors and do not replace the primary country sample. The low-income moderation tests are reported in full alongside the joint and upper-income tests.\n')
    print(summaries.to_string(),flush=True)
    return output


def common_country_audit():
    earlier=pd.read_csv(WAVE_ROOT/'Results/Fairness/country_gradients.csv')
    later=pd.read_csv(WAVE_ROOT.parent/'Results/Fairness/country_gradients.csv')
    rows=[]
    for variable in VARIABLES:
        for band in BANDS:
            left=earlier.loc[earlier.band.eq(band)].dropna(subset=[variable,'log_gdp'])
            right=later.loc[later.band.eq(band)].dropna(subset=[variable,'log_gdp'])
            shared=set(left.country)&set(right.country)
            for wave,q in [(5,left),(6,right)]:
                fit,*_=model.fit_country(q.loc[q.country.isin(shared)],variable)
                rows.append(dict(wave=wave,**fit))
    rows=pd.DataFrame(rows)
    rows['q_within_wave']=rows.groupby('wave').p.transform(model.u.bh)
    rows.to_csv(OUT/'common_country_comparison.csv',index=False)
    with (OUT/'report.md').open('a',encoding='utf-8') as report:
        report.write('\n## Common-country composition check\n\n')
        report.write('Each distributional measure is restricted to countries observed in both waves, without selecting countries on their estimated effects. Both waves are refitted on this same set.\n\n')
        report.write('| Wave | Measure | Income range | Countries | Coefficient | p |\n|---:|---|---|---:|---:|---:|\n')
        for row in rows.itertuples():
            report.write(f'| {row.wave} | {row.variable} | {row.band} | {row.countries} | {row.estimate:.5f} | {row.p:.5f} |\n')
    return rows


def main():
    source=WAVE_ROOT/'Results/Fairness/country_gradients.csv'
    original=pd.read_csv(WAVE_ROOT/'Results/Fairness/country_meta_regressions.csv')
    data=pd.read_csv(source)
    fits=[];influence=[];loo_rows=[];countries=[];draws_out={};failures=[]
    for vi,variable in enumerate(VARIABLES):
        for bi,band in enumerate(BANDS):
            q=data.loc[data.band.eq(band)].dropna(subset=[variable,'log_gdp']).reset_index(drop=True)
            x,_=model.country_design(q,variable)
            y=q.estimate.to_numpy();variance=q.variance.to_numpy()
            k,p=x.shape
            full=model.reml(y,x,variance)
            baseline=original.loc[original.variable.eq(variable)&original.band.eq(band)].iloc[0]
            assert np.isclose(full['beta'][1],baseline.estimate,rtol=1e-8,atol=1e-10)
            common=dict(variable=variable,band=band)
            fits.append(dict(**common,method='REML baseline',countries=k,
                             tau2=full['tau2'],**interval(full['beta'][1],np.sqrt(full['covariance'][1,1]),full['df'])))
            w=full['weights'];info=(x.T*w)@x
            hat=np.einsum('ij,jk,ik->i',x,np.linalg.inv(info),x)*w
            other=x[:,[0,2,3]]
            modres=x[:,1]-other@np.linalg.solve((other.T*w)@other,(other.T*w)@x[:,1])
            partial_hat=w*modres**2/np.sum(w*modres**2)
            residual=y-x@full['beta']
            z=residual/np.sqrt(variance+full['tau2'])
            diagnostic=[]
            for i,row in q.iterrows():
                keep=np.arange(k)!=i
                fit=model.reml(y[keep],x[keep],variance[keep])
                delta=full['beta']-fit['beta']
                pred=x[i]@fit['beta']
                predvar=variance[i]+fit['tau2']+x[i]@fit['covariance']@x[i]
                predictive=(y[i]-pred)/np.sqrt(predvar)
                d=dict(**common,country=row.country,n=int(row.n),moderator=row[variable],
                       log_gdp=row.log_gdp,gradient=y[i],sampling_se=np.sqrt(variance[i]),
                       meta_weight=w[i]/w.sum(),hat=hat[i],
                       moderator_partial_leverage=partial_hat[i],standardized_residual=z[i],
                       loo_predictive_residual=predictive,
                       dfbeta_moderator=delta[1]/np.sqrt(full['covariance'][1,1]),
                       cooks_distance=float(delta@info@delta/(p*full['kh_scale'])),
                       high_leverage=bool(hat[i]>LEVERAGE_MULTIPLIER*p/k),
                       residual_outlier=bool(abs(predictive)>PREDICTIVE_RESIDUAL_LIMIT))
                diagnostic.append(d);influence.append(d)
                loo_rows.append(dict(**common,omitted_country=row.country,
                    tau2=fit['tau2'],**interval(fit['beta'][1],np.sqrt(fit['covariance'][1,1]),fit['df'])))
            diagnostic=pd.DataFrame(diagnostic)
            for method_name,flag in [
                ('REML without residual outliers',diagnostic.residual_outlier.to_numpy()),
                ('REML without high leverage',diagnostic.high_leverage.to_numpy()),
                ('REML without either flag',(diagnostic.residual_outlier|diagnostic.high_leverage).to_numpy())]:
                keep=~flag
                fit=model.reml(y[keep],x[keep],variance[keep])
                fits.append(dict(**common,method=method_name,countries=int(keep.sum()),
                    excluded=';'.join(q.loc[flag,'country']),tau2=fit['tau2'],
                    **interval(fit['beta'][1],np.sqrt(fit['covariance'][1,1]),fit['df'])))
            ols=sm.OLS(y,x).fit(cov_type='HC3',use_t=True)
            fits.append(dict(**common,method='Equal-country OLS HC3',countries=k,
                             **interval(ols.params[1],ols.bse[1],k-p)))
            robust,_=huber(y,x,variance)
            fits.append(dict(**common,method='Weighted Huber H2/t',countries=k,
                             **interval(robust.params[1],robust.bse[1],k-p)))
            countries.extend(q.assign(variable=variable,band=band,
                                      huber_weight=robust.weights).to_dict('records'))
            rng=np.random.default_rng(RANDOM_SEED+100*vi+bi)
            boot=[]
            for b in range(BOOTSTRAP_REPETITIONS):
                take=rng.integers(0,k,k)
                try:
                    with warnings.catch_warnings(record=True) as caught:
                        refit,_=huber(y[take],x[take],variance[take])
                    boot.append(refit.params)
                except (ValueError,np.linalg.LinAlgError,ZeroDivisionError) as error:
                    failures.append(dict(**common,draw=b,error=str(error)))
                if (b+1)%500==0:
                    print(variable,band,'bootstrap',b+1,flush=True)
            boot=np.asarray(boot)
            if len(boot)<.98*BOOTSTRAP_REPETITIONS:
                raise RuntimeError('Too many failed country-bootstrap fits.')
            se=boot[:,1].std(ddof=1)
            point=robust.params[1]
            percentile=np.quantile(boot[:,1],[.025,.975])
            fits.append(dict(**common,method='Weighted Huber country-bootstrap',countries=k,
                             bootstrap_successes=len(boot),percentile_lo=percentile[0],
                             percentile_hi=percentile[1],
                             **interval(point,se,k-p)))
            draws_out[variable+'_'+band.replace(' ','_')]=boot
            print(variable,band,'Huber bootstrap CI',percentile.tolist(),flush=True)
    fits=pd.DataFrame(fits)
    fits['q_within_method']=fits.groupby('method').p.transform(model.u.bh)
    fits.to_csv(OUT/'method_comparison.csv',index=False)
    influence=pd.DataFrame(influence)
    influence.to_csv(OUT/'country_influence.csv',index=False)
    write_country_audit(influence)
    loo=pd.DataFrame(loo_rows)
    loo.to_csv(OUT/'leave_one_country_out.csv',index=False)
    pd.DataFrame(countries).to_csv(OUT/'huber_country_weights.csv',index=False)
    np.savez_compressed(OUT/'bootstrap_coefficients.npz',**draws_out)
    model.u.write_json(failures,OUT/'bootstrap_failures.json')
    ranges=loo.groupby(['variable','band']).agg(
        p_min=('p','min'),p_max=('p','max'),estimate_min=('estimate','min'),
        estimate_max=('estimate','max'),significant_deletions=('p',lambda s:int((s<.05).sum())))
    ranges.to_csv(OUT/'leave_one_out_ranges.csv')
    baseline6=pd.read_csv(WAVE_ROOT.parent/'Results/Fairness/country_meta_regressions.csv')
    comparison=original.merge(baseline6,on=['variable','band'],suffixes=('_wave5','_wave6'))
    comparison['effect_ratio_5_to_6']=comparison.estimate_wave5/comparison.estimate_wave6
    comparison['se_ratio_5_to_6']=comparison.se_wave5/comparison.se_wave6
    comparison.to_csv(OUT/'wave5_wave6_decomposition.csv',index=False)
    design=dict(analysis='Influence and robustness audit; no primary model or manuscript changes',
        source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        country_controls='Independent country RCS and available individual controls; unchanged',
        second_stage='Moderator per five Gini points, centered log GDP and squared centered log GDP',
        baseline='REML plus modified Knapp-Hartung t(K-4)',
        influence='All one-country deletions reestimate residual heterogeneity; full-design centers held fixed',
        leverage_rule=f'hat > {LEVERAGE_MULTIPLIER} * p/K, p=4',
        residual_rule=f'Absolute LOO predictive residual > {PREDICTIVE_RESIDUAL_LIMIT}',
        diagnostic_deletions='Sensitivity only; high leverage is not a data-error criterion',
        huber=f'Huber T with tuning {HUBER_TUNING}; MAD scale; working inverse-total-variance whitening; H2 covariance',
        bootstrap='Country-pairs bootstrap; REML variance and Huber fit reestimated in every draw; bootstrap SE with t(K-4) interval/test; percentile CI also saved',
        repetitions=BOOTSTRAP_REPETITIONS,seed=RANDOM_SEED,
        multiplicity='BH over the six contrasts within each method; all examined methods retained',
        method_sources=['https://wviechtb.github.io/metafor/reference/influence.html',
                        'https://www.statsmodels.org/stable/rlm.html'],
        fallacy_scan=dict(types_checked=11,scope='Country-level observational associations',
                         ecological_inference='No individual causal inference',
                         specification_search='All methods and diagnostic deletions reported; no significance-based replacement',
                         cross_wave_comparison='Point estimates and SEs compared descriptively, not an independent-wave difference test'))
    model.u.write_json(design,OUT/'design.json')
    lines=['# Wave 5: Gini and redistribution influence audit','',
        f"Nominal p<.05: {int(fits.p.lt(.05).sum())} of {len(fits)} method-by-range estimates; "
        f"{int(ranges.significant_deletions.sum())} one-country deletions yield p<.05.",
        f"Residual-outlier flags: {int(influence.residual_outlier.sum())}; "
        f"largest absolute LOO predictive residual: {influence.loo_predictive_residual.abs().max():.3f}.",
        'All comparisons keep the same first-stage country gradients and second-stage GDP terms.',
        'Diagnostic exclusions are sensitivity analyses, not corrections to the primary sample.','',
        '| Measure | Income range | Method | Countries | Coefficient per 5 points | 95% CI | p | BH q |',
        '|---|---|---|---:|---:|---|---:|---:|']
    for row in fits.itertuples():
        lines.append(f'| {row.variable} | {row.band} | {row.method} | {row.countries} | '
                     f'{row.estimate:.5f} | [{row.lo:.5f}, {row.hi:.5f}] | {row.p:.4g} | {row.q_within_method:.4g} |')
    lines+=['','## Leave-one-country-out results','',
            '| Measure | Income range | Smallest p | Largest p | Deletions yielding p<.05 |',
            '|---|---|---:|---:|---:|']
    for key,row in ranges.iterrows():
        lines.append(f'| {key[0]} | {key[1]} | {row.p_min:.4g} | {row.p_max:.4g} | {int(row.significant_deletions)} |')
    lines+=['','## Diagnostic flags','']
    for key,q in influence.groupby(['variable','band'],sort=False):
        high=', '.join(q.loc[q.high_leverage,'country']) or 'none'
        residual=', '.join(q.loc[q.residual_outlier,'country']) or 'none'
        lines.append(f'- {key[0]}, {key[1]}: high leverage {high}; residual outliers {residual}.')
    lines+=['','## Interpretation','',
            'Huber reduces the influence of large standardized residuals while retaining countries. '
            'Its working variance uses first-stage sampling variance plus the baseline REML heterogeneity; '
            'both components of the estimator are recomputed in every country-bootstrap resample.',
            'Equal-country OLS HC3 is a separately labeled weighting comparison. It is not the REML estimator.',
            'Influence flags identify unusual leverage or outcomes; they do not establish data errors. '
            'No country is deleted from the primary results.',
            'Bootstrap t intervals/tests and percentile intervals are both retained. '
            'Repeated method comparisons are sensitivity evidence, not independent replications.','',
            'Methods: [metafor influence documentation](https://wviechtb.github.io/metafor/reference/influence.html); '
            '[statsmodels robust linear models](https://www.statsmodels.org/stable/rlm.html).']
    lines+=['','## Wave 5 versus Wave 6','']
    for row in comparison.loc[comparison.band.eq('Income 1-5')].itertuples():
        lines.append(f'- {row.variable}, income 1–5: Wave 5 coefficient {row.estimate_wave5:.5f}, '
                     f'SE {row.se_wave5:.5f}; Wave 6 coefficient {row.estimate_wave6:.5f}, '
                     f'SE {row.se_wave6:.5f}.')
    (OUT/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    pooled_audit()
    common_country_audit()
    print(fits[['variable','band','method','estimate','lo','hi','p']].to_string(index=False),flush=True)


if __name__=='__main__':
    main()
