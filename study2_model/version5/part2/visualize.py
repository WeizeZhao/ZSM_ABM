"""External and internal calibration checks, redistribution curves and country gradients."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import sys
import matplotlib
if 'IPython' not in sys.modules:
    matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap,Normalize
from scipy.special import expit
from scipy.stats import pearsonr, false_discovery_control

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'Results'
MAX_EXTERNAL_YEAR_GAP = 2

# WVS hardship rates use positive survey weights and the valid responses to each item.
# The Findex saving rate retains its original direction (higher = more adults saved).
CRITERIA = (
    ('food', 'WVS6', 'Food shortage', 'food', 'year', False, 'hardship'),
    ('medical', 'WVS6', 'Medical shortage', 'medical', 'year', False, 'hardship'),
    ('cash', 'WVS6', 'Cash-income shortage', 'cash', 'year', False, 'hardship'),
    ('savings', 'WVS6', 'Drew on savings', 'savings', 'year', False, 'hardship'),
    ('findex_saving', 'Global Findex', 'Saved in the past year', 'saving_external_unrestricted', 'saving_external_year', False, 'buffer'),
    ('findex', 'Global Findex', 'Lacked emergency funds', 'able_to_raise_funds_pct', 'findex_year', True, 'buffer'),
    ('ilo', 'ILOSTAT', 'Vulnerable employment', 'ilo_vulnerable_employment', 'ilo_vulnerable_employment__year', False, 'context'),
)


def diagonal(ax,bounds):
    ax.plot(bounds,bounds,'--',color='.5',lw=1,zorder=1)
    ax.set(xlim=bounds,ylim=bounds,aspect='equal')


def modeled_shares():
    """Integrate the frozen threshold distribution nationally and within two income groups."""
    inputs = OUT/'Inputs'
    countries = pd.read_csv(inputs/'countries52.csv', usecols=['country','year','log_gdp','gini_disp'])
    calibrations = pd.read_csv(inputs/'country_sigma_calibration.csv').set_index('country', verify_integrity=True)
    countries = countries.join(calibrations[['nu','sigma']], on='country', validate='one_to_one')
    with np.load(inputs/'model_inputs52.npz') as archive:
        resources = archive['resource']
    if len(resources) != len(countries) or countries[['nu','sigma']].isna().any().any():
        raise ValueError('Country calibration and rank-grid inputs do not match.')
    # For elasticity < 1, r < tau if and only if the latent requirement exceeds r.
    log_nu = np.log(countries.nu.to_numpy()[:,None])
    sigma = countries.sigma.to_numpy()[:,None]
    probabilities = expit((log_nu-np.log(resources))/sigma)
    if np.any(np.diff(resources,axis=1)<0) or np.any(resources<=0):
        raise ValueError('Resources must be positive and sorted within each country.')
    # Overlap of each equal-mass rank cell with the bottom 40 percent.
    bottom_weights = np.clip(.4*resources.shape[1]-np.arange(resources.shape[1]),0.,1.)
    countries['below_threshold_pct'] = 100*probabilities.mean(axis=1)
    countries['model_bottom40'] = 100*np.average(probabilities,axis=1,weights=bottom_weights)
    countries['model_top60'] = 100*np.average(probabilities,axis=1,weights=1-bottom_weights)
    return countries


def validation_points(countries):
    inputs = OUT/'Inputs'
    # National Findex estimates are taken directly from the survey's all-adult series.
    findex = pd.read_csv(inputs/'findex2014_emergency.csv')
    wvs = pd.read_csv(inputs/'wvs_hardship_findex_saving.csv')
    ilo = pd.read_csv(inputs/'external_hardship_coverage_employment.csv',
                      usecols=['country','year','ilo_vulnerable_employment','ilo_vulnerable_employment__year'])
    base = countries.merge(findex,on='country',how='left',validate='one_to_one')
    for table in (wvs,ilo):
        base = base.merge(table,on=['country','year'],how='left',validate='one_to_one')
    matches = []
    for key, source, label, field, date, complement, kind in CRITERIA:
        eligible = (base[date]-base.year).abs().le(MAX_EXTERNAL_YEAR_GAP) & base[field].notna()
        if source == 'Global Findex':
            eligible &= base[date].eq(2014)
        columns = ['country','year','below_threshold_pct','log_gdp','gini_disp',field]
        part = base.loc[eligible,columns].rename(columns={field:'source_value_pct'}).copy()
        part['source_year'] = base.loc[eligible,date]
        if not part.source_value_pct.between(0,100).all():
            raise ValueError(f'{source}: expected percentages in [0,100].')
        part['external_pct'] = 100-part.source_value_pct if complement else part.source_value_pct
        matches.append(part.assign(indicator=key,source=source,label=label,kind=kind))
    return pd.concat(matches,ignore_index=True)


def summarize_checks(points):
    records = []
    common = points.groupby('country').indicator.nunique()
    common = common.index[common.eq(len(CRITERIA))]
    for key, group in points.groupby('indicator', sort=False):
        x = group.below_threshold_pct.to_numpy()
        y = group.external_pct.to_numpy()
        r = pearsonr(x,y)
        ci = r.confidence_interval(.95)
        controls = np.c_[np.ones(len(group)),group[['log_gdp','gini_disp']].to_numpy()]
        xy = np.column_stack([x,y])
        residuals = xy-controls@np.linalg.lstsq(controls,xy,rcond=None)[0]
        same = group.loc[group.country.isin(common)]
        common_r = pearsonr(same.below_threshold_pct,same.external_pct).statistic if len(same)>=4 else np.nan
        records.append(dict(indicator=key,source=group.source.iloc[0],label=group.label.iloc[0],
                            kind=group.kind.iloc[0],countries=len(group),pearson_r=r.statistic,
                            ci_lower=ci.low,ci_upper=ci.high,p=r.pvalue,common_countries=len(same),
                            common_sample_r=common_r,partial_r_log_gdp_gini=pearsonr(*residuals.T).statistic))
    results = pd.DataFrame(records)
    results['q_bh_seven'] = false_discovery_control(results.p)
    return results


def plot_validation(ax,countries):
    points = validation_points(countries)
    results = summarize_checks(points)
    ys = [8.1,7.1,6.1,5.1,3.2,2.2,.3]
    ax.axvline(0,color='.55',lw=1,ls='--')
    colors = {'WVS6':'#365f79','Global Findex':'#924f41','ILOSTAT':'#427660'}
    markers = {'WVS6':'o','Global Findex':'s','ILOSTAT':'D'}
    for row,y in zip(results.itertuples(),ys):
        color = colors[row.source]
        ax.errorbar(row.pearson_r,y,xerr=[[row.pearson_r-row.ci_lower],[row.ci_upper-row.pearson_r]],
                    fmt=markers[row.source],color=color,ms=5,capsize=3,lw=1.6)
        ax.text(1.03,y,f'{row.pearson_r:.2f}',transform=ax.get_yaxis_transform(),va='center',fontsize=8)
    for source,group in results.groupby('source',sort=False):
        y = ys[group.index[0]]+.82
        count = group.countries.unique()
        coverage = '–'.join(map(str,sorted(count)))
        ax.text(-.02,y,f'{source} · {coverage} countries',transform=ax.get_yaxis_transform(),
                ha='right',va='center',fontsize=8,color=colors[source],fontweight='bold')
    ax.set_yticks(ys,labels=results.label,fontsize=8.5)
    ax.tick_params(axis='y',length=0)
    ax.spines['left'].set_visible(False)
    ax.set(xlim=(-1,1),ylim=(-.36,9.45),xticks=[-1,-.5,0,.5,1],
           xlabel='Correlation with the modeled below-threshold share\n(Pearson $r$, 95% CI)')
    points.to_csv(OUT/'external_validation_countries.csv',index=False)
    results.to_csv(OUT/'external_validation_summary.csv',index=False)
    emergency = points.loc[points.indicator == 'findex',
                           ['country', 'source_year', 'source_value_pct', 'external_pct']].rename(
        columns={'source_year': 'findex_year', 'source_value_pct': 'able_to_raise_funds_pct',
                 'external_pct': 'lacking_emergency_funds_pct'})
    countries[['country','year','nu','sigma','below_threshold_pct']].merge(
        emergency, on='country', validate='one_to_one').to_csv(
            OUT/'external_calibration_findex.csv', index=False)


def plot_findex(ax,table_ax,countries):
    survey = pd.read_csv(OUT/'Inputs/findex2014_income.csv')
    survey = survey.loc[survey.year.eq(2014)&survey['group'].eq('income')]
    rates = survey.pivot(index='codewb',columns='group2',values='fin24aP')
    # Use the two published group estimates; both must be observed in the same country.
    rates = rates[['poorest 40%','richest 60%']].rename(columns={'poorest 40%':'survey_bottom40','richest 60%':'survey_top60'})
    if ((rates<0)|(rates>1)).any().any():
        raise ValueError('Findex capacity should be expressed as proportions.')
    matched = countries.loc[(2014-countries.year).abs().le(MAX_EXTERNAL_YEAR_GAP),
                            ['country','year','model_bottom40','model_top60']].join(
                                100*(1-rates),on='country',how='inner',validate='one_to_one').dropna()
    matched['model_gap'] = matched.model_bottom40-matched.model_top60
    matched['survey_gap'] = matched.survey_bottom40-matched.survey_top60
    matched['findex_year'] = 2014
    checks=[]
    for key,label in [('bottom40','Bottom 40%'),('top60','Top 60%'),('gap','Bottom − top')]:
        r=pearsonr(matched['model_'+key],matched['survey_'+key])
        ci=r.confidence_interval(.95)
        checks.append(dict(comparison=label,countries=len(matched),pearson_r=r.statistic,
                           ci_lower=ci.low,ci_upper=ci.high,p=r.pvalue))
    summary=pd.DataFrame(checks)
    matched.to_csv(OUT/'findex_income_groups.csv',index=False)
    summary.to_csv(OUT/'findex_income_correlations.csv',index=False)
    x,y=matched.model_gap.to_numpy(),matched.survey_gap.to_numpy()
    slope,intercept=np.polyfit(x,y,1)
    grid=np.array([x.min(),x.max()])
    ax.scatter(x,y,s=25,color='#924f41',alpha=.85,edgecolors='white',linewidths=.45,zorder=3)
    ax.plot(grid,intercept+slope*grid,lw=1.6,color='#553d36')
    ax.set(xlabel='Modeled below-threshold share, bottom − top (pp)',
           ylabel='Unable to raise funds, bottom − top (pp)')
    table_ax.set_axis_off()
    table_ax.text(.01,.95,f'Findex 2014 · {len(matched)} countries',transform=table_ax.transAxes,
                  fontsize=8.5,va='top')
    table_ax.text(.99,.95,'Pearson $r$ [95% CI]',transform=table_ax.transAxes,
                  fontsize=8.5,va='top',ha='right')
    for y_pos,row in zip([.64,.39,.14],summary.itertuples()):
        weight='bold' if row.comparison=='Bottom − top' else 'normal'
        table_ax.text(.01,y_pos,row.comparison,weight=weight,transform=table_ax.transAxes,fontsize=8.5)
        table_ax.text(.99,y_pos,f'{row.pearson_r:.3f} [{row.ci_lower:.2f}, {row.ci_upper:.2f}]',
                      ha='right',weight=weight,transform=table_ax.transAxes,fontsize=8.5)


def main():
    cfg=json.loads((OUT/'settings.json').read_text(encoding='utf-8'))
    curves=pd.read_csv(OUT/'redistribution_curves.csv')
    cells=pd.read_csv(OUT/'financial_calibration.csv').dropna()
    slopes=pd.read_csv(OUT/'country_predictions.csv')
    stats=pd.read_csv(OUT/'fit_summary.csv').query("block=='pooled'").iloc[0]
    gini=slopes.set_index('country').gini
    cells=cells.join(gini,on='country')
    use=slopes.loc[slopes.included]
    cmap=LinearSegmentedColormap.from_list('gini',['#285a9a','#7967a9','#d2874e','#a33c3c'])
    color_reference=use.loc[use.country.ne('ZAF'),'gini']
    norm=Normalize(color_reference.min(),color_reference.max(),clip=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    fig=plt.figure(figsize=(14.9,9.1))
    # Reserve separate space for the long criterion labels, the Findex table and the shared colorbar.
    a=fig.add_axes([.135,.572,.205,.344])
    findex_table=fig.add_axes([.418,.818,.215,.098])
    findex_plot=fig.add_axes([.418,.572,.215,.231])
    b=fig.add_axes([.710,.572,.215,.344])
    c=fig.add_axes([.142,.090,.350,.345])
    d=fig.add_axes([.560,.090,.307,.345])
    countries=modeled_shares()
    plot_validation(a,countries)
    plot_findex(findex_plot,findex_table,countries)
    colors={'Lower':'#bd464a','Higher':'#2b70a4'}
    for label,data in curves.groupby('group',sort=False):
        color=colors[label]
        c.plot(data.income,data.observed,color=color,lw=2)
        c.plot(data.income,data.predicted,'--',color=color,lw=2)
        c.fill_between(data.income,data.survey_lower,data.survey_upper,color=color,alpha=.10,lw=0)
        c.fill_between(data.income,data.mc_lower,data.mc_upper,color=color,alpha=.21,lw=0)
    handles=[Line2D([],[],color=color,lw=2,label=label+' redistribution') for label,color in colors.items()]
    handles.extend(Line2D([],[],color='.25',lw=2,ls=style,label=label) for style,label in [('-','WVS'),('--','Model')])
    c.legend(handles=handles,ncol=2,fontsize=8,frameon=False)
    c.set(xlabel='WVS income category',ylabel='ZSM relative to category 1',xticks=range(1,11))
    b.scatter(cells.observed,cells.predicted,c=cells.gini,cmap=cmap,norm=norm,s=16,alpha=.54,edgecolors='none')
    diagonal(b,(-.025,1.025))
    b.set(xlabel='Observed low financial satisfaction',ylabel='Calibrated probability of falling below threshold')
    w=cells.weight/cells.groupby('country').weight.transform('sum')
    rmse=np.sqrt(np.average((cells.observed-cells.predicted)**2,weights=w))
    b.text(.03,.96,f'{cells.country.nunique()} countries  ·  weighted RMSE = {rmse:.3f}',transform=b.transAxes,
           va='top',fontsize=9)
    dots=d.scatter(use.observed,use.predicted,c=use.gini,cmap=cmap,norm=norm,s=38,edgecolors='white',linewidths=.45,zorder=2)
    lo=min(use.observed.min(),use.predicted.min())-.025
    hi=max(use.observed.max(),use.predicted.max())+.035
    diagonal(d,(lo,hi))
    # Prefer larger samples; keep labels separated in display coordinates.
    labeled=[]
    label_order=use.assign(is_zaf=use.country.eq('ZAF')).sort_values(['is_zaf','n'],ascending=False)
    for row in label_order.itertuples():
        pt=np.array([row.observed,row.predicted])
        if all(np.max(np.abs(pt-p))>.085*(hi-lo) for p in labeled):
            d.annotate(row.country,pt,xytext=(3,5),textcoords='offset points',fontsize=7)
            labeled.append(pt)
        if len(labeled)==6:
            break
    d.text(.03,.97,f'{len(use)} countries  ·  prediction $R^2$ = {stats.r2:.3f}',transform=d.transAxes,va='top',fontsize=9)
    d.set(xlabel='Observed income–ZSM slope',ylabel='Predicted income–ZSM slope')
    bar=fig.colorbar(dots,cax=fig.add_axes([.939,.247,.012,.511]),extend='max',label='Disposable-income Gini')
    middle=np.arange(5*np.ceil((norm.vmin+1)/5),norm.vmax-1,5)
    bar.set_ticks([norm.vmin,*middle,norm.vmax],
                  labels=[f'{norm.vmin:.1f}',*[f'{value:g}' for value in middle],f'≥{norm.vmax:.1f}'])
    for ax,title in [(a,'A  Economic security indicators'),(findex_table,'B  Emergency funds by income'),
                     (b,'C  Financial-satisfaction calibration'),(c,'D  Income–ZSM curves'),(d,'E  Country-gradient check')]:
        ax.set_title(title,loc='left',fontweight='bold',fontsize=11)
    for ax in (a,findex_plot,b,c,d):
        ax.grid(axis='y',color='.92',lw=.6)
        ax.set_axisbelow(True)
    for ext in ('png','pdf'):
        fig.savefig(ROOT/f'Figures/redistribution_quantitative_fit.{ext}',dpi=cfg['FIGURE_DPI'],bbox_inches='tight')
    if 'IPython' in sys.modules:
        plt.show()
    else:
        plt.close(fig)


if __name__=='__main__':
    main()
