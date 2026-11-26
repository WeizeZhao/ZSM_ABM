"""Network examples, ZSM profiles and security-group mixing responses."""

from pathlib import Path
import json
import runpy
import numpy as np
import pandas as pd
import sys
import matplotlib
if 'IPython' not in sys.modules:
    matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import t

sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent


def interval(values):
    mean=values.mean(0)
    half=t.ppf(.975,len(values)-1)*values.std(0,ddof=1)/np.sqrt(len(values))
    return mean,mean-half,mean+half


def plot_evidence(ax,model,chi_lower,chi_upper,red,blue):
    evidence=pd.read_csv(ROOT/'Results/encounter_evidence_by_seed.csv')
    evidence=evidence.loc[evidence.model.eq(model)&evidence.group.eq('below')].copy()
    evidence['higher_only']=evidence.higher_partner_only+evidence.higher_focal_only
    evidence['lower_only']=evidence.lower_partner_only+evidence.lower_focal_only
    evidence['mutual']=evidence.both_higher_partner+evidence.both_lower_partner
    contributions=['higher_only','lower_only','mutual','zsm']
    labels=['Only higher earner competes','Only lower earner competes','Both compete','Total ZSM change']
    ypos=np.array([3.,2.,1.,-.35])
    records=[]
    paired={}

    def summarize(contrast,values):
        mean,lo,hi=interval(values.to_numpy())
        records.extend(dict(model=model,group='below',contrast=contrast,component=key,
                            paired_seeds=len(values),estimate=m,lower=l,upper=h)
                       for key,m,l,h in zip(contributions,mean,lo,hi))
        return mean,lo,hi

    for chi,offset,color,marker in [(chi_lower,.13,red,'o'),(chi_upper,-.13,blue,'s')]:
        selected=evidence.loc[np.isclose(evidence.chi,chi)].set_index(['rho','seed'])
        change=selected.xs(1.,level='rho')[contributions]-selected.xs(0.,level='rho')[contributions]
        np.testing.assert_allclose(change.iloc[:,:3].sum(axis=1),change.zsm,rtol=0.,atol=1e-10)
        paired[chi]=change
        mean,lo,hi=summarize(f'random minus local, chi={chi:g}',change)
        ax.errorbar(mean,ypos+offset,xerr=[mean-lo,hi-mean],fmt=marker,color=color,
                    lw=1.5,ms=5,capsize=3,label=rf'$\chi={chi:g}$')
    summarize('weak minus strong protection, random minus local',paired[chi_lower]-paired[chi_upper])
    pd.DataFrame(records).to_csv(ROOT/'Results'/f'panel_d_encounters_{model}.csv',index=False)
    ax.axvline(0,color='.45',lw=.8)
    ax.axhline(.32,color='.82',lw=.6)
    ax.set_yticks(ypos,labels=labels,fontsize=8.5)
    ax.set_ylim(-.85,3.8)
    ax.set_xlabel('Contribution to ZSM change (random − local)')
    ax.set_title('D  Sources of ZSM change below the threshold',loc='left',fontweight='bold')
    ax.legend(ncol=2,fontsize=8,loc='upper right')


def main(plot_model=None):
    cfg=runpy.run_path(str(ROOT/'simulate.py'))
    settings=json.loads((ROOT/'Results/settings.json').read_text())
    if settings!=cfg['settings']():
        raise ValueError('Simulation settings changed. Run simulate.py before plotting.')
    groups=pd.read_csv(ROOT/'Results/groups_by_seed.csv')
    ranks=pd.read_csv(ROOT/'Results/income_by_seed.csv')
    model=cfg['PLOT_MODEL'] if plot_model is None else plot_model
    if model not in groups.model.unique():
        raise ValueError('PLOT_MODEL is absent from the saved results.')
    groups=groups[groups.model==model]
    ranks=ranks[ranks.model==model]
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,
        'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,
        'pdf.fonttype':42,'ps.fonttype':42})
    fig,axes=plt.subplots(2,2,figsize=(11.6,8.7),layout='constrained')
    red,blue='#c44e52','#3574ad'
    cmap=LinearSegmentedColormap.from_list('protection',[red,'#8651a5',blue])
    colors=cmap(np.linspace(0,1,len(settings['CHI_VALUES'])))
    ax=axes[0,0]
    ax.set_title('A  Interaction networks',loc='left',fontweight='bold')
    ax.axis('off')
    with np.load(ROOT/'Results/network_examples.npz') as f:
        networks=f['networks']
    n=settings['N']
    angle=np.linspace(0,2*np.pi,n,endpoint=False)
    radius=.65+.35*np.random.default_rng(np.random.SeedSequence([settings['SEEDS'][0],72])).random(n)
    xy=radius[:,None]*np.c_[np.cos(angle),np.sin(angle)]
    for column,(rho,title) in enumerate([(0.,'Local'),(1.,'Random')]):
        sub=ax.inset_axes([.01+.51*column,.1,.47,.80])
        pool=networks[settings['RHO_VALUES'].index(rho)]
        pairs=sorted({(min(i,int(j)),max(i,int(j))) for i in range(n) for j in pool[i]})
        segments=np.asarray([[xy[i],xy[j]] for i,j in pairs])
        sub.add_collection(LineCollection(segments,colors='.45',linewidths=.35,alpha=.25 if rho==0 else .055))
        dots=sub.scatter(xy[:,0],xy[:,1],c=np.arange(1,n+1)/n,cmap='viridis',s=9,ec='none',zorder=3)
        sub.set_title(title,fontsize=10)
        sub.set_aspect('equal')
        sub.set_xlim(-1.1,1.1)
        sub.set_ylim(-1.1,1.1)
        sub.axis('off')
    bar=fig.colorbar(dots,ax=ax,orientation='horizontal',shrink=.65,pad=.0,fraction=.06)
    bar.set_label('Initial income percentile',fontsize=9)
    ax=axes[0,1]
    chi_lower,chi_upper=min(settings['CHI_VALUES']),max(settings['CHI_VALUES'])
    for chi,color in [(chi_lower,red),(chi_upper,blue)]:
        for rho,style,marker,network in [(0.,'-','o','Local'),(1.,'--','s','Random')]:
            take=ranks[np.isclose(ranks.chi,chi)&np.isclose(ranks.rho,rho)]
            p=take.pivot(index='seed',columns='income',values='zsm')
            mean,lower,upper=interval(p.to_numpy())
            ax.plot(p.columns,mean,style,color=color,marker=marker,ms=3.5,lw=1.8,label=rf'{network}, $\chi={chi:g}$')
            ax.fill_between(p.columns,lower,upper,color=color,alpha=.07,lw=0)
    ax.set_title('B  Income–ZSM profiles',loc='left',fontweight='bold')
    ax.set_xlabel('WVS income category')
    ax.set_ylabel('Mean ZSM')
    ax.set_xticks(range(1,11))
    ax.margins(y=.08)
    ax.legend(fontsize=8,loc='best')
    ax=axes[1,0]
    c_rows=[]
    for chi,color in zip(settings['CHI_VALUES'],colors):
        take=groups[(groups.group=='below')&np.isclose(groups.chi,chi)]
        p=take.pivot(index='seed',columns='rho',values='zsm').sort_index(axis=1)
        values=p.to_numpy()-p[0.].to_numpy()[:,None]
        mean,lower,upper=interval(values)
        ax.plot(p.columns,mean,color=color,marker='o',ms=3.5,lw=1.8,label=rf'$\chi={chi:g}$')
        ax.fill_between(p.columns,lower,upper,color=color,alpha=.08,lw=0)
        c_rows.extend(dict(model=model,group='below',chi=chi,rho=float(rho),
            estimate=float(mean[j]),lower=float(lower[j]),upper=float(upper[j]))
            for j,rho in enumerate(p.columns))
    ax.set_xlabel(r'Network randomness, $\rho$')
    ax.set_ylabel('Change in ZSM from local network')
    ax.set_xticks(settings['RHO_VALUES'])
    ax.set_xlim(-.025,1.025)
    ax.axhline(0,color='.5',lw=.8)
    ax.set_title('C  Mixing effects below the threshold',loc='left',fontweight='bold')
    ax.legend(fontsize=8,ncol=2,loc='upper left')

    # Keep the full security-group contrast available as a supplementary table.
    security_rows=[]
    for group in ['below','secure']:
        take=groups[(groups.group==group)&(np.isclose(groups.rho,0.)|np.isclose(groups.rho,1.))]
        paired=take.pivot(index=['seed','chi'],columns='rho',values='zsm')
        differences=(paired[1.]-paired[0.]).unstack('chi').sort_index(axis=1)
        mean,lower,upper=interval(differences.to_numpy())
        security_rows.extend(dict(model=model,group=group,chi=float(chi),estimate=float(mean[j]),
            lower=float(lower[j]),upper=float(upper[j])) for j,chi in enumerate(differences.columns))
    plot_evidence(axes[1,1],model,chi_lower,chi_upper,red,blue)
    for ax in axes[1]:
        ax.grid(axis='y',color='.92',lw=.6)
        ax.set_axisbelow(True)
    pd.DataFrame(c_rows).to_csv(ROOT/'Results'/f'panel_c_below_{model}.csv',index=False)
    pd.DataFrame(security_rows).to_csv(ROOT/'Results'/f'panel_d_security_{model}.csv',index=False)
    output=ROOT/'Figures'
    output.mkdir(exist_ok=True)
    for extension in ['png','pdf']:
        fig.savefig(output/f'study2_3_network_{model}.{extension}',dpi=cfg['FIGURE_DPI'],bbox_inches='tight')
    case=next(row for row in settings['MODELS'] if row['name']==model)
    caption=(f"Network mixing and downward-competition protection, model={model}. "
        'A: all agents in local and random networks, with identical annular node positions and income colors. '
        f'B: income profiles under rho=0 or 1 and chi={chi_lower:g} or {chi_upper:g}. '
        'C: within-seed ZSM changes relative to rho=0 among agents below their individual security thresholds (r<tau). '
        'D: among the same below-threshold focal agents as in C, the three encounter types partition the '
        'random-minus-local ZSM change at the weakest and strongest protection levels. Higher and lower income '
        'refer to the two participants in each encounter. Each competitive encounter contributes to the running '
        'belief from the round in which it occurs; its weight reflects its contribution to the final-window average. '
        'Mutual cooperation adds no competitive evidence, and the matched prior cancels in differences. '
        'The total equals the rho=1 endpoint in C for each protection level. '
        'Protection affects only the cost of competing against a poorer partner, using percentile-rank ratios. '
        'Higher chi retains more of the original cost. All conditions preserve individual characteristics '
        'and pair-specific opportunities; matched random encounter and decision draws are used. '
        f"N={settings['N']}, rounds={settings['ROUNDS']}, final window={settings['WINDOW']}, "
        f"seeds={len(settings['SEEDS'])}, eta={case['eta']:g}, nu={settings['NU']:g}, "
        f"sigma={settings['SIGMA']:g}, a={settings['A']:g}, b={settings['B']:g}, "
        f"kappa={settings['KAPPA']:g}, payoff CV={settings['PAYOFF_CV']:g}, information={case['information']}. "
        'Bands and error bars show pointwise 95% across-seed Monte Carlo intervals.')
    (output/f'caption_{model}.txt').write_text(caption,encoding='utf-8')
    print(f'Figure saved to {output}',flush=True)
    if cfg['SHOW_FIGURE'] and plt.get_backend().lower()!='agg':
        plt.show()
    else:
        plt.close(fig)


if __name__=='__main__':
    main()
