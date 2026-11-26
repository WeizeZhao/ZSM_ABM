"""Plot the complete TZSM moderator scan and selected economic-ZSM curves."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'Results'
FIGURES = ROOT / 'Figures'
BLUE, RED = '#2878B5', '#C83E4D'
plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':10,
                     'axes.spines.top':False, 'axes.spines.right':False,
                     'pdf.fonttype':42, 'ps.fonttype':42})


def main():
    FIGURES.mkdir(exist_ok=True)
    tests = pd.read_csv(RESULTS / 'moderator_scan_tests.csv')
    summary = pd.read_csv(RESULTS / 'moderator_scan_summary.csv')
    curves = pd.read_csv(RESULTS / 'moderator_scan_curves.csv')
    choices = [('s13', 'C', 'Conscientiousness'),
               ('s13', 'N', 'Neuroticism / negative emotionality'),
               ('s1a', 'sdo_mean', 'Social dominance orientation'),
               ('s13', 'comp_hyper_mean', 'Win-at-all-costs competitiveness')]
    fig, axes = plt.subplots(2, 2, figsize=(11., 8.1), sharex=True, sharey=True)
    for panel, (ax, (sample, col, title)) in enumerate(zip(axes.flat, choices)):
        d = curves[(curves['sample']==sample) & (curves.moderator==col) &
                   (curves.outcome=='economic') & (curves.family=='scan')]
        for level, color, label in [('low',BLUE,'Moderator -1 SD'), ('high',RED,'Moderator +1 SD')]:
            v = d[d.level==level].sort_values('income_rank')
            valid = v.within_support
            ax.plot(v.income_rank, v.estimate, color=color, alpha=.4, ls=':')
            ax.plot(v.loc[valid,'income_rank'],v.loc[valid,'estimate'],color=color,lw=2,label=label)
            ax.fill_between(v.loc[valid,'income_rank'],v.loc[valid,'lo'],v.loc[valid,'hi'],color=color,alpha=.16,lw=0)
        r = summary[(summary['sample']==sample)&(summary.moderator==col)].iloc[0]
        ax.set_title(f'{chr(65+panel)}  {title}',loc='left',fontweight='bold',fontsize=11)
        ax.text(.04,.04,f'N = {int(r.n):,}; joint interaction q = {r.q_joint_family:.4g}',
                transform=ax.transAxes,fontsize=9)
        ax.set_xticks([1,3,5,7,10]); ax.set_xlim(1,10); ax.set_ylim(1.5,6.)
        ax.grid(axis='y',color='#eeeeee')
    for ax in axes[-1]:ax.set_xlabel('Within-sample household-income rank (1-10)')
    for ax in axes[:,0]:ax.set_ylabel('Predicted three-item economic zero-sum belief')
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.5,.012))
    fig.subplots_adjust(left=.08,right=.985,top=.95,bottom=.12,hspace=.27,wspace=.18)
    for ext in ['png','pdf']:fig.savefig(FIGURES/('other_moderator_income_curves.'+ext),dpi=250)
    plt.close(fig)

    # Complete primary scan: a shared symmetric scale across three regions.
    order = summary[['sample','outcome','moderator','label','group']].copy()
    primary = tests[tests.family.eq('scan')].copy()
    n=len(order); y=np.arange(n)[::-1]
    fig, axes = plt.subplots(1,3,figsize=(12.6,13.8),sharey=True)
    contrasts=primary[primary.term.isin([r+'_difference' for r in ['full','lower','upper']])]
    limit=np.ceil(max(abs(contrasts.lo.min()),abs(contrasts.hi.max()))*10)/10
    for ax, region, title in zip(axes,['full','lower','upper'],['Income 1-10','Income 1-5','Income 6-10']):
        ax.axvline(0,color='#999999',lw=.8)
        for j, row in enumerate(order.itertuples()):
            r=primary[(primary['sample']==row.sample)&(primary.outcome==row.outcome)&
                      (primary.moderator==row.moderator)&primary.term.eq(region+'_difference')].iloc[0]
            color=RED if row.outcome=='economic' else BLUE
            filled=r.q_gradient_family<.05
            ax.errorbar(r.estimate,y[j],xerr=np.array([[r.estimate-r.lo],[r.hi-r.estimate]]),
                        fmt='o',ms=4.7,color=color,mfc=color if filled else 'white',mec=color,
                        elinewidth=1.0,capsize=2)
        ax.set_xlim(-limit,limit);ax.set_title(title,fontweight='bold')
        ax.grid(axis='x',color='#eeeeee')
        ax.tick_params(axis='y',length=0)
    labels=[f'{r.label} [{r.sample}]' for r in order.itertuples()]
    axes[0].set_yticks(y,labels,fontsize=9)
    for ax in axes[1:]:ax.tick_params(labelleft=False)
    handles=[Line2D([],[],color=RED,marker='o',label='Economic zero-sum belief'),
             Line2D([],[],color=BLUE,marker='o',label='General ZSM'),
             Line2D([],[],color='black',marker='o',ls='',label='Filled: gradient q < .05 (93 comparisons)'),
             Line2D([],[],color='black',mfc='white',marker='o',ls='',label='Open: gradient q >= .05')]
    fig.legend(handles=handles,loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.53,.012),fontsize=9)
    fig.supxlabel('Difference in income-ZSM slope (+1 SD minus -1 SD; unemployment: 1 minus 0)',
                  fontsize=10,y=.071)
    fig.subplots_adjust(left=.31,right=.985,top=.97,bottom=.11,wspace=.15)
    for ext in ['png','pdf']:fig.savefig(FIGURES/('all_context_moderators.'+ext),dpi=220)
    plt.close(fig)
    print('Saved four moderator-scan figure files.')


if __name__=='__main__':
    main()
