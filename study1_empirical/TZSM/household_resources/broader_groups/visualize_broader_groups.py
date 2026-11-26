"""Plot wider household groups, keeping income providers fixed at two."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
RESULTS=ROOT/'Results'
FIGURES=ROOT/'Figures'
BLUE,RED='#2878B5','#C83E4D'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,
                     'axes.spines.top':False,'axes.spines.right':False,
                     'pdf.fonttype':42,'ps.fonttype':42})


def main():
    FIGURES.mkdir(exist_ok=True)
    curves=pd.read_csv(RESULTS/'full_sample_curves.csv')
    curves=curves[curves.setting.eq('joint_income_demographics')]
    fig,axes=plt.subplots(2,2,figsize=(11.4,8.),sharex=True,sharey='row',layout='constrained')
    for row,outcome in enumerate(['economic','general']):
        for col,cutoff in enumerate([3,4]):
            ax=axes[row,col]
            v=curves[curves.cutoff.eq(cutoff)&curves.outcome.eq(outcome)]
            labels=('2 members','3+ members') if cutoff==3 else ('2-3 members','4+ members')
            for group,color,label in zip(['small','large'],[BLUE,RED],labels):
                g=v[v.group.eq(group)].sort_values('income_rank');keep=g.income_rank.between(1.2,9.9)
                ax.plot(g.income_rank,g.estimate,color=color,ls=':',alpha=.5)
                ax.plot(g.loc[keep,'income_rank'],g.loc[keep,'estimate'],color=color,lw=2,label=label)
                ax.fill_between(g.loc[keep,'income_rank'],g.loc[keep,'lo'],g.loc[keep,'hi'],color=color,alpha=.15,lw=0)
            name='2 vs 3+ members' if cutoff==3 else '2-3 vs 4+ members'
            ax.set_title(f'{chr(65+row*2+col)}  {name}',loc='left',fontweight='bold')
            ax.legend(frameon=False,fontsize=9)
            ax.set_xlim(1,10);ax.set_xticks([1,3,5,7,10]);ax.grid(axis='y',color='#eeeeee')
        axes[row,0].set_ylabel('Economic zero-sum belief' if outcome=='economic' else 'General ZSM')
    for ax in axes[-1]:ax.set_xlabel('Household-income rank (1-10)')
    for ext in ['png','pdf']:fig.savefig(FIGURES/('broader_household_curves.'+ext),dpi=240)
    plt.close(fig)

    current=pd.read_csv(RESULTS/'direct_comparisons.csv')
    previous=pd.read_csv(ROOT.parent/'confounder_checks'/'Results'/'direct_household_comparison.csv')
    rows=[('Exact 2 vs 4: adjusted (N=247)',None,'unweighted')]
    for cut,label in [(3,'2 vs 3+'),(4,'2-3 vs 4+')]:
        rows += [(label+': adjusted (N=392)',cut,'unweighted'),
                 (label+': overlap levels',cut,'overlap_main'),
                 (label+': overlap income moments',cut,'overlap_income_moments')]
    fig,axes=plt.subplots(1,2,figsize=(11.5,5.4),sharey=True,layout='constrained')
    yy=np.arange(len(rows))[::-1]
    for ax,outcome,title in zip(axes,['economic','general'],['Economic zero-sum belief','General ZSM']):
        for y,(label,cut,method) in zip(yy,rows):
            src=previous if cut is None else current
            sel=src.outcome.eq(outcome)&src.region.eq('lower')&src.method.eq(method)
            if cut is not None:sel &= src.cutoff.eq(cut)
            r=src.loc[sel].iloc[0]
            lo,hi=(r.lo,r.hi) if method=='unweighted' else (r.bootstrap_lo,r.bootstrap_hi)
            color='#777777' if cut is None else (BLUE if cut==3 else RED)
            ax.errorbar(r.estimate,y,xerr=np.array([[r.estimate-lo],[hi-r.estimate]]),
                        fmt='o' if method=='unweighted' else 's',ms=4.5,color=color,capsize=2)
        ax.axvline(0,color='#888888',lw=.8);ax.set_xlim(-1.3,1.3)
        ax.grid(axis='x',color='#eeeeee');ax.set_title(title,fontweight='bold')
        ax.set_yticks(yy,[r[0] for r in rows]);ax.tick_params(axis='y',length=0)
    axes[1].tick_params(labelleft=False)
    fig.supxlabel('Income 1-5 slope difference: larger minus smaller households')
    for ext in ['png','pdf']:fig.savefig(FIGURES/('broader_household_direct_checks.'+ext),dpi=240)
    plt.close(fig)
    print('Saved four wider-household figure files.')


if __name__=='__main__':main()
