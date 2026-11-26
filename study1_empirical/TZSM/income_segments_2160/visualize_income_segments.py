"""Show weighted income curves and direct slope-difference uncertainty."""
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
                     'axes.spines.right':False,'axes.spines.top':False,
                     'pdf.fonttype':42,'ps.fonttype':42})


def main():
    FIGURES.mkdir(exist_ok=True)
    curves=pd.read_csv(RESULTS/'curve_predictions.csv')
    summary=pd.read_csv(RESULTS/'summary.csv')
    fig,axes=plt.subplots(2,2,figsize=(10.6,7.8),layout='constrained')
    for col,(outcome,title,color) in enumerate([('economic','Economic zero-sum belief',RED),('general','General ZSM',BLUE)]):
        ax=axes[0,col]
        d=curves[curves.outcome.eq(outcome)&curves.model.eq('rcs')&curves.setting.eq('weighted')]
        ax.plot(d.income_rank,d.estimate,color=color,lw=2)
        ax.fill_between(d.income_rank,d.lo,d.hi,color=color,alpha=.17,lw=0)
        ax.axvline(5.5,color='#999999',ls=':',lw=1)
        ax.set_xticks([1,3,5,7,10]);ax.set_xlim(1,10)
        ax.set_title(f'{chr(65+col)}  {title}',loc='left',fontweight='bold')
        ax.set_xlabel('Weighted within-sample income rank (1-10)');ax.set_ylabel('Predicted scale score')
        ax.grid(axis='y',color='#eeeeee')
        ax=axes[1,col]
        models=['rcs','continuous_segmented','separate_intercepts']
        labels=['RCS (four knots)','Continuous two-piece line','Two pieces, separate intercepts']
        for y,model in zip([2,1,0],models):
            r=summary[summary.outcome.eq(outcome)&summary.model.eq(model)&summary.setting.eq('weighted')].iloc[0]
            ax.errorbar(r.estimate,y,xerr=np.array([[r.estimate-r.lo],[r.hi-r.estimate]]),
                        fmt='o',ms=5,color=color,capsize=3)
        ax.axvline(0,color='#888888',lw=1);ax.set_yticks([2,1,0],labels,fontsize=9)
        ax.set_xlim(-.26,.16);ax.set_ylim(-.6,2.6)
        ax.set_title(f'{chr(67+col)}  Direct slope comparison',loc='left',fontweight='bold')
        ax.set_xlabel('Upper-income minus lower-income slope')
        ax.grid(axis='x',color='#eeeeee')
    for ext in ['png','pdf']:fig.savefig(FIGURES/('income_segment_comparison.'+ext),dpi=240)
    plt.close(fig)
    print('Saved income-segment comparison PNG/PDF.')


if __name__=='__main__':main()
