"""Plot demographic and family-background checks of the household contrast."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT=Path(__file__).resolve().parent
RESULTS=ROOT/'Results'
FIGURES=ROOT/'Figures'
RED,BLUE='#C83E4D','#2878B5'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,
                     'axes.spines.top':False,'axes.spines.right':False,
                     'pdf.fonttype':42,'ps.fonttype':42})


def mark(ax,row,y,color):
    ax.errorbar(row.estimate,y,xerr=np.array([[row.estimate-row.lo],[row.hi-row.estimate]]),
                fmt='o',color=color,ms=4.5,capsize=2,elinewidth=1.2)


def main():
    FIGURES.mkdir(exist_ok=True)
    tests=pd.read_csv(RESULTS/'confounder_tests.csv')
    direct=pd.read_csv(RESULTS/'direct_household_comparison.csv')
    specs=['baseline','age_spline','age_income','education_income','sex_income',
           'joint_income_demographics','cognitive_main','cognitive_income']
    labels=['Original controls','Flexible age function','Income x age',
            'Income x education','Income x sex','Joint demographic interactions',
            '+ cognitive main effects','+ cognitive income interactions']
    fig,axes=plt.subplots(2,2,figsize=(13,9.7),layout='constrained')
    for ax,outcome,model,title,color in [
        (axes[0,0],'economic','earners_categories_threeway','A  Economic ZSM: provider categories',RED),
        (axes[0,1],'general','three_way','B  General ZSM: provider count',BLUE)]:
        dd=tests[tests['sample'].eq('full')&tests.outcome.eq(outcome)&tests.model.eq(model)&tests.term.eq('lower_difference')]
        yy=np.arange(len(specs))[::-1]
        for y,spec in zip(yy,specs):mark(ax,dd[dd.setting.eq(spec)].iloc[0],y,color)
        ax.set_yticks(yy,labels);ax.set_title(title,loc='left',fontweight='bold',fontsize=10)
    ax=axes[1,0]
    dd=tests[tests['sample'].eq('parent_complete')&tests.outcome.eq('economic')&
             tests.model.eq('earners_categories_threeway')&tests.term.eq('lower_difference')]
    for y,setting in zip([2,1,0],['none','main','income']):
        mark(ax,dd[dd.parent_setting.eq(setting)].iloc[0],y,RED)
    ax.set_yticks([2,1,0],['Same subsample, original controls','+ parental education','+ income x parental education'])
    ax.set_ylim(-.6,2.6);ax.set_title('C  Parental education (same N = 347)',loc='left',fontweight='bold',fontsize=10)
    ax=axes[1,1]
    methods=['unweighted','overlap_main','overlap_income_moments']
    for y,method in zip([2,1,0],methods):
        for outcome,offset,color in [('economic',.10,RED),('general',-.10,BLUE)]:
            row=direct[direct.method.eq(method)&direct.outcome.eq(outcome)&direct.region.eq('lower')].iloc[0].copy()
            if method!='unweighted':row.lo=row.bootstrap_lo;row.hi=row.bootstrap_hi
            mark(ax,row,y+offset,color)
    ax.set_yticks([2,1,0],['Direct comparison, original controls','Overlap: demographic/income levels',
                          'Overlap: income-demographic moments'])
    ax.set_ylim(-.6,2.6);ax.set_title('D  Direct household comparison (N = 247)',loc='left',fontweight='bold',fontsize=10)
    ax.legend(handles=[Line2D([],[],color=RED,marker='o',label='Economic ZSM'),
                       Line2D([],[],color=BLUE,marker='o',label='General ZSM')],
              loc='upper right',ncol=2,frameon=False,fontsize=8)
    for ax in axes.flat:
        ax.axvline(0,color='#888888',lw=.8);ax.set_xlim(-1.6,1.6)
        ax.grid(axis='x',color='#eeeeee');ax.tick_params(axis='y',length=0)
    fig.supxlabel('Income 1-5 slope difference: four minus two household members',fontsize=10)
    for ext in ['png','pdf']:fig.savefig(FIGURES/('household_confounder_checks.'+ext),dpi=240)
    plt.close(fig)
    print('Saved demographic-confounder comparison figure.')


if __name__=='__main__':main()
