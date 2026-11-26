"""Visualize household-size and income-provider moderation on both ZSM scales."""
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


def draw(ax,frame,color,label):
    frame=frame.sort_values('income_rank')
    # Tiny endpoint segments extend beyond the income support in this sample.
    keep=frame.income_rank.between(1.20,9.90)
    ax.plot(frame.income_rank,frame.estimate,color=color,ls=':',lw=1,alpha=.6)
    ax.plot(frame.loc[keep,'income_rank'],frame.loc[keep,'estimate'],color=color,lw=2,label=label)
    ax.fill_between(frame.loc[keep,'income_rank'],frame.loc[keep,'lo'],
                    frame.loc[keep,'hi'],color=color,alpha=.15,lw=0)
    ax.set_xlim(1,10);ax.set_xticks([1,3,5,7,10]);ax.grid(axis='y',color='#eeeeee')


def main():
    FIGURES.mkdir(exist_ok=True)
    curves=pd.read_csv(RESULTS/'household_curves.csv')
    curves=curves[curves['sample'].eq('s1a')]
    fig,axes=plt.subplots(2,2,figsize=(11.3,8.),sharex=True,sharey='row')
    for row,outcome in enumerate(['economic','general']):
        for col in range(2):
            ax=axes[row,col]
            if col==0:
                v=curves[curves.outcome.eq(outcome)&curves.model.eq('earners_given_size')&curves.H.eq(3)]
                for E,color in [(1,RED),(2,BLUE)]:draw(ax,v[v.E.eq(E)],color,f'{E} income provider'+('s' if E==2 else ''))
                title='Income providers, holding household size at 3'
            else:
                v=curves[curves.outcome.eq(outcome)&curves.model.eq('size_given_earners')&curves.E.eq(2)]
                for H,color in [(2,BLUE),(4,RED)]:draw(ax,v[v.H.eq(H)],color,f'{H} household members')
                title='Household size, holding income providers at 2'
            ax.set_title(f'{chr(65+row*2+col)}  {title}',fontsize=10,loc='left',fontweight='bold')
            ax.legend(frameon=False,fontsize=9,loc='best')
        axes[row,0].set_ylabel('Three-item economic ZSM' if outcome=='economic' else 'General ZSM')
    for ax in axes[-1]:ax.set_xlabel('Household-income rank (1-10)')
    fig.subplots_adjust(left=.075,right=.985,bottom=.085,top=.95,wspace=.14,hspace=.25)
    for ext in ['png','pdf']:fig.savefig(FIGURES/('household_mutual_adjustment.'+ext),dpi=240)
    plt.close(fig)

    fig,axes=plt.subplots(2,2,figsize=(11.3,8.),sharex=True,sharey='row')
    for row,outcome in enumerate(['economic','general']):
        for col,E in enumerate([1,2]):
            ax=axes[row,col]
            v=curves[curves.outcome.eq(outcome)&curves.model.eq('three_way')&curves.E.eq(E)]
            for H,color in [(2,BLUE),(4,RED)]:draw(ax,v[v.H.eq(H)],color,f'{H} household members')
            ax.set_title(f'{chr(65+row*2+col)}  {E} income provider'+('s' if E==2 else ''),
                         fontsize=11,loc='left',fontweight='bold')
            ax.legend(frameon=False,fontsize=9,loc='best')
        axes[row,0].set_ylabel('Three-item economic ZSM' if outcome=='economic' else 'General ZSM')
    for ax in axes[-1]:ax.set_xlabel('Household-income rank (1-10)')
    fig.subplots_adjust(left=.075,right=.985,bottom=.085,top=.95,wspace=.14,hspace=.25)
    for ext in ['png','pdf']:fig.savefig(FIGURES/('household_joint_moderation.'+ext),dpi=240)
    plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(11.3,8.),sharex=True,sharey='row')
    diagnostics=[('earners_categories_threeway','Income providers coded as 1, 2, 3+'),
                 ('equivalence_threeway','Household size on a square-root scale')]
    for row,outcome in enumerate(['economic','general']):
        for col,(model,title) in enumerate(diagnostics):
            ax=axes[row,col]
            v=curves[curves.outcome.eq(outcome)&curves.model.eq(model)&curves.E.eq(2)]
            for H,color in [(2,BLUE),(4,RED)]:draw(ax,v[v.H.eq(H)],color,f'{H} household members')
            ax.set_title(f'{chr(65+row*2+col)}  {title}',fontsize=10,loc='left',fontweight='bold')
            ax.legend(frameon=False,fontsize=9,loc='best')
        axes[row,0].set_ylabel('Three-item economic ZSM' if outcome=='economic' else 'General ZSM')
    for ax in axes[-1]:ax.set_xlabel('Household-income rank (1-10)')
    fig.subplots_adjust(left=.075,right=.985,bottom=.085,top=.95,wspace=.14,hspace=.25)
    for ext in ['png','pdf']:fig.savefig(FIGURES/('household_functional_form_checks.'+ext),dpi=240)
    plt.close(fig)
    print('Saved six household-resource figure files.')


if __name__=='__main__':
    main()
