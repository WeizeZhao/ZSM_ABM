"""Plot the saved TZSM exploratory results. Run after analyze.py in Spyder."""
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
RED='#C44E52'
BLUE='#3978B5'
GOLD='#D3A035'
BLACK='#333333'

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,
                     'axes.spines.top':False,'axes.spines.right':False,
                     'pdf.fonttype':42,'ps.fonttype':42,'axes.labelsize':10,
                     'axes.titlesize':11,'legend.fontsize':9})

def save(fig,name):
    fig.savefig(FIGURES/(name+'.png'),dpi=300,bbox_inches='tight',facecolor='white')
    fig.savefig(FIGURES/(name+'.pdf'),bbox_inches='tight',facecolor='white')
    plt.close(fig)

def label(ax,letter):
    ax.text(-.13,1.06,letter,transform=ax.transAxes,fontweight='bold',fontsize=14)

def drawcurve(ax,d,color,label_text,linestyle='-'):
    d=d[d.within_support.eq(True)].sort_values('income_rank')
    ax.plot(d.income_rank,d.estimate,color=color,lw=2,label=label_text,ls=linestyle)
    ax.fill_between(d.income_rank,d.lo,d.hi,color=color,alpha=.13,lw=0)
    ax.set(xlim=(1,10),xticks=[1,3,5,7,9,10],xlabel='Income position (within-sample rank)')
    ax.grid(axis='y',alpha=.15)

def economic_curves(p,t):
    fig,axs=plt.subplots(1,3,figsize=(12.0,3.7),sharey=True,layout='constrained')
    titles={'s1a':'U.S. MTurk sample','s13':'U.S. weighted sample','s7':'Italian sample'}
    for ax,s,letter in zip(axs,['s1a','s13','s7'],'ABC'):
        for out,c,tx in [('economic',RED,'Economic ZSM (three items)'),('general',BLUE,'General ZSM')]:
            d=p[p['sample'].eq(s)&p.outcome.eq(out)&p.specification.eq('primary')]
            drawcurve(ax,d,c,tx)
        rows=t[t['sample'].eq(s)&t.outcome.eq('economic')&t.specification.eq('primary')]
        non=rows.loc[rows.term.eq('nonlinearity')].iloc[0]
        ax.set_title(titles[s]+f"\nAnalytic N = {int(non['n']):,}")
        ax.text(.04,.04,f"Economic ZSM nonlinearity: p = {non.p:.3f}",transform=ax.transAxes,fontsize=8)
        label(ax,letter)
    axs[0].set_ylabel('Predicted ZSM (1-7)')
    axs[0].set_ylim(1,6.3)
    handles,labels=axs[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncol=2,frameon=False)
    save(fig,'economic_income_curves')

def competition_curves(p):
    fig,axs=plt.subplots(2,2,figsize=(9.6,7),sharex=True,sharey=True,layout='constrained')
    specs=[('comp_anx_mean','Anxiety-driven competition avoidance'),
           ('comp_hyper_mean','Hypercompetitive orientation'),
           ('comp_dev_mean','Self-development competition'),
           ('comp_lack_mean','Lack of interest in competition')]
    for ax,(spec,title),letter in zip(axs.flat,specs,'ABCD'):
        d=p[p['sample'].eq('s13')&p.specification.eq('moderator_'+spec)]
        for sd,color in [(-1,BLUE),(1,RED)]:
            drawcurve(ax,d[d.moderator_sd.eq(sd)],color,('Lower (-1 SD)' if sd==-1 else 'Higher (+1 SD)'))
        ax.set_title(title);label(ax,letter)
        ax.set_ylim(2,6.5)
    for ax in axs[:,0]:ax.set_ylabel('Economic ZSM (three items)')
    for ax in axs[0]:ax.set_xlabel('')
    handles,labels=axs[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncol=2,frameon=False)
    save(fig,'competition_orientation_moderation')

def context_forest(t):
    entries=[('s1a','household','Household size'),('s1a','wage.earners','Number of earners'),
             ('s2','Socioeconomic Status','Subjective status'),('s6','p_abundant','World abundance'),
             ('s10','SWL','Life satisfaction'),('s13','comp_anx_mean','Anxiety-driven avoidance'),
             ('s13','comp_hyper_mean','Hypercompetitive orientation'),('s13','comp_dev_mean','Self-development competition'),
             ('s13','comp_lack_mean','Low interest in competition')]
    fig,axs=plt.subplots(1,3,figsize=(10.1,5.8),sharey=True)
    bounds=[]
    for s,spec,_ in entries:
        rows=t[t['sample'].eq(s)&t.specification.eq('moderator_'+spec)&
               t.term.isin([r+'_plus_minus_sd' for r in ['full','lower','upper']])]
        bounds.extend(rows[['lo','hi']].to_numpy().ravel())
    limit=np.ceil(max(abs(np.asarray(bounds)))*10)/10+.05
    for ax,region,title in zip(axs,['full','lower','upper'],['Income positions 1-10','Income positions 1-5','Income positions 6-10']):
        for i,(s,spec,txt) in enumerate(entries):
            q=t[t['sample'].eq(s)&t.specification.eq('moderator_'+spec)&t.term.eq(region+'_plus_minus_sd')].iloc[0]
            color=RED if q.outcome=='economic' else BLUE
            ax.errorbar(q.estimate,i,xerr=[[q.estimate-q.lo],[q.hi-q.estimate]],fmt='o',color=color,
                        markerfacecolor=color if q.q_family<.05 else 'white',capsize=2,ms=5,lw=1.1)
        ax.axvline(0,color='gray',lw=.8,ls='--')
        ax.set(title=title,xlim=(-limit,limit),xticks=[-.6,-.3,0,.3,.6])
        ax.grid(axis='x',alpha=.12)
    axs[0].set_yticks(range(len(entries)),[a[2] for a in entries]);axs[0].invert_yaxis()
    fig.tight_layout(rect=(0,.18,1,1))
    fig.text(.64,.105,'Difference in income gradient: moderator +1 SD minus -1 SD',ha='center',fontsize=9)
    fig.legend(handles=[Line2D([],[],marker='o',color=RED,lw=0,label='Economic ZSM'),
                        Line2D([],[],marker='o',color=BLUE,lw=0,label='General ZSM'),
                        Line2D([],[],marker='o',color=BLACK,lw=0,label='Filled: FDR q < .05')],
               loc='lower center',bbox_to_anchor=(.64,.015),ncol=3,frameon=False)
    save(fig,'context_moderator_summary')

def longitudinal(t):
    d=pd.read_csv(RESULTS/'longitudinal_group_means.csv')
    fig,axs=plt.subplots(2,2,figsize=(9.5,6.9),layout='constrained')
    groups=[(-1,RED,'Income decreased'),(0,BLACK,'Income unchanged'),(1,BLUE,'Income increased')]
    for ax,s,title,letter in zip(axs[0],['s1b','s2'],['U.S. panel A: about 10 months','U.S. panel B: July 2019-March 2020'],'AB'):
        for group,c,txt in groups:
            z=d[d['sample'].eq(s)&d.group.eq(group)].sort_values('time')
            offset={-1:-.025,0:0,1:.025}[group]
            ax.errorbar(z.time+offset,z.mean_zsm,yerr=1.96*z.se,fmt='o-',color=c,capsize=3,lw=1.7,
                        label=txt+f" (N={int(z.n.iloc[0])})")
        ax.set(xlim=(.8,2.2),xticks=[1,2],xticklabels=['Baseline','Follow-up'],
               ylim=(2.05,3.5),ylabel='General ZSM (unadjusted mean)',title=title)
        label(ax,letter)
    ax=axs[1,0]
    rows=[('s1b','income_change_unweighted','Sample A'),('s1b','income_change_attrition_ipw','Sample A: attrition weighted'),
          ('s2','income_change_unweighted','Sample B')]
    for i,(s,spec,txt) in enumerate(rows):
        q=t[t['sample'].eq(s)&t.specification.eq(spec)&t.term.eq('income_change')].iloc[0]
        ax.errorbar(q.estimate,i,xerr=[[q.estimate-q.lo],[q.hi-q.estimate]],fmt='o',color=BLUE,capsize=3)
    ax.set_yticks(range(len(rows)),[a[2] for a in rows],fontsize=8);ax.invert_yaxis()
    ax.axvline(0,color='gray',ls='--',lw=.8)
    ax.set(xlabel='Follow-up ZSM per +1 income category',title='Income change, controlling baseline ZSM',xlim=(-.18,.10));label(ax,'C')
    ax=axs[1,1]
    for i,s in enumerate(['s1b','s2']):
        for off,term,c,txt in [(-.13,'downward_history',RED,'Decreased vs. unchanged'),(.13,'upward_history',BLUE,'Increased vs. unchanged')]:
            q=t[t['sample'].eq(s)&t.specification.eq('history_current_income_baseline_zsm_unweighted')&t.term.eq(term)].iloc[0]
            ax.errorbar(q.estimate,i+off,xerr=[[q.estimate-q.lo],[q.hi-q.estimate]],fmt='o',color=c,capsize=3,label=txt if i==0 else None)
    ax.set_yticks([0,1],['Sample A','Sample B']);ax.invert_yaxis();ax.axvline(0,color='gray',ls='--',lw=.8)
    ax.set(xlim=(-.55,.7),xlabel='Adjusted follow-up ZSM difference',title='Income history, controlling current income')
    label(ax,'D')
    fig.legend(handles=[Line2D([],[],color=c,marker='o',label=txt) for _,c,txt in groups],
               loc='outside lower center',ncol=3,frameon=False)
    save(fig,'longitudinal_income_zsm')

def main():
    FIGURES.mkdir(parents=True,exist_ok=True)
    p=pd.read_csv(RESULTS/'curve_predictions.csv');t=pd.read_csv(RESULTS/'tests.csv')
    economic_curves(p,t)
    competition_curves(p)
    context_forest(t)
    longitudinal(t)
    print('Figures saved to',FIGURES)

if __name__=='__main__':main()
