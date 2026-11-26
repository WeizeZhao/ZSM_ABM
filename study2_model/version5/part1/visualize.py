"""Utility and income-ZSM curves under two one-parameter scans."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import sys
import matplotlib
if 'IPython' not in sys.modules:
    matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.special import expit

ROOT=Path(__file__).resolve().parent
# The endpoints match the low/high colors in the Study 1 moderator figures.
PARAMETER_COLORS=LinearSegmentedColormap.from_list(
    'parameter_levels',['#CA4C4C','#D88882','#686D76','#79AED1','#2878B5'],N=257)


def main():
    cfg=json.loads((ROOT/'Results/settings.json').read_text())
    data=pd.read_csv(ROOT/'Results/income_profiles.csv')
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'font.size':10,'pdf.fonttype':42})
    fig,axes=plt.subplots(2,2,figsize=(10,7.8),layout='constrained',sharey='row')
    x=np.linspace(0,3,501)
    for col,(name,fixed,symbol) in enumerate([('nu','eta','ν'),('eta','nu','η')]):
        values=cfg[name.upper()+'_VALUES']
        fixed_value=cfg[fixed.upper()]
        for v,color in zip(values,PARAMETER_COLORS(np.linspace(0,1,len(values)))):
            eta=v if name=='eta' else fixed_value
            nu=v if name=='nu' else fixed_value
            tau=nu**(1-cfg['ELASTICITY'])  # Median needs, baseline resources of one.
            u=np.where(x>0,expit(eta*np.log(np.maximum(x,1e-300)/tau)),0.)
            axes[0,col].plot(x,u,color=color,lw=2,label=f'{symbol} = {v:g}')
            sub=data[np.isclose(data.eta,eta)&np.isclose(data.nu,nu)].sort_values('income')
            axes[1,col].plot(sub.income,sub['mean'],marker='o',ms=4,lw=2,color=color)
            axes[1,col].fill_between(sub.income,sub.lower,sub.upper,color=color,alpha=.13,lw=0)
        fixed_symbol = 'η' if fixed=='eta' else 'ν'
        axes[0,col].legend(title=f'{fixed_symbol} fixed at {fixed_value:g}',frameon=False,ncol=2,
                           fontsize=8,title_fontsize=9)
        axes[0,col].set_xlabel('Resources available to the individual')
        axes[1,col].set_xlabel('WVS income category')
        axes[1,col].set_xticks(range(1,11))
    for ax,title in zip(axes.flat,['A  Resource demand','B  Threshold sensitivity',
                                    'C  Demand and income–ZSM profiles','D  Sensitivity and income–ZSM profiles']):
        ax.set_title(title,loc='left',fontsize=12,fontweight='bold')
        ax.grid(axis='y',color='.92')
        ax.set_axisbelow(True)
    axes[0,0].set_ylabel('Subjective utility')
    axes[1,0].set_ylabel('Mean ZSM')
    axes[0,0].set_ylim(-.025,1.025)
    axes[1,0].set_ylim(bottom=-.025)
    for ext in ['png','pdf']:
        fig.savefig(ROOT/f'Figures/study2_1_parameter_checks.{ext}',dpi=cfg['FIGURE_DPI'],bbox_inches='tight')
    if 'IPython' in sys.modules:
        plt.show()
    else:
        plt.close(fig)


if __name__=='__main__':
    main()
