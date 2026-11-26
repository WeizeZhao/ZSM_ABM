"""Plot the complete Wave 5 robustness comparison."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

HERE=Path(__file__).resolve().parent
DPI=280
METHODS=[
    ('REML baseline','REML','#252525','o'),
    ('Weighted Huber H2/t','Huber H2/t','#367BB0','s'),
    ('Weighted Huber country-bootstrap','Huber bootstrap','#367BB0','D'),
    ('Equal-country OLS HC3','OLS HC3','#7A7A7A','o'),
    ('REML without high leverage','Exclude high leverage','#CF8E2B','^'),
]


def main():
    data=pd.read_csv(HERE/'Results/method_comparison.csv')
    shown=data.loc[data.method.isin([m[0] for m in METHODS])]
    limit=1.1*float(np.max(np.abs(shown[['lo','hi']].to_numpy())))
    fig,axes=plt.subplots(2,3,figsize=(13.8,6.6),sharex=True,sharey=True)
    for row,variable in enumerate(['gini_disp','abs_red']):
        for col,band in enumerate(['Income 1-10','Income 1-5','Income 6-10']):
            ax=axes[row,col]
            q=data.loc[data.variable.eq(variable)&data.band.eq(band)].set_index('method')
            ax.axvline(0,color='#9A9A9A',linestyle='--',lw=.9)
            for j,(method,label,color,marker) in enumerate(METHODS):
                item=q.loc[method]
                y=len(METHODS)-1-j
                ax.errorbar(item.estimate,y,
                            xerr=np.array([[item.estimate-item.lo],[item.hi-item.estimate]]),
                            fmt=marker,color=color,capsize=3,markersize=5,lw=1.5)
            ax.set_yticks(range(len(METHODS)),[m[1] for m in METHODS[::-1]])
            ax.set_ylim(-.6,len(METHODS)-.4)
            ax.set_xlim(-limit,limit)
            ax.xaxis.set_major_locator(MaxNLocator(5))
            title='Gini' if row==0 else 'Redistribution'
            ax.set_title(f"{'ABCDEF'[row*3+col]}  {title}: {band}",loc='left',weight='bold')
            ax.set_xlabel('Change in income gradient per 5 Gini points')
            ax.spines[['top','right','left']].set_visible(False)
            ax.tick_params(axis='y',length=0)
            ax.grid(axis='x',color='#E9EDF1',lw=.7)
    fig.tight_layout(h_pad=2.6,w_pad=1.3)
    out=HERE/'Figures';out.mkdir(exist_ok=True)
    for extension in ['png','pdf']:
        fig.savefig(out/f'wave5_robustness_comparison.{extension}',dpi=DPI,
                    bbox_inches='tight',facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    main()
