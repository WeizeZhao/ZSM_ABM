"""Plot the three weighted economic-ZSM income curves with pointwise intervals."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
ITEMS = ['zsb_econ_1', 'zsb_econ_2', 'zsb_econ_3']
COLORS = ['#BD3E3E', '#2E6FA3', '#B58C20']


def main():
    figures = ROOT / 'Figures'
    figures.mkdir(exist_ok=True)
    curves = pd.read_csv(ROOT / 'Results' / 'curve_predictions.csv')
    summary = pd.read_csv(ROOT / 'Results' / 'item_summary.csv')
    curves = curves[curves.setting.eq('weighted')]
    summary = summary[summary.setting.eq('weighted')].set_index('outcome')
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'ps.fonttype': 42})
    fig, axes = plt.subplots(1, 3, figsize=(11.7, 3.8), sharex=True, sharey=True)
    for k, (ax, item, color) in enumerate(zip(axes, ITEMS, COLORS)):
        z = curves[curves.outcome.eq(item)].sort_values('income_rank')
        r = summary.loc[item]
        ax.fill_between(z.income_rank, z.lo, z.hi, color=color, alpha=.16, linewidth=0)
        ax.plot(z.income_rank, z.estimate, color=color, lw=2)
        ax.set(title=f'{chr(65+k)}  Economic item {k+1}', xlabel='Income rank',
               xlim=(1, 10), xticks=[1, 3, 5, 7, 10])
        ax.text(.04, .04,
                'Nonlinear p = ' + f'{r.nonlinearity_p:.3f}'
                + ' (BH q = ' + f'{r.nonlinearity_q_bh_three:.3f})\n'
                + 'Upper - lower slope p = ' + f'{r.upper_minus_lower_p:.3f}',
                transform=ax.transAxes, fontsize=8.3, va='bottom')
        ax.grid(axis='y', alpha=.15)
    axes[0].set_ylabel('Adjusted economic ZSM (1-7)')
    all_curves = curves[curves.outcome.isin(ITEMS)]
    bottom, top = all_curves.lo.min(), all_curves.hi.max()
    padding = (top - bottom) * .28
    axes[0].set_ylim(bottom - padding, top + .05)
    fig.tight_layout(w_pad=1.4)
    fig.savefig(figures / 'economic_item_income_curves.png', dpi=220, bbox_inches='tight')
    fig.savefig(figures / 'economic_item_income_curves.pdf', bbox_inches='tight')
    plt.close(fig)
    print('Saved economic_item_income_curves.png and .pdf')


if __name__ == '__main__':
    main()
