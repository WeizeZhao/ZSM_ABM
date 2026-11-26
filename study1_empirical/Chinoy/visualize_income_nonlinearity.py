"""Plot all four Chinoy zero-sum measures using the primary common specification."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
COVARIANCE = 'HC3'
PANELS = [('pca4', 'Four-item zero-sum index', '#333333'),
          ('income_item', 'Income-class zero-sum belief', '#BA4646'),
          ('wvs_item', 'WVS-style wealth item', '#397CB0'),
          ('wealth_item', 'Two-statement wealth item', '#B38B1B')]


def main():
    figures = ROOT/'Figures'
    figures.mkdir(exist_ok=True)
    curves = pd.read_csv(ROOT/'Results'/'curve_predictions.csv')
    summary = pd.read_csv(ROOT/'Results'/'summary.csv')
    points = pd.read_csv(ROOT/'Results'/'adjusted_category_points.csv')
    curves = curves[curves.specification.eq('primary') & curves.covariance.eq(COVARIANCE)
                    & curves.within_support]
    summary = summary[summary.specification.eq('primary')
                      & summary.covariance.eq(COVARIANCE)].set_index('outcome')
    points = points[points.covariance.eq(COVARIANCE)]
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'ps.fonttype': 42})
    fig, axes = plt.subplots(2, 2, figsize=(9.7, 7.2), sharex=True, sharey=True)
    for i, (ax, (outcome, title, color)) in enumerate(zip(axes.flat, PANELS)):
        z = curves[curves.outcome.eq(outcome)].sort_values('income_rank')
        pp = points[points.outcome.eq(outcome)].sort_values('income_rank')
        r = summary.loc[outcome]
        ax.fill_between(z.income_rank, z.lo, z.hi, color=color, alpha=.15, linewidth=0)
        ax.plot(z.income_rank, z.estimate, color=color, lw=2, label='Restricted cubic spline')
        ax.errorbar(pp.income_rank, pp.estimate,
                    yerr=np.vstack([pp.estimate-pp.lo, pp.hi-pp.estimate]),
                    fmt='o', color='black', ms=3.8, capsize=2, elinewidth=.9,
                    label='Adjusted income-category means', alpha=.8)
        ax.set_title(f'{chr(65+i)}  {title}\nN = {int(r.n):,}', loc='left', fontsize=10.5)
        ax.set(xlim=(1, 10), xticks=[1, 3, 5, 7, 10], ylim=(-.34, .28))
        ax.grid(axis='y', alpha=.15)
        ax.text(.035, .035, f'Nonlinear p = {r.nonlinearity_p:.4f}\n'
                f'Upper - lower slope p = {r.upper_minus_lower_p:.4f}',
                transform=ax.transAxes, fontsize=8.5, va='bottom')
    for ax in axes[:, 0]:
        ax.set_ylabel('Adjusted zero-sum belief (SD)')
    for ax in axes[-1]:
        ax.set_xlabel('Income rank (1-10)')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=2, frameon=False,
               bbox_to_anchor=(.53, .005), fontsize=9)
    fig.tight_layout(rect=(0, .045, 1, 1), h_pad=2.0, w_pad=1.6)
    fig.savefig(figures/'chinoy_income_nonlinearity.png', dpi=240, bbox_inches='tight')
    fig.savefig(figures/'chinoy_income_nonlinearity.pdf', bbox_inches='tight')
    plt.close(fig)
    print('Saved Chinoy income-nonlinearity figure.')


if __name__ == '__main__':
    main()
