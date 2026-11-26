"""Plot children-count moderation, parenthood margins and all robustness checks."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
BLUE, RED, GOLD, BLACK = '#377DB3', '#C34B4B', '#B38C1D', '#333333'
COLORS = [BLACK, BLUE, GOLD, RED]


def save(fig, filename):
    folder = ROOT/'Figures'
    folder.mkdir(exist_ok=True)
    fig.savefig(folder/(filename+'.png'), dpi=240, bbox_inches='tight')
    fig.savefig(folder/(filename+'.pdf'), bbox_inches='tight')
    plt.close(fig)


def draw_curve(ax, data, counts, grouped=False):
    for count in counts:
        g = data[data.children.eq(count)].sort_values('income_rank')
        label = f'{int(count)} children'
        if count == 1:
            label = '1 child'
        if grouped and count == 3:
            label = '3+ children'
        ax.plot(g.income_rank, g.estimate, color=COLORS[int(count)], lw=1.9, label=label)
        ax.fill_between(g.income_rank, g.lo, g.hi, color=COLORS[int(count)], alpha=.10, lw=0)
    ax.set(xlim=(1, 10), xticks=[1, 3, 5, 7, 10], xlabel='Income rank (1-10)',
           ylabel='Adjusted wealth ZSM (SD)')
    ax.legend(frameon=False, fontsize=8, ncol=2)
    ax.grid(axis='y', alpha=.15)


def main():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'ps.fonttype': 42})
    t = pd.read_csv(ROOT/'Results'/'children_tests.csv')
    t = t[t.covariance.eq('HC3')]
    cv = pd.read_csv(ROOT/'Results'/'curve_predictions.csv')
    cv = cv[cv.covariance.eq('HC3') & cv.specification.eq('age_income_adjusted')]
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 8))
    draw_curve(axes[0, 0], cv[cv.coding.eq('continuous')], [0, 2, 3])
    draw_curve(axes[0, 1], cv[cv.coding.eq('grouped')], [0, 1, 2, 3], grouped=True)
    axes[0, 0].set_title('A  Continuous children count', loc='left', fontsize=11)
    axes[0, 1].set_title('B  Separate child-count groups', loc='left', fontsize=11)
    grouped = t[t.coding.eq('grouped')]
    combinations = [('two_vs_zero', 'low'), ('two_vs_one', 'low'),
                    ('two_vs_zero', 'high'), ('three_plus_vs_zero', 'high')]
    for region, color, offset, label in [('lower', RED, -.08, 'Income 1-5'),
                                         ('upper', BLUE, .08, 'Income 6-10')]:
        xx, yy, lo, hi = [], [], [], []
        for j, (comparison, level) in enumerate(combinations):
            r = grouped[grouped.comparison.eq(comparison) & grouped.term.eq(region+'_slope_'+level)].iloc[0]
            xx.append(j+offset); yy.append(r.estimate); lo.append(r.estimate-r.lo); hi.append(r.hi-r.estimate)
        axes[1, 0].errorbar(xx, yy, yerr=np.array([lo, hi]), color=color, fmt='o',
                            ms=4.5, capsize=3, label=label)
    axes[1, 0].axhline(0, color='gray', ls='--', lw=.8)
    axes[1, 0].set(xticks=[0, 1, 2, 3], xticklabels=['0', '1', '2', '3+'],
                   xlabel='Number of children', ylabel='Income gradient (SD per rank)')
    axes[1, 0].set_title('C  Gradients by child-count group', loc='left', fontsize=11)
    axes[1, 0].legend(frameon=False, fontsize=9)
    margins = t[t.coding.eq('parenthood_intensity') & t.term.eq('lower_difference')]
    for j, (comparison, color) in enumerate([('one_vs_zero', RED), ('three_vs_one', BLUE)]):
        r = margins[margins.comparison.eq(comparison)].iloc[0]
        axes[1, 1].errorbar(j, r.estimate, yerr=[[r.estimate-r.lo], [r.hi-r.estimate]],
                            color=color, fmt='o', ms=5, capsize=4)
    axes[1, 1].axhline(0, color='gray', ls='--', lw=.8)
    axes[1, 1].set(xlim=(-.5, 1.5), xticks=[0, 1],
                   xticklabels=['Parenthood\n1 vs 0', 'Additional children\n3 vs 1'],
                   ylabel='Difference in income 1-5 gradient')
    axes[1, 1].set_title('D  Parenthood and additional children', loc='left', fontsize=11)
    for ax in axes[1]:
        ax.grid(axis='y', alpha=.15)
    fig.tight_layout(h_pad=2, w_pad=2)
    save(fig, 'children_income_wealth_zsm')
    names = [('baseline', 'Original controls'), ('family_adjusted', '+ Marriage and employment'),
             ('age_income_adjusted', '+ Age-by-income controls'), ('flexible_age_income', 'Flexible age-by-income controls'),
             ('family_income_adjusted', '+ Family-by-income controls'), ('hq1_age_income', 'HQ1 quality restriction'),
             ('capped_three_age_income', 'Child counts capped at 3'), ('ordinal_income_age_income', 'Ordinal income spacing'),
             ('three_knots_age_income', 'Three income knots'), ('parents_age_income', 'Parents only: 3 vs 1'),
             ('prime_age_age_income', 'Ages 25-54: 2 vs 0'), ('prime_parents_age_income', 'Parents ages 25-54: 3 vs 1'),
             ('piecewise_age_income', 'Piecewise-linear income'), ('lower_half_linear', 'Lower-half-only linear model')]
    fig, ax = plt.subplots(figsize=(8.7, 7.2))
    for y, (specification, label) in enumerate(names):
        r = t[t.specification.eq(specification) & t.coding.eq('continuous')
              & t.comparison.isin(['two_vs_zero', 'three_vs_one']) & t.term.eq('lower_difference')].iloc[0]
        ax.errorbar(r.estimate, y, xerr=[[r.estimate-r.lo], [r.hi-r.estimate]], color=RED,
                    fmt='o', ms=5, capsize=3, mfc=RED if r.q_focus_sensitivity < .05 else 'white')
    ax.set_yticks(range(len(names)), [name for _, name in names])
    ax.invert_yaxis()
    ax.axvline(0, color='gray', ls='--', lw=.8)
    ax.set(xlabel='Difference in income 1-5 gradient (SD per rank)',
           title='Children-count contrasts across specifications')
    ax.grid(axis='y', alpha=.12)
    fig.tight_layout()
    save(fig, 'children_robustness')
    print('Saved main children figure and complete robustness forest.')


if __name__ == '__main__':
    main()
