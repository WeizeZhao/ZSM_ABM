"""Visualize all screened moderators and preselected economic-belief curves."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
COVARIANCE = 'HC3'
BLUE, RED = '#377DB3', '#C34B4B'
BELIEFS = [('effort_returns', 'Realized returns to effort'),
           ('external_control', 'Success determined by external forces'),
           ('perceived_opportunity', 'Everyone can succeed economically'),
           ('poverty_persistence', 'Perceived poverty persistence'),
           ('government_trust', 'Trust in government'),
           ('interpersonal_trust', 'Interpersonal trust')]


def save(fig, name):
    figures = ROOT/'Figures'
    figures.mkdir(exist_ok=True)
    fig.savefig(figures/(name+'.png'), dpi=240, bbox_inches='tight')
    fig.savefig(figures/(name+'.pdf'), bbox_inches='tight')
    plt.close(fig)


def plot_forest(tests, inventory, filename='wealth_moderator_forest'):
    regions = [('full', 'Income 1-10'), ('lower', 'Income 1-5'), ('upper', 'Income 6-10')]
    rows, cursor = [], 0
    for category, group in inventory.groupby('category', sort=False):
        if cursor:
            cursor += .7
        for _, row in group.iterrows():
            rows.append((row.moderator, row.label, category, cursor))
            cursor += 1
    selected = tests[tests.term.isin([region+'_high_minus_low' for region, _ in regions])]
    limit = np.ceil(np.nanmax(np.abs(selected[['lo', 'hi']].to_numpy()))/.05)*.05
    fig, axes = plt.subplots(1, 3, figsize=(9.7, 9.4), sharex=True, sharey=True)
    for ax, (region, title) in zip(axes, regions):
        ax.set_title(title, fontsize=11)
        for name, label, category, y in rows:
            r = tests[tests.moderator.eq(name) & tests.term.eq(region+'_high_minus_low')].iloc[0]
            color = RED if r.estimate > 0 else BLUE
            ax.errorbar(r.estimate, y, xerr=[[r.estimate-r.lo], [r.hi-r.estimate]],
                        fmt='o', color=color, ms=4, capsize=2, lw=1,
                        markerfacecolor=color if r.q_bh_family < .05 else 'white')
        ax.axvline(0, color='#777777', lw=.8, ls='--')
        ax.set_xlim(-limit, limit)
        ax.grid(axis='y', alpha=.10)
        ax.set_xlabel('Gradient difference\nHigher - lower moderator', fontsize=9)
    axes[0].set_yticks([row[-1] for row in rows], [row[1] for row in rows], fontsize=9)
    axes[0].invert_yaxis()
    for ax in axes[1:]:
        ax.tick_params(axis='y', left=False)
    fig.tight_layout(w_pad=.7, rect=(0, .035, 1, 1))
    fig.legend(handles=[Line2D([], [], marker='o', color='black', lw=0, label='BH q < .05'),
                        Line2D([], [], marker='o', color='black', mfc='white', lw=0, label='BH q >= .05')],
               loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(.66, .005), fontsize=9)
    save(fig, filename)


def plot_beliefs(curves, tests):
    fig, axes = plt.subplots(3, 2, figsize=(10, 10), sharex=True, sharey=True)
    for i, (ax, (name, title)) in enumerate(zip(axes.flat, BELIEFS)):
        z = curves[curves.moderator.eq(name)]
        for level, color, label in [('low', BLUE, 'Lower'), ('high', RED, 'Higher')]:
            q = z[z.moderator_level.eq(level)].sort_values('income_rank')
            if name == 'interpersonal_trust':
                label = 'Need to be careful' if level == 'low' else 'Most people can be trusted'
            ax.plot(q.income_rank, q.estimate, color=color, lw=2, label=label)
            ax.fill_between(q.income_rank, q.lo, q.hi, color=color, alpha=.13, lw=0)
        r = tests[tests.moderator.eq(name) & tests.term.eq('all_interaction')].iloc[0]
        ax.set_title(f'{chr(65+i)}  {title}', fontsize=10.5, loc='left')
        ax.set(xlim=(1, 10), xticks=[1, 3, 5, 7, 10])
        ax.legend(frameon=False, fontsize=8, loc='best')
        ax.grid(axis='y', alpha=.15)
        ax.text(.04, .035, f'Interaction p = {r.p:.3f}; BH q = {r.q_bh_family:.3f}',
                fontsize=8, transform=ax.transAxes)
    for ax in axes[:, 0]:
        ax.set_ylabel('Adjusted wealth ZSM (SD)')
    for ax in axes[-1]:
        ax.set_xlabel('Income rank (1-10)')
    fig.tight_layout(h_pad=1.8, w_pad=1.2)
    save(fig, 'economic_belief_and_trust_curves')


def plot_age(curves, tests, inventory):
    name = 'age_moderator'
    age = inventory.set_index('moderator').loc[name]
    z = curves[curves.moderator.eq(name)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    labels = {'low': f'Age {age.comparison_low:.0f}', 'high': f'Age {age.comparison_high:.0f}'}
    for level, color in [('low', BLUE), ('high', RED)]:
        q = z[z.moderator_level.eq(level)].sort_values('income_rank')
        axes[0].plot(q.income_rank, q.estimate, color=color, lw=2, label=labels[level])
        axes[0].fill_between(q.income_rank, q.lo, q.hi, color=color, alpha=.15, lw=0)
        for i, region in enumerate(['lower', 'upper']):
            r = tests[tests.moderator.eq(name) & tests.term.eq(region+'_slope_'+level)].iloc[0]
            x = i+(-.08 if level == 'low' else .08)
            axes[1].errorbar(x, r.estimate, yerr=[[r.estimate-r.lo], [r.hi-r.estimate]],
                             fmt='o', color=color, ms=5, capsize=3)
    axes[0].set(title='A  Income curves by age', xlabel='Income rank (1-10)',
                ylabel='Adjusted wealth ZSM (SD)', xlim=(1, 10), xticks=[1, 3, 5, 7, 10])
    axes[0].legend(frameon=False, fontsize=9)
    axes[1].set(title='B  Income gradients by age', ylabel='Income gradient (SD per rank)',
                xticks=[0, 1], xticklabels=['Income 1-5', 'Income 6-10'], xlim=(-.5, 1.5))
    axes[1].axhline(0, color='gray', lw=.8, ls='--')
    for ax in axes:
        ax.grid(axis='y', alpha=.15)
    fig.tight_layout(w_pad=2.5)
    save(fig, 'age_income_wealth_zsm')


def plot_author_index():
    curves = pd.read_csv(ROOT/'Results'/'author_index_curves.csv')
    curves = curves[curves.specification.eq('primary') & curves.covariance.eq(COVARIANCE)
                    & curves.within_support]
    tests = pd.read_csv(ROOT/'Results'/'author_index_tests.csv')
    tests = tests[tests.specification.eq('primary') & tests.covariance.eq(COVARIANCE)]
    fig, axes = plt.subplots(1, 2, figsize=(10.1, 3.9))
    labels = {'low': 'Lower effort/opportunity (-1 SD)', 'high': 'Higher effort/opportunity (+1 SD)'}
    for level, color in [('low', BLUE), ('high', RED)]:
        q = curves[curves.moderator_level.eq(level)].sort_values('income_rank')
        axes[0].plot(q.income_rank, q.estimate, color=color, lw=2, label=labels[level])
        axes[0].fill_between(q.income_rank, q.lo, q.hi, color=color, alpha=.14, lw=0)
        for i, region in enumerate(['full', 'lower', 'upper']):
            r = tests[tests.term.eq(region+'_slope_'+level)].iloc[0]
            x = i+(-.08 if level == 'low' else .08)
            axes[1].errorbar(x, r.estimate, yerr=[[r.estimate-r.lo], [r.hi-r.estimate]],
                             color=color, fmt='o', capsize=3, ms=5)
    axes[0].set(title='A  Effort/opportunity and income-ZSM curves', xlabel='Income rank (1-10)',
                ylabel='Adjusted wealth ZSM (SD)', xlim=(1, 10), xticks=[1, 3, 5, 7, 10])
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].set(title='B  Conditional income gradients', ylabel='Income gradient (SD per rank)',
                xticks=[0, 1, 2], xticklabels=['Income 1-10', 'Income 1-5', 'Income 6-10'],
                xlim=(-.5, 2.5))
    axes[1].axhline(0, color='gray', lw=.8, ls='--')
    for ax in axes:
        ax.grid(axis='y', alpha=.15)
    fig.tight_layout(w_pad=2)
    save(fig, 'effort_opportunity_moderation')


def main():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'ps.fonttype': 42})
    expanded = ROOT/'Results'/'expanded_moderator_tests.csv'
    tests = pd.read_csv(expanded if expanded.exists() else ROOT/'Results'/'moderator_tests.csv')
    if expanded.exists():
        tests['q_bh_family'] = tests.q_bh_expanded_family
    tests = tests[tests.specification.eq('primary') & tests.covariance.eq(COVARIANCE)]
    curves = pd.read_csv(ROOT/'Results'/'curve_predictions.csv')
    curves = curves[curves.specification.eq('primary') & curves.covariance.eq(COVARIANCE)
                    & curves.within_support]
    inventory = pd.read_csv(ROOT/'Results'/'moderator_inventory.csv')
    if (ROOT/'Results'/'author_index_scale.csv').exists():
        inventory = pd.concat([inventory, pd.read_csv(ROOT/'Results'/'author_index_scale.csv')], ignore_index=True)
    plot_forest(tests, inventory)
    focused_inventory = inventory[~inventory.moderator.isin(['age_moderator', 'male_gender', 'college_attainment'])]
    focused_tests = tests[tests.moderator.isin(focused_inventory.moderator)]
    plot_forest(focused_tests, focused_inventory, 'psychological_economic_moderators')
    plot_beliefs(curves, tests)
    if expanded.exists():
        plot_author_index()
    print('Saved complete/focused moderator forests, belief/trust curves and effort/opportunity figure.')


if __name__ == '__main__':
    main()
