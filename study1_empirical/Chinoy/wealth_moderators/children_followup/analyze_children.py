"""Focused children-count moderation audit for Chinoy's wealth zero-sum item.

Run directly in Spyder. Requires numpy, pandas and scipy.
"""
from pathlib import Path
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys
sys.dont_write_bytecode = True
import importlib.util
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
HELPER = ROOT.parent/'analyze_wealth_moderators.py'
if not HELPER.exists():
    HELPER = Path(r'D:\zerosumABM_paper\codes\study1_empirical\Chinoy\wealth_moderators\analyze_wealth_moderators.py')
_spec = importlib.util.spec_from_file_location('chinoy_children_core', HELPER)
screen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(screen)
core = screen.core
RESULTS = ROOT/'Results'
SPECS = ['baseline', 'family_adjusted', 'age_income_adjusted', 'flexible_age_income',
         'family_income_adjusted', 'hq1_age_income', 'capped_three_age_income',
         'ordinal_income_age_income', 'three_knots_age_income', 'parents_age_income',
         'prime_age_age_income', 'prime_parents_age_income', 'piecewise_age_income',
         'lower_half_linear']


def income_basis(x, specification, knots):
    x = np.asarray(x, float)
    if specification == 'piecewise_age_income':
        return np.column_stack([x, np.maximum(x-5.5, 0)])
    if specification == 'lower_half_linear':
        return x[:, None]
    return core.spline(x, knots)


def build(d, specification, coding='continuous'):
    dd = d[d.children_count.notna()].copy()
    if specification in ['parents_age_income', 'prime_parents_age_income']:
        dd = dd[dd.children_count.ge(1)].copy()
    if specification in ['prime_age_age_income', 'prime_parents_age_income']:
        dd = dd[dd.age.between(25, 54)].copy()
    if specification == 'lower_half_linear':
        dd = dd[dd.income_rank.le(5)].copy()
    add_family = specification != 'baseline'
    if add_family:
        dd = dd.dropna(subset=['married', 'employment'])
    core_spec = {'hq1_age_income': 'hq1', 'ordinal_income_age_income': 'ordinal_spacing',
                 'three_knots_age_income': 'three_knots'}.get(specification, 'primary')
    a, X, x, knots, old_names, singleton_n = core.make_frame(dd, 'wealth_item', core_spec)
    X = X.drop(columns=old_names)
    b = income_basis(x, specification, knots)
    bnames = ['income_basis_'+str(j) for j in range(b.shape[1])]
    for j, name in enumerate(bnames):
        X[name] = b[:, j]
    family_names = []
    if add_family:
        for column in ['married', 'employment']:
            extra = pd.get_dummies(a[column].astype('string'), prefix='family_'+column,
                                   drop_first=True, dtype=float)
            family_names += list(extra)
            X = pd.concat([X, extra], axis=1)
    nuisance = []
    age_adjusted = specification not in ['baseline', 'family_adjusted']
    if age_adjusted:
        age_names = ['age_centered', 'age_squared']
        if specification == 'flexible_age_income':
            X = X.drop(columns=age_names)
            age_values = core.spline((a.age-45)/10, (np.array([25., 40., 55., 70.])-45)/10)
            age_names = ['age_spline_'+str(j) for j in range(age_values.shape[1])]
            for j, name in enumerate(age_names):
                X[name] = age_values[:, j]
        for age_name in age_names:
            for j in range(b.shape[1]):
                name = 'nuisance_'+age_name+'_income_'+str(j)
                X[name] = X[age_name]*b[:, j]
                nuisance.append((name, age_name, j))
    if specification == 'family_income_adjusted':
        for family_name in family_names:
            for j in range(b.shape[1]):
                name = 'nuisance_'+family_name+'_income_'+str(j)
                X[name] = X[family_name]*b[:, j]
                nuisance.append((name, family_name, j))
    focal = a.children_count.clip(upper=3) if specification == 'capped_three_age_income' else a.children_count
    fmap = {}
    if coding == 'continuous':
        fmap['children_main'] = focal.to_numpy()
    elif coding == 'parenthood_intensity':
        fmap['parent_main'] = focal.gt(0).astype(float).to_numpy()
        fmap['additional_main'] = np.maximum(focal.to_numpy()-1, 0)
    else:
        group = focal.clip(upper=3)
        for level in [1, 2, 3]:
            fmap['child_group_'+str(level)] = group.eq(level).astype(float).to_numpy()
    interactions = []
    for main, values in fmap.items():
        X[main] = values
        for j in range(b.shape[1]):
            name = main+'_income_'+str(j)
            X[name] = values*b[:, j]
            interactions.append(name)
    model = core.fit_model(a, X, 'wealth_item')
    assert all(name in model['names'] for name in interactions)
    return a, model, x, knots, bnames, nuisance, fmap, interactions, singleton_n


def pred_vector(model, specification, coding, count, basis, bnames, nuisance, fmap):
    ref = model['X'].mean().to_dict()
    values = ref.copy()
    values.update(dict(zip(bnames, basis)))
    for name, source, j in nuisance:
        values[name] = ref[source]*basis[j]
    if coding == 'continuous':
        levels = {'children_main': min(count, 3.) if specification == 'capped_three_age_income' else count}
    elif coding == 'parenthood_intensity':
        levels = {'parent_main': float(count > 0), 'additional_main': max(count-1, 0)}
    else:
        levels = {'child_group_'+str(level): float(min(count, 3.) == level) for level in [1, 2, 3]}
    for name in fmap:
        values[name] = levels[name]
        for j in range(len(basis)):
            values[name+'_income_'+str(j)] = levels[name]*basis[j]
    return core.vector(model, values)


def run(d, specification, coding, tests, curves, coefficients, coverage, cells):
    a, model, x, knots, bnames, nuisance, fmap, interactions, dropped = build(d, specification, coding)
    common = {'specification': specification, 'coding': coding, 'n': model['n'],
              'r2': model['r2'], 'state_clusters': model['clusters']}
    coverage.append({**common, 'max_leverage': model['max_leverage'], 'singleton_dropped': dropped,
                     'income_min': float(x.min()), 'income_max': float(x.max()),
                     'children_min': float(a.children_count.min()), 'children_max': float(a.children_count.max())})
    a = a.copy()
    a['children_group'] = a.children_count.clip(upper=3)
    for (income, child), group in a.groupby(['income_category', 'children_group']):
        cells.append({**common, 'income_category': int(income), 'children_group': int(child),
                      'n_cell': len(group), 'age_mean': group.age.mean(),
                      'married_share': group.married_status.mean()})
    parents = specification in ['parents_age_income', 'prime_parents_age_income']
    if coding == 'continuous':
        comparisons = [('three_vs_one', 1., 3.)] if parents else [('two_vs_zero', 0., 2.), ('original_2p87_vs_zero', 0., 2.8700343328836437)]
    elif coding == 'parenthood_intensity':
        comparisons = [('one_vs_zero', 0., 1.), ('three_vs_one', 1., 3.), ('three_vs_zero', 0., 3.)]
    else:
        comparisons = [('two_vs_zero', 0., 2.), ('three_plus_vs_zero', 0., 3.),
                       ('two_vs_one', 1., 2.), ('three_plus_vs_one', 1., 3.)]
    regions = [('lower', np.arange(1., 6.))]
    if specification != 'lower_half_linear':
        regions = [('full', np.arange(1., 11.))] + regions + [('upper', np.arange(6., 11.))]
    levels = sorted(set([value for _, lo, hi in comparisons for value in [lo, hi]] + ([1.] if not parents else [])))
    gradients = {}
    for region, grid in regions:
        weights = (grid-grid.mean())/np.sum((grid-grid.mean())**2)
        for count in levels:
            grid_vectors = np.stack([pred_vector(model, specification, coding, count, bs, bnames, nuisance, fmap)
                                     for bs in income_basis(grid, specification, knots)])
            v = weights@grid_vectors
            gradients[region, count] = v
            assert np.isclose(v@model['beta'], np.polyfit(grid, grid_vectors@model['beta'], 1)[0], atol=1e-9)
    for covariance in ['HC3', 'state_cluster']:
        base = {**common, 'covariance': covariance}
        tests.append({**base, 'term': 'all_interaction', 'comparison': 'joint',
                      **screen.joint_test(model, interactions, covariance)})
        if coding == 'parenthood_intensity':
            ids = [name for name in interactions if name.startswith('additional_main_')]
            tests.append({**base, 'term': 'additional_children_interaction', 'comparison': 'joint',
                          **screen.joint_test(model, ids, covariance)})
        for comparison, lo, hi in comparisons:
            for region, _ in regions:
                for level, count in [('low', lo), ('high', hi)]:
                    tests.append({**base, 'comparison': comparison, 'children_low': lo, 'children_high': hi,
                                  'term': region+'_slope_'+level,
                                  **core.contrast(model, gradients[region, count], covariance)})
                tests.append({**base, 'comparison': comparison, 'children_low': lo, 'children_high': hi,
                              'term': region+'_difference',
                              **core.contrast(model, gradients[region, hi]-gradients[region, lo], covariance)})
            if specification != 'lower_half_linear':
                bend = ((gradients['upper', hi]-gradients['upper', lo])
                        -(gradients['lower', hi]-gradients['lower', lo]))
                tests.append({**base, 'comparison': comparison, 'children_low': lo, 'children_high': hi,
                              'term': 'upper_minus_lower_difference', **core.contrast(model, bend, covariance)})
        for j, name in enumerate(model['names']):
            coefficients.append({**base, 'term': name,
                                 **core.contrast(model, np.eye(len(model['names']))[j], covariance)})
        for count in ([1., 2., 3.] if parents else [0., 1., 2., 3.]):
            for xx, bs in zip(np.linspace(x.min(), x.max(), 161), income_basis(np.linspace(x.min(), x.max(), 161), specification, knots)):
                v = pred_vector(model, specification, coding, count, bs, bnames, nuisance, fmap)
                curves.append({**base, 'children': count, 'income_rank': xx,
                               **core.contrast(model, v, covariance)})
    print(specification, coding, model['n'], flush=True)


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    before = hashlib.sha256(core.INPUT.read_bytes()).hexdigest()
    raw, d, _, _ = core.load_data()
    d = screen.definitions(d)
    tests, curves, coefficients, coverage, cells = [], [], [], [], []
    for specification in SPECS:
        run(d, specification, 'continuous', tests, curves, coefficients, coverage, cells)
    run(d, 'age_income_adjusted', 'parenthood_intensity', tests, curves, coefficients, coverage, cells)
    run(d, 'age_income_adjusted', 'grouped', tests, curves, coefficients, coverage, cells)
    t = pd.DataFrame(tests)
    t['q_focus_sensitivity'] = np.nan
    t['q_categorical_contrasts'] = np.nan
    for covariance in ['HC3', 'state_cluster']:
        for term in ['lower_difference', 'upper_difference', 'upper_minus_lower_difference']:
            selected = (t.coding.eq('continuous') & t.covariance.eq(covariance) & t.term.eq(term)
                        & t.comparison.isin(['two_vs_zero', 'three_vs_one']))
            t.loc[selected, 'q_focus_sensitivity'] = core.adjust(t.loc[selected, 'p'])
        selected = (t.coding.eq('grouped') & t.covariance.eq(covariance)
                    & t.term.isin(['full_difference', 'lower_difference', 'upper_difference']))
        t.loc[selected, 'q_categorical_contrasts'] = core.adjust(t.loc[selected, 'p'])
    t.to_csv(RESULTS/'children_tests.csv', index=False)
    pd.DataFrame(curves).to_csv(RESULTS/'curve_predictions.csv', index=False)
    pd.DataFrame(coefficients).to_csv(RESULTS/'coefficients.csv', index=False)
    pd.DataFrame(coverage).to_csv(RESULTS/'sample_coverage.csv', index=False)
    pd.DataFrame(cells).to_csv(RESULTS/'income_children_cells.csv', index=False)
    rows = []
    for (specification, coding, comparison, covariance), group in t[t.comparison.ne('joint')].groupby(
            ['specification', 'coding', 'comparison', 'covariance'], sort=False):
        first = group.iloc[0]
        row = {name: first[name] for name in ['specification', 'coding', 'comparison', 'covariance',
                                             'n', 'children_low', 'children_high']}
        for _, r in group.iterrows():
            for field in ['estimate', 'lo', 'hi', 'p', 'q_focus_sensitivity', 'q_categorical_contrasts']:
                row[r.term+'_'+field] = r.get(field, np.nan)
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(RESULTS/'children_summary.csv', index=False)
    # Exact original-contrast checks on the same sample and parameter span.
    previous = pd.read_csv(HELPER.parent/'Results'/'moderator_tests.csv')
    previous = previous[previous.moderator.eq('children_count')]
    checked = 0
    for old_spec, new_spec in [('primary', 'baseline'), ('extended_controls', 'family_adjusted')]:
        for covariance in ['HC3', 'state_cluster']:
            old = previous[previous.specification.eq(old_spec) & previous.covariance.eq(covariance)
                           & previous.term.eq('lower_high_minus_low')].iloc[0]
            new = t[t.specification.eq(new_spec) & t.covariance.eq(covariance)
                    & t.term.eq('lower_difference') & t.comparison.eq('original_2p87_vs_zero')].iloc[0]
            assert np.allclose([old.estimate, old.lo, old.hi, old.p],
                               [new.estimate, new.lo, new.hi, new.p], rtol=1e-6, atol=1e-9)
            checked += 1
    after = hashlib.sha256(core.INPUT.read_bytes()).hexdigest()
    assert before == after
    audit = {'outcome': 'Standardized two-statement wealth zero-sum item', 'raw_sha256': before,
             'raw_unchanged': True, 'model_count': len(coverage), 'original_contrasts_reproduced': checked,
             'main_focused_specification': 'age_income_adjusted; all baseline controls, marriage/employment, and income interactions with age and age squared',
             'child_question': 'Total number of children; resident minor/dependent status unavailable',
             'coding': 'Top code11 means10-or-more and is mapped to10; zero-versus-two is primary focused contrast',
             'reference': 'Common covariate distribution within each model, including nuisance income-interaction standardization',
             'selection_context': 'Requested after observing nominal p=.0547; previous screen q values remain unchanged',
             'inference': 'HC3 with residual t/F; state-cluster CR1 with G-1 degrees of freedom',
             'multiplicity': 'Focused sensitivity q values and grouped-contrast q values do not replace the prior 20/21-moderator screen correction',
             'interpretation': 'Positive lower-income differences may indicate a more positive slope, not a flatter slope; child counts do not directly measure dependency pressure'}
    (RESULTS/'audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    selected = summary[summary.covariance.eq('HC3') & summary.coding.eq('continuous')
                       & summary.comparison.isin(['two_vs_zero', 'three_vs_one'])]
    print('\nCONTINUOUS-COUNT RESULTS')
    print(selected[['specification', 'n', 'comparison', 'lower_slope_low_estimate', 'lower_slope_high_estimate',
                    'lower_difference_estimate', 'lower_difference_lo', 'lower_difference_hi',
                    'lower_difference_p', 'lower_difference_q_focus_sensitivity']].to_string(index=False))


if __name__ == '__main__':
    main()
