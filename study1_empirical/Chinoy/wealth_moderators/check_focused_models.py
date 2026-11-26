"""Post-screen robustness checks: age and categorical agency beliefs.

These checks follow the primary 20-variable screen and do not replace it.
"""
from pathlib import Path
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import sys
sys.dont_write_bytecode = True
import importlib.util
from itertools import product
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location('chinoy_wealth_screen', ROOT/'analyze_wealth_moderators.py')
scan = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(scan)
core = scan.core
RESULTS = ROOT/'Results'


def main():
    raw, d, _, _ = core.load_data()
    d = scan.definitions(d)
    scales = scan.moderator_scales(d)
    tests, curves, coverage, coefficients, overlap = [], [], [], [], []
    for specification in ['hq1', 'three_knots', 'ordinal_spacing', 'extended_controls']:
        scan.fit_one(d, 'age_moderator', scales, specification, tests, curves,
                     coverage, coefficients, overlap)
    pd.DataFrame(tests).to_csv(RESULTS/'age_robustness_tests.csv', index=False)
    pd.DataFrame(curves).to_csv(RESULTS/'age_robustness_curves.csv', index=False)
    pd.DataFrame(coverage).to_csv(RESULTS/'age_robustness_coverage.csv', index=False)
    records, predictions, counts = [], [], []
    for moderator, specification in product(scan.AGENCY, ['primary', 'hq1', 'extended_controls']):
        dd = d.dropna(subset=[moderator]).copy()
        if specification == 'extended_controls':
            dd = dd.dropna(subset=['married', 'employment', 'children_count'])
        a, X, x, knots, bnames, dropped = core.make_frame(dd, 'wealth_item', 'hq1' if specification == 'hq1' else 'primary')
        if specification == 'extended_controls':
            for source in ['married', 'employment']:
                X = pd.concat([X, pd.get_dummies(a[source].astype('string'), prefix='extra_'+source,
                                                drop_first=True, dtype=float)], axis=1)
            X['children_control'] = a.children_count
        levels = sorted(a[moderator].unique())
        inames, main_names = [], []
        bs = core.spline(x, knots)
        for level in levels[1:]:
            dummy = a[moderator].eq(level).astype(float)
            main_name = 'focal_level_'+str(int(level))
            X[main_name] = dummy
            main_names.append(main_name)
            for j in range(bs.shape[1]):
                name = main_name+'_income_'+str(j)
                X[name] = dummy*bs[:, j]
                inames.append(name)
        model = core.fit_model(a, X, 'wealth_item')
        base = {'moderator': moderator, 'specification': specification, 'n': model['n'], 'coding': 'categorical',
                'comparison_low': float(levels[0]), 'comparison_high': float(levels[-1])}
        gradients = {}
        for region, grid in [('full', np.arange(1., 11.)), ('lower', np.arange(1., 6.)), ('upper', np.arange(6., 11.))]:
            z = grid-grid.mean()
            c = z@core.spline(grid, knots)/(z@z)
            for level in levels:
                values = dict(zip(bnames, c))
                if level != levels[0]:
                    values.update({'focal_level_'+str(int(level))+'_income_'+str(j): value for j, value in enumerate(c)})
                gradients[region, level] = core.vector(model, values)
        reference = model['X'].mean().to_dict()
        for covariance in ['HC3', 'state_cluster']:
            info = {**base, 'covariance': covariance}
            records.append({**info, 'term': 'all_interaction', **scan.joint_test(model, inames, covariance)})
            nl_names = [name for name in inames if not name.endswith('_income_0')]
            records.append({**info, 'term': 'nonlinear_interaction', **scan.joint_test(model, nl_names, covariance)})
            for region in ['full', 'lower', 'upper']:
                for level in levels:
                    records.append({**info, 'term': region+'_slope_level_'+str(int(level)),
                                    **core.contrast(model, gradients[region, level], covariance)})
                records.append({**info, 'term': region+'_high_minus_low',
                                **core.contrast(model, gradients[region, levels[-1]]-gradients[region, levels[0]], covariance)})
            v = ((gradients['upper', levels[-1]]-gradients['lower', levels[-1]])
                 -(gradients['upper', levels[0]]-gradients['lower', levels[0]]))
            records.append({**info, 'term': 'bend_high_minus_low', **core.contrast(model, v, covariance)})
            for level in levels:
                for xx, basis in zip(np.linspace(1., 10., 181), core.spline(np.linspace(1., 10., 181), knots)):
                    values = reference.copy()
                    values.update(dict(zip(bnames, basis)))
                    for name in main_names+inames:
                        values[name] = 0.
                    if level != levels[0]:
                        name = 'focal_level_'+str(int(level))
                        values[name] = 1.
                        values.update({name+'_income_'+str(j): b for j, b in enumerate(basis)})
                    predictions.append({**info, 'moderator_level': float(level), 'income_rank': xx,
                                        'within_support': bool(x.min() <= xx <= x.max()),
                                        **core.contrast(model, core.vector(model, values), covariance)})
        counts.extend(a.groupby(['income_category', moderator]).size().reset_index(name='n').rename(
            columns={moderator: 'moderator_level'}).assign(moderator=moderator, specification=specification).to_dict('records'))
        print('categorical', moderator, specification, model['n'], flush=True)
    t = pd.DataFrame(records)
    t['q_bh_categorical_family'] = np.nan
    for _, group in t.groupby(['specification', 'covariance']):
        for terms in [['all_interaction'], ['nonlinear_interaction'],
                      ['full_high_minus_low', 'lower_high_minus_low', 'upper_high_minus_low'],
                      ['bend_high_minus_low']]:
            subset = group[group.term.isin(terms)]
            t.loc[subset.index, 'q_bh_categorical_family'] = core.adjust(subset.p)
    t.to_csv(RESULTS/'categorical_agency_tests.csv', index=False)
    pd.DataFrame(predictions).to_csv(RESULTS/'categorical_agency_curves.csv', index=False)
    pd.DataFrame(counts).to_csv(RESULTS/'categorical_agency_counts.csv', index=False)
    print(t[t.covariance.eq('HC3') & t.term.isin(['all_interaction', 'lower_high_minus_low',
                                               'upper_high_minus_low', 'bend_high_minus_low'])].to_string(index=False))
    print('\nAGE ROBUSTNESS')
    a = pd.DataFrame(tests)
    print(a[a.covariance.eq('HC3') & a.term.isin(['all_interaction', 'lower_high_minus_low',
                                                'upper_high_minus_low', 'bend_high_minus_low'])].to_string(index=False))


if __name__ == '__main__':
    main()
