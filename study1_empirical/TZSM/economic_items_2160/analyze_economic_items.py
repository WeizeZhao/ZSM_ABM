"""Separate income-shape tests for the three economic ZSM items in s13.

Run this file directly in Spyder. Requires numpy, pandas and scipy.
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
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.linalg import lstsq

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'Results'
ITEMS = ['zsb_econ_1', 'zsb_econ_2', 'zsb_econ_3']
KNOTS = np.array([1., 4., 6., 8.])
_spec = importlib.util.spec_from_file_location('tzsm_economic_item_core', ROOT.parent / 'analyze.py')
core = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(core)


def fit_curve(d, outcome, setting, knots, tests, coefficients, curves):
    X = core.controls(d)
    basis = core.spline(d.income_rank, knots)
    names = ['income_linear'] + ['income_nonlinear_' + str(j) for j in range(1, basis.shape[1])]
    for j, name in enumerate(names):
        X[name] = basis[:, j]
    y, w = d[outcome].copy(), d.weight.copy()
    if setting == 'unweighted':
        w[:] = 1.
    if setting == 'omit_highest_code':
        y = y.where(d.income < d.income.max())
    m = core.fit(y, X, w)
    common = dict(outcome=outcome, setting=setting, n=m['n'], kish_n=m['neff'],
                  r2=m['r2'], residual_df=m['df'], max_leverage=m['max_leverage'])
    tests.append({**common, 'term': 'nonlinearity', **core.wald(m, names[1:])})
    gradients = {}
    for region, grid in [('lower', np.arange(1., 6.)), ('upper', np.arange(6., 11.)),
                         ('full', np.arange(1., 11.))]:
        centered = grid - grid.mean()
        c = centered @ core.spline(grid, knots) / (centered @ centered)
        gradients[region] = core.vector(m, dict(zip(names, c)))
        tests.append({**common, 'term': region + '_slope',
                      **core.contrast(m, gradients[region])})
    tests.append({**common, 'term': 'upper_minus_lower',
                  **core.contrast(m, gradients['upper'] - gradients['lower'])})
    for j, name in enumerate(m['names']):
        coefficients.append({**common, 'term': name,
                             **core.contrast(m, np.eye(len(m['names']))[j])})
    reference = m['X'].mul(m['w'], axis=0).sum() / m['w'].sum()
    xx = np.linspace(1., 10., 181)
    for x, bs in zip(xx, core.spline(xx, knots)):
        values = reference.to_dict()
        values.update(dict(zip(names, bs)))
        curves.append({**common, 'income_rank': x,
                       'within_support': bool(d.loc[m['mask'], 'income_rank'].min() <= x
                                              <= d.loc[m['mask'], 'income_rank'].max()),
                       **core.contrast(m, core.vector(m, values))})
    # Verify the WLS calculation with an independent QR-based least-squares solve.
    a = m['X'].to_numpy() * np.sqrt(m['w'][:, None])
    beta_qr = lstsq(a, m['y'] * np.sqrt(m['w']), lapack_driver='gelsy')[0]
    assert np.allclose(beta_qr, m['beta'], rtol=1e-7, atol=1e-8)
    return m


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    raw_path = core.DATA_DIR / 's13.csv'
    initial_hash = hashlib.sha256(raw_path.read_bytes()).hexdigest()
    raw, d = core.canonical('s13')
    assert len(d) == 2160
    assert np.isfinite(d[ITEMS].to_numpy()).all()
    assert d[ITEMS].ge(1).all().all() and d[ITEMS].le(7).all().all()
    assert np.allclose(d[ITEMS].mean(axis=1), raw.econ_zsb_mean)
    tests, coefficients, curves, models = [], [], [], {}
    for outcome in ITEMS:
        for setting, knots in [('weighted', KNOTS), ('unweighted', KNOTS),
                               ('omit_highest_code', KNOTS),
                               ('three_knots', np.array([1., 5., 10.]))]:
            models[(outcome, setting)] = fit_curve(d, outcome, setting, knots,
                                                  tests, coefficients, curves)
    models[('economic', 'weighted')] = fit_curve(d, 'economic', 'weighted', KNOTS,
                                                 tests, coefficients, curves)
    for a, b in combinations(ITEMS, 2):
        outcome = a + '_minus_' + b
        d[outcome] = d[a] - d[b]
        fit_curve(d, outcome, 'item_difference', KNOTS, tests, coefficients, curves)
    t = pd.DataFrame(tests)
    t['q_bh_three'] = np.nan
    t['q_bh_six'] = np.nan
    primary = t.setting.eq('weighted') & t.outcome.isin(ITEMS)
    for term in ['nonlinearity', 'upper_minus_lower']:
        sel = primary & t.term.eq(term)
        t.loc[sel, 'q_bh_three'] = core.fdr(t.loc[sel, 'p'])
    sel = primary & t.term.isin(['nonlinearity', 'upper_minus_lower'])
    t.loc[sel, 'q_bh_six'] = core.fdr(t.loc[sel, 'p'])
    sel = t.setting.eq('item_difference') & t.term.eq('nonlinearity')
    t.loc[sel, 'q_bh_three'] = core.fdr(t.loc[sel, 'p'])
    t.to_csv(RESULTS / 'item_tests.csv', index=False)
    c = pd.DataFrame(curves)
    c.to_csv(RESULTS / 'curve_predictions.csv', index=False)
    pd.DataFrame(coefficients).to_csv(RESULTS / 'coefficients.csv', index=False)
    summary = []
    for (outcome, setting), rows in t[~t.setting.eq('item_difference')].groupby(['outcome', 'setting'], sort=False):
        out = {'outcome': outcome, 'setting': setting, 'n': int(rows.n.iloc[0]),
               'kish_n': rows.kish_n.iloc[0], 'r2': rows.r2.iloc[0]}
        for _, r in rows.iterrows():
            for field in ['estimate', 'se', 'lo', 'hi', 'p', 'q_bh_three', 'q_bh_six']:
                out[r.term + '_' + field] = r[field]
        summary.append(out)
    s = pd.DataFrame(summary)
    s.to_csv(RESULTS / 'item_summary.csv', index=False)
    descriptive = []
    for item in ITEMS:
        w = d.weight.to_numpy()
        y = d[item].to_numpy()
        descriptive.append({'outcome': item, 'n': len(y), 'mean': y.mean(), 'sd': y.std(ddof=1),
                            'weighted_mean': np.average(y, weights=w),
                            'weighted_sd': np.sqrt(np.average((y - np.average(y, weights=w))**2, weights=w)),
                            'min': y.min(), 'max': y.max()})
    pd.DataFrame(descriptive).to_csv(RESULTS / 'item_descriptives.csv', index=False)
    yy = d[ITEMS].to_numpy()
    centered = yy - np.average(yy, axis=0, weights=d.weight)
    cov = (centered * d.weight.to_numpy()[:, None]).T @ centered / d.weight.sum()
    corr = cov / np.sqrt(np.outer(cov.diagonal(), cov.diagonal()))
    pd.DataFrame(corr, index=ITEMS, columns=ITEMS).to_csv(RESULTS / 'weighted_item_correlations.csv')

    benchmark = models[('economic', 'weighted')]
    mean_beta = np.mean([models[(item, 'weighted')]['beta'] for item in ITEMS], axis=0)
    assert np.allclose(benchmark['beta'], mean_beta, rtol=1e-8, atol=1e-9)
    pred = c[c.setting.eq('weighted')].pivot(index='income_rank', columns='outcome', values='estimate')
    assert np.allclose(pred.economic, pred[ITEMS].mean(axis=1), rtol=1e-8, atol=1e-9)
    gradient_checks = 0
    for _, row in s.iterrows():
        cc = c[c.setting.eq(row.setting) & c.outcome.eq(row.outcome)]
        for region, ranks in [('lower', np.arange(1., 6.)), ('upper', np.arange(6., 11.)),
                              ('full', np.arange(1., 11.))]:
            subset = cc[cc.income_rank.isin(ranks)]
            slope = np.polyfit(subset.income_rank, subset.estimate, 1)[0]
            assert np.isclose(slope, row[region + '_slope_estimate'], atol=1e-9)
            gradient_checks += 1
    # The original index model must reproduce the previous focused analysis.
    previous = ROOT.parent / 'income_segments_2160' / 'Results' / 'segment_tests.csv'
    benchmark_check = False
    if previous.exists():
        old = pd.read_csv(previous)
        old = old[old.outcome.eq('economic') & old.model.eq('rcs') & old.setting.eq('weighted')]
        now = t[t.outcome.eq('economic') & t.setting.eq('weighted')]
        z = old.merge(now, on='term', suffixes=('_old', '_new'))
        assert len(z) == 5
        assert np.allclose(z.estimate_old, z.estimate_new, atol=1e-10)
        assert np.allclose(z.p_old, z.p_new, atol=1e-10)
        benchmark_check = True
    assert initial_hash == hashlib.sha256(raw_path.read_bytes()).hexdigest()
    audit = {'sample': 's13, US Sample N in Andrews Fearon and Goetz (2024)',
             'raw_n': len(raw), 'raw_sha256': initial_hash, 'primary_knots': KNOTS.tolist(),
             'outcomes': ITEMS, 'item_wording_order_verified': False,
             'wording_note': 'Table 3 identifies the three economic statements, but public CSV column-to-statement mapping is not explicitly documented in the files checked.',
             'income': 'Survey-weighted within-sample mid-CDF rank scaled to 1-10; fixed across sensitivities.',
             'controls': ['age group', 'sex', 'education', 'race', 'political orientation'],
             'inference': 'WLS-HC3; residual t/F reference; two-sided tests; pointwise intervals',
             'multiplicity': 'BH across three nonlinear tests, separately across three segment contrasts; combined six-test BH also supplied.',
             'exploratory_context': 'Three-item index and its segment results were inspected before these item fits.',
             'highest_income_code': float(d.income.max()),
             'primary_n': {i: models[(i, 'weighted')]['n'] for i in ITEMS}}
    (RESULTS / 'audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    checks = {'index_equals_mean_items': True, 'index_coefficients_equal_mean_item_coefficients': True,
              'index_curve_equals_mean_item_curves': True, 'gradient_checks': gradient_checks,
              'independent_qr_checks': 16, 'previous_index_reproduced': benchmark_check,
              'raw_data_unchanged': True}
    (RESULTS / 'checks.json').write_text(json.dumps(checks, indent=2), encoding='utf-8')
    cols = ['outcome', 'n', 'nonlinearity_p', 'nonlinearity_q_bh_three',
            'lower_slope_estimate', 'upper_slope_estimate', 'upper_minus_lower_estimate',
            'upper_minus_lower_p', 'upper_minus_lower_q_bh_three']
    primary_s = s[s.setting.eq('weighted')]
    lines = ['# Separate economic ZSM item tests', '',
             'US s13; supplied survey weights; identical categorical demographic and political controls.',
             'Three nonlinear tests and three upper-minus-lower tests are corrected as separate BH families.',
             'Negative upper-minus-lower values indicate a steeper negative upper-income association.', '',
             primary_s[cols].to_csv(index=False), '',
             'The composite remains the original mean of all three items; no item is selected as a replacement.',
             'Column IDs are retained because the public CSV-to-wording order is not explicitly verified.',
             'These tests decompose an already-inspected composite; they are exploratory item-level results.']
    (RESULTS / 'report.md').write_text('\n'.join(lines), encoding='utf-8')
    print(primary_s[cols].to_string(index=False))
    print('\nSensitivity tests:')
    print(s.loc[s.outcome.isin(ITEMS), ['outcome', 'setting', 'nonlinearity_p',
                                       'upper_minus_lower_estimate', 'upper_minus_lower_p']].to_string(index=False))
    print('\nPairwise nonlinear-shape comparisons:')
    print(t.loc[t.setting.eq('item_difference') & t.term.eq('nonlinearity'),
                ['outcome', 'p', 'q_bh_three']].to_string(index=False))


if __name__ == '__main__':
    main()
