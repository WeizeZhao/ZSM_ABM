"""Post-screen check of the authors' effort/opportunity three-item PCA."""
from pathlib import Path
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import sys
sys.dont_write_bytecode = True
import importlib.util
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location('chinoy_author_index_screen', ROOT/'analyze_wealth_moderators.py')
scan = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(scan)
core = scan.core
RESULTS = ROOT/'Results'
NAME = 'effort_opportunity_index'


def main():
    raw, d, _, _ = core.load_data()
    d = scan.definitions(d)
    data = pd.DataFrame({'chance_success': d.perceived_opportunity,
                         'effort_past': d.effort_returns,
                         'success_control': 6-d.external_control}).dropna()
    z = (data-data.mean())/data.std(ddof=1)
    u, s, vt = np.linalg.svd(z.to_numpy(), full_matrices=False)
    sign = np.sign(np.corrcoef(u[:, 0]*s[0], z.mean(axis=1))[0, 1])
    loading = vt[0]*sign
    assert (loading > 0).all()
    d[NAME] = pd.Series(u[:, 0]*s[0]*sign, index=data.index)
    if not any(row[0] == NAME for row in scan.CANDIDATES):
        scan.CANDIDATES.append((NAME, 'Effort and opportunity composite', 'Agency and opportunity', False))
    scales = scan.moderator_scales(d)
    tests, curves, coverage, coefficients, overlap = [], [], [], [], []
    for specification in ['primary', 'hq1', 'three_knots', 'ordinal_spacing', 'extended_controls',
                          'ideology_control', 'subjective_income_control']:
        scan.fit_one(d, NAME, scales, specification, tests, curves, coverage, coefficients, overlap)
    t = pd.DataFrame(tests)
    t.to_csv(RESULTS/'author_index_tests.csv', index=False)
    pd.DataFrame(curves).to_csv(RESULTS/'author_index_curves.csv', index=False)
    pd.DataFrame(coverage).to_csv(RESULTS/'author_index_coverage.csv', index=False)
    pd.DataFrame(coefficients).to_csv(RESULTS/'author_index_coefficients.csv', index=False)
    pd.DataFrame(overlap).to_csv(RESULTS/'author_index_overlap.csv', index=False)
    pd.DataFrame([scales[NAME]]).to_csv(RESULTS/'author_index_scale.csv', index=False)
    pd.DataFrame({'item': data.columns, 'loading': loading,
                  'mean': data.mean().to_numpy(), 'sd': data.std(ddof=1).to_numpy()}).to_csv(
        RESULTS/'author_index_loadings.csv', index=False)
    combined = pd.concat([pd.read_csv(RESULTS/'moderator_tests.csv'), t], ignore_index=True)
    combined['q_bh_expanded_family'] = np.nan
    for _, group in combined.groupby(['specification', 'covariance']):
        for terms in [['all_interaction'], ['nonlinear_interaction'],
                      ['full_high_minus_low', 'lower_high_minus_low', 'upper_high_minus_low'],
                      ['bend_high_minus_low']]:
            subset = group[group.term.isin(terms)]
            combined.loc[subset.index, 'q_bh_expanded_family'] = core.adjust(subset.p)
    combined.to_csv(RESULTS/'expanded_moderator_tests.csv', index=False)
    alpha = 1.5*(1-z.var(ddof=1).sum()/z.sum(axis=1).var(ddof=1))
    (RESULTS/'author_index_audit.json').write_text(json.dumps({
        'source_definition': 'Author 00_make_analysis_data.R index_definitions luck_effort: chance_success, effort_past, success_control.',
        'orientation': 'Higher score means more perceived efficacy/opportunity; all loadings positive.',
        'pca_source_n': len(data), 'standardized_alpha': float(alpha),
        'first_component_variance_fraction': float(s[0]**2/np.sum(s**2)),
        'post_screen': True, 'expanded_primary_moderator_count': 21,
        'interpretation': 'An effort/opportunity composite, not a validated direct measure of economic security.'}, indent=2), encoding='utf-8')
    cols = ['specification', 'covariance', 'term', 'estimate', 'lo', 'hi', 'p', 'q_bh_expanded_family']
    selected = combined[combined.moderator.eq(NAME) & combined.term.isin([
        'all_interaction', 'full_high_minus_low', 'lower_high_minus_low', 'upper_high_minus_low', 'bend_high_minus_low'])]
    print(selected[cols].round(6).to_string(index=False))


if __name__ == '__main__':
    main()
