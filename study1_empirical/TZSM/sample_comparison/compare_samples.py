"""Audit MTurk versus US s13 income-shape estimates without changing manuscripts."""
from pathlib import Path
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import sys
sys.dont_write_bytecode = True
import importlib.util
import json
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent
HELPER = ROOT.parent / 'analyze.py'
_spec = importlib.util.spec_from_file_location('tzsm_sample_comparison_core', HELPER)
core = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(core)
SETTINGS = ['original', 'unweighted_original_rank', 'unweighted_recomputed_rank',
            'unweighted_recomputed_rank_without_age']


def main():
    out = ROOT / 'Results'
    out.mkdir(parents=True, exist_ok=True)
    records, models, vectors, demographics, ranks = [], {}, {}, [], []
    names = ['income_linear', 'income_nonlinear_1', 'income_nonlinear_2']
    for sample in ['s1a', 's13']:
        raw, original = core.canonical(sample)
        complete = (core.controls(original).notna().all(axis=1)
                    & original.economic.notna() & original.income_rank.notna()
                    & original.weight.gt(0))
        good = original.loc[complete]
        demographics.append({'sample': sample, 'raw_n': len(raw), 'analytic_n': len(good),
                             'age_min': good.age.min(), 'age_max': good.age.max(),
                             'age_median_raw': good.age.median(), 'income_codes': good.income.nunique(),
                             'economic_mean': good.economic.mean(), 'economic_sd': good.economic.std(),
                             'weight_min': good.weight.min(), 'weight_max': good.weight.max(),
                             'kish_n': good.weight.sum()**2 / (good.weight @ good.weight)})
        dd = original.copy()
        dd['unweighted_rank'] = core.rank_income(dd.income)
        for code, g in dd.loc[complete].groupby('income'):
            ranks.append({'sample': sample, 'income_code': code, 'n': len(g),
                          'original_rank': g.income_rank.iloc[0],
                          'unweighted_rank': g.unweighted_rank.iloc[0],
                          'weight_mean': g.weight.mean(),
                          'economic_mean': g.economic.mean(),
                          'economic_weighted_mean': np.average(g.economic, weights=g.weight)})
        for setting in SETTINGS:
            d = original.copy()
            if 'recomputed' in setting:
                # Compute ranks before complete-case restriction, as in the original analysis.
                d['income_rank'] = core.rank_income(d.income)
            d = d.loc[complete].copy()
            if 'without_age' in setting:
                d = d.drop(columns='age')
            X = core.controls(d)
            bs = core.spline(d.income_rank)
            for j, name in enumerate(names):
                X[name] = bs[:, j]
            m = core.fit(d.economic, X, d.weight if setting == 'original' else None)
            models[sample, setting] = m
            r = {'sample': sample, 'setting': setting, 'n': m['n'], 'kish_n': m['neff'],
                 'nonlinear_p': core.wald(m, names[1:])['p']}
            gradients = {}
            for label, grid in [('lower', np.arange(1., 6.)), ('upper', np.arange(6., 11.))]:
                z = grid - grid.mean()
                v = core.vector(m, dict(zip(names, z @ core.spline(grid) / (z @ z))))
                gradients[label] = v
                for k, value in core.contrast(m, v).items():
                    r[label + '_' + k] = value
            v = gradients['upper'] - gradients['lower']
            vectors[sample, setting] = v
            for k, value in core.contrast(m, v).items():
                r['difference_' + k] = value
            records.append(r)
    comparisons = []
    for setting in SETTINGS:
        a, b = [models[sample, setting] for sample in ['s1a', 's13']]
        va, vb = [vectors[sample, setting] for sample in ['s1a', 's13']]
        delta = float(va @ a['beta'] - vb @ b['beta'])
        se = float(np.sqrt(va @ a['cov'] @ va + vb @ b['cov'] @ vb))
        comparisons.append({'setting': setting, 'term': 'difference_in_segment_contrasts',
                            'estimate': delta, 'se': se, 'lo': delta - 1.96 * se,
                            'hi': delta + 1.96 * se,
                            'p': 2 * stats.norm.sf(abs(delta / se))})
        ia = [a['names'].index(name) for name in names]
        ib = [b['names'].index(name) for name in names]
        delta = a['beta'][ia] - b['beta'][ib]
        cov = a['cov'][np.ix_(ia, ia)] + b['cov'][np.ix_(ib, ib)]
        for indices, label in [([0, 1, 2], 'whole_income_shape'),
                               ([1, 2], 'nonlinear_component')]:
            vals = delta[indices]
            vc = cov[np.ix_(indices, indices)]
            chi2 = float(vals @ np.linalg.inv(vc) @ vals)
            comparisons.append({'setting': setting, 'term': label, 'estimate': chi2,
                                'test_df': len(indices), 'p': stats.chi2.sf(chi2, len(indices))})
    results = pd.DataFrame(records)
    results.to_csv(out / 'within_sample_specifications.csv', index=False)
    pd.DataFrame(comparisons).to_csv(out / 'between_sample_tests.csv', index=False)
    pd.DataFrame(demographics).to_csv(out / 'sample_descriptives.csv', index=False)
    pd.DataFrame(ranks).to_csv(out / 'income_rank_audit.csv', index=False)
    assert results[results['sample'].eq('s1a')].n.eq(811).all()
    assert results[results['sample'].eq('s13')].n.eq(2160).all()
    audit = {'purpose': 'Explain known differences, not select a significant specification.',
             'comparison': 'Independent MTurk 2018 recruitment versus i360/Populace 2023 recruitment.',
             'outcome': 'Original complete three-item economic-ZSM mean, 1-7.',
             'same_methods': 'Four-knot RCS (1,4,6,8), HC3, same gradient definitions.',
             'controls': 'Age plus age squared for s1a; categorical age groups for s13; categorical sex, education, race and ideology.',
             'fixed_complete_cases': {'s1a': 811, 's13': 2160},
             'rank_note': 'Original unweighted s13 sensitivity retained survey-weighted income ranks; recomputed-rank sensitivity changes both rank construction and regression weights.',
             'between_sample_inference': 'Independent-sample asymptotic Wald contrasts; within-sample relative-income axes, not matched dollar-income intervals.',
             'no_age_specification': 'Diagnostic only, with exactly the original complete cases retained.',
             'causal_limit': 'Sample source and survey year are confounded; this audit cannot assign their separate causal contributions.',
             'paper_source': 'Andrews Fearon and Goetz (2024), Appendix A; doi:10.1037/pspa0000404',
             'fallacy_audit': '11/11 patterns reviewed; pertinent: selection, specification dependence, significance-versus-difference, causal attribution. No causal source/year claim is made.'}
    (out / 'audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    print(results[['sample', 'setting', 'n', 'nonlinear_p', 'lower_estimate',
                   'upper_estimate', 'difference_estimate', 'difference_p']].to_string(index=False))
    print(pd.DataFrame(comparisons).to_string(index=False))


if __name__ == '__main__':
    main()
