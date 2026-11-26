"""Explore moderators of income and the two-statement wealth zero-sum item.

Run directly in Spyder. Dependencies: numpy, pandas, scipy.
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
from scipy import stats
from scipy.linalg import lstsq

ROOT = Path(__file__).resolve().parent
CORE_PATH = ROOT.parent/'analyze_income_nonlinearity.py'
if not CORE_PATH.exists():
    CORE_PATH = Path(r'D:\zerosumABM_paper\codes\study1_empirical\Chinoy\analyze_income_nonlinearity.py')
_spec = importlib.util.spec_from_file_location('chinoy_wealth_moderator_core', CORE_PATH)
core = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(core)
RESULTS = ROOT/'Results'
AGENCY = ['effort_returns', 'external_control', 'perceived_opportunity']
FOLLOWUPS = AGENCY + ['poverty_persistence', 'government_trust', 'interpersonal_trust',
                      'married_status', 'children_count']
CANDIDATES = [
    ('current_relative_income', 'Current relative household income', 'Economic position', False),
    ('childhood_relative_income', 'Childhood relative household income', 'Economic position', False),
    ('experienced_mobility', 'Experienced upward relative mobility', 'Economic position', False),
    ('job_seeking_unemployment', 'Job-seeking unemployment', 'Economic position', True),
    ('married_status', 'Married', 'Household responsibilities', True),
    ('children_count', 'Number of children', 'Household responsibilities', False),
    ('effort_returns', 'Realized returns to effort', 'Agency and opportunity', False),
    ('external_control', 'Success determined by external forces', 'Agency and opportunity', False),
    ('perceived_opportunity', 'Everyone can succeed economically', 'Agency and opportunity', False),
    ('poverty_persistence', 'Perceived poverty persistence', 'Agency and opportunity', False),
    ('interpersonal_trust', 'Most people can be trusted', 'Trust and social values', True),
    ('government_trust', 'Trust in government', 'Trust and social values', False),
    ('universalism', 'Allocation to socially distant recipients', 'Trust and social values', False),
    ('religion_importance', 'Importance of religion', 'Trust and social values', False),
    ('tradition_importance', 'Importance of tradition', 'Trust and social values', False),
    ('economic_liberalism', 'Economically liberal ideology', 'Context and demographics', False),
    ('urban_residence', 'Urban residence', 'Context and demographics', True),
    ('age_moderator', 'Age', 'Context and demographics', False),
    ('male_gender', 'Male gender', 'Context and demographics', True),
    ('college_attainment', 'Four-year college degree or higher', 'Context and demographics', True)]


def definitions(d):
    d = d.copy()
    d['current_relative_income'] = d.now_relincome.where(d.now_relincome.between(1, 5))
    d['childhood_relative_income'] = d.u18_relincome.where(d.u18_relincome.between(1, 5))
    d['experienced_mobility'] = d.current_relative_income-d.childhood_relative_income
    d['job_seeking_unemployment'] = d.employment.eq(4).astype(float).where(d.employment.isin([1, 2, 3, 4]))
    d['married_status'] = d.married.eq(2).astype(float).where(d.married.isin([1, 2, 3, 4]))
    d['children_count'] = d.children.replace({11.: 10.}).where(d.children.between(0, 11))
    d['effort_returns'] = d.effort_past.where(d.effort_past.between(1, 3))
    d['external_control'] = d.success_nocontrol.where(d.success_nocontrol.between(1, 5))
    d['perceived_opportunity'] = d.chance_success.where(d.chance_success.between(1, 5))
    ladder = d[['poor_'+str(k)+'qt' for k in range(1, 6)]]
    valid_ladder = ladder.ge(0).all(axis=1) & ladder.le(100).all(axis=1) & (ladder.sum(axis=1)-100).abs().le(1)
    d['poverty_persistence'] = d.poor_1qt.where(valid_ladder)/100
    d['interpersonal_trust'] = d.trust.eq(1).astype(float).where(d.trust.isin([1, 2]))
    d['government_trust'] = d.trust_gov.where(d.trust_gov.between(1, 4))
    far = d[['universalism_org_far', 'universalism_us_far']]
    d['universalism'] = far.mean(axis=1, skipna=False).where(far.ge(0).all(axis=1) & far.le(100).all(axis=1))/100
    d['religion_importance'] = d.religion_imp.where(d.religion_imp.between(1, 4))
    d['tradition_importance'] = 11-d.tradition.where(d.tradition.between(1, 10))
    d['economic_liberalism'] = d.liberal.where(d.liberal.between(1, 5))
    d['urban_residence'] = d.urban.eq(2).astype(float).where(d.urban.isin([0, 1, 2]))
    d['age_moderator'] = d.age
    d['male_gender'] = d.male.eq(1).astype(float).where(d.male.isin([0, 1]))
    d['college_attainment'] = d.education.ge(16).astype(float).where(d.education.isin([5, 10, 12, 13, 14, 16, 18, 21]))
    return d


def moderator_scales(d):
    scales = {}
    observed = d[d.wealth_item.notna()]
    for name, label, category, binary in CANDIDATES:
        x = observed[name].dropna()
        mean, sd = x.mean(), x.std(ddof=1)
        low, high = (0., 1.) if binary else (max(x.min(), mean-sd), min(x.max(), mean+sd))
        scales[name] = dict(moderator=name, label=label, category=category, binary=binary,
                            n_observed=len(x), mean=float(mean), sd=float(sd),
                            min=float(x.min()), max=float(x.max()),
                            comparison_low=float(low), comparison_high=float(high),
                            z_low=float(low if binary else (low-mean)/sd),
                            z_high=float(high if binary else (high-mean)/sd))
    return scales


def zscore(x, scale):
    return x if scale['binary'] else (x-scale['mean'])/scale['sd']


def joint_test(model, names, covariance):
    ids = [model['names'].index(name) for name in names]
    b = model['beta'][ids]
    cov = model['cov'][covariance][np.ix_(ids, ids)]
    q = np.linalg.matrix_rank(cov)
    f = float(b@np.linalg.pinv(cov)@b/q)
    return dict(estimate=f, test_df=q, p=float(stats.f.sf(f, q, model['df'][covariance])))


def add_main_if_needed(X, z, name):
    residual = z-lstsq(X.to_numpy(), z, lapack_driver='gelsy')[0]@X.to_numpy().T
    absorbed = np.linalg.norm(residual)/max(np.linalg.norm(z), 1.) < 1e-9
    if not absorbed:
        X[name] = z
    return absorbed


def prediction_vector(model, a, moderator, scale, value, z, bs, bnames, inames, absorbed):
    values = model['X'].mean().to_dict()
    values.update(dict(zip(bnames, bs)))
    values.update(dict(zip(inames, bs*z)))
    if 'moderator_main' in values:
        values['moderator_main'] = z
    # Other jointly estimated agency dimensions are held at their centered means.
    for name in values:
        if name.startswith('aux_'):
            values[name] = 0.
    if absorbed:
        if moderator == 'age_moderator':
            values['age_centered'] = (value-45)/10
            values['age_squared'] = ((value-45)/10)**2
        elif moderator in ['male_gender', 'college_attainment', 'married_status', 'job_seeking_unemployment']:
            prefix = {'male_gender': 'male_', 'college_attainment': 'education_',
                      'married_status': 'extra_married_', 'job_seeking_unemployment': 'extra_employment_'}[moderator]
            group = a[moderator].eq(value)
            for name in values:
                if name.startswith(prefix):
                    values[name] = model['X'].loc[group, name].mean()
        elif moderator == 'children_count' and 'children_control' in values:
            values['children_control'] = value
    return core.vector(model, values)


def fit_one(d, moderator, scales, specification, tests, curves, coverage, coefficients, overlap):
    scale = scales[moderator]
    dd = d[d[moderator].notna()].copy()
    if specification == 'extended_controls':
        dd = dd.dropna(subset=['married', 'employment', 'children_count'])
    if specification == 'mutual_agency':
        dd = dd.dropna(subset=AGENCY)
    if specification == 'ideology_control':
        dd = dd.dropna(subset=['economic_liberalism'])
    if specification == 'subjective_income_control':
        dd = dd.dropna(subset=['current_relative_income'])
    core_spec = specification if specification in ['hq1', 'three_knots', 'ordinal_spacing'] else 'primary'
    a, X, x, knots, bnames, dropped = core.make_frame(dd, 'wealth_item', core_spec)
    if specification == 'extended_controls':
        for source in ['married', 'employment']:
            cats = pd.get_dummies(a[source].astype('string'), prefix='extra_'+source,
                                  drop_first=True, dtype=float)
            X = pd.concat([X, cats], axis=1)
        X['children_control'] = a.children_count
    if specification in ['ideology_control', 'subjective_income_control']:
        other = 'economic_liberalism' if specification == 'ideology_control' else 'current_relative_income'
        X = pd.concat([X, pd.get_dummies(a[other].astype('string'), prefix='extra_'+other,
                                        drop_first=True, dtype=float)], axis=1)
    z = zscore(a[moderator].to_numpy(), scale)
    absorbed = add_main_if_needed(X, z, 'moderator_main')
    bs = core.spline(x, knots)
    inames = ['interaction_'+str(j) for j in range(bs.shape[1])]
    for j, name in enumerate(inames):
        X[name] = bs[:, j]*z
    if specification in ['ideology_control', 'subjective_income_control']:
        oz = zscore(a[other].to_numpy(), scales[other])
        for j in range(bs.shape[1]):
            X['aux_'+other+'_interaction_'+str(j)] = bs[:, j]*oz
    if specification == 'mutual_agency':
        for other in AGENCY:
            if other == moderator:
                continue
            oz = zscore(a[other].to_numpy(), scales[other])
            add_main_if_needed(X, oz, 'aux_'+other+'_main')
            for j in range(bs.shape[1]):
                X['aux_'+other+'_interaction_'+str(j)] = bs[:, j]*oz
    model = core.fit_model(a, X, 'wealth_item')
    assert all(name in model['names'] for name in inames)
    common = dict(moderator=moderator, label=scale['label'], category=scale['category'],
                  specification=specification, n=model['n'], r2=model['r2'],
                  state_clusters=model['clusters'], comparison_low=scale['comparison_low'],
                  comparison_high=scale['comparison_high'])
    halves = a[moderator].gt(a[moderator].median()).astype(int) if not scale['binary'] else a[moderator].astype(int)
    cross = pd.crosstab(a.income_category, halves).reindex(columns=[0, 1], fill_value=0)
    shared = cross.index[cross.min(axis=1).ge(30)]
    coverage.append({**common, 'main_effect_absorbed': absorbed, 'singleton_dropped': dropped,
                     'moderator_income_correlation': float(np.corrcoef(a[moderator], a.income_rank)[0, 1]),
                     'min_income_group_cell': int(cross.min().min()),
                     'overlap_categories_n30': ';'.join(str(int(code)) for code in shared),
                     'max_leverage': model['max_leverage']})
    if specification == 'primary':
        for code, row in cross.iterrows():
            overlap.append({'moderator': moderator, 'income_category': int(code),
                            'low_group_n': int(row[0]), 'high_group_n': int(row[1]),
                            'income_rank': a.loc[a.income_category.eq(code), 'income_rank'].iloc[0],
                            'group_definition': 'binary values' if scale['binary'] else 'median split for coverage only'})
    gradients = {}
    for region, grid in [('full', np.arange(1., 11.)), ('lower', np.arange(1., 6.)), ('upper', np.arange(6., 11.))]:
        centered = grid-grid.mean()
        c = centered@core.spline(grid, knots)/(centered@centered)
        for level in ['low', 'high']:
            gradients[region, level] = core.vector(model, {**dict(zip(bnames, c)),
                                                         **dict(zip(inames, c*scale['z_'+level]))})
    for covariance in ['HC3', 'state_cluster']:
        base = {**common, 'covariance': covariance}
        tests.append({**base, 'term': 'all_interaction', **joint_test(model, inames, covariance)})
        tests.append({**base, 'term': 'nonlinear_interaction', **joint_test(model, inames[1:], covariance)})
        for region in ['full', 'lower', 'upper']:
            for level in ['low', 'high']:
                tests.append({**base, 'term': region+'_slope_'+level,
                              **core.contrast(model, gradients[region, level], covariance)})
            tests.append({**base, 'term': region+'_high_minus_low',
                          **core.contrast(model, gradients[region, 'high']-gradients[region, 'low'], covariance)})
        bend_difference = ((gradients['upper', 'high']-gradients['lower', 'high'])
                           -(gradients['upper', 'low']-gradients['lower', 'low']))
        tests.append({**base, 'term': 'bend_high_minus_low', **core.contrast(model, bend_difference, covariance)})
        # Curves and coefficients are saved for primary and preselected follow-ups.
        for level in ['low', 'high']:
            for xx, basis in zip(np.linspace(1., 10., 181), core.spline(np.linspace(1., 10., 181), knots)):
                v = prediction_vector(model, a, moderator, scale, scale['comparison_'+level],
                                      scale['z_'+level], basis, bnames, inames, absorbed)
                curves.append({**base, 'moderator_level': level, 'income_rank': xx,
                               'within_support': bool(x.min() <= xx <= x.max()),
                               **core.contrast(model, v, covariance)})
        for j, name in enumerate(model['names']):
            coefficients.append({**base, 'term': name,
                                 **core.contrast(model, np.eye(len(model['names']))[j], covariance)})
    # Verify the gradient calculation using separate fitted predictions.
    for region, grid in [('full', np.arange(1., 11.)), ('lower', np.arange(1., 6.)), ('upper', np.arange(6., 11.))]:
        for level in ['low', 'high']:
            predictions = []
            for basis in core.spline(grid, knots):
                v = prediction_vector(model, a, moderator, scale, scale['comparison_'+level],
                                      scale['z_'+level], basis, bnames, inames, absorbed)
                predictions.append(v@model['beta'])
            assert np.isclose(np.polyfit(grid, predictions, 1)[0], gradients[region, level]@model['beta'], atol=1e-9)
    print(moderator, specification, model['n'], flush=True)


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    raw_hash = hashlib.sha256(core.INPUT.read_bytes()).hexdigest()
    raw, d, _, _ = core.load_data()
    d = definitions(d)
    scales = moderator_scales(d)
    pd.DataFrame(scales.values()).to_csv(RESULTS/'moderator_inventory.csv', index=False)
    tests, curves, coverage, coefficients, overlap = [], [], [], [], []
    for name, *_ in CANDIDATES:
        fit_one(d, name, scales, 'primary', tests, curves, coverage, coefficients, overlap)
    for name in FOLLOWUPS:
        for specification in ['hq1', 'three_knots', 'ordinal_spacing', 'extended_controls']:
            fit_one(d, name, scales, specification, tests, curves, coverage, coefficients, overlap)
    for name in AGENCY:
        fit_one(d, name, scales, 'mutual_agency', tests, curves, coverage, coefficients, overlap)
    t = pd.DataFrame(tests)
    t['q_bh_family'] = np.nan
    t['q_bh_region'] = np.nan
    for (_, _), group in t.groupby(['specification', 'covariance']):
        for terms in [['all_interaction'], ['nonlinear_interaction'],
                      ['full_high_minus_low', 'lower_high_minus_low', 'upper_high_minus_low'],
                      ['bend_high_minus_low']]:
            subset = group[group.term.isin(terms)]
            t.loc[subset.index, 'q_bh_family'] = core.adjust(subset.p)
        for term in ['full_high_minus_low', 'lower_high_minus_low', 'upper_high_minus_low']:
            subset = group[group.term.eq(term)]
            t.loc[subset.index, 'q_bh_region'] = core.adjust(subset.p)
    t.to_csv(RESULTS/'moderator_tests.csv', index=False)
    pd.DataFrame(curves).to_csv(RESULTS/'curve_predictions.csv', index=False)
    pd.DataFrame(coefficients).to_csv(RESULTS/'coefficients.csv', index=False)
    pd.DataFrame(coverage).to_csv(RESULTS/'sample_coverage.csv', index=False)
    pd.DataFrame(overlap).to_csv(RESULTS/'income_group_overlap.csv', index=False)
    summaries = []
    for (moderator, specification, covariance), group in t.groupby(['moderator', 'specification', 'covariance'], sort=False):
        first = group.iloc[0]
        row = {k: first[k] for k in ['moderator', 'label', 'category', 'specification', 'covariance',
                                      'n', 'comparison_low', 'comparison_high']}
        for _, r in group.iterrows():
            for col in ['estimate', 'se', 'lo', 'hi', 'p', 'q_bh_family', 'q_bh_region']:
                row[r.term+'_'+col] = r.get(col, np.nan)
        summaries.append(row)
    summary = pd.DataFrame(summaries)
    summary.to_csv(RESULTS/'moderator_summary.csv', index=False)
    assert raw_hash == hashlib.sha256(core.INPUT.read_bytes()).hexdigest()
    audit = {'raw_sha256': raw_hash, 'raw_unchanged': True, 'eligible_n': len(d),
             'outcome': 'wealth_0s_2statement, standardized once as in the preceding analysis',
             'baseline_complete_n': 11627, 'primary_candidates': len(CANDIDATES),
             'model_count': len(coverage), 'gradient_identity_checks': len(coverage)*6,
             'controls': 'Age, age squared; categorical gender, education, race, US-born, party, batch and state.',
             'fdr_primary': '20 joint tests; 20 nonlinear tests; 60 regional differences; 20 bend differences, separate families for each covariance.',
             'followup_fdr': 'Families include every candidate tested under that named follow-up specification.',
             'continuous_comparisons': 'Eligible wealth-item sample mean +/-SD, clipped to observed range, fixed across follow-ups.',
             'inference': 'HC3 primary; state-cluster CR1 sensitivity; all tests two-sided.',
             'selection_context': 'Outcome selected after prior four-outcome shape comparison; older analyses already tested effort and mobility-related variables.',
             'missing_constructs': 'Financial satisfaction and direct liquid-buffer measures absent from supplied replication file.',
             'interpretation': 'Associational moderators; not causal effects or direct measurements of a security threshold.'}
    (RESULTS/'audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    primary = summary[summary.specification.eq('primary') & summary.covariance.eq('HC3')]
    print('\nPRIMARY MODERATOR RESULTS')
    print(primary[['moderator', 'n', 'all_interaction_p', 'all_interaction_q_bh_family',
                   'lower_high_minus_low_estimate', 'lower_high_minus_low_p', 'lower_high_minus_low_q_bh_family',
                   'upper_high_minus_low_estimate', 'upper_high_minus_low_p', 'upper_high_minus_low_q_bh_family']].to_string(index=False))


if __name__ == '__main__':
    main()
