"""Verify income-ZSM nonlinearity in the Chinoy survey replication data.

Run directly in Spyder. Requires numpy, pandas and scipy. Raw data are read only.
"""
from pathlib import Path
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import hashlib
import json
from itertools import product
import numpy as np
import pandas as pd
from scipy import stats
from scipy.linalg import qr, lstsq

ROOT = Path(__file__).resolve().parent
INPUT = Path(r'D:\zerosumABM_paper\codes\datasets\Chinoy2026\data\raw\zs_survey_aer.dta')
RESULTS = ROOT / 'Results'
OUTCOMES = ['pca4', 'income_item', 'wvs_item', 'wealth_item']
ITEMS = ['ethnic_0s', 'trade_0s', 'citizen_0s', 'income_0s']
INCOME_VALUES = [7000, 20000, 32500, 47500, 65000, 87500, 125000, 200000]
KNOTS = np.array([1., 4., 6., 8.])
SPECIFICATIONS = ['primary', 'no_party', 'common', 'hq1', 'three_knots', 'ordinal_spacing']


def spline(x, knots=KNOTS):
    x = np.asarray(x, float)
    a, b = knots[-2:]
    cols = [x]
    for k in knots[:-2]:
        v = np.maximum(x-k, 0)**3
        v -= np.maximum(x-a, 0)**3 * (b-k)/(b-a)
        v += np.maximum(x-b, 0)**3 * (a-k)/(b-a)
        cols.append(v/(knots[-1]-knots[0])**2)
    return np.column_stack(cols)


def adjust(p, method='bh'):
    p = np.asarray(p, float)
    order = np.argsort(p)
    ordered = p[order]
    if method == 'bh':
        z = np.minimum.accumulate((ordered*len(p)/np.arange(1, len(p)+1))[::-1])[::-1]
    else:
        z = np.maximum.accumulate(ordered*np.arange(len(p), 0, -1))
    out = np.empty(len(p))
    out[order] = np.minimum(z, 1.)
    return out


def load_data():
    raw = pd.read_stata(INPUT, convert_categoricals=False)
    d = raw[(raw.complete.eq(1)) & raw.duration.ge(600)
            & (raw.wave.ne(7) | raw.attention_correct.eq(1))].copy()
    values = d[ITEMS].dropna()
    z = (values-values.mean())/values.std(ddof=1)
    u, s, vt = np.linalg.svd(z.to_numpy(), full_matrices=False)
    sign = np.sign(np.corrcoef(u[:, 0]*s[0], z.mean(axis=1))[0, 1])
    d['pca4'] = pd.Series(u[:, 0]*s[0]*sign, index=values.index)
    d['income_item'] = d.income_0s
    d['wvs_item'] = 11-d.wvs_0s
    d['wealth_item'] = d.wealth_0s_2statement
    scales = []
    for outcome in OUTCOMES:
        mean, sd = d[outcome].mean(), d[outcome].std(ddof=1)
        scales.append({'outcome': outcome, 'mean': mean, 'sd': sd,
                       'n_eligible_observed': int(d[outcome].notna().sum())})
        d[outcome] = (d[outcome]-mean)/sd
    d['income_category'] = d.hhincome.map(dict(zip(INCOME_VALUES, range(1, 9))))
    mass = d.income_category.value_counts().sort_index()
    mapping = 1+9*(mass.cumsum()-.5*mass)/mass.sum()
    d['income_rank'] = d.income_category.map(mapping)
    d['age_centered'] = (d.age-45)/10
    d['age_squared'] = d.age_centered**2
    d.loc[d.current_state.eq(''), 'current_state'] = np.nan
    d['hq1'] = d.attcheck.eq(1)
    for name in ['extreme_response_score', 'middle_response_score']:
        cutoff = d.groupby('wave')[name].transform(lambda x: x.quantile(.9))
        d['hq1'] &= d[name].notna() & d[name].le(cutoff)
    assert d.age.between(18, 100).all()
    assert len(mapping) == 8
    assert not any('weight' in name.lower() for name in raw.columns)
    loading = [{'item': item, 'loading': float(value)}
               for item, value in zip(ITEMS, vt[0]*sign)]
    return raw, d, scales, loading


def make_frame(d, outcome, specification):
    cats = ['male', 'education', 'race', 'born_us', 'wave', 'current_state']
    if specification != 'no_party':
        cats.append('democrat')
    needed = cats + ['age_centered', 'age_squared', 'income_rank']
    needed += OUTCOMES if specification == 'common' else [outcome]
    a = d.dropna(subset=needed).copy()
    if specification == 'hq1':
        a = a[a.hq1].copy()
    complete_n = len(a)
    while len(a):
        keep = np.ones(len(a), bool)
        for cat in cats:
            keep &= a[cat].map(a[cat].value_counts()).to_numpy() > 1
        if keep.all():
            break
        a = a.loc[keep].copy()
    X = pd.DataFrame({'intercept': 1., 'age_centered': a.age_centered,
                      'age_squared': a.age_squared}, index=a.index)
    for cat in cats:
        X = pd.concat([X, pd.get_dummies(a[cat].astype('string'), prefix=cat,
                                       drop_first=True, dtype=float)], axis=1)
    knots = np.array([1., 5.5, 10.]) if specification == 'three_knots' else KNOTS
    if specification == 'ordinal_spacing':
        x = 1+9*(a.income_category-1)/7
        knots = 1+9*(np.array([1., 3., 5., 8.])-1)/7
    else:
        x = a.income_rank
    bs = spline(x, knots)
    bnames = ['income_linear']+['income_nonlinear_'+str(i) for i in range(1, bs.shape[1])]
    for j, name in enumerate(bnames):
        X[name] = bs[:, j]
    return a, X, x, knots, bnames, complete_n-len(a)


def fit_model(a, X, outcome):
    xx = X.to_numpy()
    _, rr, pivot = qr(xx, mode='economic', pivoting=True)
    diag = np.abs(np.diag(rr))
    rank = int((diag > diag.max()*max(xx.shape)*np.finfo(float).eps).sum())
    keep = np.sort(pivot[:rank])
    X = X.iloc[:, keep]
    xx = X.to_numpy()
    yy = a[outcome].to_numpy()
    beta = lstsq(xx, yy, lapack_driver='gelsy')[0]
    bread = np.linalg.inv(xx.T@xx)
    resid = yy-xx@beta
    h = np.einsum('ij,ij->i', xx@bread, xx)
    assert h.max() < 1-1e-8
    score = xx*(resid/(1-h))[:, None]
    hc3 = bread@(score.T@score)@bread
    codes, levels = pd.factorize(a.current_state)
    g = len(levels)
    scores = xx*resid[:, None]
    summed = np.zeros((g, len(beta)))
    np.add.at(summed, codes, scores)
    cluster = bread@(summed.T@summed)@bread
    cluster *= g/(g-1)*(len(a)-1)/(len(a)-rank)
    assert np.allclose(beta, bread@xx.T@yy, rtol=1e-6, atol=1e-7)
    return {'beta': beta, 'cov': {'HC3': hc3, 'state_cluster': cluster},
            'df': {'HC3': len(a)-rank, 'state_cluster': g-1}, 'names': list(X.columns),
            'X': X, 'n': len(a), 'clusters': g, 'max_leverage': float(h.max()),
            'r2': float(1-(resid@resid)/np.sum((yy-yy.mean())**2)),
            'cov_min_eigenvalue': float(np.linalg.eigvalsh(hc3).min())}


def vector(m, values):
    return np.array([values.get(name, 0.) for name in m['names']])


def contrast(m, v, covariance):
    b = float(v@m['beta'])
    se = float(np.sqrt(max(v@m['cov'][covariance]@v, 0)))
    critical = stats.t.ppf(.975, m['df'][covariance])
    return dict(estimate=b, se=se, lo=b-critical*se, hi=b+critical*se,
                p=float(2*stats.t.sf(abs(b/se), m['df'][covariance])))


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    raw_hash = hashlib.sha256(INPUT.read_bytes()).hexdigest()
    raw, d, scales, loadings = load_data()
    tests, curves, coefficients, coverage, checks, category_points = [], [], [], [], [], []
    for outcome, specification in product(OUTCOMES, SPECIFICATIONS):
        a, X, x, knots, bnames, singleton_n = make_frame(d, outcome, specification)
        m = fit_model(a, X, outcome)
        common = dict(outcome=outcome, specification=specification, n=m['n'],
                      state_clusters=m['clusters'], r2=m['r2'])
        coverage.append({**common, 'singleton_dropped': singleton_n,
                         'income_min': float(x.min()), 'income_max': float(x.max()),
                         'knots': ';'.join(map(str, knots)),
                         'max_leverage': m['max_leverage'],
                         'cov_min_eigenvalue': m['cov_min_eigenvalue']})
        reference = m['X'].mean().to_dict()
        gradients = {}
        for label, grid in [('lower', np.arange(1., 6.)), ('upper', np.arange(6., 11.)),
                            ('full', np.arange(1., 11.))]:
            centered = grid-grid.mean()
            c = centered@spline(grid, knots)/(centered@centered)
            gradients[label] = vector(m, dict(zip(bnames, c)))
        grids = np.unique(np.concatenate([np.linspace(1, 10, 181), np.arange(1., 11.)]))
        for covariance in ['HC3', 'state_cluster']:
            info = {**common, 'covariance': covariance, 'residual_df': m['df'][covariance]}
            idx = [m['names'].index(name) for name in bnames[1:]]
            bb = m['beta'][idx]
            vv = m['cov'][covariance][np.ix_(idx, idx)]
            test_df = np.linalg.matrix_rank(vv)
            f = float(bb@np.linalg.pinv(vv)@bb/test_df)
            tests.append({**info, 'term': 'nonlinearity', 'estimate': f,
                          'test_df': test_df, 'p': float(stats.f.sf(f, test_df, m['df'][covariance]))})
            for label, v in gradients.items():
                tests.append({**info, 'term': label+'_slope', **contrast(m, v, covariance)})
            tests.append({**info, 'term': 'upper_minus_lower',
                          **contrast(m, gradients['upper']-gradients['lower'], covariance)})
            for name, v in [('change_1_to_5', vector(m, dict(zip(bnames, spline([5.], knots)[0]-spline([1.], knots)[0])))),
                            ('change_6_to_10', vector(m, dict(zip(bnames, spline([10.], knots)[0]-spline([6.], knots)[0]))))]:
                tests.append({**info, 'term': name, **contrast(m, v, covariance)})
            for xx, bs in zip(grids, spline(grids, knots)):
                values = reference.copy()
                values.update(dict(zip(bnames, bs)))
                curves.append({**info, 'income_rank': xx,
                               'within_support': bool(x.min() <= xx <= x.max()),
                               **contrast(m, vector(m, values), covariance)})
            for j, name in enumerate(m['names']):
                coefficients.append({**info, 'term': name,
                                     **contrast(m, np.eye(len(m['names']))[j], covariance)})
        # Verify the saved integer-prediction slope against its analytical contrast.
        for label, grid in [('lower', np.arange(1., 6.)), ('upper', np.arange(6., 11.)),
                            ('full', np.arange(1., 11.))]:
            preds = []
            for bs in spline(grid, knots):
                values = reference.copy()
                values.update(dict(zip(bnames, bs)))
                preds.append(float(vector(m, values)@m['beta']))
            assert np.isclose(np.polyfit(grid, preds, 1)[0], gradients[label]@m['beta'], atol=1e-10)
        checks.append({'outcome': outcome, 'specification': specification, 'qr_verified': True,
                       'all_three_gradients_verified': True})
        if specification == 'primary':
            category_X = X.drop(columns=bnames)
            indicators = pd.get_dummies(a.income_category.astype('Int64').astype('string'),
                                        prefix='income_category', drop_first=True, dtype=float)
            category_X = pd.concat([category_X, indicators], axis=1)
            category_model = fit_model(a, category_X, outcome)
            category_reference = category_model['X'].mean().to_dict()
            for code, g in a.groupby('income_category'):
                vals = category_reference.copy()
                for col in indicators:
                    vals[col] = float(col == 'income_category_'+str(int(code)))
                v = vector(category_model, vals)
                for covariance in ['HC3', 'state_cluster']:
                    category_points.append({'outcome': outcome, 'income_category': int(code),
                                            'income_rank': g.income_rank.iloc[0], 'n_category': len(g),
                                            'covariance': covariance,
                                            **contrast(category_model, v, covariance)})
        print(outcome, specification, m['n'], flush=True)
    t = pd.DataFrame(tests)
    t['q_bh_four'] = np.nan
    t['p_holm_four'] = np.nan
    for term in ['nonlinearity', 'upper_minus_lower']:
        for (_, _), group in t[t.term.eq(term)].groupby(['specification', 'covariance']):
            assert len(group) == 4
            t.loc[group.index, 'q_bh_four'] = adjust(group.p)
            t.loc[group.index, 'p_holm_four'] = adjust(group.p, 'holm')
    t.to_csv(RESULTS/'tests.csv', index=False)
    curves = pd.DataFrame(curves)
    curves.to_csv(RESULTS/'curve_predictions.csv', index=False)
    pd.DataFrame(coefficients).to_csv(RESULTS/'coefficients.csv', index=False)
    pd.DataFrame(coverage).to_csv(RESULTS/'sample_coverage.csv', index=False)
    pd.DataFrame(scales).to_csv(RESULTS/'outcome_scales.csv', index=False)
    pd.DataFrame(loadings).to_csv(RESULTS/'pca_loadings.csv', index=False)
    pd.DataFrame(checks).to_csv(RESULTS/'checks.csv', index=False)
    pd.DataFrame(category_points).to_csv(RESULTS/'adjusted_category_points.csv', index=False)
    summary = []
    for (outcome, specification, covariance), group in t.groupby(['outcome', 'specification', 'covariance'], sort=False):
        row = {'outcome': outcome, 'specification': specification, 'covariance': covariance,
               'n': int(group.n.iloc[0]), 'r2': group.r2.iloc[0]}
        for _, r in group.iterrows():
            for field in ['estimate', 'se', 'lo', 'hi', 'p', 'q_bh_four', 'p_holm_four']:
                row[r.term+'_'+field] = r.get(field, np.nan)
        summary.append(row)
    summary = pd.DataFrame(summary)
    summary.to_csv(RESULTS/'summary.csv', index=False)
    counts = []
    for (batch, code), g in d.groupby(['wave', 'income_category']):
        row = {'wave': int(batch), 'income_category': int(code), 'n': len(g),
               'income_rank': g.income_rank.iloc[0], 'income_code_dollars': g.hhincome.iloc[0]}
        row.update({outcome+'_observed': int(g[outcome].notna().sum()) for outcome in OUTCOMES})
        counts.append(row)
    pd.DataFrame(counts).to_csv(RESULTS/'income_coverage_by_batch.csv', index=False)
    assert raw_hash == hashlib.sha256(INPUT.read_bytes()).hexdigest()
    audit = {'raw_n': len(raw), 'eligible_n': len(d), 'raw_sha256': raw_hash,
             'duplicate_responseid_eligible': int(d.responseid.duplicated().sum()),
             'no_supplied_weights': True, 'primary_controls': ['age', 'age squared', 'gender', 'education',
                 'race', 'US-born status', 'party identification', 'survey batch', 'state'],
             'income_rank': 'Unweighted mid-CDF in the eligible source sample, scaled 1-10, fixed across outcomes and samples.',
             'outcome_orientation': {'pca4': 'positive loadings on all four zero-sum items',
                 'income_item': 'income_0s', 'wvs_item': '11 - wvs_0s',
                 'wealth_item': 'wealth_0s_2statement; higher indicates zero-sum, consistent with author inconsistency flags'},
             'outcome_scaling': 'Standardized once in eligible source sample; PCA coefficients treated as fixed.',
             'primary_inference': 'HC3, residual t/F; state-cluster CR1 provided separately.',
             'fdr': 'Four nonlinear tests and four upper-minus-lower tests, separate BH/Holm families within each specification/covariance.',
             'gradients': 'OLS slope through five integer predictions at ranks 1-5 or 6-10, with direct covariance-aware difference.',
             'exploratory': 'Earlier October 2026 results were inspected before this verification; protocol records this.',
             'checks': '28 QR checks, including four category-indicator fits; 72 plotted-gradient checks; singleton handling; unchanged raw hash.',
             'interpretation': 'Nonlinearity and the predicted direction of segment differences are distinct hypotheses.'}
    (RESULTS/'audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    primary = summary[summary.specification.eq('primary') & summary.covariance.eq('HC3')]
    print('\nPRIMARY RESULTS')
    print(primary[['outcome', 'n', 'nonlinearity_p', 'nonlinearity_q_bh_four',
                   'lower_slope_estimate', 'upper_slope_estimate',
                   'upper_minus_lower_estimate', 'upper_minus_lower_p']].to_string(index=False))


if __name__ == '__main__':
    main()
