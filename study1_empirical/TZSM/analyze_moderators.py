"""Transparent composite-level moderator scan of public TZSM data.

Run in Spyder or with Python. Requires analyze.py, numpy, pandas and scipy.
The manuscript, raw data, and earlier exploratory results are not modified.
"""
from pathlib import Path
import sys
sys.dont_write_bytecode = True
import json
import hashlib
import numpy as np
import pandas as pd
import analyze as core

OUTPUT_DIR = Path(__file__).resolve().parent / 'Results'
BS = ['income_linear', 'income_nonlinear_1', 'income_nonlinear_2']
INTER = [c + '_by_moderator' for c in BS]
GRIDS = {'full': np.arange(1., 11.), 'lower': np.arange(1., 6.),
         'upper': np.arange(6., 11.)}

# Candidate composites are fixed before fitting. Do not scan individual items.
TRAITS = [('O', 'Openness'), ('C', 'Conscientiousness'), ('E', 'Extraversion'),
          ('A', 'Agreeableness'), ('N', 'Neuroticism')]
COMP = [('comp_hyper_mean', 'Win-at-all-costs competitiveness'),
        ('comp_dev_mean', 'Self-developmental competitiveness'),
        ('comp_lack_mean', 'Lack of interest in competition'),
        ('comp_anx_mean', 'Anxiety-driven competition avoidance')]
WORLD = [('p_changing', 'Changing world'), ('p_interconnected', 'Interconnected world'),
         ('p_abundant', 'Abundant world'), ('p_hierarchical', 'Hierarchical world'),
         ('p_just', 'Just world'), ('p_cooperative', 'Cooperative world'),
         ('p_improvable', 'Improvable world'), ('p_harmless', 'Harmless world')]


def tasks():
    out = []
    def add(sample, outcome, column, label, group, role='trait_or_context'):
        out.append(dict(sample=sample, outcome=outcome, moderator=column,
                        label=label, group=group, role=role))
    for c, label in [('sdo_mean', 'Social dominance orientation'),
                     ('need_for_closure_mean', 'Need for cognitive closure'),
                     ('household', 'Household size'), ('wage.earners', 'Number of earners')]:
        add('s1a', 'economic', c, label, 'Economic or cognitive context')
    for c, label in COMP + TRAITS:
        add('s13', 'economic', c, label, 'Competition orientation' if c.startswith('comp_') else 'Personality')
    for c, label in TRAITS + WORLD:
        add('s6', 'general', c, label, 'Personality' if len(c) == 1 else 'World beliefs')
    add('s6', 'general', 'cooperation_under_scarcity_mean',
        'Support for cooperation under scarcity', 'Strategic attitudes', 'potentially_endogenous_attitude')
    add('s10', 'general', 'SWL', 'Life satisfaction', 'Well-being')
    add('s10', 'general', 'scarcity_cooperation_mean',
        'Support for cooperation under scarcity', 'Strategic attitudes', 'potentially_endogenous_attitude')
    add('s2', 'general', 'Socioeconomic Status', 'Subjective social status', 'Economic context')
    add('s2_T2', 'general', 'unemployed', 'Current unemployment', 'Economic context')
    return out


def load_data():
    data = {s: core.canonical(s)[1] for s in ['s1a', 's13', 's6', 's10', 's2']}
    raw = pd.read_csv(core.DATA_DIR / 's2.csv')
    d = data['s2'].copy()
    d['general'] = core.numeric(raw['zsm_mean_T2'])
    d['income'] = core.numeric(raw['income_T2'])
    d['income_rank'] = core.rank_income(d['income'])
    d['age'] = core.numeric(raw['age_T2'])
    d['education'] = core.numeric(raw['education_T2'])
    d['sex'] = raw['sex_T2'].combine_first(raw['sex'])
    data['s2_T2'] = d
    return data


def build_model(d, outcome, column, specification='primary', peers=()):
    d = d.copy()
    if specification == 'pool_sparse_categories':
        for col in ['sex', 'education', 'race', 'ideology']:
            if col in d:
                count=d[col].value_counts()
                small=count.index[count < 10]
                d[col]=d[col].astype('string').where(~d[col].isin(small),'Pooled sparse categories')
    w = d['weight'].copy()
    if specification == 'unweighted':
        w[:] = 1.
    x = d['income_rank'].copy()
    if specification == 'category_spacing':
        x = 1 + 9 * (d['income'] - d['income'].min()) / (d['income'].max() - d['income'].min())
    knots = np.array([1., 5., 10.]) if specification == 'three_knots' else core.KNOTS
    base = core.controls(d)
    y = d[outcome].copy()
    if specification == 'omit_highest_income_code':
        y = y.where(d['income'] < d['income'].max())
    z = core.numeric(d[column])
    valid = y.notna() & np.isfinite(base).all(axis=1) & x.notna() & z.notna() & w.gt(0)
    mean = np.average(z[valid], weights=w[valid])
    sd = np.sqrt(np.average((z[valid] - mean)**2, weights=w[valid]))
    binary = set(z.dropna().unique()).issubset({0, 1})
    zz = z if binary else (z - mean) / sd
    basis = core.spline(x, knots)
    bs = BS[:basis.shape[1]]
    interactions = [c + '_by_moderator' for c in bs]
    X = base.copy()
    X['moderator'] = zz
    for j, c in enumerate(bs):
        X[c] = basis[:, j]
        X[c + '_by_moderator'] = basis[:, j] * zz
    if specification == 'ideology_interactions':
        for col in base.columns:
            if col.startswith('ideology_'):
                for j, b in enumerate(bs):
                    X[b+'_by_'+col] = basis[:,j]*base[col]
    if specification in ['peer_main_effects', 'peer_interactions', 'domain_interactions']:
        for c in peers:
            if c == column:
                continue
            v = core.numeric(d[c])
            good = valid & v.notna()
            av = np.average(v[good], weights=w[good])
            vsd = np.sqrt(np.average((v[good] - av)**2, weights=w[good]))
            vv = (v - av) / vsd
            X['peer_' + c] = vv
            if specification in ['peer_interactions', 'domain_interactions']:
                for j, b in enumerate(bs):
                    X[b + '_by_peer_' + c] = basis[:, j] * vv
    m = core.fit(y, X, w)
    meta = dict(moderator_mean=float(mean), moderator_sd=float(sd), binary=binary,
                comparison='1_minus_0' if binary else 'plus1_minus_minus1_SD',
                n=m['n'], kish_n=m['neff'], r2=m['r2'], max_leverage=m['max_leverage'],
                income_support_min=float(x[m['mask']].min()),
                income_support_max=float(x[m['mask']].max()),
                low_income_n=int((x[m['mask']] <= 5).sum()),
                high_income_n=int((x[m['mask']] >= 6).sum()))
    return m, meta, knots, bs, interactions


def evaluate(task, d, specification='primary', peers=(), family='scan'):
    m, meta, knots, bs, interactions = build_model(d, task['outcome'], task['moderator'], specification, peers)
    common = {**task, **meta, 'specification': specification, 'family': family}
    tests = []
    def put(term, val):
        tests.append({**common, 'term': term, **val})
    put('joint_interaction', core.wald(m, interactions))
    low, high = (0., 1.) if meta['binary'] else (-1., 1.)
    gradients = {}
    for region, grid in GRIDS.items():
        c = (grid-grid.mean()) @ core.spline(grid, knots) / np.sum((grid-grid.mean())**2)
        v = core.vector(m, dict(zip(bs, c)))
        vi = core.vector(m, dict(zip(interactions, c)))
        gradients[region] = vi * (high-low)
        put(region + '_low', core.contrast(m, v+low*vi))
        put(region + '_high', core.contrast(m, v+high*vi))
        put(region + '_difference', core.contrast(m, vi*(high-low)))
    put('upper_minus_lower_difference', core.contrast(m, gradients['upper']-gradients['lower']))
    put('moderator_at_rank5', core.contrast(m, core.vector(m, {
        'moderator': high-low,
        **dict(zip(interactions, core.spline([5.], knots)[0]*(high-low)))})))
    predictions = []
    reference = np.average(m['X'], axis=0, weights=m['w'])
    xx = np.linspace(1., 10., 181)
    for level, value in [('low', low), ('high', high)]:
        for x, b in zip(xx, core.spline(xx, knots)):
            vals = dict(zip(m['names'], reference))
            vals['moderator'] = value
            vals.update(dict(zip(bs, b)))
            vals.update(dict(zip(interactions, b*value)))
            predictions.append({**common, 'level': level, 'income_rank': x,
                                'within_support':meta['income_support_min'] <= x <= meta['income_support_max'],
                                **core.contrast(m, core.vector(m, vals))})
    coefficients = [{**common, 'term': c, **core.contrast(m, np.eye(len(m['names']))[j])}
                    for j, c in enumerate(m['names'])]
    return tests, predictions, coefficients


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data = load_data()
    alltests, predictions, coefficients = [], [], []
    for task in tasks():
        t, p, c = evaluate(task, data[task['sample']])
        alltests.extend(t); predictions.extend(p); coefficients.extend(c)
    # Parallel general-ZSM results are outcome sensitivity, not independent samples.
    for task in tasks():
        if task['outcome'] == 'economic':
            task = {**task, 'outcome': 'general'}
            t, p, c = evaluate(task, data[task['sample']], family='alternative_outcome')
            alltests.extend(t); predictions.extend(p); coefficients.extend(c)
    # Hostile attribution is a simultaneous task outcome, analyzed separately.
    for outcome in ['economic', 'general']:
        task = dict(sample='s1a', outcome=outcome, moderator='Hostile.Bias.Mean',
                    label='Hostile attribution bias', group='Attribution task', role='potentially_endogenous_outcome')
        t, p, c = evaluate(task, data['s1a'], family='secondary_association')
        alltests.extend(t); predictions.extend(p); coefficients.extend(c)
    # Apply the same predetermined sensitivity suite to every tested moderator.
    for task in tasks():
        peers = []
        if task['sample'] == 's13':
            peers = [c for c, _ in COMP+TRAITS]
        if task['sample'] == 's6':
            peers = [c for c, _ in TRAITS+WORLD] + ['cooperation_under_scarcity_mean']
        if task['sample'] == 's1a':
            peers = ['sdo_mean', 'need_for_closure_mean', 'household', 'wage.earners']
        if task['sample'] == 's10':
            peers = ['SWL', 'scarcity_cooperation_mean']
        suite = ['unweighted', 'three_knots', 'category_spacing', 'omit_highest_income_code',
                 'pool_sparse_categories']
        if 'ideology' in data[task['sample']]:
            suite.append('ideology_interactions')
        if peers:
            suite += ['peer_main_effects', 'peer_interactions']
        for spec in suite:
            t, _, c = evaluate(task, data[task['sample']], spec, peers, family='sensitivity')
            alltests.extend(t); coefficients.extend(c)
        # Additional correlated-domain diagnostic, specified after the broad scan.
        # In s13, all Big Five main effects are retained when competition-domain
        # interactions are tested; the inverse applies for personality traits.
        if task['sample'] == 's13':
            domain = [c for c, _ in (COMP if task['moderator'].startswith('comp_') else TRAITS)]
            other = [c for c, _ in (TRAITS if task['moderator'].startswith('comp_') else COMP)]
            dd = data['s13'].copy()
            # build_model's peer set includes only domain interaction terms;
            # other-domain main effects are added as canonical control columns.
            m, meta, knots, bs, inter = build_model(dd, task['outcome'], task['moderator'], 'domain_interactions', domain)
            xx=m['X'].reindex(dd.index).copy()
            for col in other: xx['other_'+col]=core.numeric(dd[col])
            mm=core.fit(dd[task['outcome']],xx,dd['weight'])
            common={**task,**meta,'specification':'domain_interactions','family':'sensitivity'}
            alltests.append({**common,'term':'joint_interaction',**core.wald(mm,inter)})
            for region, grid in GRIDS.items():
                c=(grid-grid.mean())@core.spline(grid,knots)/np.sum((grid-grid.mean())**2)
                alltests.append({**common,'term':region+'_difference',
                                 **core.contrast(mm,core.vector(mm,dict(zip(inter,2*c))))})
    tests = pd.DataFrame(alltests)
    tests['q_joint_family'] = np.nan
    tests['q_gradient_family'] = np.nan
    tests['q_joint_all_primary_outcomes'] = np.nan
    for family in ['scan', 'alternative_outcome', 'secondary_association']:
        sel = tests.family.eq(family) & tests.term.eq('joint_interaction')
        tests.loc[sel, 'q_joint_family'] = core.fdr(tests.loc[sel, 'p'])
        sel = tests.family.eq(family) & tests.term.isin([r+'_difference' for r in GRIDS])
        tests.loc[sel, 'q_gradient_family'] = core.fdr(tests.loc[sel, 'p'])
    sel = tests.family.isin(['scan','alternative_outcome']) & tests.term.eq('joint_interaction')
    tests.loc[sel, 'q_joint_all_primary_outcomes'] = core.fdr(tests.loc[sel, 'p'])
    for frame, name in [(tests, 'tests'), (pd.DataFrame(predictions), 'curves'),
                        (pd.DataFrame(coefficients), 'coefficients')]:
        frame.to_csv(OUTPUT_DIR / ('moderator_scan_'+name+'.csv'), index=False)
    summary = tests.loc[tests.family.eq('scan') & tests.term.eq('joint_interaction')].copy()
    for term in ['full_low','full_high','full_difference','lower_difference','upper_difference','upper_minus_lower_difference']:
        v=tests.loc[tests.family.eq('scan') & tests.term.eq(term),
                    ['sample','outcome','moderator','estimate','lo','hi','p','q_gradient_family']]
        v=v.rename(columns={c:term+'_'+c for c in ['estimate','lo','hi','p','q_gradient_family']})
        summary=summary.merge(v,on=['sample','outcome','moderator'],validate='1:1')
    summary.sort_values('p').to_csv(OUTPUT_DIR/'moderator_scan_summary.csv',index=False)
    counts=tests.groupby(['family','specification']).size().to_dict()
    validation={'primary_tests':len(summary), 'all_tests':len(tests),
                'primary_joint_FDR_05':int(summary.q_joint_family.lt(.05).sum()),
                'expanded_family_joint_FDR_05':int(summary.q_joint_all_primary_outcomes.lt(.05).sum()),
                'raw_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in core.DATA_DIR.glob('*.csv')},
                'test_counts':{str(k):int(v) for k,v in counts.items()},
                'exclusions':['s3: age unavailable without selected follow-up linkage',
                              's8/s9: income-category coding not harmonized',
                              's10 health and ingroup identification: scale endpoints or reference group not verified',
                              'post-game trust/fairness: outcomes of focal game, not upstream traits',
                              'income-by-vignette condition: outside this composite-level income moderation scan']}
    (OUTPUT_DIR/'moderator_scan_validation.json').write_text(json.dumps(validation,indent=2),encoding='utf-8')
    print(summary[['sample','outcome','moderator','n','p','q_joint_family',
                   'full_difference_estimate','full_difference_p','full_difference_q_gradient_family']].to_string(index=False))
    print('Saved',len(tests),'tests; primary candidates:',len(summary))


if __name__ == '__main__':
    main()
