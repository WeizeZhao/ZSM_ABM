"""Audit public author code and build an evidence/novelty ledger.

The downloaded R sources are a read-only provenance archive, not our analyses.
An absence claim is limited to the audited paper sections, SI, and public code.
"""
from pathlib import Path
import json
import hashlib
import re
import pandas as pd

ROOT = Path(__file__).resolve().parent
SOURCES = ROOT / 'SourceDocumentation'
RESULTS = ROOT / 'Results'
IDS = {'1183972':1, '1183973':2, '1183974':3, '1183975':4,
       '1183948':5, '1183978':6, '1183988':7, '1183946':8, '1183947':9}


def classify(sample, moderator):
    if moderator.startswith('comp_'):
        return ('原文Study 5b已比较四种竞争取向与ZSM的关系；不是新的变量发现。',
                ['1183948'], 'competition orientations and their mutual main-effect regressions')
    if moderator in ['O','C','E','A','N']:
        return ('原文Study 3及Study 4、5的相关/回归已纳入大五人格；不将人格与ZSM的关联称为新发现。',
                ['1183974','1183975','1183948'], 'personality correlations and additive controls; no income-by-trait curve')
    if moderator.startswith('p_'):
        return ('原文Study 3已研究这些世界信念与一般ZSM的关系，并纳入联合回归。',
                ['1183974','1183948'], 'primal-world-belief main associations and additive controls')
    if moderator == 'sdo_mean':
        return ('原文Study 5c已报告社会支配倾向与一般/经济零和信念的关联，并控制收入及政治取向。',
                ['1183948'], 'Study 5c main association, including the distinction between general and economic ZSM')
    if moderator == 'need_for_closure_mean':
        return ('认知闭合需要已在原文Study 4、7中作为认知特质/控制变量使用。',
                ['1183975','1183988'], 'cognitive-style measures and additive controls')
    if 'scarcity' in moderator:
        return ('原文Study 5a或8已报告ZSM与短缺情境下支持合作的关系；该变量不是实际短缺暴露。',
                ['1183948' if sample=='s6' else '1183946'], 'strategic preference for cooperation under scarcity')
    if moderator == 'unemployed':
        return ('原文Study 8已将就业状态作为疫情合作分析的控制变量；未见失业调节收入-ZSM曲线的报告。',
                ['1183946'], 'unemployment as a control for COVID cooperation outcomes')
    if moderator == 'SWL':
        return ('公开数据含生活满意度；核查的原文相关章节和九份代码未见它作为收入-ZSM调节项。',
                ['1183946'], 'available variable, not a focal published income moderation result')
    return ('公开数据含此人口经济变量；未在已核查材料中发现其收入-ZSM调节分析。',
            ['1183948' if sample=='s1a' else '1183946'], 'available demographic/economic variable; moderation not identified')


def main():
    RESULTS.mkdir(exist_ok=True)
    source_records=[]
    for sid, study in IDS.items():
        p=SOURCES/(sid+'_code.R')
        code=p.read_text(encoding='utf-8')
        lines=code.splitlines()
        income=[(i+1,t.strip()) for i,t in enumerate(lines)
                if 'income' in t.lower() and not t.lstrip().startswith('#')]
        # Also inspect across line breaks; whitespace has no semantic role here.
        flat=' '.join(t for t in lines if not t.lstrip().startswith('#'))
        patterns=[r'income\w*\s*\)?\s*[\*:]',
                  r'[\*:]\s*(?:scale\s*\(\s*)?\w*\$?income',
                  r'(?:rcs|poly|ns|bs|spline)\s*\([^)]*income',
                  r'income\w*\s*\^\s*[2-9]']
        matches=[m.group(0) for pat in patterns for m in re.finditer(pat,flat,re.I)]
        source_records.append(dict(study=study,url='https://rpubs.com/andrewsfearon/'+sid,
                                   file=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                                   income_code_line_numbers=[i for i,_ in income],
                                   income_interaction_or_nonlinear_pattern_matches=matches))
    summary=pd.read_csv(RESULTS/'moderator_scan_summary.csv')
    rows=[]
    for r in summary.itertuples():
        prior,ids,evidence=classify(r.sample,r.moderator)
        code_refs=[]
        for sid in ids:
            lines=(SOURCES/(sid+'_code.R')).read_text(encoding='utf-8').splitlines()
            patterns=[r.moderator]
            if len(r.moderator)==1:patterns=[r'\$'+r.moderator+r'\b',r'\b'+r.moderator+r'\b']
            nums=[i+1 for i,t in enumerate(lines) if any(re.search(p,t) for p in patterns)]
            code_refs.append((sid+'_code.R:'+','.join(map(str,nums[:20]))))
        rows.append(dict(sample=r.sample,outcome=r.outcome,moderator=r.moderator,label=r.label,
                         prior_article_coverage=prior,prior_evidence_type=evidence,
                         original_income_moderation='未在核查的相关正文、补充材料和九份公开分析代码中发现对应检验',
                         current_evidence='本次新增的非线性收入交互/分段梯度二次分析；不等于全领域首次发现',
                         joint_p=r.p,joint_q_31=r.q_joint_family,
                         source_urls='; '.join('https://rpubs.com/andrewsfearon/'+sid for sid in ids),
                         archived_code_locations='; '.join(code_refs)))
    pd.DataFrame(rows).to_csv(RESULTS/'moderator_scan_novelty_audit.csv',index=False,encoding='utf-8-sig')
    (RESULTS/'moderator_scan_source_audit.json').write_text(json.dumps({
        'article':'Andrews Fearon & Gotz (2024), The zero-sum mindset, JPSP 127, 758-795',
        'doi':'https://doi.org/10.1037/pspa0000404',
        'supplement':'https://supp.apa.org/psycarticles/supplemental/pspa0000404/pspa0000404.pdf',
        'article_sections_checked':['Study 3','Study 4 (including Table 10)','Study 5','Study 7','Study 8','Table 21'],
        'important_scope_note':'The final article Table 21 mentions general demographic moderation checks. We do not claim that its authors never considered demographic moderation. No matching nonlinear income-by-candidate test was identified in the audited materials.',
        'sources':source_records},ensure_ascii=False,indent=2),encoding='utf-8')
    print('Audited nine author analysis documents; ledger rows:',len(rows))
    print('Income interaction/nonlinear code matches:',sum(len(r['income_interaction_or_nonlinear_pattern_matches']) for r in source_records))


if __name__=='__main__':
    main()
