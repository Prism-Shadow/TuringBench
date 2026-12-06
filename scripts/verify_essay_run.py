"""Independently bind planned labels, references, generations and frozen judge inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from turingbench.essay_data import count,present
from turingbench.essay_discriminator import frozen,evaluated_rows
from turingbench.io import Invalid,digest,read,sha256

def verify(folder:Path) -> dict:
    plan=frozen(folder/'plan.json');key=frozen(folder/'key.json')
    if plan.get('schema')!='essay-experiment/1' or key['plan_sha256']!=digest(plan) or plan['dataset_sha256']!=digest(plan['samples']):raise Invalid('Experiment schema or dataset binding mismatch')
    expected={};groups={}
    for s in plan['samples']:
        if set(s['blind_ids'])!={'human','ai'}:raise Invalid('Every work needs exactly one human/AI pair')
        if groups.setdefault(s['source_group'],s['split'])!=s['split']:raise Invalid('Source group crosses splits')
        if hashlib.sha256(s['reference_text'].encode()).hexdigest()!=s['reference_sha256']:raise Invalid('Reference SHA mismatch')
        for label,bid in s['blind_ids'].items():
            if label not in ['human','ai'] or bid in expected:raise Invalid('Invalid/duplicate planned blind ID')
            expected[bid]=(s,label)
    gs=read(folder/'generation.json');generation={g['source_id']:g for g in gs}
    if len(generation)!=len(gs) or set(generation)!={s['source_id'] for s in plan['samples']}:raise Invalid('Generation roster differs from plan')
    actual={r['blind_id']:r for r in key['roster']}
    if len(actual)!=len(key['roster']) or actual.keys()!=expected.keys():raise Invalid('Blind roster differs from plan')
    started=frozen(folder/'started.json')
    if started['plan_sha256']!=digest(plan):raise Invalid('Run start is bound to another plan')
    samples={s['source_id']:s for s in plan['samples']}
    calls=0
    for g in gs:
        s=samples[g['source_id']];limits=s['brief']['length']
        prompt=json.dumps(s['brief'],ensure_ascii=False)
        if plan.get('generator_length_instruction'):
            prompt+=f'\n硬性篇幅：正文须有 {limits["minimum"]} 至 {limits["maximum"]} 个汉字、字母或数字（标点空白不计）。目标约 {(limits["minimum"]+limits["maximum"])//2} 字。不要用标点数或token数代替正文字数。'
        attempts=g.get('attempts',[g]);calls+=len(attempts)
        if not attempts or g.get('status')=='started':raise Invalid('Unfinished generation')
        if len(attempts)>plan.get('length_repairs',0)+1:raise Invalid('Undeclared generation repair')
        for index,a in enumerate(attempts):
            if a.get('revision',index)!=index or a.get('status')=='started':raise Invalid('Incomplete or reordered generation attempt')
            if a.get('request_sha256',digest(prompt))!=digest(prompt):raise Invalid('Generation request binding mismatch')
            if a.get('text') is not None:
                if present(a['raw'])!=a['text'] or digest(a['text'])!=a['text_sha256'] or count(a['text'])!=a['character_count']:raise Invalid('Generation attempt body/count/hash mismatch')
                rc=a['receipt'];cfg=plan['generator']
                if rc['prompt_sha256']!=digest({'system':cfg['system'],'prompt':prompt}):raise Invalid('Generator receipt prompt mismatch')
                if any(rc[k]!=cfg[k] for k in ('max_tokens','temperature')):raise Invalid('Generation receipt parameters changed')
                if rc['requested_model']!=plan['provider']['model']:raise Invalid('Generation attempt model changed')
                prompt=json.dumps(s['brief'],ensure_ascii=False)+f'\n上一稿实测只有/达到 {count(a["text"])} 字，要求 {limits["minimum"]}—{limits["maximum"]} 字。请完整重写正文，目标 {(limits["minimum"]+limits["maximum"])//2} 字，不写任何解释，保留共同素材与时代。下方是你自己的上一稿，不是真人参考：\n'+a['text']
            elif a.get('status')!='failed' or index!=len(attempts)-1:raise Invalid('Failed generation cannot trigger an undeclared retry')
        if g.get('text') is not None:
            if present(g['raw'])!=g['text'] or digest(g['text'])!=g['text_sha256']:raise Invalid('Generation body/raw/hash mismatch')
            if g.get('attempts'):
                received=[a for a in attempts if a.get('text') is not None]
                if not received or received[-1]['text']!=g['text']:raise Invalid('Generation is not last completed bounded attempt')
            if g['receipt'].get('requested_model')!=plan['provider']['model']:raise Invalid('Generation provider receipt differs from plan')
    for bid,(s,label) in expected.items():
        r=actual[bid];g=generation[s['source_id']]
        if any(r[k]!=s[k] for k in ['source_id','source_group','split','era_cohort']) or r['label']!=label or r['brief']!=s['brief']:raise Invalid('Label, split or anonymous brief changed')
        text=s['reference_text'] if label=='human' else g.get('text')
        if r['text']!=text:raise Invalid('Swapped article body')
        complete=True if label=='human' else g.get('receipt',{}).get('stop_reason') in ['end_turn','stop']
        length_ok=True if label=='human' else bool(text is not None and s['brief']['length']['minimum']<=count(text)<=s['brief']['length']['maximum'])
        if r['generation_complete']!=complete or r['length_ok']!=length_ok:raise Invalid('Quality gate flags differ from measured evidence')
        comparable=bool(g.get('complete') and g.get('length_ok'))
        if 'pair_comparable' in r and r['pair_comparable']!=comparable:raise Invalid('Pair comparability was modified')
    for role,h in plan['configs'].items():
        config=frozen(folder/(role+'.json'),h)
        if config['role']!=role or config['dataset_sha256']!=plan['dataset_sha256'] or config['provider']!=plan['provider']:raise Invalid('Judge configuration differs from planned role/data/provider')
    predictions=read(folder/'predictions.json')
    calls+=sum(not a['status'].startswith('skipped') for a in predictions)
    if calls>plan['max_calls']:raise Invalid('Call budget exceeded')
    if len(predictions)!=len(expected):raise Invalid('Experiment incomplete; missing planned judgment records')
    for a in predictions:
        if a['blind_id'] not in actual:raise Invalid('Unknown judgment ID')
        r=actual[a['blind_id']]
        should_skip=r['text'] is None or bool(plan.get('skip_unmatched_pairs') and not r.get('pair_comparable'))
        if a['status'].startswith('skipped')!=should_skip:raise Invalid('Skipped or evaluated a pair contrary to the frozen plan')
        if a['status']=='started':raise Invalid('Unfinished judgment')
        if a.get('receipt') and a['receipt'].get('requested_model')!=plan['provider']['model']:raise Invalid('Judge provider receipt differs')
        if a.get('receipt'):
            cfg=frozen(folder/(a['role']+'.json'),plan['configs'][a['role']])
            prompt=json.dumps({'conditions':r['brief'],'article':r['text']},ensure_ascii=False)
            if a['receipt']['prompt_sha256']!=digest({'system':cfg['system'],'prompt':prompt}):raise Invalid('Judge receipt prompt mismatch')
            if any(a['receipt'][k]!=cfg[k] for k in ('max_tokens','temperature')):raise Invalid('Judge receipt parameters changed')
        if a['status']=='validated' and (not a.get('prediction') or not a.get('receipt') or a['receipt']['stop_reason'] not in ['end_turn','stop']):raise Invalid('Validated judgment lacks complete receipt/evidence')
    rows=evaluated_rows(folder)
    return {'verified':True,'planned_articles':len(rows),'actual_calls':calls,'max_calls':plan['max_calls'],'plan_sha256':digest(plan),'validator_sha256':sha256(Path(__file__)),'scope':'Bindings and budgets verified; no assertion of human authorship, preference alignment, model-family independence or classifier accuracy.'}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path);a=p.parse_args()
    try:print(json.dumps(verify(a.folder),ensure_ascii=False,indent=2))
    except Invalid as e:p.exit(1,str(e)+'\n')
