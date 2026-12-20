"""Replay the bounded Q v2 experiment without making model calls."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
if '--code-root' in sys.argv:
    sys.path.insert(0,str(Path(sys.argv[sys.argv.index('--code-root')+1]).resolve()))
from turingbench import essay_quality as q
from turingbench.essay_data import bounds, load, present
from turingbench.essay_generator import draft_prompt, objective
from turingbench.essay_discriminator import frozen
from turingbench.io import Invalid,digest,read,sha256,write


def verify_group(folder, config, root=ROOT):
    plan=frozen(folder/'plan.json');data=frozen(folder/'dataset.json',plan['dataset_sha256'])
    group=plan['group'];size={'regression':7,'controlled':12,'fresh':4}.get(group)
    if folder.name!=group or len(data['items'])!=size or plan['max_calls']!=size*(2 if group=='fresh' else 1):
        raise Invalid('Changed group size or budget')
    if plan['version_sha256']!=digest(config) or frozen(folder/'started.json')['plan_sha256']!=digest(plan):
        raise Invalid('Version or start binding changed')
    ids=[i['id'] for i in data['items']]
    if len(set(ids))!=size or ids!=plan['items']:raise Invalid('Changed item roster')
    seen=set();calls=0

    def replay(item,kind,user_prompt,system,parameters):
        nonlocal calls
        target=folder/'traces'/item['id']/(kind+'.json');req=target.with_suffix('.request.json')
        request=frozen(req);attempt=frozen(target)
        expected={'kind':kind,'system':system,'prompt':user_prompt,'parameters':parameters}
        if request!=expected or attempt['request_sha256']!=digest(request):raise Invalid('Changed or leaked model request')
        if attempt['status'] not in ('received','failed'):raise Invalid('Unfinished call')
        if attempt['status']=='received':
            receipt=attempt['receipt']
            if receipt['prompt_sha256']!=digest({'system':system,'prompt':user_prompt}):raise Invalid('Receipt prompt differs')
            if receipt['requested_model']!=config['provider']['model']:raise Invalid('Receipt model differs')
            if any(receipt[k]!=parameters[k] for k in ('temperature','max_tokens')):raise Invalid('Receipt parameters differ')
        seen.update((target,req));calls+=1
        return attempt

    references=frozen(folder.parent/'fresh-references.json',data['references_sha256']) if group=='fresh' else {}
    old_authors={r['source']['source_group'] for r in load(root)} if group=='fresh' else set()
    if group=='fresh' and (set(references)!=set(ids) or len({i['source_group'] for i in data['items']})!=4):
        raise Invalid('Fresh source/reference roster differs')
    for item in data['items']:
        if item['group']!=group or item.get('original_split')=='test':raise Invalid('Test item or wrong group')
        row={'id':item['id'],'group':group};text=item.get('text');conditions=item['conditions']
        if group=='fresh':
            path=(root/item['record_path']).resolve()
            if not path.is_relative_to(root.resolve()/'03_curation') or sha256(path)!=item['record_sha256']:
                raise Invalid('Source card changed')
            card=read(path);ref=references[item['id']]['text']
            if (card['conditions']!=conditions or card['source_group']!=item['source_group']
                    or item['source_group'] in old_authors or card['review']['accepted'] is not False
                    or hashlib.sha256(ref.encode()).hexdigest()!=item['reference_sha256']
                    or item['reference_sha256']!=card['extraction']['presentation_sha256']
                    or card['length']!=bounds(ref)):
                raise Invalid('Fresh source, reference or anonymous requirements changed')
            a=replay(item,'draft',draft_prompt(conditions),plan['generation_system'],plan['generation_parameters'])
            text=present(a['raw']) if a['status']=='received' else None
            done=a.get('receipt',{}).get('stop_reason') in ('stop','end_turn')
            row['generation_objective']=objective(text,conditions,done)
            if not done or not text:
                row.update(text=text,quality={'status':'skipped_generation_failure'})
                if row!=frozen(folder/'results'/(item['id']+'.json')):raise Invalid('Changed failed generation result')
                continue
        a=replay(item,'quality',q.prompt(conditions,text),config['system'],config['parameters'])
        row.update(text=text,quality=q.interpret(a,text,conditions))
        if row!=frozen(folder/'results'/(item['id']+'.json')):raise Invalid('Result differs from replay')
    if seen!=set((folder/'traces').glob('*/*.json')):raise Invalid('Extra or missing model trace files')
    if set(ids)!={p.stem for p in (folder/'results').glob('*.json')}:raise Invalid('Extra or missing result files')
    report=q.report(folder);finished=frozen(folder/'finished.json')
    if finished['plan_sha256']!=digest(plan) or finished['report_sha256']!=digest(report):raise Invalid('Changed final report')
    if calls!=report['actual_calls'] or calls>plan['max_calls']:raise Invalid('Exceeded budget or hidden calls')
    return report


def verify(version,root=ROOT):
    config=frozen(version/'version.json')
    if config['code_sha256']!=q.code_hashes():raise Invalid('Use frozen archived code for replay')
    if config['total_call_limit']!=27 or config['network_retries']!=0:raise Invalid('Changed budget policy')
    for name,expected in config['code_sha256'].items():
        if sha256(version/'code/turingbench'/name)!=expected:raise Invalid('Archived code changed')
    groups={group:verify_group(version/group,config,root) for group in ('regression','controlled','fresh')}
    calls=sum(x['actual_calls'] for x in groups.values())
    if calls>27:raise Invalid('Total call budget exceeded')
    valid=sum(x['protocol_valid'] for x in groups.values());c=groups['controlled']['assistant_labeled_controls']
    checks={'protocol_all_23':valid==23,'controlled_at_least_11_of_12':c['correct']>=11,
            'all_4_control_defects_detected':c['defects_detected']==4}
    return {'schema':'essay-quality-audit/2','verified':True,'version_sha256':digest(config),
            'actual_calls':calls,'max_calls':27,'protocol_valid':valid,'protocol_denominator':23,
            'engineering_checks':checks,'engineering_gate_passed':all(checks.values()),
            'groups':groups,'validator_sha256':sha256(Path(__file__)),
            'scope':'Request/response/body/evidence/budget replay. Controlled labels are assistant-authored; this is not human-validated semantic accuracy, source classification or RSI evidence.'}


def export(version,target,root=ROOT):
    if (target/'audit.json').exists():raise Invalid('Preserve existing public export')
    audit=verify(version,root);config=frozen(version/'version.json');target.mkdir(parents=True,exist_ok=True)
    shutil.copytree(version/'code',target/'code')
    write(target/'version.json',read(version/'version.json'))
    artifacts=[]
    for group in ('regression','controlled','fresh'):
        folder=version/group;plan=frozen(folder/'plan.json');data=frozen(folder/'dataset.json')
        write(target/group/'plan.json',read(folder/'plan.json'));write(target/group/'report.json',audit['groups'][group])
        for item in data['items']:
            row=frozen(folder/'results'/(item['id']+'.json'));quality=row['quality'];p=quality.get('prediction',{})
            public={'id':item['id'],'group':group,'source_group':item['source_group'],
                    'result_sha256':digest(row),'text_sha256':digest(row.get('text')),
                    'quality_status':quality['status'],'quality_error':quality.get('error'),
                    'decision':p.get('status'),'generation_objective':row.get('generation_objective'),
                    'expected_status':item.get('expected_status'),'human_review':'pending','calls':[]}
            if p:
                public['dimensions']={k:p[k]['status'] for k in ('era','perspective','coherence')}
                public['materials']=[{'index':m['index'],'status':m['status']} for m in p['materials']]
                public['additions']=[{'decision':a['decision'],'kind':a['kind'],'sentence_ids':a['sentence_ids']} for a in p['additions']]
            for t in sorted((folder/'traces'/item['id']).glob('*.request.json')):
                request=frozen(t);a=frozen(t.with_name(t.name.replace('.request','')))
                public['calls'].append({'kind':request['kind'],'request_sha256':digest(request),
                                        'status':a['status'],'response_sha256':digest(a.get('raw')),
                                        'receipt':a.get('receipt'),'error':a.get('error')})
            artifacts.append(public)
    write(target/'artifacts.json',{'schema':'essay-quality-public-artifacts/2','items':artifacts,
          'scope':'No human source bodies, generated bodies, or unvalidated model prose. Hash-bound private replay is needed to verify the actual calls.'})
    write(target/'audit.json',audit)
    return audit


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    v=sub.add_parser('verify');v.add_argument('version',type=Path);v.add_argument('--code-root',type=Path)
    e=sub.add_parser('export');e.add_argument('version',type=Path);e.add_argument('target',type=Path);e.add_argument('--code-root',type=Path)
    a=p.parse_args()
    try: print(json.dumps(verify(a.version) if a.command=='verify' else export(a.version,a.target),ensure_ascii=False,indent=2))
    except (Invalid,FileExistsError) as exc:p.exit(1,str(exc)+'\n')
