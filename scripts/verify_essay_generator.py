"""Replay frozen generator requests, local edits and content checks against raw receipts."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
# Historical runs can be replayed against their explicitly selected archived package.
if '--code-root' in sys.argv:
    code_root=Path(sys.argv[sys.argv.index('--code-root')+1]).resolve()
    if not (code_root/'turingbench/essay_generator.py').is_file():raise SystemExit('Missing archived generator package')
    sys.path.insert(0,str(code_root))
from turingbench import essay_generator as g
from turingbench.essay_discriminator import frozen
from turingbench.io import Invalid,digest,read,sha256,write


def verify(folder:Path,root:Path=ROOT) -> dict:
    plan=frozen(folder/'plan.json')
    if plan['schema']!='essay-generator-development/1' or plan['split'] not in ('train','validation'):
        raise Invalid('Generator development must stay in train/validation')
    if plan['max_revisions']!=3 or plan['max_calls']!=len(plan['samples'])*5 or plan['network_retries']!=0:
        raise Invalid('Unexpected generator budget policy')
    if plan['code_sha256']!=g.module_hashes():raise Invalid('Replay requires the frozen code version')
    if digest(plan['samples'])!=plan['dataset_sha256']:raise Invalid('Dataset hash changed')
    refs=frozen(folder/'references.json',plan['references_sha256'])
    sources={r['id']:r for r in g.load(root)}
    ids=[s['source_id'] for s in plan['samples']]
    if len(set(ids))!=len(ids) or set(refs)!=set(ids):raise Invalid('Reference roster differs from planned samples')
    if frozen(folder/'started.json')['plan_sha256']!=digest(plan):raise Invalid('Run-start binding differs')
    checked_files=set();total_calls=0

    def call(sample,ordinal,kind,prompt):
        nonlocal total_calls
        path=folder/'traces'/sample['source_id']/f'call-{ordinal:02d}.json'
        req_path=path.with_suffix('.request.json')
        request=frozen(req_path);attempt=frozen(path)
        expected={'kind':kind,'system':plan['systems'][kind],'prompt':prompt,'parameters':plan['parameters'][kind]}
        if request!=expected or attempt['request_sha256']!=digest(request):raise Invalid('Request differs from frozen context or operation')
        if attempt['status'] not in ('received','failed'):raise Invalid('Unfinished provider call')
        if attempt['status']=='received':
            receipt=attempt['receipt']
            if receipt['prompt_sha256']!=digest({'system':request['system'],'prompt':prompt}):raise Invalid('Provider receipt prompt binding differs')
            if receipt['requested_model']!=plan['provider']['model']:raise Invalid('Provider model differs from plan')
            if any(receipt[k]!=request['parameters'][k] for k in ('temperature','max_tokens')):raise Invalid('Provider sampling parameters changed')
        checked_files.update((path,req_path));total_calls+=1
        return attempt

    for sample in plan['samples']:
        rid=sample['source_id']
        if not re.fullmatch(r'[a-zA-Z0-9_-]+',rid) or rid not in sources:raise Invalid('Unknown or unsafe planned source')
        source=sources[rid]
        if sample['split']!=plan['split'] or source['split']!=sample['split'] or source['source']['source_group']!=sample['source_group'] or not source['generation_ready']:
            raise Invalid('Test, held or reassigned source in generator run')
        if sha256(root/source['record_path'])!=sample['record_sha256'] or g.generator_input(source)!=sample['conditions']:
            raise Invalid('Source card or anonymous conditions changed since freeze')
        ref=refs[rid]
        if hashlib.sha256(ref['text'].encode()).hexdigest()!=sample['reference_sha256'] or ref['presentation_sha256']!=sample['reference_sha256']:
            raise Invalid('Frozen human reference body changed')
        conditions=sample['conditions'];row={'source_id':rid,'split':sample['split'],'edits':[],'call_count':1}
        a=call(sample,1,'draft',g.draft_prompt(conditions))
        current=g.present(a['raw']) if a['status']=='received' else None
        complete=a.get('receipt',{}).get('stop_reason') in ('end_turn','stop')
        row['initial_text']=current;row['initial']=g.objective(current,conditions,complete)
        if complete and current:
            for revision in range(1,4):
                if g.objective(current,conditions,True)['passed']:break
                edit=g.select_edit(current,conditions,revision);before=current;row['call_count']+=1
                a=call(sample,row['call_count'],'edit',g.edit_prompt(conditions,current,edit))
                event={'revision':revision,'call_ordinal':row['call_count'],'edit':edit,'before_sha256':digest(before),'accepted':False}
                if a['status']!='received' or a['receipt']['stop_reason'] not in ('end_turn','stop'):
                    event['reason']='failed_or_truncated_edit';row['edits'].append(event);break
                replacement=g.present(a['raw'])
                # Rebuild explicitly from unchanged prefix/suffix and the actual returned replacement.
                parts=before.split('\n\n');start=edit['start_paragraph'];stop=edit['stop_paragraph_exclusive']
                candidate='\n\n'.join(parts[:start]+replacement.split('\n\n')+parts[stop:])
                improved=(g.distance(candidate,conditions)<g.distance(before,conditions) or
                          (not g.objective(before,conditions,True)['format_ok'] and g.objective(candidate,conditions,True)['passed']))
                event.update(candidate_sha256=digest(candidate),candidate_count=g.count(candidate),replacement_count=g.count(replacement),
                             accepted=bool(improved and g.objective(replacement,{'length':{'minimum':1,'maximum':100000}},True)['format_ok']))
                event['reason']='objective_improved' if event['accepted'] else 'no_objective_progress_or_invalid_format'
                row['edits'].append(event)
                if event['accepted']:current=candidate
        row['final_text']=current;row['final']=g.objective(current,conditions,complete)
        row['quality']={'status':'skipped_objective_failure'}
        if row['final']['passed']:
            row['call_count']+=1;a=call(sample,row['call_count'],'quality',g.quality_prompt(conditions,current))
            row['quality']={'status':'failed'}
            if a['status']=='received' and a['receipt']['stop_reason'] in ('end_turn','stop'):
                try:row['quality']={'status':'validated','prediction':g.quality_prediction(a['raw'],current,len(conditions['materials']))}
                except Invalid as exc:row['quality']['error']=str(exc)
            else:row['quality']['error']='failed_or_truncated_content_check'
        row['quality_proxy_qualified']=bool(row['final']['passed'] and row['quality'].get('prediction',{}).get('proxy_pass'))
        if row!=frozen(folder/'results'/(rid+'.json')):raise Invalid('Stored generation result differs from replayed trace')
    if set((folder/'traces').glob('*/*.json'))!=checked_files:raise Invalid('Extra or missing trace files')
    if {p.stem for p in (folder/'results').glob('*.json')}!=set(ids):raise Invalid('Extra or missing result files')
    report=g.report(folder);finished=frozen(folder/'finished.json')
    if finished['plan_sha256']!=digest(plan) or finished['report_sha256']!=digest(report):raise Invalid('Final report binding changed')
    if total_calls>plan['max_calls'] or total_calls!=report['actual_calls_recorded']:raise Invalid('Call count differs from frozen budget')
    return {'verified':True,'plan_sha256':digest(plan),'works':len(ids),'actual_calls':total_calls,'max_calls':plan['max_calls'],
            'validator_sha256':sha256(Path(__file__)),
            'scope':'Request/body/edit/budget replay only; not semantic accuracy, independent human quality, source classification or RSI validation.'}


def export(folder:Path,target:Path) -> dict:
    if target.exists():raise Invalid('Public export exists; preserve it and choose a new revision')
    audit=verify(folder);plan=frozen(folder/'plan.json')
    target.mkdir(parents=True)
    code_target=target/'code/turingbench';code_target.mkdir(parents=True)
    for name in {*plan['code_sha256'],'__init__.py'}:
        shutil.copyfile(Path(g.__file__).with_name(name),code_target/name)
    write(target/'plan.json',read(folder/'plan.json'));write(target/'audit.json',audit);write(target/'report.json',g.report(folder))
    items=[]
    for sample in plan['samples']:
        row=frozen(folder/'results'/(sample['source_id']+'.json'))
        item={k:row[k] for k in ('source_id','split','initial','final','call_count','edits','quality_proxy_qualified')}
        item.update(initial_text_sha256=digest(row['initial_text']),final_text_sha256=digest(row['final_text']),
                    private_result_sha256=sha256(folder/'results'/(sample['source_id']+'.json')),
                    quality_status=row['quality']['status'],quality_error=row['quality'].get('error'))
        if row['quality'].get('prediction'):
            p=row['quality']['prediction']
            item['quality_dimensions']={k:p[k]['status'] for k in ('era','perspective','coherence')}
            item['material_statuses']=[{'index':x['index'],'status':x['status']} for x in p['materials']]
            item['unsupported_detail_count']=len(p['unsupported_details'])
        item['calls']=[]
        for i in range(1,row['call_count']+1):
            base=folder/'traces'/sample['source_id']/f'call-{i:02d}.json'
            a=frozen(base);request=frozen(base.with_suffix('.request.json'))
            item['calls'].append({'ordinal':i,'kind':request['kind'],'status':a['status'],'request_sha256':digest(request),
                                  'raw_response_sha256':digest(a.get('raw')),'receipt':a.get('receipt'),'error':a.get('error')})
        items.append(item)
    write(target/'artifacts.json',{'schema':'essay-generator-public-artifacts/1','items':items,
          'scope':'Private bodies and quoted diagnoses omitted; no independently verified human-quality or source-classification score.'})
    return {'target':str(target),**audit}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('verify');p.add_argument('folder',type=Path);p.add_argument('--code-root',type=Path)
    p=sub.add_parser('export');p.add_argument('folder',type=Path);p.add_argument('target',type=Path);p.add_argument('--code-root',type=Path)
    args=parser.parse_args()
    try:print(json.dumps(verify(args.folder) if args.command=='verify' else export(args.folder,args.target),ensure_ascii=False,indent=2))
    except (Invalid,FileExistsError) as exc:parser.exit(1,str(exc)+'\n')
