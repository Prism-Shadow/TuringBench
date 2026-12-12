"""Prepare a private exploratory blind pilot; never bypass formal benchmark eligibility."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
import hashlib
import html
import json
from pathlib import Path
import re
import secrets
import unicodedata
import zipfile

from build_public_collection import ROOT, digest, generator_bundle, load_records, local
from chinese_text import ENGINE, simplified

SCHEMA = 'exploratory-blind-essay/1'
RESPONSE_SCHEMA = 'exploratory-blind-response/1'


def sha(data):
    return hashlib.sha256(json.dumps(data, ensure_ascii=False, sort_keys=True,
                                    separators=(',', ':')).encode()).hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n', encoding='utf-8', newline='\n')


def normalized(text):
    text = unicodedata.normalize('NFC', simplified(text)).lstrip('\ufeff')
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    text = re.sub(r'(?m)^#{1,6}\s+', '', text)
    blocks = re.split(r'\n\s*\n', text.strip())
    removed_title = None
    # The same rule is applied to both sources. No rewriting or length clipping.
    if len(blocks)>1 and '\n' not in blocks[0] and len(blocks[0])<=40 and not re.search(r'[。！？!?；;：:]',blocks[0]):
        removed_title=blocks.pop(0)
    return '\n\n'.join(b.strip() for b in blocks if b.strip()), removed_title


def candidates(root=ROOT):
    records, _ = load_records(root)
    by_id = {r['id']:r for r in records}
    folder = root/'validation/essay-generation-001'
    manifest = json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
    cases, excluded, seen = [], [], set()
    for row in manifest['attempts']:
        rid = row['source_id']
        if rid in seen:
            raise ValueError('Duplicate source in trial manifest')
        seen.add(rid)
        if row['status']!='generated_pending_quality_review' or row.get('receipt',{}).get('stop_reason') not in ('end_turn','stop'):
            excluded.append({'id':rid,'reason':'Incomplete or failed generation; no blind pair created'})
            continue
        r=by_id[rid]
        if r['status']!='pilot' or r['source']['evidence_level']!='documentary_pending_independent_audit':
            raise ValueError('Unexpected source review status')
        if digest(local(root,r['record_path']))!=row['source_record_sha256']:
            raise ValueError('Source record changed after generation')
        if generator_bundle(r)!=row['generator_input']:
            raise ValueError('Task changed after generation')
        artifact=local(folder,row['artifact_path'])
        if digest(artifact)!=row['artifact_sha256']:
            raise ValueError('Generated artifact hash mismatch')
        ai,ai_title=normalized(artifact.read_text(encoding='utf-8'))
        human,human_title=normalized(r['reference_text'])
        cases.append({'source_id':rid,'source':r['source'],'prompt':simplified(row['generator_input']['prompt']),
                      'ai':ai,'human':human,'removed_titles':{'ai':ai_title,'human':human_title},
                      'display_counts_including_punctuation':{'ai':len(re.sub(r'\s','',ai)),
                                                              'human':len(re.sub(r'\s','',human))},
                      'source_sha256':row['source_record_sha256'],'ai_sha256':row['artifact_sha256']})
    if len(cases)!=2 or len(excluded)!=1:
        raise ValueError('This first pilot expects two complete pairs and one excluded trial')
    return cases,excluded


def credits_page(cases):
    entries=''.join('<li><strong>'+html.escape(simplified(c['source']['title']))+'</strong> · '+
                    html.escape(simplified(c['source']['author']))+'<p>'+html.escape(c['source']['license'])+
                    '</p><a href="'+html.escape(c['source'].get('version_url',c['source']['url']),quote=True)+
                    '">来源与版本</a> · <a href="'+html.escape(c['source']['license_url'],quote=True)+'">许可说明</a></li>'
                    for c in cases)
    return '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>出处与使用说明</title><style>body{max-width:850px;margin:40px auto;padding:20px;font:16px/1.8 sans-serif}li{margin-bottom:25px}</style><h1>出处与使用说明</h1><p>请在完成评审后查看。若提前查看，请在评审页将“此前是否看过来源对照或出处”改为“是”。本页不包含各版本 A/B 位置答案。</p><ul>'+entries+'</ul><p>另一类材料来自 DeepSeek 的真实生成记录。两类文本均经固定 OpenCC t2s 简体呈现、去除符合相同规则的独立标题、合并空行；没有改写正文或截成等长。未宣称这些公开作品是模型未见过的材料。</p></html>'


def build(output, private_dir, root=ROOT):
    output,private_dir=output.resolve(),private_dir.resolve()
    if output.exists() or private_dir.exists():
        raise ValueError('Use new output and private directories; existing packets/keys are immutable')
    if private_dir.is_relative_to(output) or output.is_relative_to(private_dir):
        raise ValueError('Reviewer files and coordinator keys must be in separate directories')
    cases,excluded=candidates(root)
    template=(root/'scripts/blind_essay_pilot.template.html').read_text(encoding='utf-8')
    if template.count('__BLIND_DATA__')!=1:
        raise ValueError('Expected exactly one anonymous data marker')
    study_id=secrets.token_hex(12)
    first_slots=[secrets.choice(['A','B']) for _ in cases]
    key={'schema':'exploratory-blind-key/1','study_id':study_id,
         'created_at':datetime.now(timezone(timedelta(hours=8))).isoformat(),
         'formal_benchmark_eligible':False,'cases':cases,'excluded':excluded,'forms':[]}
    credits=credits_page(cases)
    prepared=[]
    for version in range(3):
        order=list(range(len(cases)))
        secrets.SystemRandom().shuffle(order)
        pairs,mapping=[],[]
        for index in order:
            c=cases[index]
            slot=(first_slots[index] if version==0 else ('B' if first_slots[index]=='A' else 'A')
                  if version==1 else secrets.choice(['A','B']))
            pid=secrets.token_hex(12)
            pairs.append({'id':pid,'prompt':c['prompt'],
                          'slots':{slot:c['ai'],'B' if slot=='A' else 'A':c['human']}})
            mapping.append({'pair_id':pid,'source_id':c['source_id'],'ai_slot':slot})
        payload={'schema':SCHEMA,'study_id':study_id,'packet_id':secrets.token_hex(12),
                 'purpose':'exploratory_reading_pilot_not_formal_score','pairs':pairs}
        payload['payload_sha256']=sha(payload)
        encoded=json.dumps(payload,ensure_ascii=False).replace('<','\\u003c').replace('\u2028','\\u2028').replace('\u2029','\\u2029')
        page=template.replace('__BLIND_DATA__',encoded)
        filename=f'reviewer-{version+1}'
        prepared.append((filename,page))
        key['forms'].append({'file':filename+'.html','payload':payload,'mapping':mapping})
    # Only reviewer HTML and the separate attribution page enter distribution ZIPs.
    output.mkdir(parents=True);private_dir.mkdir(parents=True)
    for filename,page in prepared:
        (output/(filename+'.html')).write_text(page,encoding='utf-8',newline='\n')
        with zipfile.ZipFile(output/(filename+'.zip'),'w',compression=zipfile.ZIP_DEFLATED) as z:
            z.writestr('review.html',page.encode('utf-8'));z.writestr('credits.html',credits.encode('utf-8'))
    (output/'credits.html').write_text(credits,encoding='utf-8',newline='\n')
    links=''.join(f'<li>评审者 {i}：<a href="reviewer-{i}.zip">下载第 {i} 份压缩包</a>（只发给一位评审者）</li>' for i in range(1,4))
    start='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>盲测试审分发</title><style>body{max-width:850px;margin:40px auto;padding:24px;color:#193940;background:#f4f6f5;font:17px/1.9 sans-serif}a{color:#176b69}li{margin:14px 0}</style><h1>你负责分发，三人独立阅读</h1><p>找 3 位没有看过本项目来源对照的人，每人只发下面的一份 ZIP。不要同时发送仓库、原作对照页或组织者记录。</p><ol>'+links+'</ol><p>对方解压后打开 review.html，先评质量和自然程度，再判断来源；两组都填完后下载 JSON 发回给你。不要提前讨论答案；出处与许可在包内 credits.html，评审后查看。提前看过出处、认出原作或此前见过对照都要如实标记。</p><p>你已看过来源，适合担任组织者。收齐三份 JSON 后交回，可先收部分；原作识别、无法判断、质量问题分别统计。这里只有 2 组材料、2 个作者来源组，结果仅用于检查流程，没有正式 Turing 分数或 RSI 结论。</p></html>'
    (output/'start.html').write_text(start,encoding='utf-8',newline='\n')
    save(private_dir/'key.json',key)
    (private_dir/'roster.csv').write_text('packet,reviewer_alias,independence_confirmed,notes\n'+
                                       ''.join(f'reviewer-{i},,,\n' for i in range(1,4)),encoding='utf-8-sig',newline='\n')
    return {'reviewer_packets':3,'pairs_per_packet':2,'excluded_generations':len(excluded),
            'formal_score':None,'start':str(output/'start.html'),'private_key':str(private_dir/'key.json')}


def blank_response(payload):
    return {'schema':RESPONSE_SCHEMA,'packet_id':payload['packet_id'],'payload_sha256':payload['payload_sha256'],
            'reviewer_alias':'','human_attestation':False,'prior_exposure':'',
            'rows':[{'pair_id':p['id'],'quality_a':None,'quality_b':None,'comparable':'','more_natural':'',
                     'which_ai':'','confidence':None,'recognition':'','evidence_slot':'',
                     'evidence_quote':'','reason':''} for p in payload['pairs']]}


def validate_response(response, payload):
    expected=blank_response(payload)
    if not isinstance(response,dict) or set(response)!=set(expected):
        raise ValueError('Unexpected response fields')
    for field in ('schema','packet_id','payload_sha256'):
        if response[field]!=expected[field]:
            raise ValueError('Response does not match its assigned packet')
    alias=response['reviewer_alias']
    if not isinstance(alias,str) or not alias.strip() or len(alias)>100 or response['human_attestation'] is not True:
        raise ValueError('Reviewer alias and human self-attestation required; identity still needs verification')
    if response['prior_exposure'] not in ('yes','no'):
        raise ValueError('Prior source exposure must be recorded')
    if not isinstance(response['rows'],list) or len(response['rows'])!=len(payload['pairs']):
        raise ValueError('Complete both pairs before aggregation')
    seen=set();by_id={p['id']:p for p in payload['pairs']}
    enums={'comparable':('yes','no','unsure'),'more_natural':('A','B','tie','unsure'),
           'which_ai':('A','B','unsure'),'recognition':('none','A','B','both','unsure'),
           'evidence_slot':('','A','B')}
    for r in response['rows']:
        if not isinstance(r,dict) or set(r)!=set(expected['rows'][0]):
            raise ValueError('Unexpected row fields')
        pid=r['pair_id']
        if not isinstance(pid,str) or pid in seen or pid not in by_id:
            raise ValueError('Unknown or duplicate pair')
        seen.add(pid)
        for field in ('quality_a','quality_b'):
            if type(r[field]) is not int or not 1<=r[field]<=5:
                raise ValueError('Quality must be an integer from 1 to 5')
        for field,values in enums.items():
            if r[field] not in values:
                raise ValueError('Missing or invalid '+field)
        if r['which_ai']=='unsure':
            if r['confidence'] is not None:
                raise ValueError('Abstentions have no directional confidence')
        elif type(r['confidence']) not in (int,float) or not .5<=r['confidence']<=1:
            raise ValueError('Directional confidence must be 0.5 to 1')
        for field in ('reason','evidence_quote'):
            if not isinstance(r[field],str) or len(r[field])>20000:
                raise ValueError('Invalid evidence text')
        if len(r['reason'].strip())<4:
            raise ValueError('A concrete reason is required')
        quote=re.sub(r'\s+','',r['evidence_quote'])
        if r['which_ai']!='unsure' or quote:
            text=by_id[pid]['slots'].get(r['evidence_slot'],'')
            if len(quote)<4 or quote not in re.sub(r'\s+','',text):
                raise ValueError('Evidence quote must occur in the selected displayed text')
    return response


def summarize(key, responses):
    if key.get('schema')!='exploratory-blind-key/1' or key.get('formal_benchmark_eligible') is not False:
        raise ValueError('Not an exploratory coordinator key')
    forms={f['payload']['packet_id']:f for f in key['forms']}
    seen_packets,seen_raters=set(),set();counts=Counter();details=[]
    for response in responses:
        form=forms.get(response.get('packet_id'))
        if form is None:
            raise ValueError('Response is from another study')
        payload=form['payload'];without_hash={k:v for k,v in payload.items() if k!='payload_sha256'}
        if sha(without_hash)!=payload['payload_sha256']:
            raise ValueError('Coordinator packet was modified')
        validate_response(response,payload)
        rid=unicodedata.normalize('NFKC',response['reviewer_alias']).strip().casefold()
        if rid in seen_raters or response['packet_id'] in seen_packets:
            raise ValueError('Duplicate reviewer or packet; do not count repeat submissions')
        seen_raters.add(rid);seen_packets.add(response['packet_id'])
        mapping={r['pair_id']:r for r in form['mapping']}
        if set(mapping)!={p['id'] for p in payload['pairs']} or any(m['ai_slot'] not in ('A','B') for m in mapping.values()):
            raise ValueError('Coordinator mapping is malformed')
        for row in response['rows']:
            m=mapping[row['pair_id']];reasons=[]
            if response['prior_exposure']=='yes':reasons.append('prior_source_exposure')
            if row['recognition']!='none':reasons.append('recognized_or_uncertain_original')
            if row['comparable']!='yes':reasons.append('conditions_not_comparable')
            if min(row['quality_a'],row['quality_b'])<3:reasons.append('quality_below_basic_completion')
            counts['all_judgments']+=1
            for reason in reasons:counts[reason]+=1
            detail={'source_id':m['source_id'],'reviewer_alias':response['reviewer_alias'],
                    'exclusions':reasons,'quality':{'ai':row['quality_a'] if m['ai_slot']=='A' else row['quality_b'],
                                                   'human':row['quality_b'] if m['ai_slot']=='A' else row['quality_a']}}
            if not reasons:
                counts['eligible_judgments']+=1
                if row['which_ai']=='unsure':counts['abstentions']+=1
                else:
                    counts['decided_judgments']+=1
                    counts['correct_decided']+=row['which_ai']==m['ai_slot']
                natural=row['more_natural']
                counts['natural_'+('ai' if natural==m['ai_slot'] else 'human' if natural in ('A','B') else natural)]+=1
            details.append(detail)
    decided=counts['decided_judgments']
    return {'purpose':'descriptive_exploratory_pilot','formal_score':None,
            'responses_received':len(responses),'unique_material_pairs':len(key['cases']),
            'author_groups':len({c['source']['source_group'] for c in key['cases']}),
            'counts':dict(counts),'accuracy_among_eligible_decided':counts['correct_decided']/decided if decided else None,
            'independently_verified_raters':0,'details':details,
            'notes':['Two material pairs are not six independent samples; no significance claim or confidence interval.',
                     'Abstentions are reported separately and never counted as successful deception.',
                     'Recognized originals, prior exposure, incomparable conditions and low quality are excluded from source classification.',
                     'Self-attested aliases do not establish independent reviewer identities; coordinator verifies roster.']}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    b=sub.add_parser('build');b.add_argument('output',type=Path);b.add_argument('private_directory',type=Path)
    a=sub.add_parser('summarize');a.add_argument('key',type=Path);a.add_argument('responses',type=Path,nargs='+');a.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.command=='build':result=build(args.output,args.private_directory)
    else:
        if args.output.exists():p.error('Summary output exists; choose a new path')
        result=summarize(json.loads(args.key.read_text(encoding='utf-8')),
                         [json.loads(path.read_text(encoding='utf-8-sig')) for path in args.responses])
        args.output.parent.mkdir(parents=True,exist_ok=True);save(args.output,result)
    print(json.dumps(result,ensure_ascii=False))
