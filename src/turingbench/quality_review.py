"""Unblinded, partial human review with exact version/question bindings."""
from pathlib import Path
import re
from .essay_discriminator import frozen
from .io import Invalid,digest,fields,read


def bundle(version:Path,root:Path) -> dict:
    cases=[];questions=[]
    def question(case,key,label,choices):
        value={'id':case['id']+'/'+key,'case_id':case['id'],'label':label,'choices':choices}
        questions.append(value);case['questions'].append(value)
    previous=[]
    for p in sorted((root/'03_curation/collections/essay-next-001/generated-content-reviews').glob('essay-content-review-*.json')):
        record=read(p)
        previous.extend({**j,'review_id':record['review_id']} for j in record['judgments'])
    refs=frozen(version/'fresh-references.json')
    for group in ('fresh','regression','controlled'):
        data=frozen(version/group/'dataset.json')
        for item in data['items']:
            row=frozen(version/group/'results'/(item['id']+'.json'));quality=row['quality'];p=quality.get('prediction')
            case={'id':item['id'],'group':group,'conditions':item['conditions'],'text':row.get('text') or '',
                  'result_sha256':digest(row),'quality':quality,'objective':row.get('generation_objective'),
                  'source':item.get('source_metadata'),'expected_status':item.get('expected_status'),
                  'questions':[],'findings':[],
                  'previous_human_judgments':[j for j in previous if j['source_id']==item['id']],
                  'needs_attention':quality['status']!='validated' or (p and p['status']!='pass')
                    or (row.get('generation_objective') and not row['generation_objective']['passed'])}
            if group=='fresh':
                case['reference_text']=refs[item['id']]['text']
                question(case,'content','生成稿是否忠实完成素材？',{'faithful':'忠实完成','defect':'有遗漏、矛盾或编造','uncertain':'暂不能判断'})
                question(case,'source_quality','真人参照作品质量如何？',{'good':'适合作为参照','poor':'不适合','uncertain':'暂不能判断'})
                question(case,'familiarity','你此前是否熟悉这篇真人作品？',{'unfamiliar':'不熟悉','familiar':'熟悉','uncertain':'不确定'})
                question(case,'fairness','时代、篇幅和素材要求是否公平？',{'fair':'公平','unfair':'不公平','uncertain':'暂不能判断'})
            if p:
                components=[(k,p[k]) for k in ('era','perspective','coherence')]
                components += [('material-'+str(m['index']),m) for m in p['materials']]
                components += [('addition-'+str(i),a) for i,a in enumerate(p['additions'])]
                for key,finding in components:
                    status=finding.get('decision',finding.get('status'))
                    if status in ('pass','covered','allowed'):continue
                    case['findings'].append({'key':key,**finding})
                    if group=='fresh':
                        question(case,'finding-'+key,'对检查意见 '+key+' 的判断',
                                 {'agree':'同意','disagree':'不同意','uncertain':'待确认'})
            elif quality['status']=='protocol_failure':
                trace=frozen(version/group/'traces'/item['id']/'quality.json')
                case['unvalidated_response']=trace.get('raw','')
            cases.append(case)
    data={'schema':'essay-quality-review-bundle/1','version_sha256':digest(frozen(version/'version.json')),
          'review_method':'unblinded_content_and_source_review','cases':cases,'questions':questions,
          'scope':'Partial independent human choices. No automatic acceptance or historical score changes.'}
    return {'sha256':digest(data),'data':data}


def validate_review(review:dict,bound:dict) -> dict:
    if digest(bound['data'])!=bound['sha256']:raise Invalid('Review bundle digest changed')
    fields(review,{'schema','bundle_sha256','reviewer_alias','review_method','answers','exported_at'})
    if (review['schema']!='essay-quality-human-review/1' or review['bundle_sha256']!=bound['sha256']
            or review['review_method']!='unblinded_content_and_source_review'):
        raise Invalid('Stale bundle or wrong review method')
    if not isinstance(review['reviewer_alias'],str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,60}',review['reviewer_alias']):
        raise Invalid('Use an anonymous reviewer alias')
    if not isinstance(review['exported_at'],str) or not review['exported_at'].strip():raise Invalid('Missing export time')
    by_id={q['id']:q for q in bound['data']['questions']};seen=set()
    if not isinstance(review['answers'],list) or not review['answers']:raise Invalid('No explicit human answers')
    for a in review['answers']:
        fields(a,{'question_id','choice','comment'})
        qid=a['question_id']
        if not isinstance(qid,str) or qid not in by_id or qid in seen:raise Invalid('Unknown or duplicate review question')
        if not isinstance(a['choice'],str) or a['choice'] not in by_id[qid]['choices']:raise Invalid('Invalid human choice')
        if not isinstance(a['comment'],str) or len(a['comment'])>6000:raise Invalid('Invalid review comment')
        seen.add(qid)
    return {'valid':True,'answered':len(seen),'total_questions':len(by_id),'partial':len(seen)<len(by_id),
            'reviewer_alias':review['reviewer_alias'],'whole_corpus_accepted':False,'old_scores_recomputed':False}
