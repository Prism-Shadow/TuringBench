"""Human-review form intake. Completion never establishes independent reviewer identity."""
from pathlib import Path
from .essay_data import generator_input,load
from .io import Invalid,digest,fields,read,write

def template(root:Path,output:Path,reviewer:str) -> dict:
    if output.exists():raise Invalid('Review form exists')
    if not reviewer.strip():raise Invalid('Reviewer alias required')
    records=load(root)
    result={'schema':'essay-curation-review/1','reviewer_alias':reviewer,'reviewer_type':'human',
            'corpus_sha256':digest([{k:r[k] for k in ('id','generator_input_sha256','presentation_sha256')} for r in records]),
            'items':[{'source_id':r['id'],'quality':None,'recognized_before_reading':None,
                      'era_comparable':None,'length_comparable':None,'materials_sufficient':None,
                      'source_verified':None,'quote':'','reason':'','decision':None} for r in records]}
    write(output,result)
    return {'items':len(records),'form':str(output),'instruction':'Read source and matching prompt; fill nulls. Do not ask an AI to impersonate the human reviewer.'}

def intake(root:Path,cache:Path,form:Path,output:Path) -> dict:
    if output.exists():raise Invalid('Intake output exists; preserve submissions separately')
    value=read(form)
    fields(value,{'schema','reviewer_alias','reviewer_type','corpus_sha256','items'})
    if value['schema']!='essay-curation-review/1' or value['reviewer_type']!='human' or not isinstance(value['reviewer_alias'],str) or not value['reviewer_alias'].strip():raise Invalid('Human review form and nonempty alias required')
    records=load(root,cache=cache)
    expected=digest([{k:r[k] for k in ('id','generator_input_sha256','presentation_sha256')} for r in records])
    if value['corpus_sha256']!=expected:raise Invalid('Review refers to a different corpus revision')
    by={r['id']:r for r in records};seen=set();items=[]
    if not isinstance(value['items'],list) or not value['items']:raise Invalid('Review items required')
    for item in value['items']:
        fields(item,{'source_id','quality','recognized_before_reading','era_comparable','length_comparable','materials_sufficient','source_verified','quote','reason','decision'})
        rid=item['source_id']
        if rid not in by or rid in seen:raise Invalid('Unknown or duplicate reviewed work')
        seen.add(rid)
        if type(item['quality']) is not int or not 1<=item['quality']<=5:raise Invalid('Quality must be an integer from 1 to 5')
        if any(type(item[k]) is not bool for k in ['recognized_before_reading','era_comparable','length_comparable','materials_sufficient','source_verified']):raise Invalid('Complete every boolean checklist field')
        if not isinstance(item['reason'],str) or len(item['reason'].strip())<10:raise Invalid('Provide a concrete review reason')
        q=item['quote'];body=by[rid]['reference_text']
        if not isinstance(q,str) or not 8<=len(q)<=60 or q not in body:raise Invalid('Review quote must occur verbatim in reference')
        if item['decision'] not in ['keep','revise','exclude']:raise Invalid('Decision must be keep/revise/exclude')
        eligible=item['decision']=='keep' and item['quality']>=3 and not item['recognized_before_reading'] and all(item[k] for k in ['era_comparable','length_comparable','materials_sufficient','source_verified'])
        items.append(dict(item,candidate_passes_this_review=eligible))
    result={'schema':'essay-curation-intake/1','form_sha256':digest(value),'corpus_sha256':expected,
            'reviewer_alias':value['reviewer_alias'],'identity_and_independence_verified':False,
            'reviewed':len(items),'passes_this_review':sum(x['candidate_passes_this_review'] for x in items),
            'human_accepted':0,'formal_benchmark_tasks':0,'items':items,
            'note':'Single submitted form is not independent consensus or proof of identity; no automatic promotion.'}
    write(output,result)
    return {k:result[k] for k in ['reviewed','passes_this_review','human_accepted','identity_and_independence_verified']}
