"""Verify extraction receipts and agent corrections; publish hashes, not full source text."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from turingbench.essay_data import load
from turingbench.io import Invalid,digest,read,sha256,write


def verify(cache:Path,output:Path) -> dict:
    if output.exists():raise Invalid('Curation audit exists; choose a new revision')
    records=load(ROOT,cache=cache);items=[]
    for r in records:
        attempt_path=cache/(r['id']+'-brief-attempt.json')
        review_path=cache/(r['id']+'-brief-review.json')
        attempt=read(attempt_path);review=read(review_path)
        if review['reviewer_type']!='assistant_not_human' or review['base_attempt_sha256']!=digest(attempt):raise Invalid('Agent review provenance differs')
        if digest(attempt['receipt'])!=r['brief_provenance']['receipt_sha256'] or sha256(review_path)!=r['brief_provenance']['agent_review_sha256']:raise Invalid('Recorded receipt/review hash differs')
        corrected=review['brief']
        if {k:v for k,v in corrected.items() if k!='evidence'}!=r['brief']:raise Invalid('Published brief differs from recorded correction')
        if not corrected['evidence'] or any(q not in r['reference_text'] for q in corrected['evidence']):raise Invalid('Corrected evidence not found in source body')
        raw=attempt['text'].strip()
        if raw.startswith('```json\n') and raw.endswith('\n```'):raw=raw[8:-4]
        try:
            parsed=json.loads(raw);quotes=parsed.get('evidence',[])
            original_misses=sum(not isinstance(q,str) or q not in r['reference_text'] for q in quotes)
        except (ValueError,TypeError,AttributeError):
            quotes=[];original_misses=None
        items.append({'source_id':r['id'],'reference_sha256':r['presentation_sha256'],
                      'raw_attempt_sha256':sha256(attempt_path),'receipt':attempt['receipt'],
                      'original_quote_count':len(quotes),'original_unmatched_quotes':original_misses,
                      'agent_review_sha256':sha256(review_path),'corrected_quote_count':len(corrected['evidence']),
                      'corrected_quotes_matched':True,'agent_changes':review['changes'],
                      'independent_human_review':False})
    result={'schema':'essay-curation-audit/1','verified':True,'source_candidates':len(items),
            'extraction_model_calls':len(items),'agent_corrections':len(items),
            'independent_human_reviews':0,'formal_accepted':0,'items':items,
            'qualification':'Exact quote location verifies provenance, not semantic sufficiency, fairness or authorship. Corrections are agent work, not human approval.'}
    write(output,result)
    return {k:v for k,v in result.items() if k!='items'}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cache',required=True,type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    try:print(json.dumps(verify(a.cache,a.output),ensure_ascii=False,indent=2))
    except Invalid as e:p.exit(1,str(e)+'\n')
