"""Describe failed output shapes; never repair, relabel or rescore a frozen run."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from turingbench.essay_discriminator import frozen
from turingbench.essay_quality import sentences
from turingbench.io import digest,write


def inspect(version):
    rows=[];counts=Counter()
    for group in ('regression','controlled','fresh'):
        for path in sorted((version/group/'results').glob('*.json')):
            result=frozen(path)
            if result['quality']['status']!='protocol_failure':continue
            attempt=frozen(version/group/'traces'/result['id']/'quality.json')
            raw=attempt.get('raw','').strip().removeprefix('```json\n').removesuffix('\n```')
            findings=[]
            try:value=json.loads(raw)
            except ValueError: findings.append('invalid_json');value={}
            valid_ids={s['id'] for s in sentences(result['text'])}
            entries=[(k,value[k],6) for k in ('era','perspective','coherence') if k in value]
            entries += [('material-'+str(i),m,6) for i,m in enumerate(value.get('materials',[]))]
            entries += [('addition-'+str(i),m,3) for i,m in enumerate(value.get('additions',[]))]
            for label,entry,limit in entries:
                if 'sentence_ids' not in entry:findings.append('missing_sentence_ids');continue
                ids=entry['sentence_ids']
                if len(ids)>limit:findings.append('too_many_sentence_ids')
                if any(i not in valid_ids for i in ids):findings.append('unknown_sentence_id')
                if len(ids)!=len(set(ids)):findings.append('duplicate_sentence_id')
            categories=sorted(set(findings));counts.update(categories)
            rows.append({'id':result['id'],'group':group,'result_sha256':digest(result),
                         'raw_response_sha256':digest(attempt.get('raw')),'observations':categories})
    return {'schema':'essay-quality-protocol-observations/1','scope':'Post-run structural diagnosis only; no repair or score changes.',
            'failed_responses':len(rows),'response_counts':dict(counts),'items':rows}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('version',type=Path);p.add_argument('--output',type=Path)
    a=p.parse_args();result=inspect(a.version)
    if a.output:
        if a.output.exists():p.error('Preserve existing inspection')
        write(a.output,result)
    print(json.dumps(result,ensure_ascii=False,indent=2))
