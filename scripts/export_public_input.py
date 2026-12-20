"""Export a source-free generator input bundle from a public collection card."""
import argparse
import json
from pathlib import Path
from build_public_collection import generator_bundle, load_records

if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('record_id');p.add_argument('output',type=Path)
    a=p.parse_args();records,_=load_records()
    record=next((r for r in records if r['id']==a.record_id),None)
    if record is None:p.error('Unknown record ID')
    if a.output.exists():p.error('Output already exists; choose a new file')
    if record['status']=='hold':p.error('This card is on hold; resolve its documented conditions before export')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(generator_bundle(record),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('Exported prompt and materials only. This is not a blind evaluation bundle.')
