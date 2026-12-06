"""Download one explicitly selected public source and check the recorded bytes."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.parse import quote

ROOT=Path(__file__).resolve().parents[1]

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source_id');p.add_argument('--max-mb',type=int,default=50)
    a=p.parse_args()
    entries=json.loads((ROOT/'03_curation/collections/public-001/source-manifest.json').read_text(encoding='utf-8'))
    entry=next((x for x in entries if x['id']==a.source_id),None)
    if not entry or entry['status']!='ok' or not entry.get('sha256'):p.error('No successful recorded source with this ID')
    if not 1<=a.max_mb<=512:p.error('--max-mb must be between 1 and 512')
    limit=a.max_mb*1024*1024
    if entry['bytes']>limit:p.error('Recorded file exceeds limit; explicitly raise --max-mb if needed')
    filename=Path(entry['cache_file']).name
    target=ROOT/'outputs/public-source-rechecks'/filename
    if target.exists():p.error('Cache output already exists; check it before downloading again')
    url=entry['url']
    if url.startswith('https://github.com/') and '/blob/' in url:
        url=url.replace('https://github.com/','https://raw.githubusercontent.com/',1).replace('/blob/','/',1)
    if not url.startswith(('https://','http://')):p.error('Unsupported URL')
    req=Request(quote(url,safe=':/?&=#%+@'),headers={'User-Agent':'TuringBench-public-research/0.1'})
    with urlopen(req,timeout=35) as response:
        data=response.read(limit+1)
    if len(data)>limit:p.error('Download exceeded byte limit; no file written')
    observed=hashlib.sha256(data).hexdigest()
    if observed!=entry['sha256']:
        p.error('SHA-256 mismatch; no file written. Content/version or connector text normalization may differ. Expected '+entry['sha256']+'; observed '+observed)
    target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
    print(json.dumps({'path':str(target),'bytes':len(data),'sha256':observed}))
