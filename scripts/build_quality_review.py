"""Build an offline, private Q v2 dispute review page, or validate a partial export."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from turingbench.quality_review import bundle,validate_review
from turingbench.io import Invalid,read,write

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    b=sub.add_parser('build');b.add_argument('version',type=Path);b.add_argument('output',type=Path)
    v=sub.add_parser('validate');v.add_argument('review',type=Path);v.add_argument('--bundle',type=Path,required=True)
    a=p.parse_args()
    if a.command=='validate':
        print(json.dumps(validate_review(read(a.review),read(a.bundle)),ensure_ascii=False));sys.exit(0)
    if not a.output.resolve().is_relative_to(ROOT/'private') or a.output.exists():
        raise Invalid('Use a new private HTML path; preserve existing pages and reviews')
    data=bundle(a.version,ROOT)
    template=(ROOT/'scripts/quality-review.template.html').read_text(encoding='utf-8')
    encoded=json.dumps(data,ensure_ascii=False).replace('&','\\u0026').replace('<','\\u003c').replace('>','\\u003e')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(template.replace('__BUNDLE_JSON__',encoded),encoding='utf-8')
    write(a.output.with_suffix('.bundle.json'),data)
    print(json.dumps({'page':str(a.output.resolve()),'questions':len(data['data']['questions']),
                      'new_disputes':sum(c['group']=='fresh' and bool(c['needs_attention']) for c in data['data']['cases'])},ensure_ascii=False))
