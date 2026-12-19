"""Freeze and run the source-isolated essay content checker v2."""
import argparse
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from turingbench import essay_quality as q
from turingbench.io import Invalid

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); s = p.add_subparsers(dest='command', required=True)
    s.add_parser('freeze').add_argument('output', type=Path)
    prepare = s.add_parser('prepare'); prepare.add_argument('version', type=Path); prepare.add_argument('dataset', type=Path)
    prepare.add_argument('output', type=Path); prepare.add_argument('--group', choices=['regression','controlled','fresh'], required=True)
    for name in ('run','report'): s.add_parser(name).add_argument('folder', type=Path)
    a = p.parse_args()
    try:
        result = q.freeze(a.output,ROOT) if a.command=='freeze' else q.prepare(a.version,a.dataset,a.output,a.group) if a.command=='prepare' else q.run(a.folder) if a.command=='run' else q.report(a.folder)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (Invalid, FileExistsError) as exc: p.exit(1, str(exc)+'\n')
