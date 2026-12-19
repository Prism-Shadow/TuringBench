"""Run bounded generator-development experiments on train/validation essays only."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from turingbench.essay_generator import prepare,run,report
from turingbench.io import Invalid

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('prepare');p.add_argument('output',type=Path);p.add_argument('--cache',type=Path,required=True);p.add_argument('--split',choices=['train','validation'],required=True);p.add_argument('--ids',nargs='+')
    for command in ('run','report'):
        sub.add_parser(command).add_argument('output',type=Path)
    args=parser.parse_args()
    try:
        result=prepare(ROOT,args.cache,args.output,args.split,args.ids) if args.command=='prepare' else run(args.output) if args.command=='run' else report(args.output)
        print(json.dumps(result,ensure_ascii=False,indent=2))
    except (Invalid,FileExistsError) as exc:parser.exit(1,str(exc)+'\n')
