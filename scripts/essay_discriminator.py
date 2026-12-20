"""Prepare, run, verify or export train-only feedback for a frozen essay experiment."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from turingbench.essay_discriminator import prepare,run,report,training_feedback
from turingbench.io import Invalid

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    c=sub.add_parser('prepare');c.add_argument('output',type=Path);c.add_argument('--cache',type=Path,required=True);c.add_argument('--ids',nargs='+',required=True);c.add_argument('--length-repairs',type=int,choices=[0,1],default=0)
    for cmd in ['run','report']:
        c=sub.add_parser(cmd);c.add_argument('output',type=Path)
    c=sub.add_parser('feedback');c.add_argument('output',type=Path);c.add_argument('target',type=Path)
    a=p.parse_args()
    try:
        result=prepare(ROOT,a.cache,a.output,a.ids,length_repairs=a.length_repairs) if a.command=='prepare' else run(a.output) if a.command=='run' else report(a.output) if a.command=='report' else training_feedback(a.output,a.target)
        print(json.dumps(result,ensure_ascii=False,indent=2))
    except (Invalid,FileExistsError) as e:p.exit(1,str(e)+'\n')
if __name__=='__main__':main()
