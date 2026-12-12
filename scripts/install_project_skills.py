"""Install versioned project skills without overwriting an existing installation."""
import argparse
from pathlib import Path
import shutil
ROOT=Path(__file__).resolve().parents[1]
NAMES=('turingbench-curation','turingbench-essay-discriminator','turingbench-essay-generator','turingbench-essay-quality')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--destination',type=Path,default=Path.home()/'.codex/skills')
    p.add_argument('--only',choices=NAMES,nargs='+',help='Install only selected skills, leaving existing ones untouched')
    args=p.parse_args()
    names=tuple(dict.fromkeys(args.only or NAMES))
    for name in names:
        if (args.destination/name).exists():p.error(f'{name} exists; inspect it before an explicit update')
    args.destination.mkdir(parents=True,exist_ok=True)
    for name in names:
        target=args.destination/name
        shutil.copytree(ROOT/'.agents/skills'/name,target)
        print(str(target))
if __name__=='__main__':main()
