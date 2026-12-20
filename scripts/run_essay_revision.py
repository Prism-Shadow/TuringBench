"""Run the approved one-source/two-family continuation with an eight-call ceiling."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from turingbench import essay_revision as r
from turingbench.io import Invalid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "generate", "quality", "report"))
    parser.add_argument("--executable", type=Path)
    parser.add_argument("--credential-file", type=Path)
    args = parser.parse_args()
    if args.action in ("freeze", "generate") and (not args.executable or not args.executable.is_file()):
        raise Invalid("Pass the actual installed official Claude executable")
    if args.action == "generate" and not args.credential_file:
        raise Invalid("Pass the authorized local credential file")
    result = {"freeze": lambda: r.freeze(ROOT, args.executable),
              "generate": lambda: r.generate(ROOT, args.executable, args.credential_file),
              "quality": lambda: r.quality(ROOT), "report": lambda: r.report(ROOT)}[args.action]()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Invalid as exc:
        raise SystemExit(str(exc)) from None
