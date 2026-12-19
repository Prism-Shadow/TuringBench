"""Regenerate an explicitly approved revision; preserve previous runs unchanged."""
import argparse
import json
from pathlib import Path
import sys

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT / "src"))
from turingbench import approved_regeneration as r
from turingbench.io import Invalid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "generate", "quality", "report"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--root", type=Path, default=CODE_ROOT)
    parser.add_argument("--proposal", type=Path)
    parser.add_argument("--approval-report", type=Path)
    parser.add_argument("--executable", type=Path)
    parser.add_argument("--credential-file", type=Path)
    parser.add_argument("--max-calls", type=int)
    parser.add_argument("--public", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    output = (root / args.output).resolve()
    if args.action in ("prepare", "generate") and (not args.executable or not args.executable.is_file()):
        raise Invalid("Pass the actual installed official Claude executable")
    if args.action == "prepare":
        if not args.proposal or not args.approval_report or args.max_calls is None:
            raise Invalid("Supply proposal, approval report and an explicit call ceiling")
        result = r.prepare(root, output, root / args.proposal, root / args.approval_report, args.executable, args.max_calls)
    elif args.action == "generate":
        if not args.credential_file:
            raise Invalid("Supply the authorized credential file")
        result = r.generate(root, output, args.executable, args.credential_file)
    elif args.action == "quality":
        result = r.quality(root, output)
    else:
        report = r.report(root, output, root / args.public if args.public else None)
        result = {k: report[k] for k in ("plan_sha256", "complete_generations", "calls_recorded", "rows")}
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Invalid as exc:
        raise SystemExit(str(exc)) from None
