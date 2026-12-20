"""Prepare independent Q/fidelity human review, ingest actual votes and report gaps."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from turingbench import audit_calibration as c
from turingbench.io import Invalid, read, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("dataset", type=Path)
    prep.add_argument("folder", type=Path)
    recv = sub.add_parser("receive")
    recv.add_argument("folder", type=Path)
    recv.add_argument("review", type=Path)
    recv.add_argument("--supersedes")
    third = sub.add_parser("adjudication")
    third.add_argument("folder", type=Path)
    flag = sub.add_parser("flag-adjudication", help="Suspend only the specified disputed adjudication receipt")
    flag.add_argument("folder", type=Path)
    flag.add_argument("receipt_sha256")
    flag.add_argument("--reason", required=True)
    report = sub.add_parser("report")
    report.add_argument("folder", type=Path)
    report.add_argument("--audit-run", type=Path)
    report.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        if args.action == "prepare":
            result = c.prepare(read(args.dataset), args.folder)
        elif args.action == "receive":
            result = c.receive(args.folder, args.review, supersedes=args.supersedes)
        elif args.action == "adjudication":
            result = c.make_packet(args.folder, "adjudicator")
        elif args.action == "flag-adjudication":
            result = c.flag_adjudication(args.folder, args.receipt_sha256, args.reason)
        else:
            result = c.report(args.folder, args.audit_run)
            if args.output:
                if args.output.exists():
                    raise Invalid("Do not overwrite an earlier calibration report")
                write(args.output, result)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (Invalid, FileExistsError) as exc:
        parser.exit(2, str(exc) + "\n")


if __name__ == "__main__":
    main()
