"""Receive a real review and prepare its versioned, two-item revision form."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from turingbench.expansion_intake import receive, build, validate_revision
from turingbench import expansion_followup
from turingbench.io import Invalid


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("receive", "validate-revision", "receive-revision", "validate-next", "receive-next"))
    p.add_argument("input", type=Path)
    a = p.parse_args()
    if a.action == "receive":
        result = build(ROOT, receive(ROOT, a.input))
    elif a.action == "receive-revision":
        result = expansion_followup.build(ROOT, expansion_followup.receive(ROOT, a.input))
    elif a.action == "validate-next":
        result = {"valid": True, "works": len(validate_revision(ROOT, a.input, expansion_followup.NEXT)["items"])}
    elif a.action == "receive-next":
        result = expansion_followup.confirm_next(ROOT, a.input)
    else:
        result = {"valid": True, "works": len(validate_revision(ROOT, a.input)["items"])}
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Invalid as exc:
        raise SystemExit(str(exc)) from None
