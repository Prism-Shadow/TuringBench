"""Build or receive the unblinded new-draft content review."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from turingbench import regeneration_review as r
from turingbench.io import Invalid, read


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("build", "validate", "receive"))
    p.add_argument("input", nargs="?", type=Path)
    p.add_argument("--supersedes")
    a = p.parse_args()
    if a.action == "build":
        result = r.build(ROOT)
    elif not a.input:
        raise Invalid("Supply the actual downloaded review file")
    elif a.action == "validate":
        result = r.validate(read(ROOT / r.BUNDLE), read(a.input))
    else:
        result = r.receive(ROOT, a.input, a.supersedes)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Invalid as exc:
        raise SystemExit(str(exc)) from None
