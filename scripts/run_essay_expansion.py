"""Collect, freeze, run and review the five-source, two-family expansion pilot."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from turingbench import essay_expansion as e
from turingbench.io import Invalid


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("build", "freeze", "controls", "generation", "quality", "report", "review", "validate-review"))
    p.add_argument("--cache", type=Path, default=ROOT / "outputs/essay-candidates-004")
    p.add_argument("--credential-file", type=Path)
    p.add_argument("--secondary-model", default="claude-sonnet-5-5")
    p.add_argument("--secondary-base", default="https://cf.api.fan")
    p.add_argument("--output", type=Path, default=ROOT / "private/essay-paired-004/index.html")
    p.add_argument("--review", type=Path)
    args = p.parse_args()
    if args.credential_file:
        e.load_credential(args.credential_file)
    if args.action == "build":
        result = e.build(ROOT, args.cache)["counts"]
    elif args.action == "freeze":
        result = e.freeze(ROOT, args.cache, args.secondary_model, args.secondary_base)
    elif args.action in ("controls", "generation", "quality"):
        result = e.run_part(ROOT, args.action)
    elif args.action == "report":
        result = e.report(ROOT)
    elif args.action == "review":
        result = e.review_page(ROOT, args.output)
    else:
        if not args.review:
            raise Invalid("Supply --review with the exported final JSON")
        result = {"valid": True, "works": len(e.validate_review(ROOT, args.review)["items"])}
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (Invalid, FileExistsError) as exc:
        raise SystemExit(str(exc)) from None
