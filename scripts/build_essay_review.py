"""Build a private, offline source-and-brief review form; never fill human judgments."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from turingbench.essay_data import generator_input, load
from turingbench.io import Invalid, digest


def build(cache: Path, output: Path, reviewer: str) -> dict:
    if output.exists():
        raise Invalid("Review page exists; use a new output path")
    if not reviewer.strip():
        raise Invalid("Reviewer alias required")
    # Bodies are included, so enforce a private ignored destination inside this checkout.
    target = output.resolve()
    if not any(target.is_relative_to(ROOT / name) for name in ("private", "outputs")):
        raise Invalid("Full-text review pages must stay in private/ or outputs/")
    records = load(ROOT, cache=cache)
    payload = {
        "corpus_sha256": digest([{k:r[k] for k in ("id", "generator_input_sha256", "presentation_sha256")} for r in records]),
        "reviewer_alias": reviewer,
        "items": [{"source_id": r["id"], "title": r["source"]["title"],
                   "author": r["source"]["author"], "url": r["source"]["url"],
                   "text": r["reference_text"], "brief": generator_input(r),
                   "generation_ready": r["generation_ready"]} for r in records],
    }
    encoded = json.dumps(payload, ensure_ascii=False).replace("<", "\\u003c").replace("&", "\\u0026")
    page = (ROOT / "scripts/essay-review.template.html").read_text(encoding="utf-8")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(page.replace("__PAYLOAD__", encoded), encoding="utf-8")
    return {"page": str(target), "items": len(records), "human_reviews_created": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--reviewer", required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(build(args.cache, args.output, args.reviewer), ensure_ascii=False))
    except Invalid as exc:
        parser.exit(1, str(exc) + "\n")
