"""Build the offline HTML reader from the repository's actual candidate files.

No model calls, network requests, or edits to questions/reviews are performed.
Run from any directory: python scripts/build_reader.py
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from turingbench.pipeline import catalog, disposition, jsonl, rubric_map, validate  # noqa: E402

READER_FILES = ("index.html", "scripts/build_reader.py", "scripts/reader.template.html")
DOC_FILES = (
    "README.md", "PIPELINE_HANDOFF.md", "CONTRIBUTING.md", "PROTOCOL.md",
    "00_methods/README.md", "00_methods/domain-discovery.md",
    "00_methods/question-authoring.md", "00_methods/curation.md",
    "01_domains/README.md", "02_questions/README.md", "03_curation/README.md",
    "02_questions/calibration/helpsteer2/README.md",
    "03_curation/pilots/pilot-001/README.md",
    "03_curation/pilots/blind-essay-001/README.md",
    "03_curation/collections/public-001/README.md",
    "03_curation/collections/public-001/essay-review/README.md",
    "validation/essay-generation-001/README.md",
    "00_methods/human-works-collection.md",
    "00_methods/essay-sampling-v2.md",
    "03_curation/collections/essay-next-001/README.md",
    "00_methods/essay-discriminator.md",
    "validation/essay-discriminator/README.md",
    "validation/essay-discriminator-001/README.md",
    "validation/essay-discriminator-002/README.md",
    ".agents/skills/turingbench-curation/SKILL.md",
    ".agents/skills/turingbench-essay-discriminator/SKILL.md",
    ".agents/skills/turingbench-essay-generator/SKILL.md",
    "00_methods/essay-generator.md",
    "validation/essay-generator-001/README.md",
    "03_curation/collections/essay-next-001/generated-content-reviews/README.md",
    "00_methods/essay-quality-v2.md",
    "validation/essay-quality-002/README.md",
    "03_curation/collections/essay-quality-002/README.md",
    ".agents/skills/turingbench-essay-quality/SKILL.md",
    "validation/essay-paired-003/README.md",
    "03_curation/collections/essay-paired-003/README.md",
)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def git(root: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(root), *args], encoding="utf-8", errors="strict"
    )


def file_manifest(root: Path, base: str) -> list[dict]:
    """Track the planned upload, excluding arbitrary untracked/private files.

    The base is the recorded upstream commit, not HEAD^, so later commits do not
    silently change the meaning of 'new file'. Git is optional in a source ZIP.
    """
    try:
        paths = set(filter(None, git(root, "ls-files", "-z").split("\0")))
        baseline = set(filter(None, git(root, "ls-tree", "-rz", "--name-only", base).split("\0")))
        changed = set(filter(None, git(root, "diff", "--name-only", "--no-renames", "-z", base).split("\0")))
        paths.update(READER_FILES)
        origin = "git"
    except (FileNotFoundError, subprocess.CalledProcessError):
        # Explicit public roots only. Never recursively scan private/, outputs/,
        # environments or dependencies when rebuilding from a downloaded ZIP.
        public_roots = ("00_methods", "01_domains", "02_questions", "03_curation",
                        "src", "scripts", "tasks", "tests", "validation", ".github", ".agents/skills")
        paths = set(DOC_FILES) | set(READER_FILES)
        for name in public_roots:
            paths.update(p.relative_to(root).as_posix() for p in (root / name).rglob("*")
                         if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc")
        paths.update(p.name for p in root.iterdir()
                     if p.is_file() and (p.suffix in {".md", ".json", ".toml"}
                                        or p.name in {"LICENSE", "uv.lock", ".gitignore", ".gitattributes"}))
        baseline, changed, origin = set(), set(), "archive"
    entries = []
    for path in sorted(paths):
        if path == "index.html" or (root / path).is_file():
            status = ("unknown" if origin == "archive" else
                      "added" if path not in baseline else
                      "modified" if path in changed else "existing")
            entries.append({"path": path, "group": path.split("/")[0] if "/" in path else "根目录",
                            "change": status})
    return entries


def build(root: Path, output: Path, snapshot_date: str) -> dict:
    structural = validate(root)
    delivery = read_json(root / "validation/pipeline-delivery.json")
    domains = catalog(root)
    rubrics = rubric_map(root)
    review_map = defaultdict(list)
    for path in sorted((root / "03_curation").glob("*/*/reviews/*.json")):
        review = read_json(path)
        review_map[review["question_id"]].append({"path": path.relative_to(root).as_posix(), "record": review})
    entries, status_counts = [], Counter()
    for path in sorted((root / "02_questions").glob("*/*/questions/*.json")):
        q = read_json(path)
        reviews = review_map[q["id"]]
        current = [r["record"] for r in reviews if r["record"]["question_sha256"] == q["content_sha256"]]
        status = disposition(q, current)
        status_counts[status] += 1
        entries.append({"question": q, "path": path.relative_to(root).as_posix(),
                        "status": status, "reviews": reviews})
    for d in domains:
        path = f"01_domains/{d['family']}/{d['id']}/README.md"
        d["readme_path"] = path
        d["notes"] = (root / path).read_text(encoding="utf-8") if (root / path).is_file() else ""
    documents = [{"path": p, "text": (root / p).read_text(encoding="utf-8")}
                 for p in DOC_FILES if (root / p).is_file()]
    legacy = [{"path": p.relative_to(root).as_posix(), "task": read_json(p)}
              for p in sorted((root / "tasks").glob("*.json"))]
    try:
        revision = git(root, "rev-parse", "--short", "HEAD").strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        revision = "源文件快照"
    data = {
        "meta": {"snapshot_date": snapshot_date, "source_commit": revision,
                 "base_commit": delivery["base_commit"],
                 "repository": delivery["public_repository"],
                 "publication_record": delivery, "reader_version": 1},
        "structural": structural, "domains": domains, "rubrics": rubrics,
        "questions": entries, "status_counts": dict(status_counts),
        "documents": documents, "legacy": legacy,
        "calibration": jsonl(root / "02_questions/calibration/helpsteer2/preferences.jsonl"),
        "calibration_receipt": read_json(root / "02_questions/calibration/helpsteer2/import-receipt.json"),
        "files": file_manifest(root, delivery["base_commit"]),
    }
    # Embedded JSON is inert data. Escape HTML delimiters so a future question
    # containing '</script>' cannot escape the data block. The UI also escapes
    # every data value before inserting it into HTML.
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    for char, escaped in (("&", "\\u0026"), ("<", "\\u003c"), (">", "\\u003e"),
                          ("\u2028", "\\u2028"), ("\u2029", "\\u2029")):
        payload = payload.replace(char, escaped)
    template = (ROOT / "scripts/reader.template.html").read_text(encoding="utf-8")
    if template.count("__TURINGBENCH_DATA__") != 1:
        raise ValueError("The reader template must contain exactly one data marker")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(template.replace("__TURINGBENCH_DATA__", payload), encoding="utf-8", newline="\n")
    return {"output": str(output), "questions": len(entries), "domains": len(domains),
            "calibration_pairs": len(data["calibration"]), "legacy_tasks": len(legacy),
            "files": len(data["files"]), "status_counts": dict(status_counts),
            "bytes": output.stat().st_size}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--date", default=datetime.now(timezone(timedelta(hours=8))).date().isoformat())
    args = parser.parse_args()
    root = args.root.resolve()
    output = args.output.resolve() if args.output else root / "index.html"
    print(json.dumps(build(root, output, args.date), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
