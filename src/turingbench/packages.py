"""RFC-0001 package export. Preview packages explicitly lack a published data source."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import re
import tomllib
from .io import Invalid, digest
from .protocol import suite


def quoted(value: str) -> str:
    import json
    return json.dumps(value, ensure_ascii=False)


def export(tasks_dir: Path, output: Path, *, data_url: str | None = None,
           commit: str | None = None, author: str = "TuringBench contributors", preview: bool = False) -> list[Path]:
    tasks = suite(tasks_dir)
    if not preview and (not data_url or not re.fullmatch(r"https://github.com/[\w.-]+/[\w.-]+", data_url)
                        or not commit or not re.fullmatch(r"[0-9a-f]{40}", commit)):
        raise Invalid("Release export requires an actual GitHub data repository and full 40-character commit")
    paths = []
    for split in ("train", "val", "test"):
        bid = f"penguinharness-benchmark-turingbench-{split}"
        base = output / bid
        if base.exists():
            raise Invalid("Package exists; export to a fresh directory and review the diff")
        base.mkdir(parents=True)
        manifest = {
            "id": bid, "title": f"TuringBench {split.title()}", "title_zh": f"TuringBench {split} 集",
            "description": "Four-domain pilot for quality-gated human-likeness: writing, visual artifacts, group chat, and interaction trajectories. Separate human-panel and model-proxy results; evidence-grounded diagnostics.",
            "version": "0.1.0", "last_update": "2026-12-03T00:00:00Z", "status": "draft"}
        if not preview:
            manifest["data_url"] = data_url
        content = "\n".join(f"{k} = {quoted(v)}" for k, v in manifest.items())
        content += '\nreferences = ["https://arxiv.org/abs/2109.13296", "https://github.com/Prism-Shadow/penguin-harness-community/issues/96"]\n'
        content += f"\n[author]\nname = {quoted(author)}\n"
        (base / "benchmark_config.toml").write_text(content, encoding="utf-8")
        for index, item in enumerate((t for t in tasks if t["split"] == split), 1):
            case_id = f"CASE-{index:03d}-{item['domain']}-{item['scenario']}"
            case = base / case_id
            (case / "statement").mkdir(parents=True)
            (case / "rubric").mkdir()
            config = f"id = {quoted(case_id)}\ntitle = {quoted(item['domain'] + ': ' + item['scenario'])}\ndescription = {quoted(item['prompt'][:180])}\n\n[budget]\ntimeout = 1200\ncpus = 2\nram = 4\ndisk = 8\ngpus = 0\n"
            (case / "task_config.toml").write_text(config, encoding="utf-8")
            source = (f"Task source: {data_url}/blob/{commit}/tasks/{item['id']}.json\nData checkout: `{commit}`.\n"
                      if not preview else "**LOCAL DEVELOPMENT PREVIEW — not ready for import/publication.**\nNo external data repository or commit has been published. Run from the local data checkout documented in DECISIONS.md.\n")
            statement = f"# {item['domain']}: {item['scenario']}\n\n{source}\n## Task\n\n{item['prompt']}\n\n"
            statement += f"Task ID: `{item['id']}`. Language: `{item['language']}`. Task revision SHA-256: `{digest(item)}`.\n\n"
            statement += "## Submission\n\nProduce a normalized artifact manifest and all referenced assets. Use the data repository's capture/render commands; do not substitute descriptions for rendered pages, slides, finished clips or recorded actions. Never read human reference assets, private pair mappings, votes or evaluator credentials.\n\n"
            statement += "## How this case is run\n\nThe task requires an isolated solver and evaluator. The data repository README specifies artifact generation, human/proxy grading, capture receipts and the release gates. Harbor integration is still pending validation; this draft must not be represented as a verified Harbor task.\n"
            (case / "statement" / "README.md").write_text(statement, encoding="utf-8")
            rubric = f"# Evaluator rubric\n\nTask: `{item['id']}`; split: `{split}`.\n\n"
            rubric += "Evaluate the actual artifact against the public requirements, then compare it with a verified same-task human reference under anonymous randomized A/B presentation. Keep task quality Q and human-likeness H separate. Objective gate failure or Q < 0.75 gives joint reward 0; otherwise reward is H. For each pair H is the proportion of candidate wins plus half the proportion of ties. Report the reward multiplied by 100, and retain both raw components.\n\n"
            rubric += "Official human-panel evaluation requires at least three independent consenting reviewers; model-proxy results must be labeled separately and cannot supply a human Turing Pass Rate. Each rater votes once per comparison. Diagnoses must point to exact quotes, image bounding boxes, video time ranges or event IDs in the immutable displayed artifacts.\n\n"
            rubric += "A missing reference, failed judge, missing signature, unsupported modality, malformed evidence or incomplete coverage produces a grading error with no reward. Do not silently drop tasks. Fixture-only reports are never benchmark results. Preserve pair/vote hashes, task/data versions, exact model identifiers, seeds, budgets and State hashes.\n\n"
            rubric += "Training feedback comes only from public briefs and observed training outputs; private references and rating rationales must not enter the Optimizer. Validation selects frozen Skills; test results do not select candidates.\n"
            (case / "rubric" / "README.md").write_text(rubric, encoding="utf-8")
        paths.append(base)
    return paths


def validate(directory: Path) -> dict:
    count = 0
    packages = []
    for path in sorted(directory.glob("penguinharness-benchmark-turingbench-*")):
        meta = tomllib.loads((path / "benchmark_config.toml").read_text(encoding="utf-8"))
        required = {"id", "title", "description", "version", "last_update", "status", "author"}
        if required - meta.keys() or meta["id"] != path.name or meta["status"] != "draft":
            raise Invalid("Invalid benchmark manifest")
        if not re.fullmatch(r"[a-zA-Z0-9-]+", meta["id"]) or not re.fullmatch(r"\d+\.\d+\.\d+", meta["version"]):
            raise Invalid("Invalid package id/version")
        datetime.fromisoformat(meta["last_update"].replace("Z", "+00:00"))
        if not meta["author"].get("name"):
            raise Invalid("Package author missing")
        cases = list(path.glob("CASE-*"))
        if not cases:
            raise Invalid("Empty package")
        for case in cases:
            conf = tomllib.loads((case / "task_config.toml").read_text(encoding="utf-8"))
            if conf.get("id") != case.name or not conf.get("title") or not conf.get("description"):
                raise Invalid("Invalid case manifest")
            for folder in ("statement", "rubric"):
                if not (case / folder / "README.md").read_text(encoding="utf-8").strip():
                    raise Invalid("Empty case description")
            count += 1
        packages.append(path.name)
    if not packages:
        raise Invalid("No TuringBench packages")
    return {"packages": packages, "cases": count, "format_valid": True,
            "note": "Format validation does not establish runnable/publication readiness."}
