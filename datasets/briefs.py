"""Export local PenguinHarness-style previews from the candidate question bank."""

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
USAGE = {
    "train": "仅训练集可用于改题和优化。",
    "val": "验证集仅用于选择版本，不向优化器反馈。",
    "test": "测试集仅用于评估锁定版本，不参与选型或优化。",
}
STAGES = {
    "artifact_required": "评分前需取得可核验的实际产物。",
    "specification_only": "仅有环境规格，尚无可运行的沙盒。请勿模拟操作记录或给出实测分数。",
}


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8", newline="\n")


def config(folder: Path, **fields: str | int) -> str:
    fields = dict(id=folder.name, **fields)
    return "".join(f"{k} = {json.dumps(v, ensure_ascii=False)}\n" for k, v in fields.items())


def rubric_text(q: dict, rubric: dict) -> str:
    gate = rubric["quality_gate"]
    dimensions = rubric["dimensions"]
    names = {d["name"] for d in dimensions}
    if len(names) != len(dimensions) or gate["dimension"] not in names or gate["minimum"] not in range(5):
        raise ValueError(f"Invalid rubric dimensions or quality gate for {q['id']}")
    rows = []
    for dim in dimensions:
        anchors = " | ".join(dim["anchors"][str(i)] for i in range(5))
        rows.append(f"| {dim['name']} | {dim['weight'] * 100:g}% | {anchors} |")
    table = "\n".join(rows)
    return f"""# 评分说明 · {rubric["id"]} · 百分制

仅供评审。{USAGE[q["split"]]}同一来源组的变体不能作为独立样本统计。

- 题目 `{q["id"]}`，分区 `{q["split"]}`，来源组 `{q["source_group"]}`
- 题目版本 SHA-256 `{q["content_sha256"]}`
- AI 辅助候选题（`candidate`），尚未通过人工审核。
- `{q["environment_status"]}` · {STAGES[q["environment_status"]]}

核验材料需覆盖 {", ".join(rubric["judge_modalities"])}。{rubric["required_evidence"]}。
{rubric["preference_alignment"]}。

| 维度 | 权重 | 0 | 1 | 2 | 3 | 4 |
| --- | --- | --- | --- | --- | --- | --- |
{table}

各项取 0–4 的整数。总分为各项得分的加权和乘以 25，满分 100 分，保留两位小数。
客观要求未通过，或「{gate["dimension"]}」低于 {gate["minimum"]} 分时，奖励为 0。其余情况奖励等于总分。
该分数不能用作人工图灵通过率或作者身份概率。
"""


def write_case(case: Path, q: dict, name: str, rubric: dict) -> None:
    title = f"{name} · {q['id']}"
    stage = STAGES[q["environment_status"]]
    scope = (
        "Specification only. No sandbox."
        if q["environment_status"] == "specification_only"
        else "Requires a verifiable artifact."
    )
    manifest = config(
        case,
        title=f"TuringBench · {q['id']}",
        title_zh=title,
        description=f"AI-assisted candidate brief in Chinese. {scope}",
        description_zh=f"AI 辅助候选题。{q['deliverable']}。{stage}",
    )
    write(case / "task_config.toml", manifest)
    statement = f"# {title}\n\n> 候选题预览。{stage}\n\n{q['prompt']}\n\n## 交付\n\n{q['deliverable']}\n"
    # Preserve the original prompt. Some briefs already include the full contract.
    for requirement in q["quality_requirements"]:
        if requirement not in q["prompt"]:
            statement += f"\n- {requirement}\n"
    write(case / "statement" / "README.md", statement)
    write(case / "rubric" / "README.md", rubric_text(q, rubric))


def export(output: Path, *, split: str | None = None, domain: str | None = None, root: Path = ROOT) -> dict:
    from turingbench import pipeline

    if output.exists() or output.is_symlink():
        raise ValueError("Choose a new output directory")
    pipeline.validate(root, require_full=True)
    names = {d["id"]: d["name"] for d in pipeline.catalog(root)}
    if domain is not None and domain not in names:
        raise ValueError("Unknown domain")
    rubrics = pipeline.rubric_map(root)
    questions = pipeline.questions(root)
    counts = {}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as scratch:
        staging = Path(scratch) / "preview"
        for part, usage in USAGE.items():
            if split is not None and split != part:
                continue
            package = staging / f"turingbench-briefs-{part}"
            candidates = (q for q in questions if q["split"] == part)
            # Filtering retains the same case IDs as a full export.
            count = 0
            for index, q in enumerate(candidates, 1):
                key = q["domain_id"]
                if domain is not None and domain != key:
                    continue
                if q["provenance"]["type"] != "original_ai_assisted" or q["environment_status"] not in STAGES:
                    raise ValueError(f"Unsupported candidate type for {q['id']}")
                write_case(package / f"CASE-{index:03d}-{q['id']}", q, names[key], rubrics[key])
                count += 1
            if not count:
                raise ValueError(f"No candidates in {part}")
            counts[part] = count
            manifest = config(
                package,
                title=f"TuringBench briefs · {domain or 'all domains'} · {part}",
                title_zh=f"TuringBench · {names[domain] if domain else '全部领域'} · {part}",
                description=f"Local preview of {count} AI-assisted briefs pending human review.",
                description_zh=f"{count} 道 AI 辅助候选题，仅供本地预览，尚未通过人工审核。{usage}",
                version="0.1.0",
                runs=1,
                status="draft",
                last_update="2026-12-19T03:18:18Z",
                data_url="https://github.com/Prism-Shadow/TuringBench",
            )
            write(package / "benchmark_config.toml", manifest + '\n[author]\nname = "Prism-Shadow"\n')
        if not counts:
            raise ValueError("Unknown split")
        staging.rename(output)
    return counts


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "src"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for the preview")
    parser.add_argument("--split", choices=USAGE)
    parser.add_argument("--domain", help="Domain ID, e.g. fiction")
    args = parser.parse_args()
    try:
        print(json.dumps(export(args.output, split=args.split, domain=args.domain)))
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))
