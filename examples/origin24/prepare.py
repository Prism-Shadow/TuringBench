"""Make an offline text evaluation kit from the already published test split."""

import argparse
import gzip
import json
import random
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urljoin

from score import get_key

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / "research/origin24"
SOURCE = BASE / "data/readable"
WEB = "https://github.com/Prism-Shadow/TuringBench/blob/work/three-stage-pipeline/"


def rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def save(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as dest:
        for row in data:
            dest.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")


def copy_notes(path, destination):
    url = WEB + path.relative_to(HERE.parents[1]).as_posix()
    text = path.read_text(encoding="utf-8")
    text = re.sub(r"\]\(([^)]+)\)", lambda match: "](" + urljoin(url, match[1]) + ")", text)
    destination.write_text(text, encoding="utf-8", newline="\n")


def prepare(folder):
    items = {}
    books = {r["book"]: r for r in rows(BASE / "sources/book-rights.jsonl.gz")}
    credits = []
    for name in ("fiction", "technical"):
        for row in rows(SOURCE / (name + ".jsonl.gz")):
            if row["split"] != "test":
                continue
            case = row["case"]
            if case in items:
                raise ValueError("Duplicate case")
            items[case] = row
            credit = {k: v for k, v in row.items() if k not in {"context", "prompt", "human", "ai"}}
            if "book" in row:
                credit["book_info"] = books[row["book"]]
            credits.append(credit)

    order = [(c, side) for c in items for side in ("human", "ai")]
    random.Random(672110).shuffle(order)
    inputs, labels = [], []
    for line, (case, side) in enumerate(order, start=1):
        row = items[case]
        domain = row.get("domain", "fiction")
        inputs.append({"domain": domain, "text": row[side]})
        labels.append({"line": line, "case": case, "domain": domain, "y": int(side == "ai")})
    save(folder / "test.jsonl", inputs)
    save(folder / "key.jsonl", labels)
    save(folder / "credits.jsonl", credits)
    get_key(folder)
    shutil.copyfile(HERE / "score.py", folder / "score.py")
    shutil.copytree(SOURCE / "notices", folder / "notices")
    copy_notes(SOURCE / "README.md", folder / "SOURCE.md")
    (folder / "README.md").write_text(
        "# Origin24 公开文本评测\n\n"
        "给检测器的输入是 `test.jsonl`，共 1,214 行。每条预测写一行，如 "
        '`{"line":1,"score":0.7}`。行号从 1 开始，分数是模型来源概率。\n\n'
        "在本目录运行 `python score.py predictions.jsonl`。也可直接传入 Origin24 的批量输出。"
        "不要向检测器提供答案或出处。转发时保留署名、来源说明和许可文件。\n\n"
        f"[完整说明]({WEB}examples/origin24/README.md) · [来源说明](SOURCE.md)\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"{len(items)} pairs / {len(inputs)} inputs")


def main():
    parser = argparse.ArgumentParser(description="导出已打乱的公开文本测试集及评分程序")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("请选择尚未存在的目录")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        part = Path(tmp) / "kit"
        part.mkdir()
        prepare(part)
        part.rename(args.output)


if __name__ == "__main__":
    main()
