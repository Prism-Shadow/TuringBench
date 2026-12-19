"""Export single-item detection data from the checkout, using only Python 3.12."""

import argparse
import json
import random
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urljoin

from catalog import (
    BOOKS,
    HERE,
    INDEX,
    READABLE,
    REVISION,
    ROOT,
    SPLITS,
    WEB,
    digest,
    lines,
    load,
    picture,
    refresh,
    relative,
    summary,
    vectors,
    verify,
)


def encode(record):
    return json.dumps(record, separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n"


def checked(catalog, name):
    path = ROOT / name
    verify(digest(path) == catalog["files"][name], name)
    return path


def examples(catalog, track, split, selected):
    """Each technical file contains multiple domains. Only open each file once."""
    entries = catalog["tracks"][track]
    for path in dict.fromkeys(entries[d]["data"] for d in selected):
        fixed = Path(path).name.split(".")[0]
        for row in lines(checked(catalog, path)):
            domain = row.get("domain", fixed)
            if row["split"] == split and domain in selected:
                yield domain, row


def credit(row, books):
    note = {k: v for k, v in row.items() if k not in {"context", "prompt", "human", "ai", "data", "images"}}
    if "book" in row:
        note["book_info"] = books[row["book"]]
    return note


def notices(catalog, private):
    for path in (READABLE / "notices").glob("*.txt"):
        checked(catalog, relative(path))
    shutil.copytree(READABLE / "notices", private / "notices")
    name = relative(READABLE / "README.md")
    text = checked(catalog, name).read_text(encoding="utf-8")
    text = re.sub(r"\]\(([^)]+)\)", lambda m: "](" + urljoin(WEB + name, m[1]) + ")", text)
    (private / "SOURCE.md").write_text(text, encoding="utf-8", newline="\n")


def prepare(folder, catalog, track, split, domain, core):
    entries = catalog["tracks"][track]
    if core and track != "features":
        raise ValueError("--core 仅用于工作簿的 24 个领域，请选 features")
    selected = {
        d: r
        for d, r in entries.items()
        if r["pairs"].get(split) and domain in ("all", d) and not (core and r["family"] == "extension")
    }
    if not selected:
        raise ValueError("该领域或分区没有对应样本")
    private = folder / "private"
    private.mkdir(parents=True)
    if track in ("features", "genres"):
        columns = {}
        for d, entry in selected.items():
            spec = load(checked(catalog, entry["schema"]))
            desc = (
                spec.get("description")
                or load(checked(catalog, catalog["tracks"]["features"]["fiction"]["schema"]))["description"]
            )
            columns[d] = [{"name": k, "description": desc[k]} for k in spec["columns"]]
        (folder / "columns.json").write_text(
            json.dumps(columns, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
    else:
        notices(catalog, private)
        books = {r["book"]: r for r in lines(checked(catalog, relative(BOOKS)))}
        credits = []
        if track == "charts":
            (folder / "images").mkdir()
    # Retain the same ordering and seed as the existing 607-pair text demo.
    items = []
    for d, row in examples(catalog, track, split, selected):
        if track in ("features", "genres"):
            pair = vectors(track, row)
        else:
            credits.append(encode(credit(row, books)))
            pair = [row[k] if track == "text" else picture(row["images"][k]) for k in ("human", "ai")]
        for y, value in enumerate(pair):
            if track != "charts":
                field = "text" if track == "text" else "values"
                value = encode({"domain": d, field: value})
            items.append((row["case"], d, y, value, row["group"]))
    counts = {d: r["pairs"][split] for d, r in selected.items()}
    verify(len(items) == sum(counts.values()) * 2, "样本数量")
    if track in ("text", "charts"):
        (private / "credits.jsonl").write_text("".join(credits), encoding="utf-8", newline="\n")
    random.Random(672110).shuffle(items)
    with (
        (folder / "inputs.jsonl").open("w", encoding="utf-8", newline="\n") as dest,
        (private / "key.jsonl").open("w", encoding="utf-8", newline="\n") as key,
    ):
        for i, (case, d, y, value, group) in enumerate(items, 1):
            if track == "charts":
                name = f"images/{i:06d}.png"
                shutil.copyfile(value, folder / name)
                value = encode({"domain": d, "image": name})
            dest.write(value)
            label = dict(line=i, case=case, domain=d, y=y)
            if track in ("features", "genres"):
                label["group"] = group
            key.write(encode(label))
    shutil.copyfile(HERE / "score.py", folder / "score.py")
    hashes = {p.relative_to(folder).as_posix(): digest(p) for p in sorted(folder.rglob("*")) if p.is_file()}
    manifest = dict(
        version=catalog["version"],
        revision=REVISION,
        track=track,
        split=split,
        domain=domain,
        core=core,
        pairs=sum(counts.values()),
        by_domain=counts,
        sha256=hashes,
    )
    (folder / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return manifest


def export(output, track, split, domain="all", core=False):
    if output.exists() or output.is_symlink():
        raise ValueError("请选择尚未存在的输出目录")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        folder = Path(temp) / "data"
        manifest = prepare(folder, load(INDEX), track, split, domain, core)
        folder.rename(output)
    print(f"{track} / {split} / {manifest['pairs']:,} pairs / {manifest['pairs'] * 2:,} inputs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="查看分区统计")
    sub.add_parser("verify", help="按记录检查原始文件、分区、校验值和目录")
    sub.add_parser("index", help="维护者使用，重建目录")
    out = sub.add_parser("export", help="导出单份评测输入、答案、评分器")
    out.add_argument("track", choices=("features", "genres", "text", "charts"))
    out.add_argument("split", choices=SPLITS)
    out.add_argument("output", type=Path)
    scope = out.add_mutually_exclusive_group()
    scope.add_argument("--domain", default="all", help="单个领域的英文 ID")
    scope.add_argument("--core", action="store_true", help="工作簿 24 域")
    args = parser.parse_args()
    try:
        if args.cmd == "export":
            export(args.output, args.track, args.split, args.domain, args.core)
        else:
            index = load(INDEX) if args.cmd == "list" else refresh(write=args.cmd == "index")
            print("track     domains   train     dev     cal    test external   pairs")
            for name, *counts in summary(index):
                print(f"{name:<9}" + "".join(f"{x:8}" for x in counts))
    except (KeyError, ValueError, OSError) as error:
        parser.error(str(error))
