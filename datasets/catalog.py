"""Index the existing Origin24 files without moving or duplicating any evidence."""

import csv
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASE = ROOT / "research/origin24"
DATA = BASE / "data"
READABLE = DATA / "readable"
BOOKS = BASE / "sources/book-rights.jsonl.gz"
INDEX = HERE / "catalog.json"
SPLITS = ("train", "dev", "cal", "test", "external")
GENRES = dict(
    books="书籍梗概",
    news="英语新闻",
    poetry="英语诗歌",
    recipes="食谱做法",
    reddit="英语论坛帖",
    reviews="电影评论",
)
SOURCE = "https://github.com/Prism-Shadow/TuringBench"
REVISION = "3df7c7325f07d3a603ed90517508ae756a92dc4c"
WEB = f"{SOURCE}/blob/{REVISION}/"


def relative(path):
    return path.relative_to(ROOT).as_posix()


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def lines(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as file:
        yield from map(json.loads, file)


def verify(condition, name):
    if not condition:
        raise ValueError(f"数据不一致 / {name}")


def vectors(track, row):
    if track == "genres":
        return row["human"], row["ai"][row["primary"]]
    return row["x"]


def picture(image):
    file = READABLE / image["file"]
    verify(
        file.resolve().parent == (READABLE / "charts").resolve()
        and file.suffix == ".png"
        and digest(file) == image["sha256"],
        image["file"],
    )
    return file


def build():
    with (ROOT / "01_domains/domains.csv").open(encoding="utf-8-sig") as file:
        core = {row["领域ID"]: row["大类"] for row in csv.DictReader(file)}
    schemas = {p.stem: p for p in sorted((DATA / "schema").glob("*.json"))}
    verify(len(core) == 24 and len(schemas) == 30 and core.keys() <= schemas.keys(), "领域表")
    catalog = dict(version="1.0.0", repository=SOURCE, revision=REVISION, tracks={}, files={}, sft={})

    def register(path):
        name = relative(path)
        catalog["files"][name] = digest(path)
        return name

    cases = set()
    groups = {}
    public = {}
    for track, names in (("features", [*core, *sorted(schemas.keys() - core.keys())]), ("genres", GENRES)):
        entries = catalog["tracks"][track] = {}
        for domain in names:
            extra = track == "genres"
            schema = DATA / "genres" / f"{domain}.json" if extra else schemas[domain]
            data = (DATA / ("genres" if extra else "")) / f"{domain}.jsonl.gz"
            spec = load(schema)
            registered = register(data)
            verify(
                spec["domain"] == domain
                and catalog["files"][registered] == spec["data" if extra else "sha256"],
                domain,
            )
            if extra:
                verify(spec["columns"] == load(schemas["fiction"])["columns"], domain)
            else:
                verify(
                    spec["family"] == core.get(domain, "extension")
                    and set(spec["columns"]) == set(spec["description"]),
                    domain,
                )
            counts = Counter()
            per_split = defaultdict(set)
            for row in lines(data):
                case, group, split = row["case"], row["group"], row["split"]
                verify(case and case not in cases and int(row["year"]) < 2022, case)
                cases.add(case)
                verify(split in SPLITS and group and groups.setdefault(group, split) == split, group)
                counts[split] += 1
                per_split[split].add(group)
                pair = vectors(track, row)
                verify(
                    len(pair) == 2
                    and all(
                        len(v) == len(spec["columns"])
                        and all(type(x) in (int, float) and math.isfinite(x) for x in v)
                        for v in pair
                    ),
                    case,
                )
                if domain in {"architecture", "fiction", "technical-blog", "data-viz"}:
                    public[case] = domain, split, group, row["model"], row["year"]
            verify(
                dict(counts) == spec["counts"]
                and {s: len(v) for s, v in per_split.items()} == spec["groups"],
                domain,
            )
            entries[domain] = dict(
                label=GENRES[domain] if extra else spec["label"],
                family="genres" if extra else spec["family"],
                data=registered,
                schema=register(schema),
                pairs=dict(counts),
                groups=spec["groups"],
            )

    for track, files in (("text", ["fiction.jsonl.gz", "technical.jsonl.gz"]), ("charts", ["charts.jsonl"])):
        entries = catalog["tracks"][track] = {}
        for name in files:
            path = READABLE / name
            registered = register(path)
            for row in lines(path):
                domain, case = row.get("domain", "fiction"), row["case"]
                verify(
                    public.pop(case, None) == (domain, row["split"], row["group"], row["model"], row["year"]),
                    case,
                )
                if track == "charts":
                    for side in ("human", "ai"):
                        picture(row["images"][side])
                else:
                    verify(row["human"].strip() and row["ai"].strip(), case)
                parent = catalog["tracks"]["features"][domain]
                entry = entries.setdefault(
                    domain,
                    dict(
                        label=parent["label"],
                        family=parent["family"],
                        data=registered,
                        subset_of=f"features/{domain}",
                        pairs=Counter(),
                    ),
                )
                entry["pairs"][row["split"]] += 1
    for path in (BOOKS, READABLE / "README.md", *sorted((READABLE / "notices").glob("*.txt"))):
        register(path)
    for path in sorted((BASE / "sft").glob("*.jsonl.gz")):
        with gzip.open(path) as file:
            count = sum(1 for _ in file)
        catalog["sft"][path.name.split(".")[0]] = dict(file=register(path), rows=count)
    return catalog


def summary(catalog):
    rows = []
    for track, entries in catalog["tracks"].items():
        counts = Counter()
        for item in entries.values():
            counts.update(item["pairs"])
        rows.append((track, len(entries), *(counts[s] for s in SPLITS), counts.total()))
    return rows


def table(catalog):
    parts = [
        "# 领域和分区",
        "",
        "数字均为对数。点击领域可查看数据文件，点击英文标识可查看字段。"
        "文本和图表是测量表中可公开原件的子集。[导出与评分](README.md) · [机器可读目录](catalog.json)",
        "",
    ]
    labels = dict(features="主研究测量表", genres="另六种英文体裁", text="公开文本", charts="公开图表")
    for track, n, *counts in summary(catalog):
        parts.extend(
            [
                f"## {labels[track]}（{track}）",
                "",
                "| 领域 | ID | 类别 | train | dev | cal | test | external | 合计 |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for domain, item in catalog["tracks"][track].items():
            ref = item.get("schema", "research/origin24/data/readable/README.md")
            sizes = [item["pairs"].get(s, 0) for s in SPLITS]
            parts.append(
                f"| [{item['label']}](../{item['data']}) | [{domain}](../{ref}) | {item['family']} | "
                + " | ".join(f"{x:,}" for x in [*sizes, sum(sizes)])
                + " |"
            )
        parts.extend([f"| {n} 域 | | | " + " | ".join(f"{x:,}" for x in counts) + " |", ""])
    return "\n".join(parts)


def refresh(write=False):
    catalog = build()
    outputs = {
        INDEX: json.dumps(catalog, ensure_ascii=False, indent=2) + "\n",
        HERE / "DOMAINS.md": table(catalog),
    }
    for file, content in outputs.items():
        if write:
            file.write_text(content, encoding="utf8", newline="\n")
        else:
            verify(file.read_bytes() == content.encode(), file.name)
    return catalog
