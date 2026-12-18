"""Evaluate natural interpretations of cues that switch a reference. Private source text never enters labels."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from .catalog import DATA, RESULTS, save_json, sha256
from .common import RAW, read, uid, write

VERSION = "paired-cues-v1"
HASHES = {
    "collection.xml": "032cf2471f99e110239dc942a5e69c88aeed7d60db2e8d559ea6a07ab855ed3a",
    "main_file.json": "3d256babd077805c8ff140cf704a26764c8cf7c4261a901fb59f90112bd714db",
    "winogrande_1.1.zip": "3619ab104d8be2977b25c90ff420cb42d491707dcc75362a1e5d22bc082b7318",
}
BASE = RAW / "twins"
HOME = DATA / "twins"
PRIVATE = Path("work/twins")
INPUTS = PRIVATE / "pairs.jsonl.gz"
LABELS = HOME / "labels.jsonl.gz"
INDEX = HOME / "index.json"
DEST = RESULTS / "referents/twins.json"
SECTIONS = ("zh", "dev", "train_xl")
LIMIT = 5000


def difference(a, b):
    """Longest common prefix and suffix with no reuse of a token in either member."""
    p = s = 0
    n = min(len(a), len(b))
    while p < n and a[p] == b[p]:
        p += 1
    while p + s < n and a[-s - 1] == b[-s - 1]:
        s += 1
    return a[p : len(a) - s], b[p : len(b) - s]


def assemble(section, index, cluster, sentences, questions, correct):
    if len(set(sentences)) != 2 or len(set(correct)) != 2:
        raise ValueError("Two sentences with different answers required")
    chunk = difference(*(a.split() for a in sentences))
    zh = section == "zh"
    sep = "" if zh else " "
    texts = [sep.join(a.split()) for a in sentences]
    query = [sep.join(q.split()) for q in questions]
    options = [sep.join(name.split()) for name in correct]
    if set(options) == {""} or "" in options or len(set(options)) != 2:
        raise ValueError("Answer variants merged")
    clean = sorted(options, key=lambda v: uid(VERSION, "option", v))
    pair = uid(VERSION, section, index)
    order = sorted(range(2), key=lambda j: uid(VERSION, "version", pair, j))
    public = dict(
        pair=pair,
        group=uid(VERSION, section, "base", cluster),
        section=section,
        same_question=query[0] == query[1],
        lengths=[len(chunk[j]) for j in order],
        y=[clean.index(options[j]) for j in order],
    )
    views = [dict(text=texts[j], question=query[j], cue=sep.join(chunk[j])) for j in order]
    private = dict(pair=pair, versions=views, options=clean, zh=zh)
    return public, private


def mandarin(audit):
    root = ET.parse(BASE / "collection.xml").getroot()
    source = json.loads((BASE / "main_file.json").read_text("utf-8"))
    audit["total"] = len(root)
    for i, (node, metadata) in enumerate(zip(root, source, strict=True)):
        if int(node.attrib["id"]) != i or [v.tag for v in node[:2]] != [
            "special_version",
            "alternate_version",
        ]:
            raise ValueError("Invalid Mandarin schema order")
        a, b = node[:2]
        y = [v.findtext("correct_answer") for v in (a, b)]
        other = [v.findtext("wrong_answer") for v in (a, b)]
        if (y[::-1] == other) == any("[" in v for v in metadata["answers"]):
            raise ValueError("Mandarin choice variants disagree with origin")
        if y[::-1] != other:
            audit["variable_answers"] += 1
            continue
        versions = [v.findtext("text") for v in (a, b)]
        questions = [v.findtext("question") for v in (a, b)]
        yield assemble("zh", i, metadata["origin"]["id"], versions, questions, y)


def english(audit):
    raw = {}
    with ZipFile(BASE / "winogrande_1.1.zip") as archive:
        for key in SECTIONS[1:]:
            with archive.open("winogrande_1.1/" + key + ".jsonl") as f:
                raw[key] = [json.loads(line) for line in f]

    def normalized(r):
        return " ".join(r["sentence"].casefold().split())

    seen = Counter(normalized(row) for rows in raw.values() for row in rows)
    for key, records in raw.items():
        groups = defaultdict(list)
        for row in records:
            base, code = row["qID"].rsplit("-", 1)
            if code not in ("1", "2") or row["sentence"].count("_") != 1:
                raise ValueError("Invalid Winogrande item")
            groups[base].append(row)
        detail = Counter(total=len(records))
        available = []
        for base, rows in groups.items():
            if len(rows) == 1:
                detail["singles"] += 1
                continue
            if len(rows) != 2 or len({q["qID"] for q in rows}) != 2:
                raise ValueError("Ambiguous pair")
            detail["matched"] += 1
            a, b = rows
            if {v["answer"] for v in rows} != {"1", "2"} or any(a[k] != b[k] for k in ("option1", "option2")):
                raise ValueError("Options or answers changed")
            if any(seen[normalized(q)] > 1 for q in rows):
                detail["duplicate_pair"] += 1
                continue
            available.append(base)
        audit[key] = dict(detail)
        for base in sorted(available, key=lambda k: uid(VERSION, "sample", key, k))[:LIMIT]:
            rows = groups[base]
            answers = [t["option" + t["answer"]] for t in rows]
            yield assemble(key, base, base, [t["sentence"] for t in rows], ["", ""], answers)


def prepare():
    for filename, digest in HASHES.items():
        if sha256(BASE / filename) != digest:
            raise ValueError("Check historical edition")
    audit = {"zh": Counter()}
    rows = sorted([*mandarin(audit["zh"]), *english(audit)], key=lambda pair: pair[0]["pair"])
    if len({k["pair"] for k, _ in rows}) != len(rows):
        raise ValueError("Duplicate items")
    counts = Counter(k["section"] for k, _ in rows)
    groups = {g: len({k["group"] for k, _ in rows if k["section"] == g}) for g in SECTIONS}
    write(INPUTS, (p for _, p in rows))
    write(LABELS, (v for v, _ in rows))
    report = dict(
        version=VERSION,
        sources=HASHES,
        audit=audit,
        counts=counts,
        groups=groups,
        queries=sha256(INPUTS),
        labels=sha256(LABELS),
    )
    save_json(INDEX, report)
    if len(list(read(INPUTS))) != len(list(read(LABELS))):
        raise ValueError("Missing prompt")
    print(counts, groups, audit, flush=True)


if __name__ == "__main__":
    prepare()
