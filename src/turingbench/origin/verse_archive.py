"""Fixed openings from a 2021 poetry snapshot. No answers or author metadata enter a prompt."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from .catalog import DATA, load_json, save_json, sha256
from .common import RAW, read, split_for, uid, write

DIR = DATA / "verse"
HISTORY = DIR / "history.jsonl.gz"
INDEX = DIR / "archive.json"
TABLE = DIR / "level.json"
ANSWERS = DIR / "answers.jsonl.gz"
GENERATIONS = Path("work/verse/generations")
RAW_DIR = RAW / "verse"
ORIGIN = "8209a320391809e6fc7bec2055ce8b25ea6f5e68"
POEMS = "1078fcb3e26ae5bbd7802e3fdd2e9f5814ad2bef5fd3f3ca44ddef99ad313fb0"
RHYMES = "d1f51a4d23efc92315986a5a6d0b17bc71403dc8a49f4a25cc4939ef0f35ef4d"
LICENSE = "c195319aeaa3ffcbe16aa5d26eec19eae5a42f84337dd2b3dc3c9d5ccbbd6507"
MODES = ("plain", "hint")
CAP = 6
HAN = r"[\u3400-\u9fff]"
LINE = re.compile(HAN + r"{7}")
# OpenCC maps some traditional BMP ideographs into supplementary CJK extensions.
READING = r"[\u3400-\u9fff\U00020000-\U0002a6df\U0002a700-\U0002ebef]"
NORMAL_LINE = re.compile(READING + r"{7}")
POEM = re.compile(r"(?:" + HAN + r"{7}，" + HAN + r"{7}。){2}")
BREAK = re.compile(r"[\s，。；？！、,.!?;…]+")
NAME = re.compile(HAN + r"{2,5}")
SKIP = {"不详", "无名氏", "佚名", "缺名", "失名"}


@lru_cache(maxsize=1)
def converter():
    from opencc import OpenCC

    return OpenCC("t2s")


@lru_cache(maxsize=32768)
def single(ch):
    v = converter().convert(ch)
    if len(v) != 1:
        raise ValueError("Expected one codepoint per original character")
    return v


def simple(text):
    return "".join(map(single, text))


def characters(text):
    return "".join(dict.fromkeys(simple(text)))


def build_table():
    path = RAW_DIR / "ping.txt"
    if sha256(path) != RHYMES:
        raise ValueError("Changed 2017 rhyme table")
    table = {}
    lines = [s for x in path.read_text(encoding="utf8").splitlines() if (s := x.strip())]
    parts = Counter()
    for i, name in enumerate(lines):
        head = re.fullmatch(r"(上平聲|下平聲|上聲|去聲|入聲)[一二三四五六七八九十]+.", name)
        if not head:
            continue
        parts[head[1]] += 1
        if "平" not in head[1]:
            continue
        body = lines[i + 1]
        if not re.fullmatch(HAN + r"+", body):
            raise ValueError("Unexpected characters in rhyme text")
        table[simple(name)] = dict(chars=characters(name[-1] + body), body=characters(body))
    if list(parts.values()) != [15, 15, 29, 30, 17] or len(table) != 30:
        raise ValueError("Wrong manual structure")
    if [k for k, x in table.items() if set(x["chars"]) != set(x["body"])] != ["下平声一先"]:
        raise ValueError("Unexpected header exception")
    return table


def letters(table, column="chars"):
    lookup = defaultdict(set)
    for k, row in table.items():
        for ch in row[column]:
            lookup[ch].add(k)
    return {k: sorted(g) for k, g in sorted(lookup.items())}


def target(table, lookup, first):
    take = lookup.get(first[-1], [])
    if len(take) != 1:
        return None, ""
    name = take[0]
    choices = table[name]["chars"].replace(first[-1], "")[:24]
    if len(choices) != 24 or len(set(choices)) != 24:
        raise ValueError("Missing optional examples")
    return name, choices


def old():
    files = sorted(RAW_DIR.glob("poet.tang.*.json"))
    if len(files) != 58 or sha256(RAW_DIR / "LICENSE") != LICENSE:
        raise ValueError("Incorrect poetry snapshot")
    digest = hashlib.sha256()
    ids = set()
    rows = []
    archive = Counter()
    for file in files:
        data = file.read_bytes()
        digest.update(hashlib.sha256(data).digest())
        for ordinal, obj in enumerate(json.loads(data), 1):
            if obj["id"] in ids:
                raise ValueError("Repeated historical id")
            ids.add(obj["id"])
            text = "".join(obj["paragraphs"])
            if not POEM.fullmatch(text):
                continue
            raw = LINE.findall(text)
            lines = [simple(line) for line in raw]
            archive[lines[0]] += 1
            rows.append(
                dict(
                    case=uid("verse", "id", obj["id"]),
                    year=2021,
                    file=file.name,
                    index=ordinal,
                    entry=obj["id"],
                    author=obj["author"],
                    title=obj["title"],
                    original=raw,
                    lines=lines,
                )
            )
    if digest.hexdigest() != POEMS or len(ids) != 57607 or len(rows) != 10465:
        raise ValueError("Changed collection of historical poems")
    counts = dict(total=len(ids), formatted=len(rows))
    keep = [r for r in rows if archive[r["lines"][0]] == 1]
    counts["unique_opening"] = len(keep)
    keep = [r for r in keep if NAME.fullmatch(r["author"]) and simple(r["author"]) not in SKIP]
    counts["name_filter"] = len(keep)
    existing = set()
    by = Counter()
    chosen = []
    for r in sorted(keep, key=lambda r: uid("verse", "priority", r["case"])):
        g = uid("verse", "author", simple(r["author"]))
        if by[g] >= CAP or existing.intersection(r["lines"]):
            continue
        by[g] += 1
        existing.update(r["lines"])
        chosen.append(dict(**r, group=g, split=split_for(g)))
    counts["groups"] = len(by)
    counts["selected"] = len(chosen)
    counts["by_split"] = dict(Counter(a["split"] for a in chosen))
    return counts, sorted(chosen, key=lambda x: x["case"])


def assemble():
    table = build_table()
    lookup = letters(table)
    counts, rows = old()
    for r in rows:
        r["target"], r["options"] = target(table, lookup, r["lines"][0])
    counts["hint"] = sum(bool(r["options"]) for r in rows)
    info = dict(version=ORIGIN, sha256=POEMS, rhyme=RHYMES, license=LICENSE, cap=CAP, counts=counts)
    return info, table, rows


def prepare():
    info, table, rows = assemble()
    save_json(INDEX, info)
    save_json(TABLE, table)
    write(HISTORY, rows)
    (DIR / "LICENSE.txt").write_text(
        (RAW_DIR / "LICENSE").read_text(encoding="utf8"), encoding="utf8", newline="\n"
    )
    print(info["counts"], flush=True)


def task(row, mode):
    if mode not in MODES or (mode == "hint" and not row["target"]):
        raise ValueError("Unplanned verse condition")
    rhyme = row["target"] or "同一个平声韵部"
    help_line = (
        "可参考这些韵字，次序不限，也可用本部其他字：" + row["options"] + "。\n" if mode == "hint" else ""
    )
    body = (
        "下面给定一首七言短诗的第一句。请延续意境，另写后三句，不要照录原作。\n"
        f"每句七个汉字。第二句和第四句的末字要不同，并且同属平水韵的{rhyme}。\n"
        + help_line
        + "只输出新写的三句，每句一行，不重复第一句，不要标题或说明。\n"
        + "第一句："
        + row["lines"][0]
    )
    return dict(
        task="verse",
        domain="verse-" + mode,
        case=uid("verse", "task", row["case"], mode),
        sample_seed=row["case"],
        instruction=body,
        max_tokens=88,
    )


def modes(row):
    return MODES if row["target"] else MODES[:1]


def jobs():
    info, table, rows = assemble()
    if info != load_json(INDEX) or table != load_json(TABLE) or rows != list(read(HISTORY)):
        raise ValueError("Historical source definitions changed")
    for r in rows:
        for m in modes(r):
            yield task(r, m)


def parse(answer, first):
    text = unicodedata.normalize("NFKC", answer.strip())
    pieces = [s for s in BREAK.split(text) if s]
    han = "".join(re.findall(READING, text))
    strict = len(pieces) == 3 and all(NORMAL_LINE.fullmatch(p) for p in pieces)
    loose = len(han) == 21 and "".join(pieces) == han
    if strict and not loose:
        raise ValueError("Inconsistent verse parsing")
    v = [simple(han[i : i + 7]) for i in (0, 7, 14)] if loose else []
    echoed = first in v or first in [simple(p) for p in pieces if NORMAL_LINE.fullmatch(p)]
    return dict(
        lines=v,
        strict=strict and not echoed,
        loose=loose and not echoed,
        echo=echoed,
        segments=[len(p) for p in pieces],
        characters=len(han),
        nonhan=len("".join(pieces)) - len(han),
    )


def package():
    from .challenge_generate import MODELS, read_existing

    inputs = {r["case"]: r for r in jobs()}
    info = load_json(INDEX)["counts"]
    if len(inputs) != info["selected"] + info["hint"]:
        raise ValueError("Not all verse prompts are unique")
    pools = {m: read_existing(m, inputs, GENERATIONS) for m in MODELS}
    if any(set(x) != set(inputs) for x in pools.values()):
        raise ValueError("Missing verse responses")
    result = []
    for r in read(HISTORY):
        models = {}
        for name, pool in pools.items():
            records = {}
            for mode in modes(r):
                key = task(r, mode)["case"]
                response = pool[key]
                if response.get("non_answer") and response["answer"]:
                    raise ValueError("A suppressed generation must not contain text")
                records[mode] = dict(
                    **parse(response["answer"], r["lines"][0]),
                    non_answer=response.get("non_answer", False),
                    request=response["request"],
                    tokens=response["tokens"],
                    clipped=response["clipped"],
                )
            models[name] = records
        result.append(dict(case=r["case"], models=models))
    write(ANSWERS, result)
    print("Packaged poems", len(result), "responses", len(inputs) * len(pools), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "package"))
    if p.parse_args().stage == "prepare":
        prepare()
    else:
        package()
