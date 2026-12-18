"""Publish a bounded readable subset of the already selected historical fiction pairs.

Only works with an explicit US public domain catalog entry and dated contributors are eligible.
Anonymous historical conversations, technical material and modern publications are never candidates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import tarfile
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

from .catalog import DATA, RESULTS, load_json, matrix, save_json, schema, sha256, vector
from .common import RAW, RELEASE, read, write
from .generate import prompt
from .samples_text import eligible
from .writing import features

CATALOG = RELEASE / "sources" / "book-rights.jsonl.gz"
INPUT = RAW / "book-rights.tar.bz2"
METADATA = RELEASE / "sources" / "book-editions.json"
EXAMPLES = DATA / "readable" / "fiction.jsonl.gz"
INFO = RESULTS / "readable.json"
US_STATUS = "Public domain in the USA."
CONTACT = re.compile(
    r"(?i)(?:[\w.-]+@[\w.-]+\.\w+|https?://|www\.|\b(?:\+?\d[ \-]*){9,}|\[removed\]|<\||\|>|gutenberg|project\s+gutenberg)"
)


def catalog():
    """The public metadata feed is mutable. Only the selected bibliographic fields are frozen."""
    books = {r["Text#"] for r in read(RELEASE / "sources" / "books.jsonl.gz")}
    found = {}
    with tarfile.open(INPUT, "r|bz2") as archive:
        for entry in archive:
            match = re.fullmatch(r"pg(\d+)\.rdf", Path(entry.name).name)
            if not match or match[1] not in books or not entry.isfile():
                continue
            number = match[1]
            if entry.size > 2_000_000 or number in found:
                raise ValueError("Unexpected bibliographic entry")
            with archive.extractfile(entry) as stream:
                raw = stream.read()
            book = ET.fromstring(raw).find("{*}ebook")
            if book is None or "ebooks/" + number not in book.attrib.values():
                raise ValueError("Edition ID mismatch")
            agents = []
            for agent in book.iterfind(".//{*}agent"):
                name = agent.findtext("{*}name")
                death = agent.findtext("{*}deathdate")
                agents.append(dict(name=name, death=int(death) if death and death.isdecimal() else None))
            found[number] = dict(
                book=number,
                rights=book.findtext("{*}rights"),
                title=book.findtext("{*}title"),
                issued=book.findtext("{*}issued"),
                contributors=agents,
                sha256=hashlib.sha256(raw).hexdigest(),
            )
    write(CATALOG, (found[k] for k in sorted(found)))
    source = load_json("origin/book-rights.tar.bz2.json")
    if sha256(INPUT) != source["sha256"]:
        raise ValueError("Catalog digest mismatch")
    save_json(METADATA, dict(feed=source, selected=len(found), wanted=len(books), sha256=sha256(CATALOG)))
    print("bibliography", len(found), len(books), flush=True)


def accepted(book):
    return bool(
        book
        and book.get("rights") == US_STATUS
        and book.get("issued")
        and book["issued"] < "2022"
        and book.get("title")
        and book.get("contributors")
        and all(a.get("name") and a.get("death") and a["death"] <= 1925 for a in book["contributors"])
    )


def clean_set(r):
    strings = [r[k] for k in ("context", "human", "ai")]
    return (
        eligible(*strings)
        and not any(CONTACT.search(s) for s in strings)
        and all(10 <= len(s) <= 1800 for s in strings)
    )


def cases():
    meta = load_json(METADATA)
    if sha256(CATALOG) != meta["sha256"]:
        raise ValueError("Unexpected edition snapshot")
    index = {r["book"]: r for r in read(CATALOG)}
    for r in read("work/text.jsonl.gz"):
        if r["domain"] != "fiction" or not r["source"].startswith(("pg/", "pg19")):
            continue
        num, where = r["locator"].split("#", 1)
        book = index.get(num)
        if not accepted(book) or not clean_set(r):
            continue
        if str(r["year"]) != book["issued"][:4]:
            continue
        item = {
            k: r[k] for k in ("case", "group", "split", "lang", "year", "human", "ai", "model", "context")
        }
        instruction, _ = prompt(r)
        yield dict(**item, book=num, loc=where, prompt=instruction, clipped=r["flags"]["ai_clipped"])


def audit():
    metadata = load_json(METADATA)
    if sha256(CATALOG) != metadata["sha256"]:
        raise ValueError("Book metadata mismatch")
    books = {v["book"]: v for v in read(CATALOG)}
    pairs = {r["case"]: r for r in matrix("fiction")}
    columns = schema("fiction")["columns"]
    groups = set()
    seen = set()
    totals = Counter()
    langs = Counter()
    clipped = 0
    for row in read(EXAMPLES):
        orig = pairs.pop(row["case"])
        record = books[row["book"]]
        if not (
            clean_set(row)
            and accepted(record)
            and record["issued"][:4] == str(row["year"])
            and all(row[k] == orig[k] for k in ("group", "lang", "year", "model", "split"))
            and orig["source"] in ("pg", "pg19.parquet", "pg19test.parquet")
        ):
            raise ValueError("Book outside release criteria")
        expected = prompt(dict(row, domain="fiction", task="continue"))[0]
        if row["prompt"] != expected or row["clipped"] != orig["audit"]["ai_clipped"]:
            raise ValueError("Reconstructed prompt mismatch")
        for side, x in zip(("human", "ai"), orig["x"], strict=True):
            if vector(columns, features(row[side])) != x:
                raise ValueError("Text does not reconstitute the study measurements")
        groups.add(row["group"])
        seen.add(row["book"])
        totals[row["split"]] += 1
        langs[row["lang"]] += 1
        clipped += int(row["clipped"])
    if not totals or not {"train", "dev", "cal", "test"} <= set(totals):
        raise ValueError("No readable development or evaluation material")
    result = dict(
        pairs=sum(totals.values()),
        partitions=dict(totals),
        langs=dict(langs),
        groups=len(groups),
        clipped=clipped,
        books=len(seen),
        sha256=sha256(EXAMPLES),
    )
    print(result, flush=True)
    return result


def library():
    """Yield text and publication data without requiring any ML or download packages."""
    if sha256(EXAMPLES) != load_json(INFO)["sha256"] or sha256(CATALOG) != load_json(METADATA)["sha256"]:
        raise ValueError("Changed examples or book metadata")
    books = {v["book"]: v for v in read(CATALOG)}
    for row in read(EXAMPLES):
        book = books[row["book"]]
        if not accepted(book):
            raise ValueError("Edition outside the curated subset")
        yield dict(
            **row,
            title=book["title"],
            contributors=book["contributors"],
            issued=book["issued"],
            url=f"https://www.gutenberg.org/ebooks/{int(row['book'])}",
        )


def show(lang, split, index, field):
    rows = [r for r in library() if r["lang"] == lang and r["split"] == split]
    if index < 1 or index > len(rows):
        raise ValueError(f"给定语言和分区的序号范围是 1 到 {len(rows)}")
    r = rows[index - 1]
    if field == "json":
        return json.dumps(r, ensure_ascii=False, indent=2)
    if field != "pair":
        return r[field]
    author = "、".join(a["name"] for a in r["contributors"])
    model = {"q4": "Qwen3-4B-Instruct-2507", "q25": "Qwen2.5-1.5B-Instruct"}.get(r["model"], r["model"])
    end = "，生成达到上限" if r["clipped"] else ""
    return "\n\n".join(
        [
            f"{index}/{len(rows)} · {lang} · {split} · {r['case']}",
            f"《{r['title']}》 {author}\n电子版发布于 {r['issued']} · {r['url']}",
            "给模型的提示和上文\n" + r["prompt"],
            "原书下文\n" + r["human"],
            f"模型续写（{model}{end}）\n" + r["ai"],
        ]
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["catalog", "export", "verify", "show"])
    p.add_argument("--lang", choices=["zh", "en"], default="zh")
    p.add_argument("--split", choices=["train", "dev", "cal", "test"], default="test")
    p.add_argument("--index", type=int, default=1, help="One-based position within lang and split")
    p.add_argument("--field", choices=["pair", "json", "human", "ai", "prompt", "context"], default="pair")
    args = p.parse_args()
    if args.step == "show":
        try:
            print(show(args.lang, args.split, args.index, args.field))
        except ValueError as exc:
            p.error(str(exc))
    elif args.step == "catalog":
        catalog()
    elif args.step == "export":
        write(EXAMPLES, sorted(cases(), key=lambda r: r["case"]))
        save_json(INFO, audit())
    elif audit() != load_json(INFO):
        raise ValueError("Readable data no longer matches study")
