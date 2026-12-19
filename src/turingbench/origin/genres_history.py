"""Trace the text of six supplemental RAID genres to independently dated works.

This step reads authorized local files. Output stays in the private workspace.
Confirmation does not use a detector, a model's chosen label or a named author in the release.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import html
import io
import json
import re
import shutil
import tarfile
import unicodedata
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from .catalog import save_json, sha256
from .common import RAW, read, uid
from .genres_cache import GENRES, WORK, cache

SOURCE_HASHES = {
    "bbc.zip": "a351031a62325b3d7ff13146eeb035c22feca8290913b5183d1ff3be35109495",
    "bbc2019.csv": "e7652d6aa0fa92b2d02c6a992ebda82281041f83e7c2a92ae6e9c1c444981a8d",
    "books.tgz": "2593556158192774816102d1463565ad0e905e45f339976775fbc858ccf5e764",
    "ebiswas.zip": "0ddd4c7b5de7432a4135cb76cbc0aa38d0a1e5b181e38e0dcab4bde35e097064",
    "food.bytes": "4edbafdaaa82bb086fc011ec62edf6c767ef7c1baca98c2c3639c0aa609c7bc4",
    "imdb.tgz": "c40f74a18d3b61f90feba1e17730e0d38e8b97c05fde7008942e91923d1658fe",
    "poetry.zip": "02eae7f57bcb072c55ca7f3b1b14f0f4282c9f6a09fc664b027f9f58d9ce3060",
    "reddit2021.jsonl.gz": "6f27f79606682d7ff59b52048e4da84a07b638ee95307ff4eac7cc78eeec4009",
    "spoiler.zip": "1ed1f31b76ead0b004289b72522da2590048602be824ade1d83725eb4f81f7a1",
}
NON_WORD = re.compile(r"[\W_]+")
BREAKS = re.compile(r"<br\s*/?>", re.I)


def checked(name):
    p = RAW / "genres" / name
    if sha256(p) != SOURCE_HASHES[name]:
        raise ValueError("Unexpected historical source")
    return p


def path(genre):
    return WORK / "history" / (genre + ".json")


def canon(s):
    return NON_WORD.sub("", unicodedata.normalize("NFKC", s).casefold())


def movie(s):
    return canon(html.unescape(BREAKS.sub(" ", s)))


def year(timestamp):
    return datetime.fromtimestamp(timestamp, timezone.utc).year


def records(f):
    """Read the six large JSON arrays through a bounded text buffer."""
    decoder = json.JSONDecoder()
    stream = io.TextIOWrapper(f, encoding="utf-8-sig")
    if stream.read(1) != "[":
        raise ValueError("Expected a review list")
    tail = ""
    rows = 0
    while True:
        block = stream.read(1 << 18)
        buf = tail + block
        i = 0
        while True:
            while i < len(buf) and buf[i].isspace():
                i += 1
            if i >= len(buf):
                break
            if buf[i] == "]":
                if buf[i + 1 :].strip() or stream.read(8).strip():
                    raise ValueError("Trailing text in the movie archive")
                return
            start = i
            if rows:
                if buf[i] != ",":
                    raise ValueError("Expected a review separator")
                i += 1
                while i < len(buf) and buf[i].isspace():
                    i += 1
            try:
                out, i = decoder.raw_decode(buf, i)
            except json.JSONDecodeError:
                i = start
                break
            if type(out) is not dict:
                raise ValueError("Expected a review object")
            yield out
            rows += 1
        tail = buf[i:]
        if not block or len(tail) > 10_000_000:
            raise ValueError("Incomplete movie archive")


def stream_reviews(name):
    p = checked(name)
    if name == "imdb.tgz":
        with tarfile.open(p, mode="r|gz") as tf:
            for item in tf:
                if item.name.count("/") == 3 and item.name.endswith(".txt"):
                    text = tf.extractfile(item).read().decode("utf-8")
                    yield text, year(item.mtime)
        return
    with zipfile.ZipFile(p) as z:
        for member in z.infolist():
            if name == "ebiswas.zip":
                if not re.fullmatch(r"part-\d\d.json", member.filename):
                    continue
                reader = records
                key = "review_detail"
            else:
                if member.filename != "IMDB_reviews.json":
                    continue
                reader = lambda s: map(json.loads, s)
                key = "review_text"
            if member.date_time[0] >= 2022:
                raise ValueError("Late archive member")
            with z.open(member) as f:
                print("scanning", member.filename, flush=True)
                for row in reader(f):
                    date = re.search(r"\b(\d{4})\s*$", str(row["review_date"]))
                    if date and isinstance(row[key], str):
                        yield row[key], int(date[1])


def reviews(items, add, counters):
    bodies = defaultdict(list)
    for r in items:
        k = movie(r["generation"])
        if len(k) >= 64:
            bodies[k].append(r)
    heads = {k[:64] for k in bodies}
    for db in ("imdb.tgz", "spoiler.zip", "ebiswas.zip"):
        for text, y in stream_reviews(db):
            counters[db] += 1
            if not 1900 <= y <= 2021:
                continue
            prefix = movie(text[:170])
            if len(prefix) >= 80 and prefix[:64] not in heads:
                continue
            for item in bodies.get(movie(text), ()):
                add(item, db, y, "movie", canon(item["title"]))


def reddit(items, add, counters):
    by_title = defaultdict(list)
    for r in items:
        by_title[canon(r["title"])].append(r)
    p = checked("reddit2021.jsonl.gz")
    with gzip.open(p, "rb") as f:
        for i, raw in enumerate(f):
            if not i and year(f.mtime) != 2021:
                raise ValueError("Changed gzip timestamp")
            r = json.loads(raw)
            counters["reddit2021.jsonl.gz"] += 1
            for item in by_title.get(canon(r["title"]), ()):
                if canon(r["body"]) == canon(item["generation"]):
                    add(item, "reddit2021.jsonl.gz", 2021, "community", canon(r["subreddit"]))
            if i % 2_000_000 == 0:
                print("posts", i, flush=True)


def decode(payload):
    try:
        return payload.decode("utf-8-sig")
    except UnicodeError:
        return payload.decode("latin-1")


def poetry(items, add, counters):
    wanted = defaultdict(list)
    for row in items:
        wanted[canon(row["generation"])].append(row)
    with zipfile.ZipFile(checked("poetry.zip")) as z:
        for member in z.infolist():
            if not member.filename.endswith(".txt"):
                continue
            counters["poetry.zip"] += 1
            text = decode(z.read(member))
            for row in wanted.get(canon(text), ()):
                author = Path(member.filename).stem.casefold().rsplit("poemby", 1)
                if len(author) != 2:
                    raise ValueError("Missing poet field")
                add(row, "poetry.zip", member.date_time[0], "poet", canon(author[1]))


def books(items, add, counters):
    wanted = defaultdict(list)
    for row in items:
        wanted[canon(row["generation"])].append(row)
    with tarfile.open(checked("books.tgz"), mode="r|gz") as tf:
        for t in tf:
            if not t.name.endswith("booksummaries.txt"):
                continue
            stamp = year(t.mtime)
            for line in tf.extractfile(t):
                parts = line.decode("utf8").split("\t", 6)
                if len(parts) != 7:
                    raise ValueError("Malformed summary")
                counters["books.tgz"] += 1
                for row in wanted.get(canon(parts[6]), ()):
                    if canon(parts[2]) == canon(row["title"]):
                        # Authorship of the underlying book, not authorship of a plot entry.
                        add(row, "books.tgz", stamp, "book_author", canon(parts[3]) or "unrecorded")


def news(items, add, counters):
    joint = defaultdict(list)
    body = defaultdict(list)
    for row in items:
        body[canon(row["generation"])].append(row)
        joint[canon(row["title"] + row["generation"])].append(row)
    with zipfile.ZipFile(checked("bbc.zip")) as z:
        for item in z.infolist():
            if not item.filename.endswith(".txt"):
                continue
            counters["bbc.zip"] += 1
            s = decode(z.read(item)).partition("\n")[-1]
            for row in body.get(canon(s), ()):
                if item.date_time[0] < 2022:
                    add(row, "bbc.zip", item.date_time[0], "headline", canon(row["title"]))
                else:
                    counters["late_bbc_article_links"] += 1
    with checked("bbc2019.csv").open(encoding="utf-8-sig", newline="") as f:
        for item in csv.DictReader(f):
            counters["bbc2019.csv"] += 1
            for row in joint.get(canon(item["text"]), ()):
                add(row, "bbc2019.csv", 2019, "headline", canon(row["title"]))


def recipes(items, add, counters):
    """Confirm only the instruction sequence, not the full ingredient list."""
    import pyarrow.parquet as pq

    wanted = defaultdict(list)
    for row in items:
        wanted[canon(row["title"])].append(row)
    p = WORK / "food.parquet"
    with zipfile.ZipFile(checked("food.bytes")) as z:
        src = z.getinfo("recipes.parquet")
        if src.date_time[0] != 2020 or src.file_size != 178723234:
            raise ValueError("Unexpected recipe file")
        with z.open(src) as f, p.open("wb") as g:
            shutil.copyfileobj(f, g)
    columns = ["Name", "DatePublished", "RecipeInstructions", "AuthorId"]
    for batch in pq.ParquetFile(p).iter_batches(batch_size=2048, columns=columns, use_threads=False):
        counters["food.bytes"] += batch.num_rows
        for i, name in enumerate(batch["Name"].to_pylist()):
            for row in wanted.get(canon(html.unescape(name)), ()):
                info = batch.slice(i, 1).to_pylist()[0]
                text = "".join(canon(html.unescape(s)) for s in info["RecipeInstructions"] if s)
                if len(text) > 60 and text in canon(row["generation"]):
                    date = info["DatePublished"].year
                    add(
                        row,
                        "food.bytes",
                        date,
                        "recipe_author",
                        str(info["AuthorId"]),
                        directions=text,
                        steps=" ".join(s for s in info["RecipeInstructions"] if s),
                    )


SOURCES = dict(books=books, poetry=poetry, news=news, reviews=reviews, reddit=reddit, recipes=recipes)


def collect(genre):
    entries = list(read(cache(genre, True)))
    result = defaultdict(list)
    counters = Counter()

    def add(r, name, stamp, field, group, **kw):
        if not 1800 <= stamp < 2022 or not group:
            counters["invalid"] += 1
            return
        result[r["id"]].append(dict(archive=name, year=stamp, group=uid("archive-genre", field, group), **kw))

    SOURCES[genre](entries, add, counters)
    matched = Counter(db for v in result.values() for db in {x["archive"] for x in v})
    meta = dict(
        domain=genre,
        candidates=len(entries),
        examined=counters,
        verified=len(result),
        databases=matched,
        input=sha256(cache(genre, True)),
    )
    save_json(path(genre), dict(metadata=meta, records=result))
    print(meta, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("genres", nargs="+", choices=GENRES)
    for domain in parser.parse_args().genres:
        collect(domain)
