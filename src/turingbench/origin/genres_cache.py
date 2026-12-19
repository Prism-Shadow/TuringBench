"""Split the unmodified labelled RAID training partition into six local files for source verification.

Never read the project's blind test split. Only the public training archive, also
used for our separate abstract panel, is read. Cache files contain original texts.
"""

from __future__ import annotations

import csv
import gzip
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

from .catalog import sha256
from .common import RAW, dump

INPUT = RAW / "raid.csv"
HASH = "52f04ceebc126064e68fbd22d8b736964065745464f4bfd52e488150b49f84e4"
WORK = Path("work/genres")
GENRES = ("books", "news", "poetry", "recipes", "reddit", "reviews")


def cache(genre, human):
    if genre not in GENRES:
        raise ValueError("Unknown genre")
    return WORK / "source" / (genre + ("-human" if human else "-synthesis") + ".jsonl.gz")


def build():
    csv.field_size_limit(20_000_000)
    if sha256(INPUT) != HASH:
        raise ValueError("Requires the pinned RAID training archive")
    count = Counter()
    written = Counter()
    paths = {}
    with INPUT.open(encoding="utf-8", newline="") as f, ExitStack() as stack:
        writers = {}
        for row in csv.DictReader(f):
            genre = row["domain"]
            count[genre] += 1
            if count[genre] == 1:
                print(genre, flush=True)
            if genre not in GENRES or row["attack"] != "none":
                continue
            is_human = row["model"] == "human"
            if is_human != (row["source_id"] == row["id"]):
                raise ValueError("Unexpected RAID link")
            key = (genre, is_human)
            if key not in writers:
                path = cache(*key)
                path.parent.mkdir(parents=True, exist_ok=True)
                paths[key] = path.with_suffix(".partial")
                writers[key] = stack.enter_context(
                    gzip.GzipFile(
                        filename="",
                        fileobj=stack.enter_context(paths[key].open("wb")),
                        mode="wb",
                        mtime=0,
                        compresslevel=1,
                    )
                )
            selected = {
                k: row[k]
                for k in ("id", "source_id", "model", "decoding", "repetition_penalty", "title", "generation")
            }
            writers[key].write((dump(selected) + "\n").encode("utf-8"))
            written[key] += 1
    print(count, written)
    if len(paths) != 2 * len(GENRES):
        raise ValueError("Missing unmodified labelled records")
    for key, partial in paths.items():
        partial.replace(cache(*key))


if __name__ == "__main__":
    build()
