"""Small, deterministic file and sample primitives used by every modality."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import random
from collections import Counter
from pathlib import Path

SEED = 743359
SPLITS = ("train", "dev", "cal", "test")
ROOT = Path(os.environ.get("TB_ROOT", Path(__file__).resolve().parents[3])).resolve()
if "TB_ROOT" not in os.environ and not (ROOT / "01_domains/domains.csv").is_file():
    ROOT = Path.cwd().resolve()
RELEASE = ROOT / "research" / "origin24"
RAW = Path("raw")


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def uid(*parts, length=24):
    return hashlib.sha256(dump([SEED, *parts]).encode()).hexdigest()[:length]


def rng(*parts):
    return random.Random(int(uid(*parts), 16))


def split_for(group):
    p = int(uid("split", group)[:8], 16) % 100
    return "train" if p < 60 else "dev" if p < 70 else "cal" if p < 85 else "test"


def row(domain, source, locator, group, human, *, year, lang="zxx", split=None, **extra):
    """Only source metadata determines the group or initial split. No label-derived features."""
    if not 0 < year < 2022:
        raise ValueError(f"Not a historical control: {source} {year}")
    g = uid("group", group)
    return dict(
        case=uid("case", domain, source, str(locator)),
        domain=domain,
        source=source,
        locator=str(locator),
        group=g,
        split=split or split_for(g),
        lang=lang,
        year=year,
        human=human,
        **extra,
    )


def read(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def write(path, rows):
    """Atomic JSONL output. Compressed files do not contain a filename or a wall-clock time."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as dest:
        fh = (
            gzip.GzipFile(filename="", mode="wb", fileobj=dest, mtime=0, compresslevel=6)
            if path.suffix == ".gz"
            else dest
        )
        for r in rows:
            fh.write((dump(r) + "\n").encode())
        if fh is not dest:
            fh.close()
    tmp.replace(path)


def summarize(rows):
    partitions = SPLITS + ("external",)
    print("domain", *partitions, "groups", "sources", flush=True)
    for d in sorted({r["domain"] for r in rows}):
        data = [r for r in rows if r["domain"] == d]
        counts = Counter(r["split"] for r in data)
        print(
            d,
            *(counts[s] for s in partitions),
            len({r["group"] for r in data}),
            dict(Counter(r["source"].split("/")[0] for r in data).most_common(8)),
            flush=True,
        )
    print("total", len(rows), "unique", len({r["case"] for r in rows}), flush=True)
