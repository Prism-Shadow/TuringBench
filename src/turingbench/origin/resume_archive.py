"""Convert KaVE events to anonymous within-session indices in the private workspace only."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from . import saves
from .catalog import sha256
from .common import read, uid, write

ROOT = Path("work/resume")
HASH = "faa5fb9a5da66445422f2b19889c48b054c37683721ff1659fb1cb93ddb36330"
NAMES = ("edit", *saves.ACTION)
VERSION = "edit-switches-1"


def ordered():
    with ZipFile(saves.ARCHIVE) as z:
        items = [
            i for i in z.infolist() if i.filename.endswith(".zip") and not i.filename.startswith("__MACOSX")
        ]
    keys = [
        (uid("kave-participant", t.filename), t.filename) for t in sorted(items, key=lambda r: -r.file_size)
    ]
    if len(set(k for k, _ in keys)) != 85 or len(keys) != 85:
        raise ValueError("Incomplete session archive")
    return keys


def target(key):
    return ROOT / (uid(VERSION, key) + ".jsonl.gz")


def redact(events):
    docs = {}
    first = min(t for t, *_ in events)
    for t, a, d, n in sorted(events, key=lambda r: r[0]):
        yield [round((t - first) * 1_000_000), NAMES.index(a), docs.setdefault(d, len(docs)), n]


def official(key):
    path = saves.CACHE / (key + ".npz")
    if not path.exists():
        raise FileNotFoundError("Run saves first in the same private workspace")
    with np.load(path, allow_pickle=False) as f:
        return Counter(json.loads(str(f["counts"])))


def rows(key):
    expected = official(key)
    measured = Counter()
    for events in read(target(key)):
        for _, a, _, _ in events:
            measured[NAMES[a]] += 1
        if events:
            yield events
    if any(expected[k] != measured[k] for k in NAMES):
        raise ValueError("Mismatch in operation totals")


def build(entry):
    key, filename = entry
    path = target(key)
    if not path.exists():
        counts = Counter()
        sessions = saves.load_sessions(filename, counts, ROOT)
        if counts != official(key):
            raise ValueError("Archive differs from original save study")
        write(path, (list(redact(v)) for v in sessions.values() if v))
    return sum(len(v) for v in rows(key))


def collect(workers):
    ROOT.mkdir(parents=True, exist_ok=True)
    if sha256(saves.ARCHIVE) != HASH:
        raise ValueError("Different edition of KaVE")
    entries = ordered()
    n = 0
    with mp.Pool(workers) as pool:
        for i, k in enumerate(pool.imap_unordered(build, entries, chunksize=1), 1):
            n += k
            if i % 10 == 0:
                print(i, "of", len(entries), flush=True)
    print(len(entries), "archives", n, "edit and document events verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=2)
    collect(parser.parse_args().workers)
