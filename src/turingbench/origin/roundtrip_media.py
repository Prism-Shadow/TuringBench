"""Recover held-out binary inputs from verified archives and compare against actual inference."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from zipfile import ZipFile

import cv2
import pyarrow.parquet as pq

from .catalog import RESULTS, matrix, save_json, schema, vector
from .classify import file_observation, panel_observation
from .common import RAW, read
from .local import observe

HELD = {"test", "external"}


def selected(study):
    for r in read(f"work/{study}.jsonl.gz"):
        if r["split"] in HELD:
            yield r


def small():
    from .pictures import cifake_batches

    lookup = {}
    for r in selected("cifake"):
        for side, pos in enumerate(r["locator"].split("/")):
            lookup[int(pos)] = (r["case"], side)
    for batch in cifake_batches(RAW / "cifake/test-00000-of-00001.parquet", "test"):
        for pos, label, b, _ in batch:
            if pos in lookup:
                key, i = lookup.pop(pos)
                if i == label or not b.startswith(b"\xff\xd8"):
                    raise ValueError("Unexpected CIFAKE class or encoding")
                yield key, i, b, ".jpg"
    if lookup:
        raise ValueError("Unmatched CIFAKE file")


def large():
    lookup = defaultdict(dict)
    for r in selected("paired"):
        for side, f in enumerate(("source", "ai_source")):
            lookup[r[f]][r["locator"], r["model"] if side else "real"] = (r["case"], side)
    for f, requests in sorted(lookup.items()):
        for batch in pq.ParquetFile(RAW / f).iter_batches(batch_size=16):
            for rec in batch.to_pylist():
                index = str(rec["source_real_id"]), rec["generator"]
                if index in requests:
                    key, i = requests.pop(index)
                    b = rec["image"]
                    if i != int(rec["label"]) or not b.startswith((b"\xff\xd8", b"\x89PNG")):
                        raise ValueError("Unexpected class or encoding")
                    yield key, i, b, ".jpg" if b.startswith(b"\xff\xd8") else ".png"
        if requests:
            raise ValueError("Missing photo")


def clips():
    from .speech import choose, recordings

    lookup = {}
    cases = {r["case"] for r in selected("speech")}
    for r in choose():
        if r["case"] in cases:
            for i, name in enumerate(("human", "ai")):
                lookup[r[name]] = (r["case"], i)
    for k, b, label, _ in recordings():
        if k in lookup:
            key, i = lookup.pop(k)
            if label != i:
                raise ValueError("Unexpected speaker label")
            yield key, i, b, ".flac"
    if lookup:
        raise ValueError("Missing speech samples")


def sequences(d, expected, compare):
    """The public video entry point inspects the first window. Human videos only, plus ordered panels."""
    n = 0
    with ZipFile(RAW / "ducks.zip") as z:
        root = z.namelist()[0]
        names = [
            root + "images/" + s["url"].replace(".png", "-thumbnail.png")
            for s in json.loads(z.read(root + "ducks.storyboarder"))["boards"]
        ]
        for r in selected("editing"):
            if r["domain"] != d:
                continue
            key = r["case"]
            source, idx = r["locator"].rsplit("/", 1)
            if r.get("explicit_panels"):
                images = [z.read(names[int(a)]) for a, b in r["cuts"]]
                for side, order in enumerate((range(len(images)), r["edl"])):
                    compare(key, side, panel_observation([images[j] for j in order]))
                    n += 1
            elif idx == "0":
                path = RAW / r["source"]
                compare(key, 0, file_observation(path, d))
                n += 1
    if not n:
        raise ValueError("No full video could be checked")
    return n


STAGES = {"speech": clips, "photo": large, "photo-32": small, "storyboard": None, "finished-video": None}


def verify(d):
    columns = schema(d)["columns"]
    targets = {r["case"]: r["x"] for r in matrix(d, HELD)}
    checks = Counter()

    def compare(key, i, observation):
        actual, x, *_ = observation
        if actual != d or vector(columns, x) != targets[key][i]:
            raise ValueError(f"Measurement mismatch in {d} for {key} side {i}")
        checks[key, i] += 1

    if STAGES[d]:
        for case, i, content, kind in STAGES[d]():
            compare(case, i, observe(content, kind, d))
            if len(checks) % 2000 == 0:
                print(d, len(checks), flush=True)
        if len(checks) != len(targets) * 2:
            raise ValueError("Missing held-out items")
    else:
        sequences(d, targets, compare)
    if set(checks.values()) != {1}:
        raise ValueError("Repeated check")
    result = dict(
        held_pairs=len(targets),
        checked=len(checks),
        human=sum(i == 0 for _, i in checks),
        model=sum(i == 1 for _, i in checks),
    )
    save_json(RESULTS / "binary-inputs" / (d + ".json"), result)
    print(d, result, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("domains", nargs="*")
    a = p.parse_args()
    cv2.setNumThreads(1)
    for d in a.domains or STAGES:
        verify(d)
