"""Convert single-page layout votes to paired image measurements with creator details stripped."""

from __future__ import annotations

import hashlib
from collections import Counter

from . import poster_archive as source
from .catalog import DATA, RESULTS, load_json, matrix, save_json, schema, sha256, vector
from .common import read, write

HOME = DATA / "poster-preference"
OUT = RESULTS / "poster-preference"
SUMMARY = OUT / "readers.json"
ARTICLES = HOME / "comparisons.jsonl.gz"
DATASET = HOME / "archive.json"
TRAIN = HOME / "targets.jsonl.gz"
METRICS = ("weak_ink", "overprint", "clipped_ink")
PANEL_SIZES = {"designer": 90, "random": 196, "best": 196, "worst": 196}
JUDGES = ("qvl", "ministral")


def targets():
    training = {r["case"] for r in matrix("poster", ["train"])}
    for r in read("work/design.jsonl.gz"):
        if r["domain"] != "poster" or r["split"] != "train":
            continue
        training.remove(r["case"])
        yield dict(
            case=r["case"],
            quality={k: [round(r["quality"][s][k], 7) for s in ("human", "ai")] for k in METRICS},
        )
    if training:
        raise ValueError("Missing training diagnostics")


def participants():
    from .pixels import decode_rgb, features

    cols = schema("poster")["columns"]
    for k, (entry, files, _) in enumerate(source.rows(), 1):
        values = []
        digests = []
        sizes = []
        for i, path in enumerate(files):
            rgb = decode_rgb(path)
            digests.append(hashlib.sha256(rgb.tobytes()).hexdigest()[:32])
            sizes.append(list(map(int, rgb.shape[1::-1])))
            if i < 2:
                values.append(vector(cols, features(rgb, "poster")))
        if k % 100 == 0:
            print(k, entry["panel"], flush=True)
        yield dict(**entry, x=values, images=digests, canvas=sizes)


def prepare():
    import cv2

    cv2.setNumThreads(1)
    training = sorted(targets(), key=lambda v: v["case"])
    data = list(participants())
    check(data)
    write(ARTICLES, data)
    write(TRAIN, training)
    info = dict(
        year=2014,
        source=source.BASE,
        index=source.SOURCE,
        sets=PANEL_SIZES,
        columns=schema("poster")["columns"],
        sha256=sha256(ARTICLES),
        observations=len(data),
        targets=sha256(TRAIN),
        train_pairs=len(training),
        poster=sha256(DATA / "poster.jsonl.gz"),
    )
    save_json(DATASET, info)
    print(info["sha256"], "published", info["observations"], "probe pairs", len(training), flush=True)


def check(rows):
    import math

    if (
        Counter(r["panel"] for r in rows) != PANEL_SIZES
        or len({r["case"] for r in rows}) != sum(PANEL_SIZES.values())
        or {k for r in rows for k in r}
        != {
            "case",
            "family",
            "topic",
            "panel",
            "human",
            "automatic",
            "training_names",
            "images",
            "canvas",
            "x",
        }
    ):
        raise ValueError("Unexpected visual preference set")
    topics = {k: Counter(r["topic"] for r in rows if r["panel"] == k) for k in PANEL_SIZES}
    if (
        topics["random"] != topics["best"]
        or topics["random"] != topics["worst"]
        or not (
            set(topics["designer"]) < set(topics["random"])
            and set(topics["random"].values()) == {2}
            and len(topics["designer"]) == 90
        )
    ):
        raise ValueError("Mismatched source designs")
    cols = schema("poster")["columns"]
    for r in rows:
        if (
            r["family"] != r["topic"].rsplit("_", 1)[0]
            or r["human"] + r["automatic"] < 1
            or min(r["human"], r["automatic"]) < 0
            or len(r["x"]) != 2
            or len(r["canvas"]) != len(r["images"])
            or len(r["images"]) != 2 + int(r["panel"] == "designer")
            or any(len(x) != len(cols) or not all(math.isfinite(z) for z in x) for x in r["x"])
        ):
            raise ValueError("Invalid design pair")


def checked():
    m = load_json(DATASET)
    if (
        sha256(ARTICLES) != m["sha256"]
        or sha256(TRAIN) != m["targets"]
        or m["year"] != 2014
        or m["sets"] != PANEL_SIZES
        or m["index"] != source.SOURCE
        or m["columns"] != schema("poster")["columns"]
        or m["poster"] != sha256(DATA / "poster.jsonl.gz")
    ):
        raise ValueError("Design archive changed")
    rows = list(read(ARTICLES))
    check(rows)
    return rows


if __name__ == "__main__":
    prepare()
