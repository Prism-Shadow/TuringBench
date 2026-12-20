"""External image comparisons using held-out COCO references and anonymous human ratings."""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
from collections import Counter, defaultdict
from io import TextIOWrapper
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .catalog import DATA, RESULTS, load_json, save_json, schema, sha256, vector
from .common import RAW, read, uid, write

FOLDER = RAW / "tti"
PUBLIC = DATA / "rated-photo.jsonl.gz"
AUDIT = RESULTS / "rated-photo-inputs.json"
HUMAN = "coco_val2017"
SOURCES = (HUMAN, "cogview2", "glide", "lafite", "stable_diffusion")
CRITERIA = {"alignment": "faithfull", "realism": "quality"}
SCALES = ("native", "normalized")
TASK = "photo"


def sheet(z, k):
    with TextIOWrapper(z.open("coco/" + k + ".csv"), encoding="utf-8-sig") as f:
        yield from csv.DictReader(f)


def decode(r, field):
    active = [i for i in range(1, 6) if r["Answer." + field + "." + str(i)] == "True"]
    if len(active) != 1:
        raise ValueError("Expected one grade")
    return active[0]


def ratings():
    groups = defaultdict(dict)
    tickets = {}
    with ZipFile(FOLDER / "human_annos.zip") as archive:
        for t in sheet(archive, "hits"):
            k = t["HITId"]
            source = t["model_name"]
            seq = int(Path(t["file_name"]).stem)
            if k in tickets or source in groups[seq] or source not in SOURCES:
                raise ValueError("Repeated task")
            t["scores"] = {}
            groups[seq][source] = tickets[k] = t
        for r in sheet(archive, "results"):
            task = tickets[r["HITId"]]
            user = r["WorkerId"]
            if any(r["Input." + k] != task[k] for k in ("model_name", "file_name")):
                raise ValueError("Wrong task identity")
            observed = r["Input.caption"]
            if task.setdefault("seen", observed) != observed or task["caption"].replace(
                '"', ""
            ) != observed.replace('"', ""):
                raise ValueError("Unexpected difference between ticket and evaluation caption")
            if not user or user in task["scores"]:
                raise ValueError("Repeated rater for task")
            task["scores"][user] = dict(
                unsure=r["Answer.lack-confidence.on"] == "True",
                **{k: decode(r, v) for k, v in CRITERIA.items()},
            )
    for row in groups.values():
        if set(row) != set(SOURCES) or len({(a["caption"], a["seen"]) for a in row.values()}) != 1:
            raise ValueError("Different captions or incomplete source set")
        if any(len(x["scores"]) != 3 for x in row.values()):
            raise ValueError("Unexpected vote count")
    return groups


def item_id(seq):
    return uid("tti", seq)


def group_id(r):
    return uid("picture-description", r[HUMAN]["seen"])


def official(annotations):
    with ZipFile(FOLDER / "annotations_trainval2017.zip") as archive:
        base = json.loads(archive.read("annotations/captions_val2017.json"))
    captions = defaultdict(set)
    for r in base["annotations"]:
        captions[r["image_id"]].add(r["caption"])
    val = {q["id"]: q for q in base["images"]}
    reasons = Counter()
    for seq, items in annotations.items():
        q = items[HUMAN]
        if val[seq]["file_name"] != q["file_name"] or val[seq]["date_captured"] >= "2022":
            raise ValueError("Wrong original file or date")
        text = q["seen"]
        if text != q["caption"]:
            if text not in captions[seq]:
                raise ValueError("No exact archive match for corrected ticket")
            reasons["ticket_quotes"] += 1
        if text in captions[seq]:
            key = "identical"
        elif text.strip() in {s.strip() for s in captions[seq]}:
            key = "trim"
        elif text.strip().replace('"', "") in {s.strip().replace('"', "") for s in captions[seq]}:
            key = "quotes"
        else:
            raise ValueError("Unmatched caption")
        reasons[key] += 1
    return reasons


def vote_counts(item):
    scores = list(item["scores"].values())

    def counts(selected):
        return {key: [sum(s[key] == i for s in selected) for i in range(1, 6)] for key in CRITERIA}

    return dict(all=counts(scores), confident=counts([s for s in scores if not s["unsure"]]))


def jobs(all_rows):
    with ZipFile(FOLDER / "val2017.zip") as real, ZipFile(FOLDER / "img.zip") as others:
        for key, row in sorted(all_rows.items()):
            for name in SOURCES:
                filename = row[name]["file_name"]
                raw = (
                    real.read("val2017/" + filename)
                    if name == HUMAN
                    else others.read("img/coco/" + name + "/" + filename)
                )
                yield key, name, raw


def normalize(array):
    from PIL import Image

    from .pixels import jpeg

    height, width = array.shape[:2]
    n = min(width, height)
    left, top = (width - n) // 2, (height - n) // 2
    crop = array[top : top + n, left : left + n]
    normalized = Image.fromarray(crop).resize((256, 256), Image.Resampling.LANCZOS)
    return jpeg(np.asarray(normalized), 78)


def describe(item):
    import cv2

    from .pictures import original
    from .pixels import decode_rgb, features

    cv2.setNumThreads(1)
    key, name, raw = item
    rgb = decode_rgb(raw)
    transformed = normalize(rgb)
    outcome = dict(native=features(rgb, TASK), normalized=features(transformed, TASK), shape=rgb.shape[:2])
    signature = original((key, raw)) if name == HUMAN else None
    return key, name, outcome, signature


def known_images():
    expected = {r["match"] for r in read("work/paired.jsonl.gz")}
    signatures = []
    for path, digest, code, thumbnail in read("work/coco-training-signatures.jsonl.gz"):
        if path in expected:
            signatures.append((path, digest, code, np.asarray(thumbnail, dtype=np.int16)))
    if len(signatures) != len(expected):
        raise ValueError("Incomplete original photograph set")
    return signatures


def prepare(workers):
    data = ratings()
    reasons = official(data)
    columns = schema(TASK)["columns"]
    training = known_images()
    paths = {q[0] for q in training}
    ids = {int(Path(p).stem) for p in paths}
    seen = {q[1] for q in training}
    overlap = Counter()
    near = set()
    tasks = {}
    with mp.Pool(workers) as pool:
        for j, (seq, source, obs, signature) in enumerate(pool.imap(describe, jobs(data), chunksize=4), 1):
            if source == HUMAN:
                _, digest, ph, thumbnail = signature
                overlap["shared_id"] += seq in ids
                overlap["same_processed_pixels"] += digest in seen
                if any(
                    (ph ^ key).bit_count() <= 3 and np.mean(np.abs(np.array(thumbnail) - tiny)) <= 10
                    for _, _, key, tiny in training
                ):
                    near.add(seq)
            doc = tasks.setdefault(
                seq,
                dict(
                    case=item_id(seq),
                    group=group_id(data[seq]),
                    year=2017,
                    votes={},
                    images={},
                    possible_overlap=seq in near,
                ),
            )
            doc["votes"][source] = vote_counts(data[seq][source])
            doc["images"][source] = dict(shape=obs["shape"], **{k: vector(columns, obs[k]) for k in SCALES})
            if j % 250 == 0:
                print(j, len(data) * len(SOURCES), flush=True)
    rows = sorted(tasks.values(), key=lambda r: r["case"])
    if len(rows) != len(data) or any(set(q["images"]) != set(SOURCES) for q in rows):
        raise ValueError("Missing images")
    write(PUBLIC, rows)
    users = Counter(user for values in data.values() for r in values.values() for user in r["scores"])
    report = dict(
        tasks=len(rows),
        groups=len({v["group"] for v in rows}),
        images=len(rows) * len(SOURCES),
        assessments=users.total(),
        reviewers=len(users),
        largest_reviewer=max(users.values()),
        captions=dict(reasons),
        overlap=dict(**overlap, near=len(near)),
        sha256=sha256(PUBLIC),
        input_spec=sha256(DATA / "schema/photo.json"),
    )
    save_json(AUDIT, report)
    print(report)


def records():
    info = load_json(AUDIT)
    if sha256(PUBLIC) != info["sha256"] or info["input_spec"] != sha256(DATA / "schema/photo.json"):
        raise ValueError("Stale reference photos")
    return list(read(PUBLIC))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    prepare(parser.parse_args().workers)
