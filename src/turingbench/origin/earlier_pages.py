"""Historical PDF controls held apart from both layout training and threshold selection."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

from . import conference as corpus
from .catalog import DATA, load_json, save_json, sha256
from .common import RAW, read, uid, write

FOLDER = RAW / "earlier-acl"
SERIES = (
    "D10 D11 D12 D13 D14 D15 E12 E14 K15 N10 N12 N13 N15 P10 P11 P12 P13 P14 P15 W10 W11 W12 W13 W14 W15"
).split()
HOME = DATA / "earlier-layouts"
META = HOME / "archive.json"
WORK = Path("work") / "earlier-layouts"
LIST = HOME / "publications.csv"
ALL = HOME / "all-slides.jsonl.gz"


def candidates():
    rows = list(corpus.candidates(SERIES, FOLDER))
    if len(rows) != 56 or len({r["file"] for r in rows}) != len(rows):
        raise ValueError("Earlier publication catalog changed")
    return rows


def extract(rec):
    import pymupdf as pdf

    valid = corpus.verify(rec, FOLDER)
    if valid != "valid":
        return dict(rec, status=valid), []
    filename = FOLDER / rec["file"]
    source = dict(rec, sha256=sha256(filename))
    pdf.TOOLS.mupdf_display_warnings(False)
    with pdf.open(filename) as doc:
        if doc.needs_pass:
            return dict(source, status="encrypted"), []
        status, matches = corpus.selected(doc, rec, limit=None)
        shared = {k: rec[k] for k in ("year", "domain", "article", "group", "author")}
        rows = [
            dict(case=uid("acl-geometry", rec["file"], i), page=i + 1, **shared, **spec)
            for i, spec in matches
        ]
        return dict(source, status=status, pages=len(doc), eligible=len(rows), sample=min(3, len(rows))), rows


def prepare():
    HOME.mkdir(parents=True, exist_ok=True)
    sample = {d: [] for d in corpus.KINDS.values()}
    records = []
    all_slides = []
    for r in candidates():
        publication, eligible = extract(r)
        records.append(publication)
        sample[r["domain"]].extend(eligible[:3])
        if r["domain"] == "slide-aesthetics":
            all_slides.extend(eligible)
    with LIST.open("w", encoding="utf-8", newline="") as stream:
        dst = csv.DictWriter(stream, sorted({k for p in records for k in p}), lineterminator="\n")
        dst.writeheader()
        dst.writerows(records)
    index = dict(revision=corpus.REVISION, listing=sha256(LIST), domains={})
    for domain, rows in [*sample.items(), ("all-slides", all_slides)]:
        path = HOME / f"{domain}.jsonl.gz"
        write(path, sorted(rows, key=lambda r: r["case"]))
        selected = "slide-aesthetics" if domain == "all-slides" else domain
        index["domains"][domain] = dict(
            sha256=sha256(path),
            tasks=len(rows),
            files=len({r["article"] for r in rows}),
            authors=len({r["author"] for r in rows}),
            original_year=Counter(str(r["year"]) for r in rows),
            statuses=Counter(r["status"] for r in records if r["domain"] == selected),
        )
        print(domain, index["domains"][domain], flush=True)
    save_json(META, index)


def metadata():
    index = load_json(META)
    if index["revision"] != corpus.REVISION or sha256(LIST) != index["listing"]:
        raise ValueError("Unexpected historical catalog")
    with LIST.open(encoding="utf-8", newline="") as stream:
        publications = list(csv.DictReader(stream))
    if len(publications) != 56 or len({r["file"] for r in publications}) != 56:
        raise ValueError("Incomplete historical publication list")
    return index, publications


def records(d):
    index, publications = metadata()
    spec = index["domains"][d]
    path = HOME / f"{d}.jsonl.gz"
    if spec["sha256"] != sha256(path):
        raise ValueError("Stale page data")
    rows = list(read(path))
    selected = "slide-aesthetics" if d == "all-slides" else d
    source = {r["article"]: r for r in publications if r["domain"] == selected and r["status"] == "used"}
    if (
        spec["tasks"] != len(rows)
        or [r["case"] for r in rows] != sorted({r["case"] for r in rows})
        or {r["article"] for r in rows} != source.keys()
    ):
        raise ValueError("Mismatched publication sample")
    for r in rows:
        q = source[r["article"]]
        if (
            r["domain"] != selected
            or r["author"] != q["author"]
            or r["group"] != q["group"]
            or not 2010 <= r["year"] <= 2015
            or r["year"] != int(q["year"])
            or r["case"] != uid("acl-geometry", q["file"], r["page"] - 1)
            or len(r["moving"]) != corpus.LAYERS
            or not r["fixed"]
        ):
            raise ValueError("Invalid historical layout")
    return rows


if __name__ == "__main__":
    prepare()
