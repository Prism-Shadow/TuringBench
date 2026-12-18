"""Dated ACL Anthology attachments. Publish geometry and numeric observations, not contents."""

from __future__ import annotations

import argparse
import csv
import math
import multiprocessing as mp
import re
import zlib
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET

from .catalog import DATA, RESULTS, load_json, save_json, schema, sha256, vector
from .common import RAW, read, uid, write
from .samples_text import clean, eligible

META = RAW / "acl-review"
ARCHIVE = RAW / "acl-pdf"
SERIES = tuple(
    f"{prefix}{y}"
    for prefix in "DEKNPW"
    for y in range(16, 20)
    if prefix != "E" and not (prefix == "N" and y == 17) or prefix == "E" and y == 17
)
REVISION = "072440a085d6f80b402585f1fa9f6f2b9f980d80"
WORK = Path("work/conference")
HOME = DATA / "conference"
REPORT = RESULTS / "conference"
KINDS = {"poster": "poster", "presentation": "slide-aesthetics"}
LAYERS = 3


def candidates(series=SERIES, directory=META):
    seen = set()
    for serial in sorted(series):
        meta = directory / (serial + ".xml")
        root = ET.parse(meta)
        for vol in root.iter("volume"):
            if vol.findtext("meta/publisher") != "Association for Computational Linguistics":
                continue
            for paper in vol.iter("paper"):
                if not eligible("".join(paper.find("title").itertext())):
                    continue
                for a in paper.iter("attachment"):
                    kind = a.attrib.get("type", "").lower()
                    if kind not in KINDS or not re.fullmatch(
                        r"[A-Z]\d\d-\d+\.(Presentation|Poster)\.pdf", a.text
                    ):
                        continue
                    article = a.text.split(".")[0]
                    index = f"{serial}-{vol.attrib['id']}{int(paper.attrib['id']):03d}"
                    if (
                        not article.startswith(serial + "-")
                        or a.text in seen
                        or a.text.split(".")[1].lower() != kind
                        or article != (paper.findtext("url") or index)
                    ):
                        raise ValueError("Unexpected publication record")
                    seen.add(a.text)
                    first = paper.find("author")
                    identity = clean(" ".join(first.itertext())).casefold() if first is not None else ""
                    yield dict(
                        file=a.text,
                        article=article,
                        page_url=f"https://aclanthology.org/{article}/",
                        domain=KINDS[kind],
                        year=2000 + int(serial[1:]),
                        group=uid("paper", article),
                        author=uid("acl-lead", identity or article),
                        crc32=a.attrib["hash"].lower(),
                    )


def verify(meta, directory=ARCHIVE):
    path = directory / meta["file"]
    if not path.exists():
        return "unavailable"
    with path.open("rb") as h:
        if h.read(5) != b"%PDF-":
            return "not_pdf"
        h.seek(0)
        crc = 0
        for block in iter(lambda: h.read(1024 * 1024), b""):
            crc = zlib.crc32(block, crc)
    return "valid" if crc == int(meta["crc32"], 16) else "changed"


def box(values, w, h):
    x0, y0, x1, y1 = values
    rect = (x0 / w, y0 / h, x1 / w, y1 / h)
    if not all(math.isfinite(t) and -0.005 <= t <= 1.005 for t in rect):
        return
    x, y, right, bottom = [max(0, min(1, t)) for t in rect]
    a, b = right - x, bottom - y
    if a < 0.01 or b < 0.003 or a * b < 0.0001:
        return
    return [round(t, 6) for t in (x, y, a, b)]


def layout(page, *, with_indices=False):
    import pymupdf as pdf

    w, h = page.rect.width, page.rect.height
    parts = page.get_text("dict", flags=pdf.TEXTFLAGS_DICT & ~pdf.TEXT_PRESERVE_IMAGES)["blocks"]
    blocks = []
    words = []
    for i, item in enumerate(parts):
        if item["type"] != 0:
            continue
        rect = box(item["bbox"], w, h)
        if rect is None or not all(
            abs(line["dir"][1]) < 0.02 and line["dir"][0] > 0.95 for line in item["lines"]
        ):
            continue
        spans = [sp for line in item["lines"] for sp in line["spans"] if sp["text"].strip()]
        txt = "".join(s["text"] for s in spans)
        n = sum(c.isalnum() for c in txt)
        if n < 1:
            continue
        size = max(s["size"] for s in spans) / h
        if not 0.0001 < size < 0.4 or rect[2] * rect[3] >= 0.8:
            continue
        words.append(txt)
        blocks.append((rect, round(size, 6), n, uid("break", i)))
    if not 4 <= len(blocks) <= 500:
        return
    movable = [v for v in blocks if v[2] >= 4 and v[0][2] >= 0.04 and v[0][3] <= 0.36 and v[0][2] <= 0.99]
    if len(movable) < LAYERS:
        return
    result = sorted(movable, key=lambda v: (-v[1], -v[0][2] * v[0][3], v[3]))[:LAYERS]
    fixed = [r[0] for r in blocks if r not in result]
    figures = set()
    for pic in page.get_image_info():
        rect = box(pic["bbox"], w, h)
        if rect and 0.003 <= rect[2] * rect[3] < 0.7:
            figures.add(tuple(rect))
    text_id = uid("printed", re.sub(r"\W+", "", clean(" ".join(words))).casefold())
    spec = dict(
        aspect=round(w / h, 6),
        moving=[v[0] for v in result],
        font=[v[1] for v in result],
        fixed=fixed,
        figures=[list(f) for f in sorted(figures)],
    )
    if with_indices:
        # Used only while extracting private character geometry. Do not publish PDF block indices.
        by_hash = {uid("break", i): i for i in range(len(parts))}
        moved = [by_hash[v[3]] for v in result]
        kept = [by_hash[v[3]] for v in blocks if v not in result]
        if len(by_hash) != len(parts) or len(kept) != len(fixed):
            raise ValueError("Ambiguous page block mapping")
        return text_id, spec, moved, kept
    return text_id, spec


def raster(page):
    import numpy as np
    import pymupdf as pdf

    ratio = 768 / max(page.rect.width, page.rect.height)
    pm = page.get_pixmap(matrix=pdf.Matrix(ratio, ratio), colorspace=pdf.csRGB, alpha=False, annots=False)
    return np.frombuffer(pm.samples, np.uint8).reshape(pm.height, pm.width, 3).copy()


def selected(doc, record, *, limit=3):
    d = record["domain"]
    n = len(doc)
    if d == "poster" and n != 1:
        return "poster_page_count", []
    if d == "slide-aesthetics" and n < 3:
        return "too_few_pages", []
    candidates = [0] if d == "poster" else list(range(1, n - 1))
    candidates.sort(key=lambda i: uid("conference-pages", record["file"], i))
    items = []
    seen = set()
    for i in candidates:
        page = doc[i]
        if page.rotation != 0 or min(page.rect.width, page.rect.height) <= 1:
            continue
        aspect = page.rect.width / page.rect.height
        if not 0.3 <= aspect <= 3 or d == "slide-aesthetics" and not 1.1 <= aspect <= 2.2:
            continue
        q = layout(page)
        if not q:
            continue
        key, spec = q
        if key in seen:
            continue
        seen.add(key)
        items.append((i, spec))
        if len(items) == limit:
            break
    return ("used" if items else "no_eligible_page"), items


def extract(rec):
    import cv2
    import pymupdf as pdf

    from .pixels import features

    cv2.setNumThreads(1)
    pdf.TOOLS.mupdf_display_warnings(False)
    status = verify(rec)
    if status != "valid":
        return dict(rec, status=status), []
    path = ARCHIVE / rec["file"]
    source = dict(rec, sha256=sha256(path))
    with pdf.open(path) as doc:
        if doc.needs_pass:
            return dict(source, status="encrypted"), []
        status, items = selected(doc, rec)
        out = []
        for i, spec in items:
            d = source["domain"]
            x = vector(schema(d)["columns"], features(raster(doc[i]), d))
            shared = {k: source[k] for k in ("year", "domain", "article", "group", "author")}
            out.append(dict(case=uid("acl-geometry", rec["file"], i), page=i + 1, x=x, **shared, **spec))
        return dict(source, status=status, pages=len(doc), chosen=len(out)), out


def prepare(workers):
    files = list(candidates())
    names = sorted(KINDS.values())
    docs = []
    rows = {d: [] for d in names}
    if len(files) != 504:
        raise ValueError("Incomplete historical index")
    with mp.Pool(workers, maxtasksperchild=32) as pool:
        for meta, extracts in pool.imap(extract, files):
            docs.append(meta)
            rows[meta["domain"]].extend(extracts)
            if len(docs) % 40 == 0:
                print("read", len(docs), {k: len(v) for k, v in rows.items()}, flush=True)
    HOME.mkdir(exist_ok=True, parents=True)
    listing = HOME / "publications.csv"
    with listing.open("w", encoding="utf-8", newline="") as dst:
        writer = csv.DictWriter(dst, sorted({k for row in docs for k in row}), lineterminator="\n")
        writer.writeheader()
        writer.writerows(docs)
    results = {}
    for d in names:
        file = HOME / (d + ".jsonl.gz")
        data = sorted(rows[d], key=lambda r: r["case"])
        write(file, data)
        results[d] = dict(
            sha256=sha256(file),
            measurements=schema(d)["sha256"],
            tasks=len(data),
            files=len({v["article"] for v in data}),
            authors=len({v["author"] for v in data}),
            statuses=dict(Counter(r["status"] for r in docs if r["domain"] == d)),
            years=dict(Counter(r["year"] for r in data)),
        )
        print(d, results[d], flush=True)
    save_json(HOME / "meta.json", dict(revision=REVISION, listing=sha256(listing), domains=results))


def records(d):
    cfg = load_json(HOME / "meta.json")
    file = HOME / (d + ".jsonl.gz")
    v = cfg["domains"][d]
    rows = list(read(file))
    if (
        cfg["revision"] != REVISION
        or cfg["listing"] != sha256(HOME / "publications.csv")
        or v["sha256"] != sha256(file)
        or v["measurements"] != schema(d)["sha256"]
        or v["tasks"] != len(rows)
        or len({r["case"] for r in rows}) != len(rows)
    ):
        raise ValueError("Stale conference inputs")
    for r in rows:
        if r["domain"] != d or not 2016 <= r["year"] <= 2019 or len(r["moving"]) != LAYERS or not r["fixed"]:
            raise ValueError("Ineligible page")
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=3)
    prepare(p.parse_args().workers)
