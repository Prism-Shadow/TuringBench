"""Stress-test conference layout findings with non-space character boxes and clearances.

Only aggregate character counts are saved. All other geometry is reproducible
from the public conference data and the original placements.
"""

from __future__ import annotations

import argparse
import csv
import multiprocessing as mp
from collections import defaultdict

import numpy as np
from scipy.spatial import cKDTree

from . import conference as corpus
from . import conference_design as design
from .catalog import load_json, save_json, sha256
from .common import read, uid, write
from .conference_eval import GENERATORS, GRID, N, choices
from .metrics import paired

ORDER = ("original", "snapped", "uniform", "greedy", *GENERATORS)
SIZES = (1, 1, 32, 1, 2, 2)
COUNT = sum(SIZES)
FILE = corpus.HOME / "characters.jsonl.gz"
META = corpus.HOME / "characters.json"


def placements(r, decoded):
    grids, free = choices(r, decoded)
    old = np.asarray(r["moving"])[:, :2]
    coords = [old[None, :, :]] + [np.asarray(grids[k]) / GRID * free for k in ORDER[1:]]
    out = np.concatenate(coords)
    if tuple(map(len, coords)) != SIZES or out.shape != (COUNT, N, 2) or not np.isfinite(out).all():
        raise ValueError("Unexpected placements")
    return out


def readers(d):
    return {m: design.outputs(d, m) for m in GENERATORS}


def identity():
    names = [f"{d}.jsonl.gz" for d in design.DOMAINS]
    names += [design.answer_path(d, m).name for d in design.DOMAINS for m in GENERATORS]
    return {k: sha256(corpus.HOME / k) for k in names + ["meta.json", "publications.csv"]}


def extract(page, r):
    """Return [center x, center y, half width, half height] rectangles per original block."""
    import pymupdf as pdf

    _, spec, moved, kept = corpus.layout(page, with_indices=True)
    if any(r[k] != v for k, v in spec.items()):
        raise ValueError("PDF no longer has the archived page layout")
    w, h = page.rect.width, page.rect.height
    parts = page.get_text("rawdict", flags=pdf.TEXTFLAGS_DICT & ~pdf.TEXT_PRESERVE_IMAGES)["blocks"]

    def item(i, expected):
        part = parts[i]
        if part["type"] != 0 or corpus.box(part["bbox"], w, h) != expected:
            raise ValueError("Character and text block extraction disagree")
        out = []
        for line in part["lines"]:
            for span in line["spans"]:
                for char in span["chars"]:
                    if not char["c"].strip():
                        continue
                    x, y, a, b = char["bbox"]
                    if x < a and y < b and 0 <= x + a <= 2 * w and 0 <= y + b <= 2 * h:
                        out.append(
                            ((x + a) / (2 * w), (y + b) / (2 * h), (a - x) / (2 * w), (b - y) / (2 * h))
                        )
        return np.asarray(out, dtype=float).reshape(-1, 4)

    anchors = [item(i, b) for i, b in zip(moved, r["moving"], strict=True)]
    static = np.vstack([item(i, b) for i, b in zip(kept, r["fixed"], strict=True)])
    return anchors, static


def hit(points, rects):
    """Exact rectangle inclusion after a conservative nearest-neighbor search, no pixel grid.

    Chunking keeps a single oversized character from forcing a dense all-pairs matrix.
    A value of 0 denotes the center. Values >1 are outside every full rectangle.
    """
    points = np.asarray(points, dtype=float)
    rects = np.asarray(rects, dtype=float)
    out = np.full(len(points), np.inf)
    if not len(points) or not len(rects):
        return out
    if np.any(rects[:, 2:] <= 0):
        raise ValueError("Nonpositive character size")
    exponents = np.frexp(rects[:, 2:].max(axis=1))[1]
    for exp in np.unique(exponents):
        boxes = rects[exponents == exp]
        radius = boxes[:, 2:].max()
        tree = cKDTree(boxes[:, :2])
        step = min(32768, max(1, 2_000_000 // len(boxes)))
        for start in range(0, len(points), step):
            query = points[start : start + step]
            lo, hi = boxes[:, :2].min(axis=0) - radius, boxes[:, :2].max(axis=0) + radius
            select = np.flatnonzero(((query >= lo) & (query <= hi)).all(axis=1))
            if not len(select):
                continue
            near = cKDTree(query[select]).sparse_distance_matrix(
                tree, float(radius), p=np.inf, output_type="ndarray"
            )
            if not len(near):
                continue
            ix = select[near["i"]]
            others = boxes[near["j"]]
            dist = (abs(query[ix] - others[:, :2]) / others[:, 2:]).max(axis=1)
            np.minimum.at(out, start + ix, dist)
    return out


def clashes(anchors, fixed, offset):
    """Compare moving centers to all fixed characters and to *other* moving blocks only."""
    if len(anchors) != N:
        raise ValueError("Wrong number of moving blocks")
    counts = np.zeros((len(offset), 2), dtype=np.int64)
    for i, chars in enumerate(anchors):
        if not len(chars):
            continue
        xy = chars[None, :, :2] + offset[:, i, None, :]
        best = hit(xy.reshape(-1, 2), fixed)
        for j, others in enumerate(anchors):
            if i != j:
                # Move the query into the coordinate system of the other block.
                points = xy - offset[:, j, None, :]
                np.minimum(best, hit(points.reshape(-1, 2), others), out=best)
        stats = best.reshape(len(offset), -1)
        counts[:, 0] += (stats <= 0.6).sum(axis=1)
        counts[:, 1] += (stats <= 1).sum(axis=1)
    return counts


def char_record(page, r, coords):
    blocks, fixed = extract(page, r)
    sizes = [len(a) for a in blocks]
    counts = clashes(blocks, fixed, coords - coords[0])
    return dict(case=r["case"], moved=sizes, fixed=len(fixed), conflicts=counts.tolist())


def process(job):
    import pymupdf as pdf

    meta, pages = job
    path = corpus.ARCHIVE / meta["file"]
    if sha256(path) != meta["sha256"]:
        raise ValueError("Unverified conference document")
    pdf.TOOLS.mupdf_display_warnings(False)
    with pdf.open(path) as doc:
        return [char_record(doc[r["page"] - 1], r, coords) for r, coords in pages]


def prepare(workers):
    items = defaultdict(list)
    for d in design.DOMAINS:
        decoded = readers(d)
        for r in corpus.records(d):
            items[r["domain"], r["group"]].append((r, placements(r, decoded)))
    jobs = []
    with (corpus.HOME / "publications.csv").open(encoding="utf-8") as f:
        for m in csv.DictReader(f):
            if m["status"] == "used":
                pages = items.pop((m["domain"], m["group"]))
                if len(pages) != int(m["chosen"]) or any(
                    uid("acl-geometry", m["file"], r["page"] - 1) != r["case"] for r, _ in pages
                ):
                    raise ValueError("Page and source mismatch")
                jobs.append((m, pages))
    if items:
        raise ValueError("Missing originating PDF")
    out = []
    with mp.Pool(workers, maxtasksperchild=32) as pool:
        for i, records in enumerate(pool.imap(process, jobs), 1):
            out.extend(records)
            if i % 40 == 0:
                print(i, len(jobs), len(out), flush=True)
    write(FILE, sorted(out, key=lambda v: v["case"]))
    save_json(META, dict(sha256=sha256(FILE), pages=len(out), systems=ORDER, repeats=SIZES, deps=identity()))
    print("pages", len(out), flush=True)


def vacant(fixed, moved):
    """Proportion of grid anchors where a 10% x 10% rectangle fits without positive-area contact."""
    step = 101
    grid = np.linspace(0, 0.9, step)

    def occupancy(boxes):
        # At exact edge contact the intersection area is zero.
        start = np.searchsorted(grid, boxes[:, :2] - 0.1 + 1e-12, side="right")
        end = np.searchsorted(grid, boxes[:, :2] + boxes[:, 2:] - 1e-12, side="left")
        return start, end

    def apply(a, boxes, trial):
        (x, y), (xx, yy) = map(np.transpose, occupancy(boxes))
        for i, j, k in ((x, y, 1), (xx, yy, 1), (x, yy, -1), (xx, y, -1)):
            np.add.at(a, (trial, i, j), k)

    static = np.zeros((1, step + 1, step + 1), dtype=np.int32)
    apply(static, fixed, 0)
    a = np.repeat(static, len(moved), axis=0)
    apply(a, moved.reshape(-1, 4), np.arange(len(moved)).repeat(moved.shape[1]))
    mask = a[:, :-1, :-1].cumsum(axis=1, dtype=np.int32).cumsum(axis=2, dtype=np.int32)
    return (mask == 0).mean(axis=(1, 2))


def geometry(r, coords):
    fixed = np.asarray(r["fixed"])
    pictures = np.asarray(r["figures"]).reshape(-1, 4)
    wh = np.asarray(r["moving"])[:, 2:]
    other = np.broadcast_to(fixed, (len(coords), *fixed.shape))
    moved = np.concatenate((coords, np.broadcast_to(wh, coords.shape)), axis=2)
    boxes = np.concatenate((moved, other), axis=1)
    a = moved[:, :, None, :]
    b = boxes[:, None, :, :]
    top = np.maximum(a[:, :, :, :2], b[:, :, :, :2])
    bottom = np.minimum(a[:, :, :, :2] + a[:, :, :, 2:], b[:, :, :, :2] + b[:, :, :, 2:])
    delta = (top - bottom).max(axis=3)
    delta[:, np.arange(N), np.arange(N)] = np.inf
    out = dict(
        separated=(delta.min(axis=2) >= 0.01 - 1e-12).mean(axis=1),
        open_space=vacant(np.vstack((fixed, pictures)), moved),
    )
    if r["font"][0] >= 1.2 * r["font"][1]:
        centers = coords[:, :, 1] + wh[None, :, 1] / 2
        out["large_first"] = (centers[:, 1:].min(axis=1) - centers[:, 0] >= 0.01 - 1e-12).astype(float)
    return out


def trial_values(r, coords, c):
    if c["case"] != r["case"] or len(c["moved"]) != N or min(c["moved"]) < 0:
        raise ValueError("Incorrect character record")
    out = geometry(r, coords)
    if min(c["moved"]):
        total = sum(c["moved"])
        counts = np.asarray(c["conflicts"])
        if (
            counts.shape != (len(coords), 2)
            or np.any(counts[:, 0] > counts[:, 1])
            or np.any(counts < 0)
            or np.any(counts > total)
        ):
            raise ValueError("Invalid conflict counts")
        out.update(
            inner=counts[:, 0] / total, whole=counts[:, 1] / total, any_inner=(counts[:, 0] > 0).astype(float)
        )
    return out


def items():
    meta = load_json(META)
    if (
        sha256(FILE) != meta["sha256"]
        or meta["deps"] != identity()
        or tuple(meta["systems"]) != ORDER
        or tuple(meta["repeats"]) != SIZES
    ):
        raise ValueError("Stale character measurements")
    rows = {r["case"]: r for r in read(FILE)}
    if len(rows) != meta["pages"]:
        raise ValueError("Duplicate page")
    return rows


def collapsed(values):
    cuts = np.cumsum((0, *SIZES))
    return {
        k: {name: float(v[cuts[i] : cuts[i + 1]].mean()) for i, name in enumerate(ORDER)}
        for k, v in values.items()
    }


def duplicated(r):
    rects = [tuple(v) for v in (*r["moving"], *r["fixed"])]
    return len(set(rects)) != len(rects)


def summarize(d, rows):
    decoded = readers(d)
    tasks = corpus.records(d)
    n = skipped = 0
    obs = defaultdict(list)
    for r in tasks:
        c = rows.pop(r["case"])
        v = collapsed(trial_values(r, placements(r, decoded), c))
        if "inner" in v:
            n += sum(c["moved"])
        else:
            skipped += 1
        for k, values in v.items():
            obs[k].append((r, values))
    data = []
    for k, sample in sorted(obs.items()):
        for grouping in ("group", "author"):
            groups = [r[grouping] for r, v in sample]
            for base in ("original", "snapped"):
                for m in ORDER[1:]:
                    if m == base:
                        continue
                    est = paired(
                        groups,
                        [v[base] for r, v in sample],
                        [v[m] for r, v in sample],
                        ("char-geometry", d, k, grouping),
                        draws=2000,
                        tests=False,
                    )
                    est["reference_mean"] = est.pop("human")
                    est["comparison_mean"] = est.pop("ai")
                    est["comparison_higher"] = est.pop("ai_higher")
                    data.append(dict(measure=k, grouped_by=grouping, reference=base, comparison=m, **est))
    # After examining outliers, check how much repeated PDF boxes change the page-level means.
    sensitivity = {}
    for k, sample in sorted(obs.items()):
        kept = [v for r, v in sample if not duplicated(r)]
        sensitivity[k] = dict(
            n=len(kept),
            means={name: float(np.mean([v[name] for v in kept])) for name in ORDER} if kept else {},
        )
    print(d, len(tasks), n, skipped, flush=True)
    return dict(n=len(tasks), characters=n, skipped=skipped, results=data, unique_boxes=sensitivity)


def summary():
    from threadpoolctl import threadpool_limits

    with threadpool_limits(1):
        counts = items()
        report = {d: summarize(d, counts) for d in design.DOMAINS}
        if counts:
            raise ValueError("Unmatched page")
        save_json(corpus.REPORT / "page-detail.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("prepare", "summary"))
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    if args.stage == "prepare":
        prepare(args.workers)
    else:
        summary()
