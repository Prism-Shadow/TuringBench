"""Counterfactual re-layout of real, layered Crello templates. No new copy or image generation.

The learned generator ranks candidate placements from a training-only nearest-neighbour
library. It sees the background, canvas and unordered glyph layers, never their positions.
The same deterministic compositor replays the reference layout and all predictions.
"""

from __future__ import annotations

import multiprocessing as mp
from collections import Counter
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from .common import RAW, SEED, row, summarize, write

FORMATS = {6: "poster", 20: "poster", 26: "slide-aesthetics", 32: "slide-aesthetics", 63: "slide-aesthetics"}
COLUMNS = [
    "id",
    "format",
    "canvas_width",
    "canvas_height",
    "left",
    "top",
    "width",
    "height",
    "angle",
    "type",
    "cluster_index",
]
WORK = Path("work/design")
MAX_SIDE = 768


def eligible(r):
    if r["format"] not in FORMATS:
        return "not_target"
    if int(r["id"][:8], 16) >= 1640995200:
        return "late_id"
    w, h = r["canvas_width"], r["canvas_height"]
    text = [i for i, t in enumerate(r["type"]) if t == 1]
    if not 2 <= len(text) <= 14:
        return "count"
    for i in text:
        if abs(r["angle"][i]) > 0.01:
            return "angled_text"
        if not (0.015 <= r["width"][i] / w <= 1.02 and 0.006 <= r["height"][i] / h <= 0.91):
            return "extreme_text"
    if max(max(r["width"]) / w, max(r["height"]) / h) > 6:
        return "extreme_layer"
    return "keep"


def load_layers(r):
    w, h = r["canvas_width"], r["canvas_height"]
    scale = MAX_SIDE / max(w, h)
    size = round(w * scale), round(h * scale)
    layers, texts = [], []
    for i, (t, im) in enumerate(zip(r["type"], r["image"])):
        x, y, a, b = [round(r[key][i] * scale) for key in ("left", "top", "width", "height")]
        a, b = max(1, a), max(1, b)
        # Previews are already rasterised with alpha. Applying opacity again darkens edges.
        source = Image.open(BytesIO(im["bytes"])).convert("RGBA").resize((a, b), Image.Resampling.LANCZOS)
        if t == 1:
            if source.getchannel("A").getextrema()[1] < 65:
                return None
            texts.append(i)
        elif abs(r["angle"][i]) > 0.01:
            source = source.rotate(-r["angle"][i], expand=True, resample=Image.Resampling.BICUBIC)
            x += (a - source.width) // 2
            y += (b - source.height) // 2
        layers.append((source, (x, y)))
    # No source x or y in the order definition.
    texts.sort(key=lambda i: (-layers[i][0].width * layers[i][0].height, -layers[i][0].height, i))
    return size, layers, texts


def compose(size, layers, texts, new_xy=None, background=False):
    canvas = Image.new("RGBA", size, "white")
    changes = {} if new_xy is None else dict(zip(texts, new_xy))
    ink = np.zeros(size[::-1], dtype=np.int16)
    total = 0
    for i, (sprite, orig) in enumerate(layers):
        xy = changes.get(i, orig)
        if i in texts:
            if background:
                continue
            mask = np.asarray(sprite.getchannel("A")) >= 64
            total += mask.sum()
            x, y = xy
            a, b = max(x, 0), max(y, 0)
            right, bottom = min(x + sprite.width, size[0]), min(y + sprite.height, size[1])
            if right > a and bottom > b:
                ink[b:bottom, a:right] += mask[b - y : bottom - y, a - x : right - x]
        canvas.alpha_composite(sprite, dest=tuple(xy))
    canvas = canvas.convert("RGB")
    if background:
        return canvas
    # Count glyph pixels obstructed by glyphs, not bounding box overlaps.
    q = {
        "overprint": float(np.maximum(0, ink - 1).sum() / max(total, 1)),
        "clipped_ink": float(1 - ink.sum() / max(total, 1)),
    }
    return canvas, q, ink


def describe(size, layers, texts):
    w, h = size
    bg = compose(size, layers, texts, background=True)
    gray = np.asarray(bg.convert("L").resize((64, 64)), dtype=np.float64) / 255
    wh = np.array([layers[i][0].size for i in texts]) / size
    orig = np.array([layers[i][1] for i in texts]) / size
    tone = []
    for i in texts:
        sprite = layers[i][0]
        mask = np.asarray(sprite.getchannel("A")) >= 64
        tone.append(float(np.median(np.asarray(sprite.convert("L"))[mask])) / 255)
    return dict(
        aspect=float(np.log(w / h)),
        wh=wh,
        pos=orig,
        tone=np.array(tone),
        gray=gray,
        edge=np.abs(cv2.Laplacian(gray, cv2.CV_64F)),
    )


def batches(path, cols):
    index = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=12, columns=cols):
        for r in batch.to_pylist():
            if eligible(r) == "keep":
                yield index, r
            index += 1


def load(path):
    cv2.setNumThreads(1)
    rows = []
    counts = Counter(eligible(r) for r in pq.ParquetFile(path).read(columns=COLUMNS).to_pylist())
    for j, r in batches(path, COLUMNS + ["image"]):
        layout = load_layers(r)
        if layout is None:
            counts["invisible"] += 1
            counts["keep"] -= 1
            continue
        year = datetime.fromtimestamp(int(r["id"][:8], 16), timezone.utc).year
        rec = row(
            FORMATS[r["format"]],
            path.name,
            j,
            "crello:" + str(r["cluster_index"]),
            None,
            year=year,
            source_id=r["id"],
        )
        rows.append((rec, describe(*layout)))
    print(path.name, dict(counts), flush=True)
    return rows, counts


def overlaps(pos, wh):
    hi = pos + wh
    area = wh.prod(axis=1)
    delta = np.minimum(hi[:, None], hi) - np.maximum(pos[:, None], pos)
    inter = np.maximum(0, delta).prod(axis=2)
    return np.triu(inter, k=1).sum() / max(1e-8, area.sum())


def matrix(me, pos):
    """Candidate quality signals. All use only the proposed positions and available inputs."""
    wh, gray, edge, tone = (me[k] for k in ("wh", "gray", "edge", "tone"))
    center, hi = pos + 0.5 * wh, pos + wh
    lo = np.maximum(0, np.minimum(63, np.floor(pos * 64).astype(int)))
    end = np.maximum(lo + 1, np.minimum(64, np.ceil(hi * 64).astype(int)))
    c, s, e = [], [], []
    for (x, y), (r, b), t in zip(lo, end, tone):
        tile = gray[y:b, x:r]
        c.append(abs(t - np.mean(tile)))
        s.append(np.std(tile))
        e.append(np.mean(edge[y:b, x:r]))
    margin = np.minimum(pos, 1 - hi)
    same = []
    for points in [pos, center, hi]:
        gap = np.abs(points[:, None, :] - points) + np.eye(len(points))[:, :, None]
        same.extend(np.mean(gap.min(axis=1) < 0.02, axis=0))
    return [
        np.mean(c),
        min(c),
        np.mean(s),
        max(s),
        np.mean(e),
        np.max(e),
        overlaps(pos, wh),
        margin.min(),
        np.mean(margin < 0.025),
        np.mean(margin),
        *np.ptp(center, axis=0),
        *np.abs(center.mean(axis=0) - 0.5),
        *same,
    ]


def candidates(me, bank):
    """Transfer complete patterns, from the same task family and same glyph-block count."""
    wh = me["wh"]

    def distance(d):
        return abs(me["aspect"] - d["aspect"]) + np.mean(np.abs(np.log(wh) - np.log(d["wh"])))

    nearest = sorted(bank, key=distance)[:16]
    if not nearest:
        return []
    coords = []
    for donor in nearest:
        diff = donor["wh"] - wh
        base = donor["pos"]
        c = base + 0.5 * donor["wh"]
        # Preserve edge anchoring for side-aligned text.
        xy = base + diff * np.where(c < 0.35, 0.0, np.where(c > 0.65, 1.0, 0.5))
        coords.append(np.clip(xy, 0.01, np.maximum(0.01, 0.99 - wh)))
    return coords


def infer(data):
    from sklearn.ensemble import ExtraTreesClassifier

    plans, training = [], []
    for i, (rec, me) in enumerate(data):
        k = (rec["domain"], len(me["wh"]))
        fold = int(rec["group"][:8], 16) % 5 if rec["split"] == "train" else -1
        bank = [
            v
            for r, v in data
            if r["split"] == "train"
            and (r["domain"], len(v["wh"])) == k
            and int(r["group"][:8], 16) % 5 != fold
        ]
        props = candidates(me, bank)
        if not props:
            continue
        xs = [matrix(me, p) for p in props]
        if fold != -1:
            # Negatives independent of donor libraries so no held-out donor can enter ranking training.
            g = np.random.default_rng(int(rec["case"][:8], 16))
            training.append((fold, matrix(me, me["pos"]), 1))
            for _ in range(5):
                p = g.random(me["wh"].shape) * np.maximum(0.005, 1 - me["wh"])
                training.append((fold, matrix(me, p), 0))
        plans.append((fold, rec, props, xs))
    for fold in range(-1, 5):
        x, y = zip(*[(x, y) for f, x, y in training if f != fold])
        clf = ExtraTreesClassifier(
            n_estimators=128, random_state=SEED, min_samples_leaf=4, class_weight="balanced", n_jobs=2
        ).fit(x, y)
        sub = [p for p in plans if p[0] == fold]
        if not sub:
            continue
        scores = iter(clf.predict_proba(np.concatenate([xs for _, _, _, xs in sub]))[:, 1])
        for _, rec, props, xs in sub:
            # Repeated ink is expensive; keep the unranked nearest candidate as a second generator.
            best = int(np.argmax([next(scores) - 0.7 * v[6] for v in xs]))
            yield (rec, props[best], props[0])


def replay(job):
    cv2.setNumThreads(1)
    path, plans = job
    chosen = {int(record["locator"]): (record, a, b) for record, a, b in plans}
    result = []
    for j, r in batches(path, COLUMNS + ["image", "preview"]):
        if j not in chosen:
            continue
        rec, first, second = chosen[j]
        size, layers, texts = load_layers(r)
        bg = compose(size, layers, texts, background=True)
        gray = np.array(bg.convert("L"), dtype=float)
        q = {}
        for tag, positions in (("human", None), ("ai", first), ("alternative", second)):
            xy = None if positions is None else np.rint(positions * size).astype(int).tolist()
            im, info, mask = compose(size, layers, texts, xy)
            visible = np.abs(np.asarray(im.convert("L")) - gray)
            info["weak_ink"] = float(((mask > 0) & (visible < 24)).sum() / max((mask > 0).sum(), 1))
            if tag == "human":
                preview = Image.open(BytesIO(r["preview"]["bytes"])).convert("RGB").resize((96, 96))
                rec["preview_mae"] = float(
                    np.abs(np.array(im.resize((96, 96)), dtype=float) - np.asarray(preview)).mean() / 255
                )
            q[tag] = info
            f = WORK / (rec["case"] + "-" + tag + ".png")
            im.save(f, compress_level=1)
            rec[tag] = str(f.as_posix())
        rec.update(quality=q, model="layout-ranker", alt_model="layout-1nn", n_text=len(texts))
        result.append(rec)
    return result


def build(workers=4):
    WORK.mkdir(exist_ok=True, parents=True)
    files = [RAW / f"crello{i}.parquet" for i in range(38)]
    with mp.Pool(workers) as pool:
        parts = pool.map(load, files, chunksize=1)
        print("eligibility", dict(sum([b for _, b in parts], Counter())), flush=True)
        data = [x for part, _ in parts for x in part]
        plans = list(infer(data))
        print("available", len(data), "with_donors", len(plans), flush=True)
        jobs = [(p, [x for x in plans if x[0]["source"] == p.name]) for p in files]
        rows = [r for result in pool.map(replay, jobs, chunksize=1) for r in result]
    print("reference thumbnail MAE", np.percentile([r["preview_mae"] for r in rows], [50, 90, 99, 100]))
    summarize(rows)
    write("work/design.jsonl.gz", rows)


if __name__ == "__main__":
    build()
