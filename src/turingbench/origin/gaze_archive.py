"""Local FiWI extraction. Publish two aggregate fifteen-cell maps, never individual paths."""

from __future__ import annotations

import hashlib
import io
import re
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from .catalog import RESULTS, sha256
from .common import RAW, read, uid, write

ARCHIVE = RAW / "webpage_dataset.zip"
DIGEST = "e2931b93eaa6858a6fbbe5383e6e86ed2169097f628d793b2ccb39570a7f6bc2"
OUT = RESULTS / "gaze"
DATA = OUT / "screens.jsonl.gz"
PANELS = {"text": 50, "mixed": 49, "pictorial": 50}
WINDOWS = {"early": (1, 4), "next": (4, 7)}
SIZE = (1360, 768)
SHAPES = {(1360, 768): 87, (1366, 768): 61, (1200, 750): 1}
GRID = (5, 3)
COUNT = 15
PEOPLE = 11
STEPS = 3
FEATURES = (
    "luma",
    "luma_sd",
    "white",
    "dark",
    "chroma",
    "chroma_sd",
    "gradient_h",
    "gradient_v",
    "edge",
    "edge_h",
    "edge_v",
    "center_edge",
    "center_luma_sd",
    "empty_tiles",
    "busy_tiles",
)
ALIASES = {
    "flipboad": "flipboard",
    "insta": "facebook",
    "instagram": "facebook",
    "natureblog": "nature",
    "picasa": "google",
    "youtube": "google",
    "flickr": "yahoo",
    "yoursg": "your",
}


def family(path):
    """Proxy for a site, fixed before training. This cannot recognize every shared template."""
    tag = re.match("[a-z]+", Path(path).stem.lower())
    if tag is None:
        raise ValueError("Missing site tag")
    return ALIASES.get(tag[0], tag[0])


def check_archive():
    if sha256(ARCHIVE) != DIGEST:
        raise ValueError("Wrong webpage archive")


def files(z):
    names = {}
    for n in z.namelist():
        p = Path(n)
        if not (n.startswith("dataset/stimuli/") and n.count("/") == 3 and n.endswith(".png")):
            continue
        if (
            p.name in names
            or p.parent.name not in PANELS
            or z.getinfo(n).date_time[0] > 2014
            or z.getinfo(n).CRC != z.getinfo("dataset/stimuli/" + p.name).CRC
        ):
            raise ValueError("Unexpected screenshot")
        names[p.name] = n
    if Counter(Path(n).parent.name for n in names.values()) != PANELS:
        raise ValueError("Wrong website classification")
    return names


def screenshot(z, name):
    with Image.open(io.BytesIO(z.read(name))) as src:
        if src.size not in SHAPES or src.format != ("JPEG" if src.size == (1200, 750) else "PNG"):
            raise ValueError("Unexpected screen shape")
        return src.convert("RGB")


def digest(image):
    return hashlib.sha256(image.tobytes()).hexdigest()


def grid_id(x, y):
    x, y = np.asarray(x), np.asarray(y)
    if x.shape != y.shape or not (np.all((x >= 1) & (x <= SIZE[0])) and np.all((y >= 1) & (y <= SIZE[1]))):
        raise ValueError("Off-screen coordinates")
    return (np.ceil(x / (SIZE[0] / GRID[0])) - 1 + GRID[0] * (np.ceil(y / (SIZE[1] / GRID[1])) - 1)).astype(
        int
    )


def hits(q):
    q = np.asarray(q)
    top = q == q.max(axis=-1, keepdims=True)
    return top / top.sum(axis=-1, keepdims=True)


def viewers(traces):
    if traces.shape != (PEOPLE, STEPS):
        raise ValueError("Wrong fixation window")
    votes = np.eye(COUNT, dtype=int)[traces].sum(axis=1)
    total = votes.sum(axis=0)
    peers = (total[None, :] - votes) / ((PEOPLE - 1) * STEPS)
    target = votes / STEPS
    human_hit = float((hits(peers) * target).sum() / PEOPLE)
    return dict(grid=total.tolist(), other_hit=round(human_hit, 10))


def panel(record):
    paths = []
    n = 0
    for v in record.subjects:
        f = grid_id(v.fix_x, v.fix_y)
        if (
            len(f) < 7
            or len(v.fix_time) != len(f)
            or not np.all(np.diff(np.asarray(v.fix_time, dtype=float)) > 0)
        ):
            raise ValueError("Short or unordered fixation sequence")
        n += len(f)
        paths.append(f[:7])
    return {slot: viewers(np.asarray(paths)[:, a:b]) for slot, (a, b) in WINDOWS.items()}, n


def statistics(tile):
    rgb = tile.astype(np.float64) / 255
    y = rgb @ np.asarray([0.299, 0.587, 0.114])
    c = np.ptp(rgb, axis=-1)
    # Nonwrapped first differences avoid injecting grid lines between regions.
    u = np.abs(np.diff(y, axis=1, prepend=y[:, :1]))
    v = np.abs(np.diff(y, axis=0, prepend=y[:1, :]))
    edge = np.maximum(u, v) > 0.14
    center = np.s_[32:96, 34:102]
    tiles = y.reshape(8, 16, 8, 17).std(axis=(1, 3))
    return [
        round(float(x), 6)
        for x in (
            y.mean(),
            y.std(),
            (y > 0.94).mean(),
            (y < 0.20).mean(),
            c.mean(),
            c.std(),
            u.mean(),
            v.mean(),
            edge.mean(),
            (u > 0.14).mean(),
            (v > 0.14).mean(),
            edge[center].mean(),
            y[center].std(),
            (tiles < 0.025).mean(),
            (tiles > 0.22).mean(),
        )
    ]


def features(image):
    rgb = np.asarray(image.resize((680, 384), Image.Resampling.LANCZOS))
    return [statistics(rgb[y : y + 128, x : x + 136]) for y in range(0, 384, 128) for x in range(0, 680, 136)]


def fingerprint(image):
    from scipy.fft import dctn

    small = np.asarray(image.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=float)
    v = dctn(small, norm="ortho")[:8, :8].ravel()[1:]
    return v > np.median(v), small


def components(names, fps):
    labels = [family(n) for n in names]
    merge = 0
    for i, (bits, gray) in enumerate(fps):
        for j, (other, preview) in enumerate(fps[:i]):
            if labels[i] == labels[j]:
                continue
            if int((bits != other).sum()) <= 4 or float(np.mean(np.abs(gray - preview))) <= 7.5:
                a, b = labels[i], labels[j]
                labels = [min(a, b) if s in (a, b) else s for s in labels]
                merge += 1
    return [uid("fiwi-site", x) for x in labels], merge


def case(name):
    return uid("fiwi-page", name)


def prepare():
    from scipy.io import loadmat

    check_archive()
    rows, names, fps = [], [], []
    with zipfile.ZipFile(ARCHIVE) as z:
        index = files(z)
        path = "dataset/fixations.mat"
        if z.getinfo(path).date_time[0] > 2014:
            raise ValueError("Check recording date")
        records = loadmat(io.BytesIO(z.read(path)), squeeze_me=True, struct_as_record=False)["fixations"]
        if len(records) != len(index) or {r.img for r in records} != set(index):
            raise ValueError("Fixation/image mismatch")
        for rec in sorted(records, key=lambda q: case(q.img)):
            name = rec.img
            img = screenshot(z, index[name])
            panels, length = panel(rec)
            names.append(name)
            fps.append(fingerprint(img))
            rows.append(
                dict(
                    case=case(name),
                    rgb=digest(img),
                    panel=Path(index[name]).parent.name,
                    size=list(img.size),
                    measurements=features(img),
                    windows=panels,
                    fixations=length,
                )
            )
    groups, merge = components(names, fps)
    for r, g in zip(rows, groups, strict=True):
        r["group"] = g
        r["fold"] = int(uid("gaze-fold", g)[:8], 16) % 5
    check_data(rows)
    write(DATA, rows)
    print(len(rows), len(set(groups)), merge, Counter(r["fold"] for r in rows), sha256(DATA))


def check_data(rows):
    if Counter(r["panel"] for r in rows) != PANELS or Counter(tuple(r["size"]) for r in rows) != SHAPES:
        raise ValueError("Wrong screen distribution")
    if len({q["case"] for q in rows}) != len(rows) or sum(q["fixations"] for q in rows) != 29215:
        raise ValueError("Wrong number of pages or fixations")
    if {r["fold"] for r in rows} != set(range(5)):
        raise ValueError("Missing fold")
    for r in rows:
        if r["fold"] != int(uid("gaze-fold", r["group"])[:8], 16) % 5:
            raise ValueError("Wrong group assignment")
        x = np.asarray(r["measurements"])
        if x.shape != (COUNT, len(FEATURES)) or not np.all((x >= 0) & (x <= 1)):
            raise ValueError("Wrong cell statistics")
        if r["windows"].keys() != WINDOWS.keys():
            raise ValueError("Missing ordinal window")
        for v in r["windows"].values():
            g = v["grid"]
            if (
                len(g) != COUNT
                or not all(type(a) is int and a >= 0 for a in g)
                or sum(g) != PEOPLE * STEPS
                or not 0 <= v["other_hit"] <= 1
            ):
                raise ValueError("Wrong gaze summary")


def checked():
    rows = list(read(DATA))
    check_data(rows)
    return rows


if __name__ == "__main__":
    prepare()
