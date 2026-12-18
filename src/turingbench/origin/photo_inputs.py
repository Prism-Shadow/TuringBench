"""Prepare a bounded local cache of RGB views. No images or embeddings are published."""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import tarfile
import time
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image

from . import photo_views as views
from . import realism
from .catalog import load_json, save_json, schema, sha256, vector
from .common import RAW, read, uid, write
from .pixels import decode_rgb, features, signature

CACHE = Path("work/photometry")
OLDER = RAW / "older-images"
FAMILIES = ("paired", "rated", "unrated", "historical", "synthbuster", "lens")
HUMAN = "human"
BUCKET = 256


def pair_lookup():
    out = defaultdict(dict)
    for r in read("work/paired.jsonl.gz"):
        case = r["case"]
        pairs = [(r["source"], "real", "human"), (r["ai_source"], r["model"], "primary")]
        pairs.extend((src, k, k) for k, src in r.get("variant_sources", {}).items())
        for source, system, role in pairs:
            key = (r["locator"], system)
            if key in out[source]:
                raise ValueError("Repeated paired photograph")
            out[source][key] = dict(case=case, group=r["group"], split=r["split"], system=system, role=role)
    return out


def matched():
    import pyarrow.parquet as pq

    from .pictures import PROCESSED

    for source, requested in sorted(pair_lookup().items()):
        db = {
            (v["source"], v["gen"]): v["rgb_hash"]
            for v in read(PROCESSED / (Path(source).stem + ".jsonl.gz"))
        }
        for batch in pq.ParquetFile(RAW / source).iter_batches(
            batch_size=12, columns=["source_real_id", "generator", "image"]
        ):
            for r in batch.to_pylist():
                key = (str(r["source_real_id"]), r["generator"])
                if key in requested:
                    item = requested.pop(key)
                    yield item, r["image"], db[key]
            if not requested:
                break
        if requested:
            raise ValueError("Missing paired image")


def rated():
    labels = realism.ratings()
    for k, system, img in realism.jobs(labels):
        yield (
            dict(
                case=realism.item_id(k),
                group=realism.group_id(labels[k]),
                system=system,
                split="rated",
                role=HUMAN if system == realism.HUMAN else system,
            ),
            img,
            None,
        )


def single(collection, k, system="real"):
    key = uid(collection, k)
    return dict(
        case=key, group=key, system=system, split=collection, role=HUMAN if system == "real" else system
    )


def unrated():
    used = set(realism.ratings())
    with (
        ZipFile(realism.FOLDER / "annotations_trainval2017.zip") as anns,
        ZipFile(realism.FOLDER / "val2017.zip") as z,
    ):
        val = json.loads(anns.read("annotations/captions_val2017.json"))["images"]
        for entry in sorted(val, key=lambda a: a["id"]):
            if entry["id"] not in used:
                if entry["date_captured"] >= "2022":
                    raise ValueError("Unknown photography date")
                yield single("coco-other", entry["id"]), z.read("val2017/" + entry["file_name"]), None


def historical():
    count = Counter()
    for path in sorted(OLDER.glob("DIV2K_*_HR.zip")):
        with ZipFile(path) as z:
            for name in sorted(z.namelist()):
                if name.endswith(".png") and Path(name).stem.isdigit():
                    count["div2k"] += 1
                    yield single("div2k", Path(name).stem), z.read(name), None
    with tarfile.open(OLDER / "BSR_bsds500.tgz") as z:
        for member in z:
            if (
                member.isfile()
                and member.name.startswith("BSR/BSDS500/data/images/")
                and member.name.endswith(".jpg")
                and Path(member.name).stem.isdigit()
            ):
                count["bsds500"] += 1
                yield single("bsds500", Path(member.name).stem), z.extractfile(member).read(), None
    if count != {"div2k": 900, "bsds500": 500}:
        raise ValueError(count)


def synthbuster():
    with ZipFile(RAW / "synthbuster.zip") as z:
        for fname in sorted(z.namelist()):
            f = Path(fname)
            if f.suffix.lower() in (
                ".jpg",
                ".jpeg",
                ".png",
                ".tif",
                ".tiff",
                ".webp",
            ) and not f.name.startswith("."):
                yield single("synthbuster", f.stem, f.parent.name), z.read(fname), None


def lens():
    """Unseen historical images, with no labels or archive names in the model inputs."""
    from scipy.io import loadmat

    root = RAW / "lens"
    counts = Counter()
    held = {"train": 1633, "valid": 102, "test": 428}
    for group in ("mobile", "professional"):
        for part in held:
            source = f"CLIC2020{group.title()}_test.zip" if part == "test" else f"{group}_{part}_2020.zip"
            with ZipFile(root / source) as z:
                for entry in sorted(z.infolist(), key=lambda v: v.filename):
                    f = Path(entry.filename)
                    if f.suffix.lower() != ".png" or f.name.startswith(".") or "__MACOSX" in f.parts:
                        continue
                    if entry.date_time[0] >= 2022:
                        raise ValueError("Unexpected CLIC member timestamp")
                    counts[part] += 1
                    yield single("clic-" + group, [part, f.name]), z.read(entry), None
    if counts != held:
        raise ValueError(f"Incomplete CLIC transfer: {counts}")
    tags = loadmat(root / "imagelabels.mat")["labels"].reshape(-1)
    if len(tags) != 8189 or set(tags) != set(range(1, 103)):
        raise ValueError("Unknown flower taxonomy")
    seen = set()
    with tarfile.open(root / "102flowers.tgz", "r|gz") as tf:
        for entry in tf:
            f = Path(entry.name)
            if not entry.isfile() or f.suffix.lower() != ".jpg":
                continue
            ix = int(f.stem.removeprefix("image_"))
            if not 1 <= ix <= len(tags) or ix in seen or entry.mtime >= 1640995200:
                raise ValueError("Unexpected historical flower image")
            seen.add(ix)
            item = single("flowers102", ix)
            item["group"] = uid("flower-category", int(tags[ix - 1]))
            yield item, tf.extractfile(entry).read(), None
    if len(seen) != len(tags):
        raise ValueError("Incomplete flower archive")


@lru_cache(maxsize=1)
def names():
    return schema("photo")["columns"]


def make(item):
    row, raw, digest = item
    rgb = decode_rgb(raw)
    if digest and hashlib.sha256(rgb.tobytes()).hexdigest() != digest:
        raise ValueError("Pixels changed since primary study")
    if row["split"] in ("train", "dev", "cal"):
        x = views.current(rgb)
        x["crop"] = views.jpeg(views.resize(views.square(rgb, 0.8), 384, Image.Resampling.BICUBIC), 90)
    else:
        main = row["split"] == "test"
        x = views.held(rgb, main)
        row["measurements"] = {
            k: vector(names(), features(x[k], "photo"))
            for k in (views.STRESS + (("jpeg", "crop") if main else ()))
        }
    row["kinds"] = list(x)
    # A fixed lookup representation used solely for near duplicate screening.
    ref = views.resize(views.square(rgb), 512, Image.Resampling.LANCZOS)
    ph, thumb = signature(ref)
    row["near_id"] = ph, thumb.tolist()
    return row, np.stack([views.view(image) for image in x.values()])


def init():
    cv2.setNumThreads(1)


def prepare(kind, workers):
    start = time.monotonic()
    folder = CACHE / kind
    folder.mkdir(exist_ok=True, parents=True)
    fn = dict(
        paired=matched,
        rated=rated,
        unrated=unrated,
        historical=historical,
        synthbuster=synthbuster,
        lens=lens,
    )[kind]
    index, blocks = [], []
    current = np.empty((BUCKET, views.SIDE, views.SIDE, 3), dtype=np.uint8)
    n = 0

    def flush():
        dest = folder / f"block-{len(blocks):04d}.npy"
        np.save(dest, current[:n], allow_pickle=False)
        blocks.append(dict(name=dest.name, sha256=sha256(dest), n=n))

    with mp.Pool(workers, initializer=init) as pool:
        # Explicit bounded scheduling prevents large TIFFs from accumulating in a task queue.
        from itertools import islice

        src = iter(fn())
        while batch := list(islice(src, workers * 2)):
            for row, images in pool.imap(make, batch, chunksize=1):
                row["offset"] = BUCKET * len(blocks) + n
                index.append(row)
                for img in images:
                    current[n] = img
                    n += 1
                    if n == BUCKET:
                        flush()
                        n = 0
                if len(index) % 500 == 0:
                    print(
                        kind,
                        len(index),
                        BUCKET * len(blocks) + n,
                        round(time.monotonic() - start, 1),
                        flush=True,
                    )
    if n:
        flush()
    if len({(v["case"], v["role"]) for v in index}) != len(index) or not index:
        raise ValueError("Unexpected empty or repeated sample")
    size = sum(b["n"] for b in blocks)
    counts = Counter(v["split"] for v in index)
    if kind == "paired" and counts != {"train": 6018, "dev": 1008, "cal": 1492, "test": 2964}:
        raise ValueError(counts)
    if kind == "synthbuster" and set(Counter(v["role"] for v in index).values()) != {1000}:
        raise ValueError("Incomplete synthetic archive")
    if (
        len(index)
        != {
            "paired": 11482,
            "rated": 5000,
            "unrated": 4000,
            "historical": 1400,
            "synthbuster": 9000,
            "lens": 10352,
        }[kind]
    ):
        raise ValueError((kind, len(index)))
    path = folder / "order.jsonl.gz"
    write(path, index)
    save_json(
        folder / "meta.json",
        dict(
            version=views.REVISION,
            family=kind,
            views=size,
            source=sha256(path),
            count=len(index),
            blocks=blocks,
        ),
    )
    print(counts, size, flush=True)


def manifest(family):
    folder = CACHE / family
    cfg = load_json(folder / "meta.json")
    if (
        cfg["version"] != views.REVISION
        or cfg["source"] != sha256(folder / "order.jsonl.gz")
        or cfg["family"] != family
    ):
        raise ValueError("Inconsistent image cache")
    return cfg


def encode(name, families, device, batch):
    import torch

    torch.set_num_threads(4)
    model = views.Encoder(name, device)
    for family in families:
        cfg = manifest(family)
        folder = CACHE / family
        start = time.monotonic()
        ckpt = views.snapshot(name)["sha"]
        stamp = uid(cfg, ckpt, name, device, batch)
        out = folder / stamp
        out.mkdir(exist_ok=True)
        saved = []
        for i, chunk in enumerate(cfg["blocks"]):
            file = folder / chunk["name"]
            if sha256(file) != chunk["sha256"]:
                raise ValueError("Mismatched pixels")
            target = out / chunk["name"]
            if not target.exists():
                x = np.load(file, allow_pickle=False)
                z = np.vstack([model(x[j : j + batch]) for j in range(0, len(x), batch)])
                if z.shape != (chunk["n"], views.SIZES[name]) or not np.isfinite(z).all():
                    raise ValueError("Invalid embedding data")
                partial = target.with_suffix(".tmp.npy")
                np.save(partial, z, allow_pickle=False)
                partial.replace(target)
            saved.append(sha256(target))
            if (i + 1) % 20 == 0 or i + 1 == len(cfg["blocks"]):
                print(name, family, i + 1, len(cfg["blocks"]), round(time.monotonic() - start, 1), flush=True)
        save_json(
            folder / (name + ".json"),
            dict(snapshot=ckpt, request=uid(cfg), folder=stamp, hashes=saved, batch=batch, device=device),
        )


def embeddings(family, name):
    cfg = manifest(family)
    folder = CACHE / family
    meta = load_json(folder / (name + ".json"))
    if meta["snapshot"] != views.snapshot(name)["sha"] or meta["request"] != uid(cfg):
        raise ValueError("Stale image representations")
    arrays = []
    for chunk, digest in zip(cfg["blocks"], meta["hashes"], strict=True):
        file = folder / meta["folder"] / chunk["name"]
        if sha256(file) != digest:
            raise ValueError("Damaged embeddings")
        arrays.append(np.load(file, allow_pickle=False))
    result = np.concatenate(arrays)
    if result.shape != (cfg["views"], views.SIZES[name]) or not np.isfinite(result).all():
        raise ValueError("Invalid representation")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("prepare", *views.BACKBONES))
    p.add_argument("families", nargs="*")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--device", default="cuda")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    kinds = a.families or FAMILIES
    if not set(kinds) <= set(FAMILIES):
        p.error("Invalid image collection")
    if a.stage == "prepare":
        for kind in kinds:
            prepare(kind, a.workers)
    else:
        encode(a.stage, kinds, a.device, a.batch)
