"""Two additional image studies. Separate rows and evaluation for 32px and 512px images."""

from __future__ import annotations

import argparse
import hashlib
import multiprocessing as mp
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageOps

from .common import RAW, read, rng, row, summarize, uid, write
from .pixels import decode_rgb, features, jpeg, signature

PROCESSED = Path("work/photo-cache")


def chunk(items):
    cv2.setNumThreads(1)
    out = []
    for pos, label, raw, perturb in items:
        img = decode_rgb(raw)
        ph, thumb = signature(img)
        d = features(img, "photo-32")
        out.append((pos, label, ph, thumb, d, features(jpeg(img), "photo-32") if perturb else None))
    return out


def cifake_batches(path, official):
    i = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=256):
        items = []
        for r in batch.to_pylist():
            items.append((i, int(r["label"]), r["image"]["bytes"], official == "test"))
            i += 1
        yield items


class Near:
    """Block by four separate 16-bit keys, verify Hamming <=3 and mean RGB error <=10."""

    def __init__(self):
        self.bands = [defaultdict(list) for _ in range(4)]

    def present(self, ph, thumb):
        keys = [(ph >> (16 * i)) & 65535 for i in range(4)]
        for k, band in zip(keys, self.bands):
            for old, data in band[k]:
                if (old ^ ph).bit_count() <= 3 and cv2.norm(data, thumb, cv2.NORM_L1) <= 10 * data.size:
                    return True
        for k, band in zip(keys, self.bands):
            band[k].append((ph, thumb))
        return False


def tiny(workers):
    seen, report = Near(), Counter()
    pairs = []
    with mp.Pool(workers) as pool:
        for partition in ("test", "train"):
            by_label = [[], []]
            source = f"cifake/{partition}-00000-of-00001.parquet"
            for batch in pool.imap(chunk, cifake_batches(RAW / source, partition)):
                for pos, label, ph, thumb, x, j in batch:
                    if seen.present(ph, thumb):
                        report[(partition, label, "near")] += 1
                        continue
                    by_label[label].append((pos, x, j))
            for label, vals in enumerate(by_label):
                rng("cifake", partition, label).shuffle(vals)
                report[(partition, label, "usable")] = len(vals)
            for (m, fx, jx), (n, fy, jy) in zip(*by_label):
                group = uid("cifake", partition, n, m)
                p = int(group[:8], 16) % 100
                split = "test" if partition == "test" else "train" if p < 70 else "dev" if p < 82 else "cal"
                case = row(
                    "photo-32",
                    source,
                    f"{n}/{m}",
                    group,
                    fy,
                    year=2009,
                    split=split,
                    model="cifake-sd14",
                    ai=fx,
                    matched=False,
                    precomputed=True,
                )
                if jx is not None:
                    case.update(jpeg_human=jy, jpeg_ai=jx)
                pairs.append(case)
            print(partition, len(pairs), report, flush=True)
    summarize(pairs)
    write("work/cifake.jsonl.gz", pairs)


def original(path):
    """Test for identical pixels after reproducing COCO crop/resize/JPEG preprocessing."""
    cv2.setNumThreads(1)
    name, raw = path
    src = ImageOps.exif_transpose(Image.open(BytesIO(raw))).convert("RGB")
    w, h = src.size
    s = min(w, h)
    box = ((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)
    buf = BytesIO()
    src.crop(box).resize((512, 512), Image.Resampling.LANCZOS).save(buf, "JPEG", quality=95, subsampling=0)
    rgb = decode_rgb(buf.getvalue())
    ph, thumb = signature(rgb)
    return name, hashlib.sha256(rgb.tobytes()).hexdigest(), ph, thumb.tolist()


def coco(workers):
    with ZipFile(RAW / "train2017.zip") as z, mp.Pool(workers) as pool:
        todo = ((name, z.read(name)) for name in z.namelist() if name.endswith(".jpg"))
        write("work/coco-training-signatures.jsonl.gz", pool.imap(original, todo, chunksize=10))


def extract_file(f):
    cv2.setNumThreads(1)
    dest = PROCESSED / (f.stem + ".jsonl.gz")
    if dest.exists():
        return

    def records():
        for batch in pq.ParquetFile(f).iter_batches(batch_size=10):
            for rec in batch.to_pylist():
                source = str(rec["source_real_id"])
                gen = rec["generator"]
                if int(rec["label"]) != int(gen != "real"):
                    raise ValueError("inconsistent label")
                rgb = decode_rgb(rec["image"])
                if rgb.shape != (512, 512, 3):
                    raise ValueError("unexpected shape")
                key = hashlib.sha256(rgb.tobytes()).hexdigest()
                d = dict(
                    source=source,
                    gen=gen,
                    rgb_hash=key,
                    raw_origin=rec["source_dataset"],
                    prompt=uid(rec["prompt"]),
                    file=f.relative_to(RAW).as_posix(),
                    data=features(rgb, "photo"),
                )
                ph, thumb = signature(rgb)
                d.update(ph=ph, thumb=thumb.tolist())
                if int(uid("photo", source)[:8], 16) % 100 >= 85:
                    d.update(jpeg=features(jpeg(rgb), "photo"))
                yield d

    write(dest, records())


def paired(workers):
    PROCESSED.mkdir(parents=True, exist_ok=True)
    files = sorted((RAW / "paired").rglob("*.parquet"))
    with mp.Pool(workers) as pool:
        for i, _ in enumerate(pool.imap_unordered(extract_file, files, chunksize=1), 1):
            if i % 50 == 0:
                print(i, "/", len(files), flush=True)
    print("archives", len(files), flush=True)


def merge():
    by_key = defaultdict(dict)
    count = Counter()
    for path in sorted(PROCESSED.glob("*.jsonl.gz")):
        for r in read(path):
            old = by_key[r["source"]].setdefault(r["gen"], r)
            if old is not r:
                count["repeated_record"] += 1
            count[r["gen"]] += 1
    reference = list(read("work/coco-training-signatures.jsonl.gz"))
    fingerprints = {h: name for name, h, _, _ in reference}
    # A very close match permits small cross-version JPEG decoding differences.
    thumbs = np.array([thumb for _, _, _, thumb in reference], np.int16)
    phashes = [h for _, _, h, _ in reference]
    pairs, seen, exact = [], Near(), set()
    for k in sorted(by_key):
        bank = by_key[k]
        if "real" not in bank:
            count["no_reference"] += 1
            continue
        real = bank.pop("real")
        if real["raw_origin"] != "coco":
            count["out_of_scope"] += 1
            continue
        match = fingerprints.get(real["rgb_hash"])
        how = "exact_rgb"
        if match is None:
            how = "matched_thumbnail"
            thumb = np.array(real["thumb"], dtype=np.int16)
            candidates = [i for i, h in enumerate(phashes) if (h ^ real["ph"]).bit_count() <= 4]
            valid = [i for i in candidates if np.abs(thumbs[i] - thumb).mean() <= 2.0]
            if len(valid) != 1:
                count["unverified_coco"] += 1
                continue
            match = reference[valid[0]][0]
        if seen.present(real["ph"], np.array(real["thumb"], dtype=np.uint8)):
            count["near_real"] += 1
            continue
        if len({obj["prompt"] for obj in bank.values()}) != 1:
            count["missing_or_inconsistent_prompts"] += 1
            continue
        chosen = rng("primary", k).choice(["sd15", "sdxl", "kandinsky22", "wuerstchen"])
        if chosen not in bank:
            count["missing_primary"] += 1
            continue
        p = int(uid("photo", k)[:8], 16) % 100
        split = "train" if p < 60 else "dev" if p < 70 else "cal" if p < 85 else "test"
        example = bank[chosen]
        if any(r["rgb_hash"] in exact for r in bank.values()):
            count["reused_synthetic"] += 1
            continue
        exact.update(r["rgb_hash"] for r in bank.values())
        case = row(
            "photo",
            real["file"],
            k,
            "photo:" + k,
            real["data"],
            year=2017,
            split=split,
            model=chosen,
            ai=example["data"],
            matched=True,
            precomputed=True,
            verified=how,
            match=match,
            ai_source=example["file"],
        )
        if split == "test":
            case["variants"] = {n: bank[n]["data"] for n in ("flux_schnell", "pixart_sigma") if n in bank}
            case["variant_sources"] = {n: bank[n]["file"] for n in case["variants"]}
            case.update(jpeg_human=real["jpeg"], jpeg_ai=example["jpeg"])
        count[how] += 1
        pairs.append(case)
    print(count)
    summarize(pairs)
    write("work/paired.jsonl.gz", pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["tiny", "coco", "paired", "merge"])
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    if args.step == "merge":
        merge()
    else:
        {"tiny": tiny, "coco": coco, "paired": paired}[args.step](args.workers)
