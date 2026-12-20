"""Independently trace the CIFAKE mirror to the original binary CIFAR-10 release."""

from __future__ import annotations

import hashlib
import tarfile
from collections import Counter
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from .catalog import RESULTS, save_json, sha256
from .common import RAW, RELEASE, read, write
from .pictures import cifake_batches

ARCHIVE = RAW / "cifar10.tar.gz"
REFERENCE_MD5 = "c32a1d4ab5d03f1284b67883e8d87530"


MAX_ERROR = 5


def pixels(raw):
    """Requiring an exact decoded RGB match tolerates different JPEG container metadata."""
    with Image.open(BytesIO(raw)) as image:
        if image.size != (32, 32):
            raise ValueError("Unexpected image dimensions")
        return np.asarray(image.convert("RGB"))


def signature(images):
    """Mean absolute error of block averages is a lower bound on RGB MAE."""
    return images.reshape(-1, 4, 8, 4, 8, 3).mean(axis=(2, 4)).reshape(-1, 48)


def originals():
    with ARCHIVE.open("rb") as f:
        if hashlib.file_digest(f, "md5").hexdigest() != REFERENCE_MD5:
            raise ValueError("Published CIFAR-10 archive checksum mismatch")
    with tarfile.open(ARCHIVE, "r|gz") as tar:
        for member in tar:
            fn = Path(member.name).name
            if not fn.endswith(".bin"):
                continue
            if member.size != 10000 * 3073:
                raise ValueError("Unexpected record size")
            with tar.extractfile(member) as f:
                arr = np.frombuffer(f.read(), np.uint8).reshape(-1, 3073)
            pix = arr[:, 1:].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
            for j, rgb in enumerate(pix):
                buf = BytesIO()
                Image.fromarray(rgb).save(buf, "JPEG", quality=75, subsampling=2)
                yield (fn, j, int(arr[j, 0])), buf.getvalue()


def locate():
    refs = []
    images = np.empty((60000, 32, 32, 3), np.uint8)
    for key, encoded in originals():
        images[len(refs)] = pixels(encoded)
        refs.append(key)
        if len(refs) % 10000 == 0:
            print(key[0], len(refs), flush=True)
    if len(refs) != 60000 or len(set(refs)) != 60000:
        raise ValueError("Missing CIFAR-10 training or test batch")
    return refs, images


def verify():
    refs, pool = locate()
    tree = cKDTree(signature(pool))
    used = Counter()
    selected = {
        (Path(r["source"]).name.split("-")[0], int(r["locator"].split("/")[0])): r["case"]
        for r in read("work/cifake.jsonl.gz")
    }
    results = {}
    mapping = []
    for part in ("train", "test"):
        stats = Counter()
        for batch in cifake_batches(RAW / "cifake" / (part + "-00000-of-00001.parquet"), part):
            obs = np.stack([pixels(b) for _, _, b, _ in batch])
            possible = tree.query_ball_point(
                signature(obs), MAX_ERROR * 48 + 1e-7, p=1, workers=3, return_sorted=True
            )
            for (j, label, b, _), image, candidates in zip(batch, obs, possible, strict=True):
                options = []
                for idx in candidates:
                    error = int(np.abs(pool[idx].astype(np.int16) - image).sum())
                    if error <= MAX_ERROR * image.size:
                        options.append([*refs[idx], error])
                options.sort(key=lambda o: (o[-1], o[0], o[1]))
                exact = bool(options and options[0][-1] == 0)
                if not label:
                    stats["model"] += 1
                    stats["model_exact"] += int(exact)
                    stats["model_within_5"] += int(bool(options))
                    continue
                stats["human"] += 1
                stats["human_exact"] += int(exact)
                stats["human_within_5"] += int(bool(options))
                stats["human_within_3"] += int(bool(options and options[0][-1] <= 3 * image.size))
                match = [r for r in options if (r[0] == "test_batch.bin") == (part == "test")]
                stats["same_partition"] += int(bool(match))
                stats["unique"] += int(len(options) == 1 and bool(match))
                sig = (part, j)
                if sig in selected:
                    stats["released"] += 1
                    stats["released_exact"] += int(exact)
                    stats["released_unique"] += int(len(options) == 1 and bool(match))
                    stats["released_within_5"] += int(bool(options))
                    stats["released_within_3"] += int(bool(options and options[0][-1] <= 3 * image.size))
                    if options and match and len(options) == 1:
                        used[tuple(options[0][:2])] += 1
                    mapping.append({"case": selected.pop(sig), "candidates": options})
        results[part] = dict(stats)
        print(part, stats, flush=True)
    if selected:
        raise ValueError("Missing historical record")
    path = RELEASE / "sources/cifar-anchors.jsonl.gz"
    write(path, sorted(mapping, key=lambda r: r["case"]))
    save_json(
        RESULTS / "cifar-anchors.json",
        dict(
            archive_md5=REFERENCE_MD5,
            archive_sha256=sha256(ARCHIVE),
            matches=results,
            total_released=len(mapping),
            reused_unique=sum(n > 1 for n in used.values()),
            unique_anchors=len(used),
            mean_error_threshold=MAX_ERROR,
            candidate_fields=["batch", "zero_based_row", "cifar_label", "sum_absolute_rgb_difference"],
            mapping_sha256=sha256(path),
        ),
    )


if __name__ == "__main__":
    verify()
