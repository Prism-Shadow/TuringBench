"""Domain suggestion only. No route score enters the individual origin models."""

from __future__ import annotations

import math
import zlib
from collections import Counter

from .catalog import ARTIFACTS, load_json
from .writing import TOKEN, clean

ROUTES = ARTIFACTS / "routes"
HASH_SIZE = 1 << 17
MIN_CONFIDENCE = 0.60


def sparse_text(text):
    """Signed feature hashing, separate bins for character and lexical n-grams."""
    s = clean(text).lower()
    words = TOKEN.findall(s)
    result = {}
    half = HASH_SIZE // 2
    for seq, sizes, offset in ((s, (2, 3, 4), 0), (words, (1, 2), half)):
        freq = Counter()
        for n in sizes:
            for i in range(0, len(seq) - n + 1):
                gram = seq[i : i + n] if isinstance(seq, str) else " ".join(seq[i : i + n])
                crc = zlib.crc32(gram.encode("utf-8"))
                freq[offset + (crc & (half - 1))] += 1 if crc & (1 << 31) else -1
        weights = {k: math.copysign(1 + math.log(abs(v)), v) for k, v in freq.items() if v}
        scale = math.sqrt(sum(v * v for v in weights.values())) or 1.0
        result.update({k: v / scale for k, v in weights.items()})
    return result


def suggestions(scores, config):
    values = [float(v) * config["scale"] for v in scores]
    norm = [math.exp(v - max(values)) for v in values]
    probs = [v / sum(norm) for v in norm]
    return sorted(
        ({"domain": d, "probability": p} for d, p in zip(config["domains"], probs)),
        key=lambda z: -z["probability"],
    )


def text_route(text):
    import numpy as np

    cfg = load_json(ROUTES / "text.json")
    vector = sparse_text(text)
    w = np.load(ROUTES / "text.npy", allow_pickle=False, mmap_mode="r")
    scores = np.asarray(cfg["intercept"], dtype=float)
    if vector:
        scores += w[:, list(vector)] @ np.asarray(list(vector.values()), np.float32)
    return suggestions(scores, cfg)


def image_route(rgb):
    from .pixels import features

    if rgb.shape[:2] == (32, 32):
        return [{"domain": "photo-32", "probability": 1.0}]
    cfg = load_json(ROUTES / "image.json")
    x = features(rgb, "poster")
    cols = [(x[k] - m) / s for k, m, s in zip(cfg["columns"], cfg["mean"], cfg["sd"])]
    out = [b + sum(w * v for w, v in zip(row, cols)) for b, row in zip(cfg["intercept"], cfg["weights"])]
    return suggestions(out, cfg)
