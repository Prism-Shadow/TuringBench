"""A grounded Chinese evidence prefix followed by a two-token choice. No author fields or raw passages."""

from __future__ import annotations

import math
from bisect import bisect_right
from functools import lru_cache

from . import genres
from .catalog import ARTIFACTS, DOMAINS, RESULTS, load_json, schema
from .common import RELEASE, read, uid

VERSION = "paired-counts-v1"
NAMES = (*DOMAINS, *genres.LABELS)
FOLDS = 5
TRAIN_CAP = 1100
DEV_CAP = 72
ROOT = ARTIFACTS / "counts"
ADAPTER = ROOT / "adapter"
TRAINING = ROOT / "training.json"
INVENTORY = ROOT / "dataset.json"
CORPUS = RELEASE / "sft/counts.jsonl.gz"
OUT = RESULTS / "counts"
SUMMARY = OUT / "summary.json"
DIRECTIONS = ("model", "human")
CHOICES = ("人类", "模型")
QUALIFY = 8
MIN_GROUPS = 4
SMOOTH = 12
SLOTS = 3
MIN_CHANGE = 0.08
PROMPT = (
    "比较同题训练对。每行依次为指标、当前值、只有模型稿同档的对数、只有人类稿同档的对数、优先级。"
    "按较多的一侧分方向，各选最高优先级的一行，同分取最先一行。列出两条依据后判断来源。"
)
EMPTY = "没有符合条件的指标。"
LETTERS = "ABCDEF"


@lru_cache(maxsize=48)
def definition(domain):
    if domain not in NAMES:
        raise ValueError("Unknown count comparison")
    return genres.schema(domain) if domain in genres.LABELS else schema(domain)


def path(domain, folder="reference"):
    if domain not in NAMES or folder not in (
        "reference",
        "calibration",
        "held",
        "detail",
        "raw",
        "cross",
        "manifest",
    ):
        raise ValueError("Unknown count artifact")
    root = ROOT if folder in ("reference", "calibration") else OUT
    suffix = ".jsonl.gz" if folder in ("held", "raw", "cross") else ".json"
    return root / ("predictions" if folder == "raw" else folder) / (domain + suffix)


def matrix(domain):
    definition(domain)
    if domain in genres.LABELS:
        yield from genres.matrix(domain)
    else:
        from . import archive_set, period

        if domain in archive_set.DOMAINS:
            yield from archive_set.eligible(domain)
            return
        from .catalog import DATA, sha256

        skip = period.excluded("archive")
        f = DATA / (domain + ".jsonl.gz")
        if sha256(f) != schema(domain)["sha256"]:
            raise ValueError("Wrong observations")
        for row in read(f):
            if row["case"] not in skip:
                yield {k: row[k] for k in ("case", "group", "year", "lang", "split", "x")}


def fold(group):
    return int(uid("cross-fit", group)[:10], 16) % FOLDS


def draw(rows, split, cap):
    return sorted(
        (r for r in rows if r["split"] == split), key=lambda r: uid(VERSION, "draw", split, r["case"])
    )[:cap]


def rank(a, h):
    return round(1000 * abs(a - h) / (a + h + SMOOTH))


def clues(ref, x):
    """Represent one item's measurements with reference counts. Selection never sees the other item's x."""
    if len(ref["columns"]) != len(x) or any(not math.isfinite(v) for v in x):
        raise ValueError("Wrong measurement vector")
    pool = [[], []]
    for row in ref["terms"]:
        j = row["column"]
        value = x[j]
        idx = bisect_right(row["cuts"], value)
        a, h, k = row["cells"][idx]
        if a + h < QUALIFY or k < MIN_GROUPS or a == h:
            continue
        cell = [j, value, a, h, rank(a, h)]
        pool[int(a < h)].append(cell)
    best = []
    for entries in pool:
        best.extend(sorted(entries, key=lambda c: (-c[4], c[0]))[:SLOTS])
    return sorted(best)


def leaders(cells):
    best = {}
    for j, side in enumerate(DIRECTIONS):
        options = [i for i, v in enumerate(cells) if (v[2] > v[3]) == (j == 0)]
        if options:
            best[side] = max(options, key=lambda i: cells[i][4])
    return best


def variants(cells):
    yield "full", cells
    for label, k in leaders(cells).items():
        yield label, cells[:k] + cells[k + 1 :]


def simple(cells):
    return math.fsum(math.log((a + SMOOTH / 2) / (h + SMOOTH / 2)) for _, _, a, h, _ in cells)


def measured(value):
    # Training uses this exact string, including rounding. The JSON record retains the original number.
    return format(value, ".5g") if value else "0"


def generate(domain, cells):
    """Deterministic reference completion to train, validate and correct a model's short explanation."""
    spec = definition(domain)
    rows = []
    facts = []
    seen = set()
    for i, (j, value, a, h, score) in enumerate(cells):
        if (
            j in seen
            or not 0 <= j < len(spec["columns"])
            or min(a, h) < 0
            or a + h < QUALIFY
            or a == h
            or score != rank(a, h)
            or not math.isfinite(value)
            or i >= len(LETTERS)
        ):
            raise ValueError("Unverifiable count statement")
        seen.add(j)
        label = spec["description"][spec["columns"][j]]
        v = measured(value)
        rows.append(f"{LETTERS[i]} {label} | {v} | {a} | {h} | {score}")
        facts.append(f"{LETTERS[i]} {label}为 {v}。仅模型稿落入该档的有 {a} 对，仅人类稿落入的有 {h} 对。")
    body = "\n".join(rows) if rows else EMPTY
    prompt = f"<|im_start|>user\n{PROMPT}\n{spec['label']}\n{body}<|im_end|>\n<|im_start|>assistant\n"
    indices = leaders(cells)
    reason = "\n".join(
        f"偏向{side}　" + (facts[indices[k]] if k in indices else EMPTY)
        for k, side in zip(DIRECTIONS, ("模型", "人类"), strict=True)
    )
    return prompt, reason + "\n来源判断　"


def item(domain, reference, x):
    cells = clues(reference, x)
    prompt, reason = generate(domain, cells)
    return dict(cells=cells, prompt=prompt, reason=reason)


def fingerprint(domain, rows):
    import hashlib

    from .common import dump

    h = hashlib.sha256()
    for r in rows:
        h.update(
            (dump([domain, r["case"], r["group"], r["split"], r["year"], r["x"]]) + "\n").encode("utf-8")
        )
    return h.hexdigest()


@lru_cache(maxsize=48)
def reference(domain):
    meta = load_json(INVENTORY)["datasets"][domain]
    file = path(domain)
    from .catalog import sha256

    if sha256(file) != meta["reference"]:
        raise ValueError("Changed comparison archive")
    data = load_json(file)
    if (
        data["version"] != VERSION
        or data["domain"] != domain
        or data["columns"] != definition(domain)["columns"]
    ):
        raise ValueError("Inconsistent definitions")
    return data
