"""Matched-product sensitivity using archived originals; no ad copy or lexical n-grams exported."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np

from . import challenge_pack, writing, zh_history
from .catalog import DATA, RESULTS, load_json, save_json, sha256
from .common import read, write
from .metrics import interval, rand

HOME = DATA / "challenge" / "briefs"
STATS = RESULTS / "briefs.json"
SOURCES = ("original", "ai", *challenge_pack.MODELS)
FILTERS = ("all", "attributes", "strict")
LIMIT = 96
K = 6
DRAWS = 2000


def tokens(text):
    return tuple(writing.TOKEN.findall(text.casefold()))


GENERIC = frozenset(tokens(word) for lang in writing.TERMS["generic"] for word in lang.split("|"))


def contains(seq, word):
    return any(seq[i : i + len(word)] == word for i in range(len(seq) - len(word) + 1))


def blocked(seq, words):
    """Use positions of complete tokens. Mark before clipping so edge-spanning terms also count."""
    positions = set()
    for word in words:
        if not word:
            raise ValueError("Empty attribute")
        for j in range(len(seq) - len(word) + 1):
            if seq[j : j + len(word)] == word:
                positions.update(range(j, j + len(word)))
    return positions


def windows(seq, attributes, n):
    by_attr = blocked(seq, attributes)
    by_word = by_attr | blocked(seq, GENERIC)
    result = []
    for skip in (set(), by_attr, by_word):
        result.append(Counter(seq[i : i + K] for i in range(n - K + 1) if skip.isdisjoint(range(i, i + K))))
    return result


def counts(a, b):
    """Positions in a times positions in b. Count repeats, not just distinct phrases."""
    if len(a) > len(b):
        a, b = b, a
    return sum(n * b.get(key, 0) for key, n in a.items())


def parse(context):
    keys = [part.split("#") for part in context.split("*")]
    [kind] = [v for k, v in keys if k == "类型"]
    if kind not in ("上衣", "裤", "裙"):
        raise ValueError("Unknown clothing type")
    return (
        kind,
        {tokens(v) for _, v in keys},
        {tokens(v) for k, v in keys if k != "类型" and len(tokens(v)) >= 2},
    )


def distinguish(a, b):
    return {x for x in a - b if not any(contains(y, x) for y in b)}


def contrast(first, second):
    """Each row is an eligible product. Compare two briefs in both directions."""
    left, right = first["words"], second["words"]
    if not left & right:
        return None
    a, b = distinguish(left, right), distinguish(right, left)
    if not a or not b:
        return None

    def hits(text, wordlist):
        return sum(contains(text, word) for word in wordlist)

    return [
        [len(a), len(b)],
        [
            [hits(x, a), hits(x, b), hits(y, a), hits(y, b)]
            for x, y in zip(first["seq"], second["seq"], strict=True)
        ],
    ]


def product(r, historical):
    if any(historical[k] != r[k] for k in ("group", "split", "context")) or historical["study"] != r["human"]:
        raise ValueError("Archive alignment mismatch")
    if not historical["flags"]["attributes_same"]:
        return None
    sources = dict(original=historical["original"], ai=r["ai"], **r["variants"])
    if r["split"] != "test" or set(sources) != set(SOURCES) or historical["flags"]["candidate_count"] != 1:
        raise ValueError("Unexpected held-out product")
    full = [tokens(sources[k]) for k in SOURCES]
    n = min(LIMIT, *map(len, full))
    if n < K:
        raise ValueError("An answer is shorter than a window")
    kind, attrs, words = parse(r["context"])
    grams = list(zip(*(windows(x, attrs, n) for x in full), strict=True))
    sizes = [[sum(c.values()) for c in block] for block in grams]
    clipped = sorted(k for k, v in r["audit"].items() if v["clipped"])
    info = dict(case=r["case"], group=r["group"], length=n, sizes=sizes, clipped=clipped)
    return dict(kind=kind, attrs=attrs, words=words, seq=[x[:n] for x in full], grams=grams, info=info)


def prepare():
    hist = {r["case"]: r for r in read(zh_history.TEXTS) if r["split"] == "test"}
    rows = []
    for r in read(challenge_pack.PRIVATE):
        if r["domain"] == "copywriting":
            item = product(r, hist.pop(r["case"]))
            if item:
                rows.append(item)
    if hist or len(rows) != 514:
        raise ValueError("Incomplete product set")
    rows.sort(key=lambda v: v["info"]["case"])
    out = defaultdict(list)
    for i, j in combinations(range(len(rows)), 2):
        a, b = rows[i], rows[j]
        if a["kind"] == b["kind"]:
            measure = contrast(a, b)
            if measure:
                out["attributes"].append([i, j, *measure])
        elif not a["attrs"] & b["attrs"]:
            joint = [
                [counts(x, y) for x, y in zip(p, q, strict=True)]
                for p, q in zip(a["grams"], b["grams"], strict=True)
            ]
            out["windows"].append([i, j, joint])
    write(HOME / "products.jsonl.gz", (r["info"] for r in rows))
    for name in ("attributes", "windows"):
        write(HOME / (name + ".jsonl.gz"), out[name])
    save_json(
        HOME / "info.json",
        dict(
            sources=list(SOURCES),
            filters=list(FILTERS),
            units=LIMIT,
            k=K,
            files={key: sha256(HOME / (key + ".jsonl.gz")) for key in ("products", "windows", "attributes")},
            originals=sha256(zh_history.ADS),
            challenge=sha256(challenge_pack.ROOT / "copywriting.jsonl.gz"),
            pairs={key: len(v) for key, v in out.items()},
        ),
    )
    print("Brief measurements", len(rows), {key: len(v) for key, v in out.items()}, flush=True)


def attribute_scores(sizes, hits):
    """(pair, source, four counts). Compare coverage rates by integer cross multiplication."""
    a, b = sizes[:, 0, None], sizes[:, 1, None]
    px, py, qx, qy = np.moveaxis(hits, -1, 0)
    first = px * b - py * a
    second = qy * a - qx * b
    return dict(
        credit=0.5 + 0.25 * (np.sign(first) + np.sign(second)),
        tied=0.5 * ((first == 0).astype(float) + (second == 0)),
        own=0.5 * (px / a + qy / b),
        rival=0.5 * (py / b + qx / a),
    )


def multipliers(n, included, draws, tag):
    """Count clustered products. Repeated draws of one product never make a new eligible edge."""
    keep = np.flatnonzero(included)
    if len(keep) < 2:
        raise ValueError("Too few products")
    w = np.zeros((draws, n), dtype=np.float64)
    w[:, keep] = rand("briefs", tag).multinomial(len(keep), np.full(len(keep), 1 / len(keep)), size=draws)
    return w


def bootstrap(i, j, x, weights):
    """U-statistic on eligible pairs. Evaluate in chunks to limit peak RAM."""
    dist = np.empty((len(weights), x.shape[1]))
    for offset in range(0, len(weights), 32):
        chunk = weights[offset : offset + 32]
        w = chunk[:, i] * chunk[:, j]
        total = w.sum(axis=1, keepdims=True)
        if (total == 0).any():
            raise ValueError("No eligible pairs on a bootstrap draw")
        dist[offset : offset + len(w)] = (w @ x) / total
    return dist


def measure(edges, weights, keep, fields, sources=SOURCES):
    i, j = edges[keep].T
    if not len(i) or not (i < j).all():
        raise ValueError("No ordered pairs")
    data = np.column_stack(list(fields.values())).astype(float)
    if not np.isfinite(data).all() or data.shape != (len(i), len(fields) * len(sources)):
        raise ValueError("Incomplete paired observations")
    sample = bootstrap(i, j, data, weights)
    avg = data.mean(axis=0)
    out = dict(products=len(np.unique(np.r_[i, j])), pairs=len(i))
    for k, key in enumerate(fields):
        start = k * len(sources)
        entry = {}
        for s, name in enumerate(sources, start=start):
            obs = dict(value=float(avg[s]), interval=interval(sample[:, s]))
            if s != start:
                obs.update(delta=float(avg[s] - avg[start]), change=interval(sample[:, s] - sample[:, start]))
            entry[name] = obs
        out[key] = entry
    return out


def verify():
    cfg = load_json(HOME / "info.json")
    if (
        cfg["sources"] != list(SOURCES)
        or cfg["filters"] != list(FILTERS)
        or cfg["k"] != K
        or cfg["units"] != LIMIT
        or cfg["originals"] != sha256(zh_history.ADS)
        or cfg["challenge"] != sha256(challenge_pack.ROOT / "copywriting.jsonl.gz")
    ):
        raise ValueError("Unexpected briefs or version")

    def records(key):
        path = HOME / (key + ".jsonl.gz")
        if cfg["files"][key] != sha256(path):
            raise ValueError("Changed product measurements")
        return list(read(path))

    products = records("products")
    edges = records("windows")
    alternatives = records("attributes")
    source = {r["case"]: r["group"] for r in read(challenge_pack.ROOT / "copywriting.jsonl.gz")}
    expected = {
        r["case"] for r in read(zh_history.ADS) if r["case"] in source and r["flags"]["attributes_same"]
    }
    if (
        len(products) != 514
        or len({p["group"] for p in products}) != len(products)
        or {p["case"] for p in products} != expected
        or any(source[p["case"]] != p["group"] for p in products)
    ):
        raise ValueError("Invalid product selection")
    for name, pairs in (("windows", edges), ("attributes", alternatives)):
        if (
            len(pairs) != cfg["pairs"][name]
            or len({(i, j) for i, j, *_ in pairs}) != len(pairs)
            or any(not 0 <= i < j < len(products) for i, j, *_ in pairs)
        ):
            raise ValueError("Invalid product pairs")
    return products, edges, alternatives


def summary(draws):
    products, edges, alternatives = verify()
    sizes = np.asarray([p["sizes"] for p in products], int)
    lengths = np.asarray([p["length"] for p in products], int)
    i = np.asarray([r[:2] for r in edges], int)
    joint = np.asarray([r[2] for r in edges], int)
    others = np.asarray([r[:2] for r in alternatives], int)
    vocab = np.asarray([r[2] for r in alternatives], int)
    hits = np.asarray([r[3] for r in alternatives], int)
    if (
        (lengths < K).any()
        or (lengths > LIMIT).any()
        or (sizes < 0).any()
        or (np.diff(sizes, axis=1) > 0).any()
        or (sizes[:, 0] != lengths[:, None] - K + 1).any()
        or (joint < 0).any()
        or (hits < 0).any()
        or (vocab < 1).any()
        or (hits > vocab[:, None, [0, 1, 0, 1]]).any()
    ):
        raise ValueError("Impossible window or hit counts")
    scores = attribute_scores(vocab, hits)
    out = dict(draws=draws, inputs=sha256(HOME / "info.json"))
    for label, included in (
        ("all", np.ones(len(products), bool)),
        ("uncapped", np.asarray([not r["clipped"] for r in products])),
    ):
        weights = multipliers(len(products), included, draws, label)
        m = included[others].all(axis=1)
        record = dict(
            products=int(included.sum()),
            median=float(np.median(lengths[included])),
            alignment=measure(others, weights, m, {k: v[m] for k, v in scores.items()}),
        )
        for pos, name in enumerate((*FILTERS, "strict10")):
            k = min(pos, len(FILTERS) - 1)
            active = included & (sizes[:, k].min(axis=1) >= (10 if name == "strict10" else 1))
            keep = active[i].all(axis=1)
            left, right = i[keep].T
            denom = sizes[left, k] * sizes[right, k]
            if (joint[keep, k] > denom).any():
                raise ValueError("Impossible overlap")
            fields = dict(per_million=1e6 * joint[keep, k] / denom, any_match=joint[keep, k] > 0)
            record[name] = measure(i, weights, keep, fields)
        out[label] = record
    save_json(STATS, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("prepare", "summary"))
    a = p.parse_args()
    if a.mode == "prepare":
        prepare()
    else:
        summary(DRAWS)
