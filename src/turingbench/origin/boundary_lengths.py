"""Post-hoc checks of four-word recurrence, with the same reader risks and common support."""

from __future__ import annotations

import argparse
from itertools import accumulate

import numpy as np
from threadpoolctl import threadpool_limits

from . import boundary as b
from . import boundary_study as st
from .catalog import load_json, save_json, sha256
from .common import read, write

FEATURES = b.HOME / "lengths.jsonl.gz"
COMPONENTS = b.HOME / "length_variance.json"
OUTPUT = b.OUT / "lengths.json"
KEYS = (*st.OUTCOMES, "literal3", "literal5", "literal6")
CUTS = (4, 8, 12, 20, 32, 48)
BEFORE = (1, 16, 48, 96)


def features(sentences):
    if len(sentences) != 10:
        raise ValueError("Expected exactly ten sentences")
    tokens = [b.writing.TOKEN.findall(s.casefold()) for s in sentences]
    n = [len(x) for x in tokens]
    prior = list(accumulate(max(0, t - 3) for t in n))
    repeat = {}
    for w in (3, 4, 5, 6):
        seen = set()
        hits = []
        for words in tokens:
            flag = 0
            for i in range(len(words) - w + 1):
                gram = tuple(words[i : i + w])
                if gram in seen:
                    flag = 1
                seen.add(gram)
            hits.append(flag)
        repeat[w] = hits[1:]
    if repeat[4] != b.repeat4(sentences):
        raise ValueError("Inconsistent four-unit measurement")
    return [[n[i + 1], prior[i], repeat[3][i], repeat[5][i], repeat[6][i]] for i in range(9)]


def checked():
    expected = {r["case"]: r for r in b.checked()}
    values = {}
    for entry in read(FEATURES):
        key = entry["case"]
        block = entry["values"]
        if key not in expected or len(block) != 9 or not all(len(a) == 5 for a in block):
            raise ValueError("Mismatched sentence lengths")
        src = expected.pop(key)
        previous = None
        for row, v in zip(block, src["repeat"], strict=True):
            n, k, a, c, d = row
            if (
                any(type(x) is not int or x < 0 for x in row)
                or not 1 >= a >= v >= c >= d
                or (previous is not None and k != previous)
                or any(hit and n < width for width, hit in enumerate((a, v, c, d), 3))
            ):
                raise ValueError("Invalid recurrence flags")
            previous = k + max(n - 3, 0)
        values[key] = block
    if expected:
        raise ValueError("Missing length measurements")
    return values


def compare(risk, mode, genre=None, coarse=False, minimum=5):
    chosen = risk.x[:, 5] == 0
    if genre is not None:
        chosen &= risk.x[:, 2] // 18 == b.GENRES.index(genre)
    extra = risk.details[chosen]
    x = np.column_stack((risk.x[chosen], extra[:, 2:]))
    length, previous = extra[:, :2].T
    if mode == "primary":
        return risk.estimate(x, st.STRATA, KEYS, 10, risk.private)
    if mode == "exact":
        bins = length
    else:
        bins = np.searchsorted(CUTS, length, side="right")
        if mode == "both":
            bins = bins * (len(BEFORE) + 1) + np.searchsorted(BEFORE, previous, side="right")
        elif mode != "current":
            raise ValueError("Unknown matching policy")
    labels, g = np.unique(bins * st.STRATA + x[:, 2], return_inverse=True)
    counts = np.zeros((len(labels), 2), np.int64)
    np.add.at(counts, (g, x[:, 3]), x[:, 6])
    valid = counts.min(axis=1) >= minimum
    eligible = int(counts[:, 1].sum())
    if coarse:
        return risk.estimate(x[valid[g]], st.STRATA, KEYS, minimum, risk.private, eligible)
    x[:, 2] = g
    return risk.estimate(x, len(labels), KEYS, minimum, risk.private, eligible)


def plans():
    yield "primary", dict(mode="primary")
    for k in ("current", "both", "exact"):
        yield k, dict(mode=k)
        yield k + "-reference", dict(mode=k, coarse=True)
    for g in b.GENRES:
        yield g, dict(mode="both", genre=g)


def export():
    rows, judges, texts, _ = b.raw()
    if rows != list(b.checked()):
        raise ValueError("Unexpected RoFT release")
    write(FEATURES, (dict(case=c, values=features(texts[c])) for c in sorted(texts)))
    risk = st.Risks(rows, judges, details=checked())
    stats = {k: compare(risk, **options) for k, options in plans()}
    save_json(COMPONENTS, dict(selection=sha256(b.INDEX), details=sha256(FEATURES), keys=KEYS, reader=stats))
    print("Checked extra measurements", len(rows))


def summary():
    meta = load_json(COMPONENTS)
    if (
        meta["selection"] != sha256(b.INDEX)
        or meta["details"] != sha256(FEATURES)
        or meta["keys"] != list(KEYS)
    ):
        raise ValueError("Stale length verification")
    risk = st.Risks(list(b.checked()), details=checked())
    out = {}
    for k, opts in plans():
        data = compare(risk, **opts)
        out[k] = st.with_variance(data, meta["reader"][k], names=KEYS)
        if opts.get("coarse"):
            base = out[opts["mode"]]
            if any(base[j] != data[j] for j in ("first", "eligible", "control", "groups", "readers")) or any(
                abs(data["measures"][m]["first"] - base["measures"][m]["first"]) > 1e-12 for m in KEYS
            ):
                raise ValueError("Matched and unstratified samples differ")
        print(k, data["first"], round(data["measures"]["literal4"]["difference"], 5), flush=True)
    primary = load_json(b.SUMMARY)["hazards"]["primary"]
    for name in st.OUTCOMES:
        delta = primary["measures"][name]["difference"]
        if abs(delta - out["primary"]["measures"][name]["difference"]) > 1e-12:
            raise ValueError("Changed initial effect")
    save_json(
        OUTPUT,
        dict(source=sha256(COMPONENTS), baseline=sha256(b.SUMMARY), current=CUTS, prior=BEFORE, results=out),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=["extract", "summary"])
    with threadpool_limits(1):
        (export if p.parse_args().step == "extract" else summary)()
