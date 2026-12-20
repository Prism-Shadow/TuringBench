"""Descriptive nearest-neighbor diagnostics for images outside the fixed 5-level tolerance.

These outputs do not promote any record to a confirmed match.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from .catalog import RESULTS, save_json
from .common import RAW, RELEASE, read
from .pictures import cifake_batches
from .verify_tiny import locate, pixels


def records():
    for part in ("train", "test"):
        for batch in cifake_batches(RAW / "cifake" / (part + "-00000-of-00001.parquet"), part):
            yield [((part, j), label, pixels(b)) for j, label, b, _ in batch]


def closest(queries, batches):
    top = np.full((len(queries), 2), np.inf)
    keys = [[None, None] for _ in queries]
    x = np.array(queries).reshape(len(queries), -1)
    for identifiers, pool in batches:
        d = cdist(x, np.asarray(pool).reshape(len(pool), -1), "cityblock") / x.shape[1]
        for i in np.flatnonzero(np.min(d, axis=1) < top[:, 1]):
            order = np.argsort(d[i], kind="stable")[:2]
            options = list(zip(top[i], keys[i])) + [(d[i, k], identifiers[k]) for k in order]
            new = sorted(options, key=lambda q: q[0])[:2]
            top[i], keys[i] = zip(*new)
    return top, keys


def main():
    keys = {r["case"] for r in read(RELEASE / "sources/cifar-anchors.jsonl.gz") if not r["candidates"]}
    info = {
        (Path(r["source"]).name.split("-")[0], int(r["locator"].split("/")[0])): r["case"]
        for r in read("work/cifake.jsonl.gz")
        if r["case"] in keys
    }
    pending = [(sig, img) for batch in records() for sig, label, img in batch if label and sig in info]
    if len(pending) != len(keys):
        raise ValueError("Missing unmatched file")
    refs, pool = locate()
    forward, best = closest(
        [img for _, img in pending],
        ((np.arange(i, i + 500), pool[i : i + 500]) for i in range(0, len(pool), 500)),
    )
    reverse, ids = closest(
        [pool[a] for a, _ in best],
        (([sig for sig, label, img in batch], [img for sig, label, img in batch]) for batch in records()),
    )
    out = []
    for i, (sig, img) in enumerate(pending):
        ref = refs[best[i][0]]
        out.append(
            dict(
                case=info[sig],
                nearest=ref,
                distances=forward[i].tolist(),
                reverse=reverse[i].tolist(),
                mutual=bool(sig == ids[i][0]),
                same_partition=bool((sig[0] == "test") == (ref[0] == "test_batch.bin")),
            )
        )
    save_json(RESULTS / "cifar-unresolved.json", out)
    print(
        len(out),
        sum(r["mutual"] for r in out),
        sum(r["same_partition"] for r in out),
        np.min(forward, axis=0),
        np.max(forward, axis=0),
        flush=True,
    )


if __name__ == "__main__":
    main()
