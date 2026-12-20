"""Fit descriptive distances on other groups and freeze one rank reference per calibration group."""

from __future__ import annotations

from collections import Counter

import numpy as np

from . import counts
from . import typicality as t
from .catalog import DATA, save_json, sha256
from .common import read, uid


def records(family, d):
    if family == "counts":
        yield from counts.matrix(d)
    elif family == "main":
        path = DATA / (d + ".jsonl.gz")
        if sha256(path) != counts.definition(d)["sha256"]:
            raise ValueError("Main observations changed")
        for r in read(path):
            yield {k: r[k] for k in ("case", "group", "split", "x")}
    else:
        raise ValueError("Unknown population")


def partitions(rows):
    used = {}
    parts = {k: [] for k in ("train", "cal", "test")}
    seen = set()
    for r in rows:
        split = r["split"]
        if r["case"] in seen or used.setdefault(r["group"], split) != split:
            raise ValueError("Overlapping groups or cases")
        seen.add(r["case"])
        if split in parts:
            parts[split].append(r)
    reps = {}
    for r in sorted(parts["cal"], key=lambda q: uid(t.VERSION, q["case"])):
        reps.setdefault(r["group"], r)
    return parts["train"], parts["cal"], list(reps.values()), parts["test"]


def transform(x, spec):
    k = t.split(spec)
    return np.arcsinh(((x - np.array(spec["centering"]))[..., k]) / np.array(spec["scaling"])[k])


def squared(z, spec, side):
    diff = z - np.asarray(spec[side]["center"])
    return np.round(np.sum((diff @ np.asarray(spec["precision"])) * diff, axis=-1), t.DIGITS)


def train(rows, columns):
    x = np.asarray([r["x"] for r in rows], dtype=float)
    if x.shape[1:] != (2, len(columns)) or not np.all(np.isfinite(x)):
        raise ValueError("Invalid training measurements")
    center = np.median(x, axis=(0, 1))
    scale = np.sqrt(np.mean((x - center) ** 2, axis=(0, 1)))
    spec = dict(centering=center.tolist(), scaling=scale.tolist(), columns=list(columns))
    z = transform(x, spec)
    if z.shape[2] == 0:
        raise ValueError("All training measures constant")
    mean = z.mean(axis=0)
    residual = (z - mean).reshape(-1, z.shape[-1])
    cov = residual.T @ residual / len(residual)
    inv = np.linalg.inv(cov + np.eye(len(cov)) * t.REGULARIZER)
    spec["precision"] = ((inv + inv.T) / 2).tolist()
    for j, side in enumerate(t.SIDES):
        spec[side] = dict(center=mean[j].tolist())
    return spec


def fit(rows, family, d):
    training, cal, sample, test = partitions(rows)
    spec = train(training, counts.definition(d)["columns"])
    spec.update(
        version=t.VERSION,
        family=family,
        domain=d,
        training=len(training),
        train_groups=len({r["group"] for r in training}),
        cal_pairs=len(cal),
        cal_groups=len(sample),
    )
    z = transform(np.asarray([r["x"] for r in sample], dtype=float), spec)
    for j, side in enumerate(t.SIDES):
        spec[side]["bank"] = sorted(squared(z[:, j], spec, side).tolist())
    return spec, test


def ranks(x, spec):
    z = transform(x, spec)
    result = []
    for side in t.SIDES:
        ref = spec[side]["bank"]
        d = squared(z, spec, side)
        result.append((len(ref) + 1 - np.searchsorted(ref, d, side="left")) / (len(ref) + 1))
    return np.stack(result, axis=-1)


def evaluate(spec, test):
    g = Counter(r["group"] for r in test)
    weights = np.array([1 / g[r["group"]] for r in test])
    track = ranks(np.array([r["x"] for r in test], dtype=float), spec)
    eligible = (spec["cal_groups"] + 1) * t.CUTOFF >= 1
    res = dict(
        training=spec["training"],
        train_groups=spec["train_groups"],
        cal_pairs=spec["cal_pairs"],
        cal_groups=spec["cal_groups"],
        active=len(t.split(spec)),
        test=len(test),
        test_groups=len(g),
        eligible=eligible,
    )
    for j, side in enumerate(t.SIDES):
        far = track[:, j].max(axis=1) <= t.CUTOFF
        res[side] = dict(
            far=int(far.sum()),
            rate=float(far.mean()) if eligible else None,
            group_rate=float(np.average(far, weights=weights)) if eligible else None,
        )
    return res


def build():
    outputs = {}
    for family in ("main", "counts"):
        panels = {}
        for d in t.domains(family):
            spec, test = fit(records(family, d), family, d)
            panels[d] = evaluate(spec, test)
            save_json(t.path(family, d), spec)
            print(
                family, d, spec["cal_groups"], len(test), *(panels[d][k]["far"] for k in t.SIDES), flush=True
            )
        eligible = [r for r in panels.values() if r["eligible"]]
        totals = {k: sum(r[k] for r in panels.values()) for k in ("training", "cal_pairs", "test")}
        totals.update(
            domains=len(panels), eligible=len(eligible), eligible_test=sum(r["test"] for r in eligible)
        )
        for side in t.SIDES:
            totals[side] = dict(
                far=sum(r[side]["far"] for r in eligible),
                macro=float(np.mean([r[side]["rate"] for r in eligible])),
                group_macro=float(np.mean([r[side]["group_rate"] for r in eligible])),
            )
        outputs[family] = dict(domains=panels, summary=totals)
    save_json(t.OUT / "held.json", outputs)


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits

    with threadpool_limits(1):
        build()
