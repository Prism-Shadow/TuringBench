"""Recalibrate and compare raw, review, character and format scores without seeing documents."""

from __future__ import annotations

import argparse
import math
from collections import defaultdict

import numpy as np
from threadpoolctl import threadpool_limits

from . import form_score as engine
from . import metrics, score_shift, short_inputs, short_study, transfer_review
from .catalog import ARTIFACTS, load_json, matrix, save_json, sha256
from .common import read, uid
from .evidence import calibrated
from .writing import TEXT_DOMAINS

READERS = (*engine.KINDS, "direct", "review")
PAIRS = (("direct", "characters"), ("direct", "shape"), ("characters", "shape"), ("review", "direct"))
DRAWS = 2000
HOME = engine.OUT
H = "human"


def inputs(d):
    root = HOME / d
    fit = load_json(root / "fit.json")
    models = fit["parameters"]
    if (
        fit["version"] != engine.VERSION
        or fit["domain"] != d
        or tuple(fit["order"]) != engine.KINDS
        or fit["training"] != load_json(ARTIFACTS / "training-direct.json")["data"][d]
        or models["shape"]["sha256"] != sha256(engine.DIRECTORY / f"{d}.jsonl.gz")
        or sha256(root / "scores.jsonl.gz") != fit["scores"]
        or sha256(root / "cal.jsonl.gz") != fit["calibration"]
    ):
        raise ValueError("Changed feature inputs")
    cal = list(read(root / "cal.jsonl.gz"))
    if len(cal) != fit["cal"] or sorted((r["case"], r["group"]) for r in cal) != sorted(
        (r["case"], r["group"]) for r in matrix(d, ["cal"])
    ):
        raise ValueError("Changed calibration subjects")
    for j, kind in enumerate(engine.KINDS):
        margins = [x for r in cal for x in r["scores"][j]]
        cfg = metrics.calibrate([0, 1] * len(cal), margins)
        if any(abs(v - models[kind]["calibration"][k]) > 1e-6 for k, v in cfg.items()):
            raise ValueError("Cannot reproduce calibration")
    records = defaultdict(dict)
    for r in read(root / "scores.jsonl.gz"):
        name, case = r["panel"], r["case"]
        if case in records[name]:
            raise ValueError("Duplicated observation")
        records[name][case] = r
    if sum(map(len, records.values())) != fit["test"]:
        raise ValueError("Incorrect evaluation count")
    return models, records


def service():
    from . import service_inputs as src

    data = short_inputs.inputs(src.TAG, src.RESULT, src.signature())
    for r in read(src.OUTPUT):
        scores = {}
        for key, answer in r["sides"].items():
            if not answer["present"]:
                raise ValueError("Unmatched service reply")
            q = data.pop((r["case"], key))["native"]
            scores[key] = {k: short_study.evaluate(k, src.D, q)[:3] for k in short_study.ENGINES}
        yield dict(case=r["case"], group=r["group"], scores={"native": scores})
    if data:
        raise ValueError("Unknown service subjects")


def join(name, predictions, models):
    """Verify both readers, assignment, grouping, availability and every previously held-out generation."""
    fresh = name == "service"
    held = name.startswith("held-")
    given = service() if fresh else transfer_review.rows(name)
    rows = []
    for r in given:
        if not fresh and r["split"] != ("test" if held else "external"):
            continue
        record = predictions.pop(r["case"])
        if r["group"] != record["group"] or set(record["views"]) != set(r["scores"]):
            raise ValueError("Incompatible partitions")
        views = {}
        for view, conditions in record["views"].items():
            prior = r["scores"][view]
            if set(prior) != set(conditions):
                raise ValueError("Different generator coverage")
            views[view] = {}
            for key, margins in conditions.items():
                p = [
                    calibrated(x, models[method]["calibration"])
                    for x, method in zip(margins, engine.KINDS, strict=True)
                ]
                views[view][key] = [*p, prior[key]["direct"][0], prior[key]["review"][0]]
        if fresh or set(views["native"]) == set(score_shift.SOURCES if held else score_shift.FRESH):
            rows.append((r["group"], views))
    if predictions or not rows:
        raise ValueError("Unmatched predictions")
    return rows


def cluster_weights(groups, draws):
    groups = sorted(set(groups))
    if len(groups) < 2 or draws < 1:
        raise ValueError("Need independent groups and positive draws")
    sample = np.concatenate(
        [r.astype(np.int32) for r in metrics.weights(len(groups), draws, uid("form-study", groups))]
    )
    return {g: i for i, g in enumerate(groups)}, sample


def weighted(h, m, indices, weights):
    """Negative scores below each positive, plus half the ties. Inputs share case weights."""
    order = np.argsort(h, kind="stable")
    lo = np.searchsorted(h[order], m, "left")
    hi = np.searchsorted(h[order], m, "right")
    gap = m - h
    fixed = np.column_stack(((h * h + (1 - m) ** 2) / 2, (gap > 0) * 1.0 + (gap == 0) * 0.5))
    pool = []
    for first in range(0, len(weights), 128):
        w = weights[first : first + 128, indices].astype(float)
        n = w.sum(axis=1, keepdims=True)
        below = np.zeros((len(w), w.shape[1] + 1))
        np.cumsum(w[:, order], axis=1, out=below[:, 1:])
        total = ((below[:, lo] + below[:, hi]) * w).sum(axis=1, keepdims=True) / 2
        with np.errstate(divide="ignore", invalid="ignore"):
            pool.append(np.column_stack((total / (n * n), (w @ fixed) / n)))
    draws = np.concatenate(pool)
    if not np.all(np.isfinite(draws[0])):
        raise ValueError("Incomplete point estimate")
    y = np.repeat([0, 1], len(m))
    if not math.isclose(metrics.roc(y, np.r_[h, m]), draws[0, 0], abs_tol=1e-12):
        raise ValueError("Rank computations disagree")
    return draws


def compare(pop, m, view, group_weights):
    ids, draws = group_weights
    indices = np.array([ids[g] for g, _ in pop])
    values = np.array([[v[view][k] for k in (H, m)] for _, v in pop])
    scores = {k: weighted(values[:, 0, j], values[:, 1, j], indices, draws) for j, k in enumerate(READERS)}
    for a, b in PAIRS:
        scores[a + "-" + b] = scores[a] - scores[b]
    return scores


def prepared(groups, draws):
    who, boot = cluster_weights(groups, draws)
    return who, np.vstack([np.ones((1, len(who)), int), boot])


def describe(scores):
    out = {}
    for engine_name, values in scores.items():
        item = {}
        for name, column in zip(("auc", "brier", "paired"), values.T, strict=True):
            item[name] = dict(
                estimate=float(column[0]),
                interval=metrics.interval(column[1:]),
                finite=int(np.isfinite(column[1:]).sum()),
            )
        out[engine_name] = item
    return out


def evaluate(draws):
    records = {}
    for d in sorted(TEXT_DOMAINS):
        models, panels = inputs(d)
        for name, entries in panels.items():
            if name in records or (
                ("context-recall" if name == "service" else transfer_review.SETTINGS[name]) != d
            ):
                raise ValueError("Unknown evaluation panel")
            records[name] = join(name, entries, models)
    if set(records) != set(transfer_review.SETTINGS) | {"service"}:
        raise ValueError("Changed panel coverage")
    combined = [g for key, v in records.items() if key.startswith("held-") for g, _ in v]
    shared = prepared(combined, draws)
    results = {}
    aggregates = defaultdict(list)
    for name, rows in records.items():
        held = name.startswith("held-")
        weights = shared if held else prepared([g for g, _ in rows], draws)
        common = [r for r in rows if "equal" in r[1]]
        sources = sorted(set(rows[0][1]["native"]) - {H})
        out = {}
        for kind, subset, view in (
            ("native", rows, "native"),
            ("matched", common, "native"),
            ("equal", common, "equal"),
        ):
            if not subset:
                continue
            current = dict(n=len(subset), groups=len({g for g, _ in subset}), models={})
            for m in sources:
                scores = compare(subset, m, view, weights)
                current["models"][m] = describe(scores)
                if held:
                    aggregates[kind, m].append((len(subset), scores))
            out[kind] = current
        print(name, len(rows), len(common), flush=True)
        results[name] = out
    average = {}
    for (kind, m), series in aggregates.items():
        if len(series) != 12:
            raise ValueError("Missing test domain")
        target = average.setdefault(kind, dict(n=sum(n for n, _ in series), models={}))
        combined = {k: np.mean([s[k] for _, s in series], axis=0) for k in series[0][1]}
        target["models"][m] = describe(combined)
    return dict(draws=draws, average=average, cohorts=results, version=engine.VERSION)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--draws", type=int, default=DRAWS)
    args = p.parse_args()
    with threadpool_limits(1):
        data = evaluate(args.draws)
    for k, v in data["average"]["native"]["models"]["ai"].items():
        print(k, v["auc"])
    if args.draws == DRAWS:
        save_json(HOME / "report.json", data)


if __name__ == "__main__":
    main()
