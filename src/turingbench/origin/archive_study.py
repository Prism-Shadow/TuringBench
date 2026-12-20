"""Matched re-fit comparison. Neither a historical test nor a transfer task is used to tune a reader."""

from __future__ import annotations

from collections import Counter

import numpy as np
from threadpoolctl import threadpool_limits

from . import archive_inputs as work
from . import archive_reader as reader
from . import archive_set as arc
from . import direct, segments, short_inputs, transfer_review
from .catalog import load_json, save_json, sha256
from .classify import artifacts, input_flags
from .common import read
from .decision import decide, gates
from .evidence import calibrated
from .metrics import (
    calibrate,
    calibration_bins,
    performance,
    probability,
    rand,
    roc,
    thresholds,
)
from .reliability import KEYS, Scores, bounds

DRAWS = 2000
ENGINES = ("archive", "direct")
LABELS = ("human", "uncertain", "model")
SOURCES = ("ai", *work.ALTERNATES)


def controls(s, rows, estimates):
    cfg = {}
    for split in ("dev", "cal"):
        scores = [
            estimates[r["case"], side]["margin"]
            for r in rows
            if r["split"] == split
            for side in ("human", "ai")
        ]
        if len(scores) != 2 * s["counts"][split]:
            raise ValueError("Different development or calibration count")
        y = np.tile([0, 1], len(scores) // 2)
        if split == "dev":
            cfg["dev_auc"] = roc(y, scores)
            continue
        cfg.update(calibrate(y, scores))
        p = probability(cfg, scores)
        cfg.update(thresholds(y, p))
        cfg["calibration_fpr"] = float((p[y == 0] > cfg["high"]).mean())
        cfg["calibration_tpr"] = float((p[y == 1] > cfg["high"]).mean())
    cfg["blockers"] = gates(cfg["dev_auc"], s, cfg)
    return cfg


def result(item, cal, s, ref, settings, x):
    p = calibrated(item["margin"], cal)
    if len(item["removed"]) != (item["parts"] if item["parts"] > 1 else 0):
        raise ValueError("Missing fragment verification")
    audit = segments.checks(item["codes"], item["margin"], item["removed"])
    if "flags" in item:
        flags = list(item["flags"])
    else:
        flags = input_flags(x, s, ref, settings, lang=item["lang"])
    flags.extend(segments.support_flags(audit, p))
    decision, _ = decide(cal, p, p, flags)
    return (p, cal["high"], decision), audit


def prior_reader(d):
    if d == work.LEGACY:
        return work.outputs(d, legacy=True)
    key = "held-" + d
    old = short_inputs.inputs(key, transfer_review.CACHE, transfer_review.metadata(key))
    return {k: v["native"] for k, v in old.items()}


def test_cases(d, rows, overlap, estimates, cal):
    earlier = prior_reader(d)
    original = direct.artifacts(d)[0]["direct"]
    base = artifacts(d)[:3]
    info = reader.reference(d)
    extra = work.additional(d)
    pairs = []
    totals = {e: Counter() for e in ENGINES}
    expected = set()
    for row in rows:
        c = row["case"]
        if row["split"] == "train":
            continue
        vectors = dict(zip(("human", "ai"), row["x"], strict=True))
        if row["split"] not in work.HOLDOUT:
            expected.update((c, side) for side in vectors)
            continue
        other = extra.pop(c)
        if set(other["x"]) - set(work.ALTERNATES) or any(
            other[k] != row[k] for k in ("group", "lang", "split")
        ):
            raise ValueError("Mismatched held-out response")
        vectors.update(other["x"])
        out = {}
        for side, x in vectors.items():
            key = c, side
            expected.add(key)
            out[side] = {}
            for engine, pred, cfg, inputs in (
                ("archive", estimates, cal, info),
                ("direct", earlier, original, base),
            ):
                item = pred[key]
                values, audit = result(item, cfg, *inputs, x)
                out[side][engine] = values
                if side in ("human", "ai") and row["split"] == "test":
                    counts = totals[engine]
                    counts.update({k: int(v) for k, v in audit.items() if k != "deltas"})
                    counts["deletions"] += len(audit["deltas"])
                    counts["clipped"] += int(item["clipped"])
        seen = overlap.pop(c)
        if set(seen) != {"case", "whole", "prefix"} or any(
            len(seen[k]) != 2 or not all(type(x) is bool for x in seen[k]) for k in ("whole", "prefix")
        ):
            raise ValueError("Wrong overlap fields")
        pairs.append(
            dict(
                case=c,
                group=row["group"],
                split=row["split"],
                lang=row["lang"],
                scores=out,
                repeated=any(seen["whole"] + seen["prefix"]),
            )
        )
    if set(estimates) != expected:
        raise ValueError("Unexpected reader outputs")
    return pairs, totals


def describe(rows, model, engine, index, weights):
    p = []
    verdicts = []
    levels = set()
    groups = []
    for row in rows:
        scores = row["scores"]
        h, a = scores["human"][engine], scores[model][engine]
        p.append([h[0], a[0]])
        levels.update([h[1], a[1]])
        verdicts.append([h[2], a[2]])
        groups.append(row["group"])
    if len(levels) != 1 or not set(x for pair in verdicts for x in pair) <= set(LABELS):
        raise ValueError("Inconsistent threshold or verdicts")
    high = levels.pop()
    values = np.asarray(p)
    labels = np.tile([0, 1], len(groups))
    flags = np.asarray(verdicts)
    issued, covered = flags == "model", flags != "uncertain"
    s = performance(labels, values.ravel(), dict(high=high))
    counts = {
        side: dict(zip(LABELS, [int((flags[:, j] == k).sum()) for k in LABELS], strict=True))
        for j, side in enumerate(("human", "model"))
    }
    s.update(
        groups=len(set(groups)),
        coverage=float(covered.mean()),
        issued_fpr=float(issued[:, 0].mean()),
        issued_tpr=float(issued[:, 1].mean()),
        model_as_human=float((flags[:, 1] == "human").mean()),
        counts=counts,
    )
    sample = Scores([], np.empty(0), groups, values, issued, covered, high, s)
    fixed = sample.fixed()
    s["group_weighted"] = fixed["by_group"]
    s["group_alerts"] = fixed["alerts"]
    if model == "ai":
        s["calibration_curve"] = calibration_bins(labels, values.ravel())
    draws = None
    if s["groups"] >= 2:
        draws = sample.bootstrap(weights, index)
        s["interval"] = bounds(draws)
    return s, draws


def compare(rows, index, weights, model="ai"):
    selected = [r for r in rows if model in r["scores"]]
    if not selected:
        raise ValueError("No complete test pairs")
    report = dict(requested=len(rows), missing=len(rows) - len(selected), model=model, view="native")
    both = {}
    for engine in ENGINES:
        report[engine], sample = describe(selected, model, engine, index, weights)
        if sample is not None:
            both[engine] = sample
    report["difference"] = {k: report["archive"][k] - report["direct"][k] for k in KEYS}
    if both:
        both["difference"] = both["archive"] - both["direct"]
        report["difference"]["interval"] = bounds(both["difference"])
    return report, both


def aggregate(stats, dist, domains):
    out = dict(domains=len(domains))
    for engine in (*ENGINES, "difference"):
        record = {k: float(np.mean([stats[d][engine][k] for d in domains])) for k in KEYS}
        record["interval"] = bounds(np.mean([dist[d][engine] for d in domains], axis=0))
        out[engine] = record
    return out


def evaluate(d, pairs, index, weights):
    test = [r for r in pairs if r["split"] == "test"]
    views = {"test": test, "unseen": [r for r in test if not r["repeated"]]}
    distributions = {}
    report = {}
    for name, rows in views.items():
        report[name], distributions[name] = compare(rows, index, weights)
    for side in work.ALTERNATES:
        report[side], distributions[side] = compare(test, index, weights, side)
    report["by_language"] = {
        lang: compare([r for r in test if r["lang"] == lang], index, weights)[0]
        for lang in sorted({r["lang"] for r in test})
    }
    outside = [r for r in pairs if r["split"] == "external"]
    if outside:
        report["external"] = {side: compare(outside, index, weights, side)[0] for side in SOURCES}
    print(
        "archive evaluation", d, len(test), len(views["unseen"]), report["test"]["archive"]["auc"], flush=True
    )
    return report, distributions


def field_sensitivity(results, distributions):
    """How much of the change comes from a single field? No model fits or thresholds change."""
    outcomes = {}
    names = sorted(results)
    if len(names) != 12 or set(distributions) != set(results):
        raise ValueError("Expected 12 paired archive comparisons")
    blocks = {"all": names}
    for d in names:
        blocks["only/" + d] = [d]
        blocks["without/" + d] = [k for k in names if k != d]
    for source in ("test", *work.ALTERNATES):
        for measure in ("auc", "brier"):
            index = KEYS.index(measure)
            vectors = {}
            for d in names:
                point = results[d][source]["difference"][measure]
                samples = distributions[d][source]["difference"][:, index]
                vectors[d] = np.r_[point, samples]
            for label, members in blocks.items():
                outcomes[f"{source}/{measure}/{label}"] = np.mean([vectors[k] for k in members], axis=0)
    keys = sorted(outcomes)
    m = np.column_stack([outcomes[k] for k in keys])
    if not np.isfinite(m).all():
        raise ValueError("Nonfinite field contrast")
    means = m[0]
    err = m[1:].std(axis=0, ddof=1)
    live = err >= 1e-12
    if not live.any():
        raise ValueError("No estimable contrasts")
    worst = np.max(np.abs(m[1:, live] - means[live]) / err[live], axis=1)
    critical = float(np.quantile(worst, 0.95, method="higher"))
    intervals = {}
    for k, p, e, ok in zip(keys, means, err, live, strict=True):
        ci = [float(p - critical * e), float(p + critical * e)] if ok else None
        intervals[k] = dict(estimate=float(p), standard_error=float(e), ci=ci)
    return dict(
        draws=len(m) - 1,
        level=0.95,
        critical=critical,
        comparisons=len(keys),
        estimable=int(live.sum()),
        intervals=intervals,
    )


def summary():
    h = load_json(arc.MODEL / "training.json")
    if (
        h["selection"] != sha256(arc.SELECTION)
        or h["overlap"] != sha256(arc.REPEATS)
        or h["adapter_sha256"] != sha256(arc.ADAPTER / "adapter_model.safetensors")
        or h["experiment"] != arc.VERSION
    ):
        raise ValueError("Different historical fit")
    rows = {d: arc.selected(d) for d in arc.DOMAINS}
    group_ids = sorted({r["group"] for values in rows.values() for r in values if r["split"] in work.HOLDOUT})
    index = {g: i for i, g in enumerate(group_ids)}
    # The same random weight applies to both sides, all generators and all domains containing this group.
    weights = rand(arc.VERSION, "joint").standard_exponential((DRAWS, len(index)))
    overlap = {r["case"]: r for r in read(arc.REPEATS)}
    if len(overlap) != sum(1 for _ in read(arc.REPEATS)):
        raise ValueError("Duplicate overlap record")
    results = {}
    distributions = {}
    for d in arc.DOMAINS:
        scores = work.outputs(d)
        s = reader.reference(d)[0]
        cal = controls(s, rows[d], scores)
        deps = reader.dependencies(d)
        save_json(reader.calibration(d), dict(deps=deps, direct=cal))
        pairs, counts = test_cases(d, rows[d], overlap, scores, cal)
        report, distributions[d] = evaluate(d, pairs, index, weights)
        results[d] = dict(**report, deps=deps, verification=counts)
    if overlap:
        raise ValueError("Extra overlap record")
    macro = {}
    for name in ("test", "unseen", *work.ALTERNATES):
        stats = {d: results[d][name] for d in arc.DOMAINS}
        samples = {d: distributions[d][name] for d in arc.DOMAINS}
        macro[name] = aggregate(stats, samples, arc.DOMAINS)
        if name == "test":
            macro["without_products"] = aggregate(
                stats, samples, [d for d in arc.DOMAINS if d != work.LEGACY]
            )
    save_json(arc.SUMMARY, dict(experiment=arc.VERSION, draws=DRAWS, domains=results, macro=macro))
    save_json(arc.SUMMARY.with_name("field-sensitivity.json"), field_sensitivity(results, distributions))


if __name__ == "__main__":
    with threadpool_limits(1):
        summary()
