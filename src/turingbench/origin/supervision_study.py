"""Paired counterfactual training comparison under two fixed initialization seeds."""

from __future__ import annotations

import argparse

import numpy as np

from . import cue_probe, metrics
from . import supervision as sup
from .catalog import (
    ARTIFACTS,
    CORE,
    EXTRA,
    RESULTS,
    load_json,
    matrix,
    save_json,
    sha256,
)
from .challenge_files import MODELS
from .common import read
from .writing import TEXT_DOMAINS

DRAWS = 2000
ARMS = ("evidence", "empty", "constant")
NAMES = ("auc", "brier", "log_loss")
PRIMARY = "ai"


def load(engine, d, seed, arm):
    name = sup.tag(engine, arm, seed)
    meta = load_json(sup.ROOT / name / f"{d}.json")
    path = sup.ROOT / name / f"{d}.jsonl.gz"
    info = sup.training(engine, arm, seed)
    expected = dict(
        domain=d,
        run=name,
        weights=info["adapter_sha256"],
        batch=32,
        challenge=sha256(RESULTS / "challenge-inputs.json"),
        source=sha256(ARTIFACTS / "reference" / (d + ".json")),
        sha256=sha256(path),
    )
    if meta != expected:
        raise ValueError(f"Changed predictions for {name}/{d}")
    return read(path)


def verified(engine, d):
    streams = {(seed, arm): load(engine, d, seed, arm) for seed in sup.SEEDS for arm in sup.ARMS}
    allowed = set(MODELS) if d in TEXT_DOMAINS else set()
    known = {}
    if allowed:
        from .challenge_pack import ROOT

        known = {r["case"]: set(r["x"]) for r in read(ROOT / (d + ".jsonl.gz")) if r["split"] == "test"}
    for row in matrix(d, ["cal", "test"]):
        key = row["case"]
        expect = {"human", PRIMARY}
        if allowed and row["split"] == "test":
            extra = known.pop(key)
            if extra - allowed:
                raise ValueError("Unexpected generator")
            expect.update(extra)
        readings = {}
        for (seed, arm), stream in streams.items():
            item = next(stream)
            if item["case"] != key or set(item["scores"]) != expect:
                raise ValueError("Mismatched experimental unit")
            for name, record in item["scores"].items():
                if arm == "evidence":
                    cue_probe.perturb(record["codes"])
                    readings[seed, arm, name] = record["margin"]
                    readings[seed, "empty", name] = record["empty"]
                else:
                    if set(record) != {"empty"}:
                        raise ValueError("Control leaked cues")
                    readings[seed, arm, name] = record["empty"]
        if not np.isfinite(list(readings.values())).all():
            raise ValueError("Non-finite prediction")
        yield dict(group=row["group"], split=row["split"], sources=expect, values=readings)
    if known or any(next(v, None) is not None for v in streams.values()):
        raise ValueError("Incomplete score join")


def pair(rows, seed, arm, source):
    return np.array([[r["values"][seed, arm, k] for k in ("human", source)] for r in rows], float)


def bootstrap(groups, draws):
    names, idx = np.unique(groups, return_inverse=True)
    weights = np.ones((draws + 1, len(names)))
    for i, g in enumerate(names):
        weights[1:, i] = metrics.rand("training-contrast", str(g)).exponential(size=draws)
    for k in range(0, draws + 1, 128):
        yield weights[k : k + 128, idx]


def estimate(scores, cal, weight):
    y = np.array([0, 1])
    p = metrics.probability(cal, scores.ravel()).reshape(-1, 2)
    brier = ((y - p) ** 2).mean(axis=1)
    raw = np.logaddexp(0, (1 - 2 * y) * scores).mean(axis=1)
    w = weight / weight.sum(axis=1, keepdims=True)
    return np.column_stack((cue_probe.auc_weights(scores, weight), w @ brier, w @ raw))


def distributions(items, cal, source, draws):
    values = {(seed, arm): pair(items, seed, arm, source) for seed in sup.SEEDS for arm in ARMS}
    chunks = []
    for w in bootstrap([v["group"] for v in items], draws):
        part = np.array([[estimate(values[s, a], cal[s, a], w) for a in ARMS] for s in sup.SEEDS])
        chunks.append(part)
    return np.concatenate(chunks, axis=2)


def report(v):
    def inner(row):
        def describe(x):
            return {
                n: dict(estimate=float(x[0, j]), ci=metrics.interval(x[1:, j])) for j, n in enumerate(NAMES)
            }

        out = {k: describe(row[i]) for i, k in enumerate(ARMS)}
        out.update(
            evidence_minus_constant=describe(row[0] - row[2]),
            empty_minus_constant=describe(row[1] - row[2]),
            evidence_minus_empty=describe(row[0] - row[1]),
        )
        return out

    return dict(
        seeds={str(k): inner(v[j]) for j, k in enumerate(sup.SEEDS)},
        average=inner(v.mean(axis=0)),
    )


def compute(engine, d, draws):
    rows = list(verified(engine, d))
    training = [r for r in rows if r["split"] == "cal"]
    test = [r for r in rows if r["split"] == "test"]
    cal = {}
    for s in sup.SEEDS:
        for a in ARMS:
            x = pair(training, s, a, PRIMARY)
            cal[s, a] = metrics.calibrate(np.tile([0, 1], len(x)), x.ravel())
    local = {}
    dist = {}
    for source in (PRIMARY, *MODELS):
        matched = [r for r in test if source in r["sources"]]
        if not matched:
            continue
        v = distributions(matched, cal, source, draws)
        dist[source] = v
        local[source] = dict(
            pairs=len(matched),
            groups=len({r["group"] for r in matched}),
            missing=len(test) - len(matched),
            **report(v),
        )
    grouped = {f"{s}-{a}": cfg for (s, a), cfg in cal.items()}
    return dict(calibration=grouped, cal_pairs=len(training), results=local), dist


def simultaneous(contrasts):
    """Post-hoc maximum standardized absolute error over the reported primary AUC comparisons."""
    labels = sorted(contrasts)
    series = np.column_stack([contrasts[k] for k in labels])
    if not np.isfinite(series).all() or len(series) < 3:
        raise ValueError("Need at least two valid joint resamples")
    observed = series[0]
    scale = series[1:].std(axis=0, ddof=1)
    errors = abs(series[1:] - observed)
    if np.any((scale == 0) & (errors.max(axis=0) > 0)):
        raise ValueError("Undefined standardized contrast")
    ratios = np.divide(errors, scale, out=np.zeros_like(errors), where=scale > 0)
    critical = float(np.quantile(np.max(ratios, axis=1), 0.95, method="higher"))
    half_width = scale * critical
    estimates = {
        k: dict(
            estimate=float(observed[j]),
            standard_error=float(scale[j]),
            ci=[float(observed[j] - half_width[j]), float(observed[j] + half_width[j])],
        )
        for j, k in enumerate(labels)
    }
    return dict(
        level=0.95,
        draws=len(series) - 1,
        comparisons=len(labels),
        critical=critical,
        statistic="auc/evidence_minus_constant",
        results=estimates,
    )


def run(draws=DRAWS):
    output = {}
    distribution = {}
    for engine, domains in cue_probe.VERSIONS.items():
        for d in domains:
            rec, series = compute(engine, d, draws)
            name = engine + "/" + d
            output[name] = rec
            for generator, v in series.items():
                distribution[engine, d, generator] = v
            print(name, len(rec["results"]), flush=True)
    macro = {}
    contrasts = {}
    blocks = [
        ("table", "core", CORE),
        ("table", "extra", EXTRA),
        ("table", "text", TEXT_DOMAINS),
        ("direct", "text", TEXT_DOMAINS),
    ]
    for engine, group, ds in blocks:
        for source in (PRIMARY, *MODELS):
            if group != "text" and source != PRIMARY:
                continue
            names = [(engine, d, source) for d in sorted(ds)]
            array = np.mean([distribution[v] for v in names], axis=0)
            total = sum(output[engine + "/" + d]["results"][source]["pairs"] for d in ds)
            label = f"{engine}/{group}/{source}"
            macro[label] = dict(pairs=total, domains=len(ds), **report(array))
            contrasts[label] = (array[:, 0, :, 0] - array[:, 2, :, 0]).mean(axis=0)
    save_json(
        sup.ROOT / "summary.json",
        dict(draws=draws, domains=output, macro=macro, simultaneous=simultaneous(contrasts)),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--draws", type=int, default=DRAWS)
    run(parser.parse_args().draws)
