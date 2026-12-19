"""Predefined contrasts, grouped uncertainty, cross-generator transfer and listener checks."""

from __future__ import annotations

import csv
from collections import Counter

import numpy as np

from .catalog import load_json, save_json
from .chorale_archive import BASE, PANEL, scores
from .chorale_fit import (
    BANDS,
    ESTIMANDS,
    LAMBDA,
    LEARN,
    Ranking,
    held_out,
    load,
    rank_correlation,
)
from .chorale_score import NAMES
from .common import read

REPS = 3000
SEED = 74335937
DEST = BASE / "summary.json"
PRED = BASE / "predictions.csv"
FULL = "all"
REDUCED = "omit_largest"


def inventory(dataset):
    info = {}
    for panel in PANEL:
        subset = dataset.subset(dataset.panel == panel)
        _, ix, sizes = np.unique(subset.family, return_inverse=True, return_counts=True)
        pooled = subset.counts.sum(0)
        any_event = subset.counts[:, :2].sum(1) > 0
        info[panel] = dict(
            n=len(subset.keys),
            groups=len(sizes),
            max_group=int(max(sizes)),
            by_fold=np.bincount(subset.fold, minlength=5).tolist(),
            means=dict(zip(NAMES, subset.data.mean(0).tolist(), strict=True)),
            group_means=dict(
                zip(NAMES, ((subset.data / sizes[ix, None]).sum(0) / len(sizes)).tolist(), strict=True)
            ),
            opportunity_zero=(subset.counts[:, 2:] == 0).sum(0).tolist(),
            flagged=int(any_event.sum()),
            fifths=int(pooled[0]),
            octaves=int(pooled[1]),
            opportunities=int(pooled[2]),
        )
    return info


def draws(dataset, steps=REPS, block=24):
    """One draw shared across all sources, measurements and fitted scorers."""
    yield np.ones((1, len(dataset.keys)), dtype=float)
    _, ix = np.unique(dataset.family, return_inverse=True)
    n = int(ix.max()) + 1
    rng = np.random.default_rng(SEED)
    for start in range(0, steps, block):
        m = min(block, steps - start)
        idx = rng.integers(n, size=(m, n))
        weights = np.bincount((idx + n * np.arange(m)[:, None]).ravel(), minlength=m * n).reshape(m, n)
        yield weights[:, ix].astype(float)


def references(dataset):
    folds = {k: np.flatnonzero(dataset.panel == k) for k in PANEL}
    sections = sorted(set(dataset.section) - {""})
    for k in sections:
        folds["coco_" + k] = np.flatnonzero(dataset.section == k)
    folds["coco_timing"] = np.flatnonzero((dataset.panel == "coco") & (dataset.residual <= 1500))
    return folds


def contrast(dataset, panels, w):
    means = []
    for panel in PANEL:
        idx = panels[panel]
        select = w[:, idx]
        means.append((select @ dataset.data[idx]) / select.sum(1)[:, None])
    return np.hstack([m - means[0] for m in means[1:]])


def bands(estimates, names, simultaneous=False):
    estimates = np.asarray(estimates)
    center = estimates[0]
    samples = estimates[1:]
    if not np.isfinite(estimates).all():
        raise ValueError("Statistic undefined")
    lo, hi = np.quantile(samples, [0.025, 0.975], axis=0)
    if simultaneous:
        scale = samples.std(0, ddof=1)
        multiplier = np.quantile(
            np.max(np.abs((samples - center) / np.where(scale > 0, scale, 1)), axis=1), 0.95
        )
    out = {}
    for i, key in enumerate(names):
        row = dict(value=float(center[i]), interval=[float(lo[i]), float(hi[i])])
        if simultaneous:
            e = scale[i] * multiplier
            row["family_interval"] = [float(center[i] - e), float(center[i] + e)]
        out[key] = row
    return out


def fixed(dataset, estimates, panels):
    results = {}
    ones = np.ones((1, len(dataset.keys)))
    base = panels["bach"]
    for panel, index in panels.items():
        if panel == "bach":
            continue
        vals = dict(n=len(index), means=dict(zip(NAMES, dataset.data[index].mean(0).tolist(), strict=True)))
        for source, p in estimates.items():
            stats = Ranking(p, base, index).stats(ones)[0]
            fold_area = []
            for fold in range(5):
                h = base[dataset.fold[base] == fold]
                g = index[dataset.fold[index] == fold]
                fold_area.append(float(Ranking(p, h, g).stats(ones)[0, 0]))
            vals[source] = dict(
                scores=dict(zip(ESTIMANDS, stats.tolist(), strict=True)),
                fold_auc=fold_area,
                mean_fold=float(np.mean(fold_area)),
            )
        results[panel] = vals
    return results


def analysis(dataset):
    estimates, models = {}, {}
    for source in LEARN:
        estimates[source], models[source] = held_out(dataset, source)
    panels = references(dataset)
    queries = {
        f"{source}-{target}": Ranking(estimates[source], panels["bach"], panels[target])
        for source in LEARN
        for target in PANEL[1:]
    }
    answered = dataset.voters()
    share = dataset.votes[answered, 1] / dataset.votes[answered, 0]
    associations = {**estimates, "parallel": dataset.data[:, 0]}
    results = {key: [] for key in queries}
    intervals = []
    listener = []
    for w in draws(dataset):
        intervals.append(contrast(dataset, panels, w))
        for name, query in queries.items():
            results[name].append(query.stats(w))
        listener.append(
            np.column_stack(
                [rank_correlation(p[answered], share, w[:, answered]) for p in associations.values()]
            )
        )
    names = [f"{panel}-{key}" for panel in PANEL[1:] for key in NAMES]
    out = dict(
        n=len(dataset.keys),
        groups=len(set(dataset.family)),
        panels=inventory(dataset),
        models=models,
        differences=bands(np.vstack(intervals), names, True),
        ranking={key: bands(np.vstack(v), ESTIMANDS) for key, v in results.items()},
        by_panel=fixed(dataset, estimates, panels),
        voted_songs=len(answered),
        votes=dataset.votes[answered].sum(0).tolist(),
        listener=bands(np.vstack(listener), associations),
    )
    return out, estimates


def summarized_votes():
    pieces = list(read(scores("ks")))
    full = np.array([s["votes"] for s in pieces])
    keep = np.array(["satb" in s for s in pieces])
    return dict(
        total=full.sum(0).tolist(),
        retained=full[keep].sum(0).tolist(),
        not_retained=full[~keep].sum(0).tolist(),
        min_per_song=int(min(full[:, -1, 0])),
        max_per_song=int(max(full[:, -1, 0])),
    )


def run():
    dataset = load()
    largest = Counter(dataset.family).most_common(1)[0][0]
    out = dict(
        coverage=load_json(BASE / "coverage.json"),
        votes=summarized_votes(),
        seed=SEED,
        groups_excluded=[largest],
        resamples=REPS,
        bands=list(BANDS),
        variables=list(NAMES),
        penalty=LAMBDA,
    )
    all_predictions = {}
    for stage, batch in [(FULL, dataset), (REDUCED, dataset.subset(dataset.family != largest))]:
        print("music", stage, len(batch.keys), flush=True)
        out[stage], values = analysis(batch)
        all_predictions[stage] = {
            key: [f"{values[source][i]:.10f}" for source in LEARN] for i, key in enumerate(batch.keys)
        }
    with PRED.open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["id", "fold", "ks", "coco", "ks_omit", "coco_omit"])
        for key, fold in zip(dataset.keys, dataset.fold, strict=True):
            writer.writerow(
                [key, int(fold), *all_predictions[FULL][key], *all_predictions[REDUCED].get(key, ["", ""])]
            )
    save_json(DEST, out)
    print("saved", DEST.name, flush=True)


if __name__ == "__main__":
    run()
