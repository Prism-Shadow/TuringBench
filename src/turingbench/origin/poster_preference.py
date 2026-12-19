"""Re-analyse human AB votes, keeping source topics paired and all template variants clustered."""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations
from statistics import fmean

import numpy as np
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

from . import poster_votes as data
from .catalog import matrix, save_json, sha256
from .classify import artifacts
from .common import read
from .evidence import score
from .metrics import interval, rand

DRAWS = 4000


def rate(r):
    return r["automatic"] / (r["automatic"] + r["human"])


def compare(x, y):
    return float(x > y) + 0.5 * float(x == y)


def approval(r, choice):
    if choice is None:
        return 0.5
    if choice not in (0, 1):
        raise ValueError("Choose the first or second design")
    return rate(r) if choice else 1 - rate(r)


def block(topic_means, families):
    """Sample complete families. Large families keep their original topic count per draw."""
    names = sorted(topic_means)
    if len(names) != len(set(names)) or not names or any(k not in families for k in names):
        raise ValueError("Missing layout topic")
    groups = sorted({families[k] for k in names})
    values = np.asarray([topic_means[k] for k in names], dtype=float)
    counts = np.array([sum(families[k] == g for k in names) for g in groups])
    total = np.array([sum(topic_means[k] for k in names if families[k] == g) for g in groups], float)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite summary")
    by_group = {k: float(v) for k, v in zip(groups, total / counts, strict=True)}
    bounds = jack = None
    if len(groups) > 1:
        ids = rand("poster-votes", *groups).integers(len(groups), size=(DRAWS, len(groups)))
        bounds = interval(total[ids].sum(1) / counts[ids].sum(1))
        jack = [float(x) for x in (total.sum() - total) / (counts.sum() - counts)]
        jack = [min(jack), max(jack)]
    return dict(
        topics=len(names),
        families=len(groups),
        mean=float(values.mean()),
        interval=bounds,
        by_family=by_group,
        equal_family=fmean(by_group.values()),
        leave_one_out=jack,
    )


def topics(rows, outcome):
    families = {}
    scores = defaultdict(list)
    for r in rows:
        key = r["topic"]
        if families.setdefault(key, r["family"]) != r["family"]:
            raise ValueError("Overlapping layout family")
        value = outcome(r)
        if value is not None:
            scores[key].append(float(value))
    return {k: fmean(v) for k, v in scores.items()}, families


def summarize(rows, outcome):
    values, groups = topics(rows, outcome)
    return block(values, groups) if values else None


def difference(a, b, outcome=rate):
    left, fa = topics(a, outcome)
    right, fb = topics(b, outcome)
    if fa != fb or set(left) != set(right):
        raise ValueError("Different designs")
    return block({k: left[k] - right[k] for k in left}, fa)


def preference(rows):
    a = sum(r["automatic"] for r in rows)
    h = sum(r["human"] for r in rows)
    win = Counter(
        "automatic" if r["automatic"] > r["human"] else "human" if r["human"] > r["automatic"] else "tie"
        for r in rows
    )
    return dict(
        n=len(rows),
        human=h,
        automatic=a,
        total=a + h,
        pooled=a / (a + h),
        winners=dict(win),
        topic_weighted=summarize(rows, rate),
        majority=summarize(rows, lambda r: compare(r["automatic"], r["human"])),
        ideal=summarize(rows, lambda r: max(rate(r), 1 - rate(r))),
    )


def duplicates(a, b):
    """Detect repeated graphics using decoded RGB, without relying on worker identifiers."""

    def keys(rows, n):
        sets = defaultdict(list)
        for r in rows:
            sets[(r["topic"], *r["images"][:n])].append((r["human"], r["automatic"]))
        return sets

    h, k = keys(a, 1), keys(b, 1)
    l, r = keys(a, 2), keys(b, 2)
    return dict(
        same_original=len(h.keys() & k.keys()),
        same_pair=len(l.keys() & r.keys()),
        same_votes=sum(sorted(l[key]) == sorted(r[key]) for key in l.keys() & r.keys()),
    )


def ridge(x, y, penalty=20.0):
    """Treat the two sides symmetrically and trust only a training-derived scale."""
    x = np.array(x, dtype=float)
    y = np.array(y, dtype=float)
    if x.ndim != 2 or y.ndim != 2 or len(x) != len(y) or penalty <= 0 or np.any(y < 0):
        raise ValueError("Wrong layout matrices")
    center = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-8] = 1.0
    z = (x - center) / scale
    target = np.sqrt(y)
    level = target.mean(axis=0)
    w = np.linalg.solve(z.T @ z + penalty * np.eye(x.shape[1]), z.T @ (target - level))

    def predict(values):
        return ((np.asarray(values) - center) / scale) @ w + level

    return predict


def probe():
    targets = list(read(data.TRAIN))
    truth = {r["case"]: r["quality"] for r in targets}
    train = matrix("poster", ["train"])
    if len(train) != len(truth) or len(truth) != len(targets) or set(truth) != {r["case"] for r in train}:
        raise ValueError("Use all paired training targets, and no other data")
    x = [v for r in train for v in r["x"]]
    y = [[truth[r["case"]][k][i] for k in data.METRICS] for r in train for i in range(2)]
    f = ridge(x, y)
    test = matrix("poster", ["test"])
    preds = f([r["x"] for r in test])
    checks = {}
    for j, k in enumerate(data.METRICS):
        measured = np.asarray([r["checks"][k] for r in test])
        quality = preds[:, :, j]

        def rho(a, b):
            if len(a) < 2 or min(float(np.std(a)), float(np.std(b))) < 1e-12:
                return None
            return float(spearmanr(a, b).statistic)

        delta = measured[:, 1] - measured[:, 0]
        estimated = quality[:, 1] - quality[:, 0]
        correct = np.sign(delta) * np.sign(estimated)
        informative = delta != 0
        pos = int(np.count_nonzero(np.array(y)[:, j]))
        n = int(informative.sum())
        checks[k] = dict(
            train_nonzero=pos,
            eligible=pos >= 20 and n >= 20,
            measured_nonzero=np.count_nonzero(measured, axis=0).tolist(),
            pairs=len(test),
            different=n,
            concordant=float(np.mean((1 + correct[informative]) / 2)) if n else None,
            correlation=rho(measured.ravel(), quality.ravel()),
            within=[rho(measured[:, i], quality[:, i]) for i in range(2)],
            changes=rho(delta, estimated),
            positive=int(np.sum(estimated > 0)),
            negative=int(np.sum(estimated < 0)),
        )
    return f, checks


def scores(rows, predict):
    ref = artifacts("poster")[1]
    results = {}
    values = predict([r["x"] for r in rows])
    for r, z in zip(rows, values, strict=True):
        v = {k: z[:, j].tolist() for j, k in enumerate(data.METRICS)}
        v["source"] = [score(ref, x) for x in r["x"]]
        results[r["case"]] = v
    return results


def popularity(rows, lookup, k):
    def pair(r):
        return lookup[r["case"]][k]

    def choose_low(r):
        a, b = pair(r)
        return None if a == b else int(b < a)

    return dict(
        chosen_automatic=sum(choose_low(r) == 1 for r in rows),
        equal=sum(choose_low(r) is None for r in rows),
        preference_for_lower=summarize(rows, lambda r: approval(r, choose_low(r))),
        automatic_higher=summarize(rows, lambda r: compare(*pair(r)[::-1])),
    )


def panels(rows):
    datasets = {k: [r for r in rows if r["panel"] == k] for k in data.PANEL_SIZES}
    datasets["designer_filtered"] = [r for r in datasets["designer"] if "retarget" not in r["training_names"]]
    return datasets


@threadpool_limits.wrap(limits=1)
def summary():
    rows = data.checked()
    sets = panels(rows)
    f, check = probe()
    lookup = scores(rows, f)
    studies = {}
    for k, subset in sets.items():
        stats = preference(subset)
        stats["training"] = {
            study: sum(study in r["training_names"] for r in subset) for study in ("retarget", "improvement")
        }
        stats["same_canvas"] = sum(r["canvas"][0] == r["canvas"][1] for r in subset)
        stats["marginals"] = {j: popularity(subset, lookup, j) for j in (*data.METRICS, "source")}
        studies[k] = stats
        z = stats["topic_weighted"]
        print(
            k,
            stats["n"],
            stats["automatic"],
            stats["total"],
            z["mean"],
            z["interval"],
            stats["winners"],
            flush=True,
        )
    matched = {}
    for a, b in combinations(("worst", "random", "best"), 2):
        matched[a + "-" + b] = dict(**duplicates(sets[a], sets[b]), delta=difference(sets[a], sets[b]))
    save_json(
        data.SUMMARY,
        dict(index=sha256(data.DATASET), panels=studies, paired=matched, checks=check, draws=DRAWS),
    )
    print("checks", check, flush=True)


if __name__ == "__main__":
    summary()
