"""Exploratory check including repeated edits within the current document."""

from __future__ import annotations

from collections import Counter

import numpy as np

from . import resume_archive as src
from . import resume_context as state
from .catalog import RESULTS, load_json, save_json
from .common import SEED, uid
from .resume_study import DEST, DRAWS, SEED_TAG

OUT = RESULTS / "document-switch.json"


def load():
    audit = Counter()
    source = load_json(DEST)
    blocks = []
    for key, _ in sorted(src.ordered(), key=lambda z: uid(SEED_TAG, z[0])):
        labels = []
        values = []
        for stream in src.rows(key):
            for query, y, _ in state.opportunities(stream, audit, continuations=True):
                labels.append(int(y <= state.MAX_CHOICES))
                values.append(query.features["events"])
        if labels:
            blocks.append((np.asarray(labels), np.asarray(values, dtype=np.float64)))
    state.verify(audit)
    switched = sum(int(y.any()) for y, _ in blocks)
    if switched != source["audit"]["participants"] or dict(audit, participants=switched) != source["audit"]:
        raise ValueError("Cohort or timing differs from main analysis")
    # Keep the original group folds for everyone present in the destination analysis.
    blocks.sort(key=lambda pair: not pair[0].any())
    group = np.concatenate([np.full(len(y), j) for j, (y, _) in enumerate(blocks)])
    y = np.concatenate([v for v, _ in blocks])
    if int(y.sum()) != audit["candidates_3"]:
        raise ValueError("The destination and change studies must count identical switches")
    return np.concatenate([v for _, v in blocks]), y, group


def predict(x, y, group):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from threadpoolctl import threadpool_limits

    if not np.isfinite(x).all():
        raise ValueError("Missing features")
    constant, model = (np.full(len(y), np.nan) for _ in range(2))
    for fold in range(5):
        test = group % 5 == fold
        labels = y[~test]
        if not test.any() or len(np.unique(labels)) != 2 or set(group[test]) & set(group[~test]):
            raise ValueError("Invalid fold")
        constant[test] = (labels.sum() + 1) / (len(labels) + 2)
        with threadpool_limits(1):
            learner = HistGradientBoostingClassifier(
                max_iter=85, max_leaf_nodes=15, l2_regularization=2, early_stopping=False, random_state=SEED
            ).fit(x[~test], labels)
            model[test] = learner.predict_proba(x[test])[:, 1]
        print("Fold", fold + 1, int(test.sum()), "predicted", flush=True)
    return model, constant


def selected(p, g):
    mask = np.zeros(len(g), dtype=bool)
    for fold in range(5):
        j = np.flatnonzero(g % 5 == fold)
        k = (len(j) + 9) // 10
        mask[j[np.argsort(-p[j], kind="stable")[:k]]] = True
    return mask


def auc_counts(y, p, g):
    """For each pair of clusters store concordant pos/neg counts, splitting ties evenly."""
    n = int(g.max()) + 1
    table = np.zeros((n, n))
    scores = p[y == 1]
    users = g[y == 1]
    for j in range(n):
        negative = np.sort(p[(g == j) & (y == 0)])
        credits = (
            negative.searchsorted(scores, side="left") + negative.searchsorted(scores, side="right")
        ) / 2
        table[:, j] = np.bincount(users, weights=credits, minlength=n)
    return table


def describe(y, p, ref, g, draws=DRAWS):
    from sklearn.metrics import roc_auc_score

    if any(not np.isfinite(q).all() or q.min() < 0 or q.max() > 1 for q in (p, ref)):
        raise ValueError("Invalid prediction")
    top = selected(p, g)

    def totals(z):
        return np.bincount(g, weights=z)

    one = totals(np.ones(len(g)))
    hits = totals(y)
    chosen = totals(top)
    right = totals(top & (y == 1))
    high = p >= 0.5
    n = len(one)
    w = np.random.default_rng(SEED).multinomial(n, np.full(n, 1 / n), draws)
    w = np.vstack((np.ones(n), w))
    counts = w @ one
    changes = w @ hits
    if np.any((changes == 0) | (changes == counts)):
        raise ValueError("Need both labels in each sample")
    bins = auc_counts(y, p, g)
    auc = ((w @ bins) * w).sum(axis=1) / (changes * (counts - changes))
    if abs(auc[0] - roc_auc_score(y, p)) > 1e-10:
        raise ArithmeticError("Cluster AUC error")
    metrics = dict(
        rate=changes / counts,
        mean=w @ totals(p) / counts,
        brier=w @ totals((y - p) ** 2) / counts,
        constant_brier=w @ totals((y - ref) ** 2) / counts,
        difference=w @ totals((y - p) ** 2 - (y - ref) ** 2) / counts,
        auc=auc,
        selected_rate=w @ chosen / counts,
        selected_precision=(w @ right) / (w @ chosen),
        selected_recall=(w @ right) / changes,
        high_rate=w @ totals(high) / counts,
        high_recall=w @ totals(high & (y == 1)) / changes,
    )
    return dict(
        participants=n,
        steps=len(g),
        switched=int(y.sum()),
        users_switched=int((hits > 0).sum()),
        selected=int(chosen.sum()),
        selected_correct=int(right.sum()),
        high=int(high.sum()),
        high_correct=int(y[high].sum()),
        estimates={k: float(a[0]) for k, a in metrics.items()},
        interval={k: np.quantile(a[1:], [0.025, 0.975]).tolist() for k, a in metrics.items()},
    )


def main():
    from threadpoolctl import threadpool_limits

    x, y, g = load()
    print("Opportunities", x.shape, "switches", y.sum(), flush=True)
    p, ref = predict(x, y, g)
    with threadpool_limits(1):
        summary = describe(y, p, ref, g)
    result = dict(
        version="edit-any-v1",
        seed=SEED,
        archive=src.HASH,
        draws=DRAWS,
        folds=5,
        features=x.shape[1],
        summary=summary,
    )
    save_json(OUT, result)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
