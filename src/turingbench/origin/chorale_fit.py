"""Group-held-out linear estimates. Training uses measured ratios alone, never the listener votes."""

from __future__ import annotations

import csv
from typing import NamedTuple

import numpy as np

from .chorale_archive import PANEL
from .chorale_measure import TABLE
from .chorale_score import NAMES

LEARN = ("ks", "coco")
LAMBDA = 0.02
ESTIMANDS = ("auc", "brier", "human_high", "model_high", "human_low", "model_low", "coverage")
BANDS = (0.2, 0.8)


class Corpus(NamedTuple):
    keys: np.ndarray
    panel: np.ndarray
    family: np.ndarray
    fold: np.ndarray
    data: np.ndarray
    counts: np.ndarray
    section: np.ndarray
    residual: np.ndarray
    votes: np.ndarray

    def subset(self, keep):
        return Corpus(*(v[keep] for v in self))

    def voters(self):
        return np.flatnonzero((self.panel == "ks") & (self.votes[:, 0] > 0))


def load():
    with TABLE.open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))

    def arr(k):
        return np.asarray([r[k] for r in rows])

    def number(k):
        return np.asarray([int(r[k] or -1) for r in rows], dtype=int)

    def values(name):
        bottom = number(name + "_of")
        return number(name + "_n") / np.maximum(1, bottom)

    panels = arr("panel")
    if set(panels) != set(PANEL):
        raise ValueError("Missing scores")
    unique, inverse = np.unique(arr("group"), return_inverse=True)
    folded = number("fold")
    freq = np.bincount(inverse * 5 + folded)
    if np.count_nonzero(freq) != len(unique):
        raise ValueError("Tune leakage")
    return Corpus(
        arr("id"),
        panels,
        arr("group"),
        folded,
        np.column_stack([values(k) for k in NAMES]),
        np.column_stack(
            [number(k) for k in ("fifth", "octave", "parallel_of", "leap_of", "contrary_of", "together_of")]
        ),
        arr("section"),
        number("max_error_3750"),
        np.column_stack([number(k) for k in ("heard", "recognized")]),
    )


def sigmoid(z):
    return np.exp(-np.logaddexp(0.0, -z))


def fit(x, labels):
    """Newton update with an unpenalized intercept. Both sources receive half of the weight."""
    y = np.asarray(labels, dtype=int)
    sizes = np.bincount(y, minlength=2)
    if len(sizes) != 2 or min(sizes) <= 0 or x.shape != (len(y), len(NAMES)):
        raise ValueError("Expected both sources and eight measurements")
    w = 0.5 / sizes[y]
    mu = w @ x
    sd = np.sqrt(w @ ((x - mu) ** 2))
    sd[sd < 1e-12] = 1
    z = np.column_stack([np.ones(len(y)), (x - mu) / sd])
    beta = np.zeros(z.shape[1])
    penalty = np.diag([0.0, *([LAMBDA] * x.shape[1])])

    def objective(b):
        return w @ np.logaddexp(0.0, (1 - 2 * y) * (z @ b)) + 0.5 * b @ penalty @ b

    for _ in range(60):
        p = sigmoid(z @ beta)
        residual = z.T @ (w * (p - y)) + penalty @ beta
        if np.max(np.abs(residual)) < 1e-11:
            break
        hess = z.T @ ((w * p * (1 - p))[:, None] * z) + penalty
        step = np.linalg.solve(hess, residual)
        before = objective(beta)
        while objective(beta - step) > before + 1e-14:
            step /= 2
        beta -= step
    else:
        raise ValueError("Music model did not converge")
    return dict(mean=mu.tolist(), sd=sd.tolist(), beta=beta.tolist(), n=sizes.tolist())


def predict(estimator, x):
    beta = np.asarray(estimator["beta"])
    return sigmoid(beta[0] + ((x - np.asarray(estimator["mean"])) / estimator["sd"]) @ beta[1:])


def training_set(dataset, source, fold):
    return ((dataset.panel == "bach") | (dataset.panel == source)) & (dataset.fold != fold)


def held_out(dataset, source):
    if source not in LEARN:
        raise ValueError("Unknown training set")
    estimates = np.full(len(dataset.keys), np.nan)
    models = []
    for fold in range(5):
        train = training_set(dataset, source, fold)
        test = dataset.fold == fold
        if set(dataset.family[train]) & set(dataset.family[test]):
            raise ValueError("Overlapping melodies in train and test")
        estimator = fit(dataset.data[train], dataset.panel[train] == source)
        estimates[test] = predict(estimator, dataset.data[test])
        models.append(estimator)
    if not np.isfinite(estimates).all():
        raise ValueError("Invalid predictions")
    return np.round(estimates, 10), models


class Ranking:
    """For each model score precompute how many historical scores it ties and exceeds."""

    def __init__(self, p, ref, test):
        self.rows = ref[np.argsort(p[ref], kind="stable")]
        self.cols = test
        h = p[self.rows]
        g = p[self.cols]
        self.left = np.searchsorted(h, g, side="left")
        self.right = np.searchsorted(h, g, side="right")
        self.base = np.column_stack([h * h, h >= BANDS[1], h <= BANDS[0]])
        self.other = np.column_stack([(1 - g) ** 2, g >= BANDS[1], g <= BANDS[0]])

    def stats(self, w):
        human = w[:, self.rows]
        model = w[:, self.cols]
        n = human.sum(1)
        m = model.sum(1)
        if np.any(n <= 0) or np.any(m <= 0):
            raise ValueError("Empty panel")
        totals = np.column_stack([np.zeros(len(w)), np.cumsum(human, axis=1)])
        favorable = totals[:, self.left] + totals[:, self.right]
        auc = (model * favorable).sum(1) / (2 * n * m)
        h = (human @ self.base) / n[:, None]
        g = (model @ self.other) / m[:, None]
        return np.column_stack(
            [
                auc,
                (h[:, 0] + g[:, 0]) / 2,
                h[:, 1],
                g[:, 1],
                h[:, 2],
                g[:, 2],
                (h[:, 1:].sum(1) + g[:, 1:].sum(1)) / 2,
            ]
        )


def rank_correlation(x, y, w):
    """Spearman including ties and bootstrap multiplicities, without expanding repeated observations."""
    if len(x) != len(y) or w.shape[1] != len(x):
        raise ValueError("Paired ranks expected")

    def midranks(a):
        _, index = np.unique(a, return_inverse=True)
        freq = np.stack([np.bincount(index, weights=k) for k in w])
        return (freq.cumsum(1) - freq / 2)[:, index] - w.sum(1)[:, None] / 2

    r, s = midranks(x), midranks(y)
    return (w * r * s).sum(1) / np.sqrt((w * r * r).sum(1) * (w * s * s).sum(1))
