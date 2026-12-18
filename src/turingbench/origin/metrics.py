"""Calibration, operating points, group bootstrap, paired sign tests and multiplicity control."""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

from .common import uid


def rand(*keys):
    return np.random.default_rng(int(uid("statistics", *keys), 16))


def roc(y, s):
    y = np.asarray(y, int)
    n = y.sum()
    if n == 0 or n == len(y):
        return None
    return float((rankdata(s)[y == 1].sum() - n * (n + 1) / 2) / (n * (len(y) - n)))


def calibrate(y, z):
    """Monotone Platt scaling, ridge on the standardized slope. No reversal after seeing calibration."""
    z = np.asarray(z, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(z) < 2 or len(z) != len(y) or not np.isfinite(z).all() or y.mean() != 0.5:
        raise ValueError("Use a balanced independent calibration set")
    mu, sd = z.mean(), z.std()
    if sd < 1e-9:
        return {"offset": 0.0, "slope": 0.0}
    norm = (z - mu) / sd

    def loss(theta):
        intercept, slope = theta
        lin = intercept + norm * slope
        total = np.logaddexp(0, (1 - 2 * y) * lin).sum() + 0.5 * slope * slope
        diff = expit(lin) - y
        return total, np.array([diff.sum(), diff @ norm + slope])

    result = minimize(
        loss,
        np.array([0.0, 0.0]),
        jac=True,
        method="L-BFGS-B",
        bounds=[(None, None), (0, None)],
        options={"ftol": 1e-12, "maxiter": 300},
    )
    if not result.success:
        raise RuntimeError(result.message)
    slope = float(result.x[1] / sd)
    return dict(offset=float(result.x[0] - mu * slope), slope=slope)


def probability(cal, raw):
    # A one-ulp difference can change a strict tail decision when BF16 scores tie.
    # Use the exact same scalar calculation used by the CLI and local HTTP service.
    from .evidence import calibrated

    return np.asarray([calibrated(float(z), cal) for z in raw], dtype=float)


def thresholds(y, probs, alpha=0.05):
    if not 0 < alpha < 0.5:
        raise ValueError("Expected a low error rate")
    human = np.sort(np.asarray(probs)[np.asarray(y) == 0])
    model = np.sort(np.asarray(probs)[np.asarray(y) == 1])
    return {
        "high": float(human[-1 - math.floor(alpha * len(human))]),
        "low": float(model[math.floor(alpha * len(model))]),
    }


def calibration_bins(y, probs, count=10):
    y = np.asarray(y, float)
    p = np.asarray(probs, float)
    ids = np.minimum((p * count).astype(int), count - 1)
    result = []
    for i in range(count):
        active = ids == i
        if active.any():
            result.append(
                dict(bin=i, n=int(active.sum()), pred=float(p[active].mean()), rate=float(y[active].mean()))
            )
    return result


def performance(y, probs, cal):
    y = np.asarray(y, int)
    p = np.asarray(probs, float)
    if len(y) != len(p) or not len(y) or not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
        raise ValueError("Invalid predictions")
    h, m = y == 0, y == 1
    bins = calibration_bins(y, p)
    decision = p > cal["high"]

    def fraction(mask, which):
        return float(mask[which].mean()) if which.any() else None

    data = dict(
        n=len(y),
        real=int(h.sum()),
        synthetic=int(m.sum()),
        auc=roc(y, p),
        brier=float(np.mean((y - p) ** 2)),
        ece=float(sum(r["n"] * abs(r["pred"] - r["rate"]) for r in bins) / len(y)),
        fpr=fraction(decision, h),
        tpr=fraction(decision, m),
        fpr50=fraction(p > 0.5, h),
        tpr50=fraction(p > 0.5, m),
        mean_human=float(p[h].mean()) if h.any() else None,
        mean_model=float(p[m].mean()) if m.any() else None,
    )
    return data


def weights(g, draws, seed):
    """Ordinary nonparametric cluster bootstrap. One draw resamples g whole groups."""
    if g < 1 or draws < 1:
        raise ValueError("Need observations and draws")
    generator = rand("bootstrap", seed)
    batch = max(1, min(draws, 500_000 // g))
    for start in range(0, draws, batch):
        size = min(batch, draws - start)
        ix = generator.integers(g, size=(size, g))
        ix += np.arange(size)[:, None] * g
        yield np.bincount(ix.ravel(), minlength=size * g).reshape(size, g)


def interval(data):
    good = np.asarray(data)[np.isfinite(data)]
    if len(good) < 2:
        return None
    return [float(v) for v in np.quantile(good, [0.025, 0.975])]


def grouped_metrics(y, probs, groups, cal, draws=1000):
    """Weighted Mann–Whitney statistic with half-credit for ties. Keep both sides of a case."""
    y = np.asarray(y, np.int8)
    p = np.asarray(probs, float)
    order = np.argsort(p, kind="stable")
    labels, who = np.unique(groups, return_inverse=True)
    g = len(labels)
    result = performance(y, p, cal)
    result["groups"] = g
    if g < 2 or not draws:
        return result, {}
    starts = np.r_[0, np.flatnonzero(np.diff(p[order])) + 1]
    flags = y[order]
    by_group = np.column_stack(
        [
            np.bincount(who, weights=v, minlength=g)
            for v in (1 - y, y, (p > cal["high"]) * (1 - y), (p > cal["high"]) * y, (p - y) ** 2)
        ]
    )
    series = {k: [] for k in ("fpr", "tpr", "auc", "brier")}
    for resampled in weights(g, draws, uid(labels.tolist())):
        negatives, positives, fp, tp, sq = (resampled @ by_group).T
        with np.errstate(invalid="ignore", divide="ignore"):
            series["fpr"].append(fp / negatives)
            series["tpr"].append(tp / positives)
            series["brier"].append(sq / (negatives + positives))
            w = resampled[:, who[order]]
            pos = np.add.reduceat(w * flags, starts, axis=1)
            neg = np.add.reduceat(w * (1 - flags), starts, axis=1)
            below = np.cumsum(neg, axis=1) - 0.5 * neg
            series["auc"].append((below * pos).sum(axis=1) / (negatives * positives))
    raw = {k: np.concatenate(v) for k, v in series.items()}
    result["interval"] = {k: interval(v) for k, v in raw.items()}
    return result, raw


def adjust_bh(records):
    """Update q-values in place; tests without a p-value are explicitly excluded."""
    selected = sorted((r for r in records if r.get("p") is not None), key=lambda r: r["p"])
    prev = 1.0
    for rank in range(len(selected), 0, -1):
        r = selected[rank - 1]
        prev = min(prev, r["p"] * len(selected) / rank)
        r["q"] = prev


def sign_pvalue(group_sums, key, draws=19999):
    """Two-sided group-level random sign test under a sign-symmetric null."""
    x = np.asarray(group_sums, float)
    x = x[np.abs(x) > 1e-12]
    n = len(x)
    if n == 0:
        return 1.0
    observed = abs(x.sum())
    tolerance = 1e-11 * max(1, observed)
    if n <= 16:
        idx = np.arange(2**n)[:, None]
        signs = 2 * ((idx >> np.arange(n)) & 1) - 1
        return float(np.mean(np.abs(signs @ x) >= observed - tolerance))
    generator = rand("sign", key)
    extreme = 0
    size = min(2048, max(10, 2_000_000 // n))
    for start in range(0, draws, size):
        signs = generator.integers(0, 2, size=(min(size, draws - start), n), dtype=np.int8) * 2 - 1
        extreme += int((np.abs(signs @ x) >= observed - tolerance).sum())
    return (extreme + 1) / (draws + 1)


def paired(groups, human, model, key, draws=2000, tests=True):
    human, model = np.asarray(human, float), np.asarray(model, float)
    labels, index = np.unique(groups, return_inverse=True)
    g = len(labels)
    totals = np.bincount(index, weights=model - human)
    counts = np.bincount(index)
    estimate = dict(
        n=len(model),
        groups=g,
        human=float(human.mean()),
        ai=float(model.mean()),
        diff=float((model - human).mean()),
        group_mean=float((totals / counts).mean()),
        ai_higher=float((model > human).mean()),
        same=float((model == human).mean()),
    )
    if g >= 2 and draws:
        dist = np.concatenate([(w @ totals) / (w @ counts) for w in weights(g, draws, key)])
        estimate["interval"] = interval(dist)
    if tests and g >= 2:
        estimate["p"] = sign_pvalue(totals, key)
    return estimate
