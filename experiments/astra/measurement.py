"""Balanced scores and confidence intervals clustered by known author or document."""

import math
from collections import Counter

import numpy as np
from core import SEED, require
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


def weights_for(rows):
    counts = Counter((r["source_id"], r["y"]) for r in rows)
    require(len(counts) == 2 * len({r["source_id"] for r in rows}), "Unbalanced source")
    return np.array([1 / counts[r["source_id"], r["y"]] for r in rows], float)


def calibrate(rows, field="margin"):
    require(rows and all(x["split"] == "cal" for x in rows), "Use calibration data only")
    x = np.array([r[field] for r in rows])
    y = np.array([r["y"] for r in rows])
    w = weights_for(rows)

    def loss(p):
        z = x * p[0] + p[1]
        return np.average(np.logaddexp(0, z) - y * z, weights=w) + 0.0008 * ((p[0] - 1.0) ** 2 + p[1] ** 2)

    res = minimize(loss, [1.0, 0.0], bounds=[(0.001, 6.0), (-12.0, 12.0)], method="L-BFGS-B")
    require(res.success, "calibration failed")
    a, b = map(float, res.x)
    return dict(
        slope=a,
        intercept=b,
        penalty=0.0008,
        field=field,
        records=len(rows),
        sources=len({r["source_id"] for r in rows}),
        evaluation_prior=0.5,
        objective="equal-weighted source, class-balanced log loss with weak identity shrinkage",
        split="cal",
    )


def probability(value, cal):
    return float(expit(cal["slope"] * value + cal["intercept"]))


def balanced_auc(y, values, w):
    order = np.argsort(values, kind="stable")
    v = values[order]
    labels = y[order]
    weights = w[order]
    starts = np.r_[0, np.flatnonzero(v[1:] != v[:-1]) + 1]
    neg = np.add.reduceat(weights * (1 - labels), starts)
    pos = np.add.reduceat(weights * labels, starts)
    return float((pos * (np.cumsum(neg) - 0.5 * neg)).sum() / (neg.sum() * pos.sum()))


def boot(rows, fields, nboot=1500):
    """Cluster bootstrap. Reuse a single set of group draws across all methods."""
    groups = sorted({r["group"] for r in rows})
    table = {g: i for i, g in enumerate(groups)}
    pos = np.array([table[r["group"]] for r in rows])
    rng = np.random.default_rng(SEED)
    n = len(groups)
    draws = rng.multinomial(n, np.full(n, 1 / n), size=nboot)
    w = weights_for(rows)
    y = np.array([r["y"] for r in rows])
    by_draw = draws[:, pos] * w[None, :]
    out = {}

    def interval(nums):
        return [round(float(x), 5) for x in np.quantile(nums, [0.025, 0.975])]

    samples = {}
    for name in fields:
        v = np.asarray([r[name] for r in rows], float)
        order = np.argsort(v, kind="stable")
        starts = np.r_[0, np.flatnonzero(np.diff(v[order])) + 1]
        truth = y[order]
        W = by_draw[:, order]
        neg = np.add.reduceat(W * (1 - truth), starts, axis=1)
        positive = np.add.reduceat(W * truth, starts, axis=1)
        auc = (positive * (np.cumsum(neg, axis=1) - 0.5 * neg)).sum(1) / (neg.sum(1) * positive.sum(1))
        acc = (by_draw * ((v >= 0.5) == y)).sum(1) / by_draw.sum(1)
        samples[name] = auc
        out[name] = dict(auc_95=interval(auc), balanced_accuracy_95=interval(acc))
    if "p_ai" in samples:
        out["auc_difference_95"] = {
            key: interval(samples["p_ai"] - vals) for key, vals in samples.items() if key != "p_ai"
        }
    return out


def score(rows, field):
    ws = weights_for(rows)
    y = np.array([r["y"] for r in rows])
    pred = np.asarray([r[field] for r in rows])
    require(np.isfinite(pred).all() and pred.min() >= 0 and pred.max() <= 1, "invalid probabilities")

    def avg(x):
        return float(np.average(x, weights=ws))

    est = pred >= 0.5
    auc = balanced_auc(y, pred, ws)
    require(abs(auc - roc_auc_score(y, pred, sample_weight=ws)) < 1e-8, "AUC cross-check failed")
    fp = float(np.average(est[y == 0], weights=ws[y == 0]))
    tp = float(np.average(est[y == 1], weights=ws[y == 1]))
    brier = avg((pred - y) ** 2)
    p = np.clip(pred, 1e-7, 1 - 1e-7)
    ce = avg(-y * np.log(p) - (1 - y) * np.log(1 - p))
    ece = 0.0
    for b in range(10):
        use = np.minimum(np.floor(pred * 10), 9) == b
        if use.any():
            ece += float(abs(np.sum(ws[use] * (pred[use] - y[use]))) / ws.sum())
    return {
        k: round(float(v), 6)
        for k, v in dict(
            auc=auc,
            balanced_accuracy=avg(est == y),
            tpr=tp,
            fpr=fp,
            brier=brier,
            ece10=ece,
            log_loss=ce,
            high_confidence_fpr=np.average(pred[y == 0] >= 0.9, weights=ws[y == 0]),
        ).items()
    }


def length_fit(rows):
    require(all(r["split"] == "train" for r in rows), "future length observations")
    params = {}
    for lang in ("zh", "en"):
        sub = [r for r in rows if r["lang"] == lang]
        x = np.log([r["units"] for r in sub])[:, None]
        y = [r["y"] for r in sub]
        c = LogisticRegression(C=1.0).fit(x, y, sample_weight=weights_for(sub))
        params[lang] = dict(slope=float(c.coef_[0, 0]), intercept=float(c.intercept_[0]))
    return params


def length_predict(params, r):
    return probability(math.log(r["units"]), params[r["lang"]])


def summary(rows, method_names, nboot=1500):
    d = dict(
        documents=len(rows),
        sources=len({r["source_id"] for r in rows}),
        groups=len({r["group"] for r in rows}),
        generated=sum(r["y"] for r in rows),
        methods={key: score(rows, key) for key in method_names},
    )
    if nboot and d["groups"] >= 5:
        d["intervals"] = boot(rows, method_names, nboot)
    return d


def slices(predictions, pairs, view, methods, nboot=1500):
    byid = {r["id"]: r for r in predictions}
    require(all(r["split"] == "test" for r in predictions), "test scores only")
    parts = {"all": summary(predictions, methods, nboot)}
    for key in ("track", "domain", "lang"):
        for value in sorted({r[key] for r in pairs}):
            ps = [r for r in pairs if r[key] == value]
            if view == "full":
                ids = {p[k] for p in ps for k in ("ai_id", "human_id")}
                sub = [byid[x] for x in sorted(ids)]
            else:
                keys = {p["id"] for p in ps}
                sub = [r for r in predictions if r["pair_id"] in keys]
            parts[key + "/" + value] = summary(sub, methods, nboot)
    return parts
