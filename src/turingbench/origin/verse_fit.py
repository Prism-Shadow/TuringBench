"""A small additive probe for Chinese quatrain continuations, separate from every language adapter."""

from __future__ import annotations

import argparse
import math
from collections import Counter, defaultdict

import numpy as np

from . import verse_archive as a
from . import verse_features as f
from . import verse_study as s
from .catalog import save_json, sha256
from .challenge_files import MODELS
from .metrics import calibrate, interval, rand, roc

PENALTIES = (0.001, 0.01, 0.1, 1.0, 10.0)
DRAWS = 2000


def complete(rows, split, systems):
    return [r for r in rows if r["split"] == split and all(s.poem(r, m)["strict"] for m in systems)]


def record(r, m):
    return [r["lines"][0], *s.poem(r, m)["lines"]]


def books(rows, systems):
    yield from ([record(r, m) for m in ("historical", *systems)] for r in rows)


def describe(rows):
    return dict(pairs=len(rows), groups=len({r["group"] for r in rows}))


def matrix(rows, systems, lookup):
    parts = []
    folds = []
    for fold in range(5):
        fitted = [r for r in rows if f.fold(r["group"]) != fold]
        excluded = [r for r in rows if f.fold(r["group"]) == fold]
        if not excluded or not fitted:
            raise ValueError("Missing cross-fit fold")
        lex = f.lexicon(books(fitted, systems))
        parts.extend([[f.inputs(q, lex, lookup) for q in variants] for variants in books(excluded, systems)])
        folds.append(describe(excluded))
    if sum(x["groups"] for x in folds) != describe(rows)["groups"]:
        raise ValueError("An author appears in multiple folds")
    return np.asarray(parts), folds


def balance(x):
    n, k, d = x.shape
    if k < 2:
        raise ValueError("Need both sources")
    w = np.tile([1.0] + [1 / (k - 1)] * (k - 1), n)
    y = np.tile([0] + [1] * (k - 1), n)
    return x.reshape((-1, d)), y, w


def logistic(train, c):
    """Deterministic Newton steps on a strongly regularized, low-dimensional convex problem."""
    from scipy.special import expit

    x, y, w = balance(train)
    center = np.average(x, weights=w, axis=0)
    sd = np.sqrt(np.average((x - center) ** 2, weights=w, axis=0))
    sd[sd < 1e-10] = 1.0
    z = np.column_stack((np.ones(len(y)), (x - center) / sd))
    cost = np.r_[0.0, np.full(z.shape[1] - 1, 1.0 / c)]
    theta = np.zeros(len(cost))

    def objective(t):
        scores = z @ t
        return np.logaddexp(0.0, (1 - 2 * y) * scores) @ w + 0.5 * cost @ (t * t)

    for _ in range(80):
        p = expit(z @ theta)
        g = z.T @ ((p - y) * w) + cost * theta
        if np.max(abs(g)) < 1e-9:
            break
        H = z.T @ ((w * p * (1 - p))[:, None] * z) + np.diag(cost)
        step = np.linalg.solve(H, g)
        if np.max(abs(step)) < 1e-11:
            break
        val = objective(theta)
        rate = 1.0
        while objective(theta - rate * step) > val + 1e-10:
            rate *= 0.5
            if rate < 1e-9:
                raise ValueError("Unstable regularized verse fit")
        theta -= step * rate
    else:
        raise ValueError("Verse model did not converge")
    return dict(center=center.tolist(), weight=(theta[1:] / sd).tolist(), offset=float(theta[0]))


def scores(x, fit):
    return (x - np.asarray(fit["center"])) @ np.asarray(fit["weight"]) + fit["offset"]


def for_one(raw, index):
    y = np.repeat([0, 1], len(raw))
    z = np.r_[raw[:, 0], raw[:, index]]
    return y, z


def train(rows, systems, lookup):
    train, dev, cal = [complete(rows, k, systems) for k in ("train", "dev", "cal")]
    lex = f.lexicon(books(train, systems))
    X, folds = matrix(train, systems, lookup)

    def mat(subset):
        return np.asarray(
            [[f.inputs(q, lex, lookup) for q in variants] for variants in books(subset, systems)]
        )

    D = mat(dev)
    attempts = []
    for c in PENALTIES:
        fit = logistic(X, c)
        raw = scores(D, fit)
        dev_loss = {}
        dev_auc = {}
        for i, m in enumerate(systems, 1):
            y, z = for_one(raw, i)
            dev_loss[m] = float(np.mean(np.logaddexp(0.0, (1 - 2 * y) * z)))
            dev_auc[m] = roc(y, z)
        attempts.append(dict(C=c, loss=dev_loss, auc=dev_auc, worst=max(dev_loss.values())))
    best = min(attempts, key=lambda t: (t["worst"], t["C"]))
    fit = logistic(X, best["C"])
    # Use the exact individual scoring formula for calibration rank ties.
    raw = np.asarray(
        [
            [
                math.fsum(
                    [
                        fit["offset"],
                        *((u - v) * w for u, v, w in zip(values, fit["center"], fit["weight"], strict=True)),
                    ]
                )
                for values in entity
            ]
            for entity in mat(cal)
        ]
    )
    data = [for_one(raw, i) for i in range(1, len(systems) + 1)]
    parameters = calibrate(np.concatenate([y for y, _ in data]), np.concatenate([z for _, z in data]))
    bounds = defaultdict(list)
    for row, values in zip(cal, raw, strict=True):
        bounds[row["group"]].append(values)
    ref = dict(
        human=sorted(float(max(v[0] for v in group)) for group in bounds.values()),
        model=sorted(float(min(min(v[1:]) for v in group)) for group in bounds.values()),
        usable=len(bounds) >= 30 and min(best["auc"].values()) >= 0.6 and parameters["slope"] > 0,
    )
    return dict(
        systems=list(systems),
        train=describe(train),
        dev=describe(dev),
        cal=describe(cal),
        folds=folds,
        selection=attempts,
        C=best["C"],
        lexicon=lex,
        fit=fit,
        calibration=parameters,
        tails=ref,
    )


def evaluate(h, m, groups, bootstrap):
    n = len(h)
    if n == 0:
        return None
    if not n == len(m) == len(groups):
        raise ValueError("Unpaired scores")
    x, y = [np.array([r["probability"] for r in side]) for side in (h, m)]
    correct = (x < y) + 0.5 * (x == y)
    by = np.column_stack(
        (
            correct,
            (x * x + (1 - y) ** 2) * 0.5,
            [r["direction"] == "model" for r in h],
            [r["direction"] == "model" for r in m],
            [r["direction"] == "human" for r in m],
            [r["direction"] == "human" for r in h],
        )
    )
    labels = ("paired", "brier", "fpr", "tpr", "reverse", "human")
    a = (x[:, None] < y[None, :]) + 0.5 * (x[:, None] == y[None, :])
    ids = sorted(set(groups))
    index = {k: i for i, k in enumerate(ids)}
    q = np.array([index[g] for g in groups])
    pairs = np.zeros((len(ids), len(ids)))
    np.add.at(pairs, (q[:, None], q[None, :]), a)
    weights = np.column_stack([bootstrap[k] for k in ids])
    den = weights @ np.bincount(q)
    area = (weights @ pairs * weights).sum(1) / den**2
    table = weights[:, q] @ by / den[:, None]
    return dict(
        n=n,
        groups=len(ids),
        auc=float(a.mean()),
        ties=int(np.sum(x == y)),
        **dict(zip(labels, by.mean(0).tolist(), strict=True)),
        interval=dict(auc=interval(area), **{k: interval(z) for k, z in zip(labels, table.T, strict=True)}),
        predictions={
            k: dict(Counter(r["direction"] for r in side)) for k, side in [("historical", h), ("model", m)]
        },
    )


def score(rows, systems, recipe, lookup, bootstrap):
    out = {}
    for r in rows:
        candidates = {}
        for m in ("historical", *systems):
            text = record(r, m)
            prediction = f.predict(recipe, text, lookup)
            candidates[m] = {k: prediction[k] for k in ("probability", "direction", "raw")}
            if m != "historical" and text == r["lines"] and candidates["historical"] != candidates[m]:
                raise ValueError("An identical input received a different outcome")
        out[r["case"]] = candidates

    def summary(subset, m):
        return evaluate(
            [out[r["case"]]["historical"] for r in subset],
            [out[r["case"]][m] for r in subset],
            [r["group"] for r in subset],
            bootstrap,
        )

    return out, {
        m: dict(
            all=summary(rows, m),
            unquoted=summary([r for r in rows if record(r, m) != r["lines"]], m),
        )
        for m in systems
    }


def main():
    from threadpoolctl import threadpool_limits

    rows, lookup, _ = s.source()
    s.answers(rows)
    with threadpool_limits(1):
        test = complete(rows, "test", MODELS)
        systems = (*MODELS, *(m + "/hint" for m in MODELS))
        named = complete([r for r in rows if r["target"]], "test", systems)
        groups = sorted({r["group"] for r in test})
        if len(groups) < 2:
            raise ValueError("Insufficient held-out author blocks")
        boot = dict(zip(groups, rand("verse", "test").exponential(size=(len(groups), DRAWS)), strict=True))
        recipe = train(rows, MODELS, lookup)
        predictions, summary = score(test, MODELS, recipe, lookup, boot)
        extras, comparison = score(named, systems, recipe, lookup, boot)
        for key, answers in extras.items():
            for m, x in answers.items():
                if "/" not in m and x != predictions[key][m]:
                    raise ValueError("Mismatched test intersection")
                predictions[key][m] = x
        alt = {}
        transferred = {}
        for excluded in MODELS:
            others = tuple(m for m in MODELS if m != excluded)
            variant = train(rows, others, lookup)
            _, view = score(test, [excluded], variant, lookup, boot)
            transferred[excluded] = view[excluded]
            alt[excluded] = {k: v for k, v in variant.items() if k != "lexicon"}
        save_json(
            s.OUT / "reader.json",
            dict(
                history=sha256(a.HISTORY),
                table=sha256(a.TABLE),
                answers=sha256(a.ANSWERS),
                columns=list(f.LABELS),
                deploy=recipe,
                excluding=alt,
            ),
        )
        save_json(
            s.OUT / "test.json",
            dict(
                draws=DRAWS,
                test=describe(test),
                named=describe(named),
                standard=summary,
                transfer=transferred,
                by_hint=comparison,
                predictions=predictions,
            ),
        )
    print("Verse test", len(test), "hint", len(named), flush=True)
    for m, v in summary.items():
        print(m, v["all"]["auc"], transferred[m]["all"]["auc"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--text", help="Read one Chinese 4x7 poem against the released training comparison")
    args = p.parse_args()
    if args.text is not None:
        f.fit_reader(args.text)
    else:
        main()
