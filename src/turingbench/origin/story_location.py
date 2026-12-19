"""Cross-fit sentence-boundary choices on complete historical ten-sentence story displays."""

from __future__ import annotations

from collections import Counter

import numpy as np
from scipy.special import logsumexp

from . import boundary as archive
from . import boundary_story as story
from . import metrics, passage_inputs, passages
from .catalog import load_json, save_json, sha256
from .common import uid

OUT = archive.OUT / "location.json"
PREDICTIONS = archive.OUT / "positions.json"
VERSION = "story-choice-v1"
ARMS = {"all": (None, None), "to_xl": ("gpt2", "gpt2-xl"), "to_small": ("gpt2-xl", "gpt2")}
MODELS = {"position": (), "length": ("length",), "scores": ("margin",), "joint": ("length", "margin")}
DRAWS = 2000
FOLDS = 5


def fold(group):
    return int(uid(VERSION, group), 16) % FOLDS


def observations():
    sources = {r["case"]: r for r in passage_inputs.recorded(story.TAG)}
    base = load_json(story.OUT)
    if base["source"] != sha256(archive.INDEX) or base["scores"] != sha256(
        passage_inputs.CACHE / (story.TAG + ".json")
    ):
        raise ValueError("Changed story checkpoint")
    rows = []
    dropped = Counter()
    for r in archive.checked():
        if r["genre"] != "Short Stories":
            continue
        parts = sources.pop(r["case"])
        detail, point = story.facts(r, parts)
        if "max_jump" not in detail:
            dropped[r["model"]] += 1
            continue
        if (point is None) != (r["last"] == 9):
            raise ValueError("Incorrect continuation label")
        snippets = [parts["views"]["sentence"][str(i)] for i in range(10)]
        probabilities = np.zeros(10)
        for _, j, _, n in r["answers"]:
            probabilities[j] += n
        rows.append(
            dict(
                case=r["case"],
                group=r["group"],
                fold=fold(r["group"]),
                model=r["model"],
                last=r["last"],
                units=[s["units"] for s in snippets],
                margins=[passages.score(s["parts"])[0] for s in snippets],
                readers=(probabilities / probabilities.sum()).tolist(),
                votes=int(probabilities.sum()),
            )
        )
    if (
        sources
        or len(rows) + sum(dropped.values()) != base["n"]
        or len(rows) != len({r["case"] for r in rows})
    ):
        raise ValueError("Changed story set")
    return rows, dropped


def signal(x):
    """Columns are the one-step jump, the standardized two-block contrast and suffix mean."""
    x = np.asarray(x, float)
    if x.ndim != 2 or x.shape[1] != 10 or not np.isfinite(x).all():
        raise ValueError("Provide ten finite readings per story")
    t = np.arange(1, 10)
    prefix = np.cumsum(x, axis=1)
    start = prefix[:, :-1]
    after = (prefix[:, [-1]] - start) / (10 - t)
    shift = (after - start / t) * np.sqrt(t * (10 - t) / 10)
    return np.stack((np.diff(x, axis=1), shift, after), axis=2)


def probabilities(x, theta):
    y = x @ theta
    return y - logsumexp(y, axis=1, keepdims=True)


def objective(x, labels, theta):
    """Negative log likelihood with a fixed unit quadratic penalty on every coefficient."""
    z = probabilities(x, theta)
    p = np.exp(z)
    selected = x[np.arange(len(z)), labels]
    avg = np.einsum("nb,nbj->nj", p, x)
    centered = x - avg[:, None, :]
    loss = float(-z[np.arange(len(z)), labels].sum() + 0.5 * theta @ theta)
    gradient = theta + (avg - selected).sum(axis=0)
    matrix = centered.reshape(-1, len(theta))
    hessian = matrix.T @ (matrix * p.reshape(-1, 1)) + np.eye(len(theta))
    return loss, gradient, hessian


def fit(x, labels):
    """Newton iterations with guarded steps. No hyperparameter or epoch selection."""
    theta = np.zeros(x.shape[-1])
    for _ in range(50):
        f, g, h = objective(x, labels, theta)
        if np.max(np.abs(g)) < 1e-7:
            return theta
        step = np.linalg.solve(h, g)
        for index in range(20):
            trial = theta - step * 2.0 ** (-index)
            z = probabilities(x, trial)
            v = float(-z[np.arange(len(z)), labels].sum() + 0.5 * trial @ trial)
            if v <= f + 1e-10:
                theta = trial
                break
        else:
            raise ArithmeticError("Position fit failed to decrease loss")
    raise ArithmeticError("Position fit did not converge")


def design(features, keys, training):
    n = len(training)
    columns = [np.broadcast_to(np.eye(10), (n, 10, 10))]
    for key in keys:
        x = features[key]
        train = x[training]
        avg, sd = train.mean(axis=(0, 1)), train.std(axis=(0, 1))
        z = (x - avg) / np.where(sd > 1e-12, sd, 1)
        columns.append(np.pad(z, ((0, 0), (0, 1), (0, 0))))
    return np.concatenate(columns, axis=2)


def partitions(rows, arm):
    source, target = ARMS[arm]
    keep = np.array([not target or r["model"] in ("human", target) for r in rows])
    can_fit = np.array([not source or r["model"] in ("human", source) for r in rows])
    assignment = np.array([fold(r["group"]) for r in rows])
    for number in range(FOLDS):
        train = (assignment != number) & can_fit
        test = (assignment == number) & keep
        if not train.any() or not test.any():
            raise ValueError("Empty fold")
        yield train, test


def cross_fit(rows, features, arm):
    y = np.array([r["last"] for r in rows])
    predictions = {m: np.full((len(rows), 10), np.nan) for m in MODELS}
    count = np.zeros(len(rows), int)
    sizes = []
    for train, test in partitions(rows, arm):
        sizes.append(dict(fit=int(train.sum()), evaluate=int(test.sum())))
        for name, keys in MODELS.items():
            x = design(features, keys, train)
            theta = fit(x[train], y[train])
            predictions[name][test] = probabilities(x[test], theta)
        count[test] += 1
    if count.max() != 1 or any(not np.isfinite(a[count == 1]).all() for a in predictions.values()):
        raise ValueError("Incomplete or repeated prediction")
    return count == 1, predictions, sizes


def shares(x):
    best = np.isclose(x, x.max(axis=1, keepdims=True), atol=1e-12, rtol=0)
    return best / best.sum(axis=1, keepdims=True)


def weighted_auc(had_change, score, weights):
    """Half-credit for ties, including probability ties shared by every reader of a fold."""
    s = np.round(score, 12)
    low = np.argsort(s[~had_change])
    h = s[~had_change][low]
    m = s[had_change]
    a = np.searchsorted(h, m, "left")
    b = np.searchsorted(h, m, "right")
    cum = np.column_stack((np.zeros(len(weights)), np.cumsum(weights[:, ~had_change][:, low], axis=1)))
    mass = weights[:, had_change]
    rate = 0.5 * ((cum[:, a] + cum[:, b]) * mass).sum(axis=1) / (mass.sum(axis=1) * cum[:, -1])
    if not np.isclose(rate[0], metrics.roc(had_change, s)):
        raise ValueError("Inconsistent AUC")
    return rate


def within_folds(truth, score, weights, folds):
    """Omit between-fold pairs. Different training prevalences alone can skew pooled AUC."""
    num = np.zeros(weights.shape[0])
    den = np.zeros_like(num)
    for k in np.unique(folds):
        take = folds == k
        w = weights[:, take]
        labels = truth[take]
        if not labels.any() or labels.all():
            continue
        pairs = w[:, labels].sum(axis=1) * w[:, ~labels].sum(axis=1)
        num += pairs * weighted_auc(labels, score[take], w)
        den += pairs
    if np.min(den) <= 0:
        raise ValueError("No within-fold comparisons")
    return num / den


def summarize(v):
    if not np.isfinite(v).all():
        raise ValueError("Undefined resample")
    return dict(estimate=float(v[0]), interval=metrics.interval(v[1:]))


def statistics(rows, features, arm):
    include, pred, sizes = cross_fit(rows, features, arm)
    valid = [r for r, yes in zip(rows, include, strict=True) if yes]
    n = len(valid)
    truth = np.array([r["last"] for r in valid])
    mixed = truth < 9
    labels, ix = np.unique([r["group"] for r in valid], return_inverse=True)
    if not mixed.any() or mixed.all():
        raise ValueError("Need pure and mixed examples")
    weights = np.ones((DRAWS + 1, n))
    weights[1:] = metrics.rand(VERSION, arm).standard_exponential((DRAWS, len(labels)))[:, ix]

    def average(x, mask=None):
        q = weights if mask is None else weights * mask
        return (q @ x) / q.sum(axis=1)

    rows_index = np.arange(n)

    def hit(choices):
        return choices[rows_index, truth]

    def forced(y):
        return average(hit(np.pad(shares(y), ((0, 0), (0, 1)))), mixed)

    def choice_stats(q):
        correct = hit(q)
        return dict(
            exact=average(correct),
            mixed=average(correct, mixed),
            pure=average(correct, ~mixed),
            early=average((q * (np.arange(10) < truth[:, None])).sum(axis=1), mixed),
            late=average((q * ((np.arange(10) > truth[:, None]) & (np.arange(10) < 9))).sum(axis=1), mixed),
            silent=average(q[:, 9], mixed),
        )

    def validate(data):
        if not np.allclose(sum(data[k] for k in ("mixed", "early", "late", "silent")), 1):
            raise ValueError("Inconsistent mixed-choice counts")
        return {k: summarize(v) for k, v in data.items()}

    membership = np.eye(10)[truth]
    freq = weights @ membership
    if np.min(freq) <= 0:
        raise ValueError("Missing outcome class")

    def balanced(v, classes=10):
        weighted = weights @ (membership * v[:, None])
        return (weighted / freq)[:, :classes].mean(axis=1)

    folds = np.array([r["fold"] for r in valid])
    estimates = {}
    simulated = {}
    for name, p in pred.items():
        x = p[include]
        q = np.exp(x)
        ai = q[:, :9].sum(axis=1)
        data = choice_stats(shares(x))
        data.update(
            loss=average(-hit(x)),
            forced=forced(x[:, :9]),
            brier=average((mixed - ai) ** 2),
            auc=weighted_auc(mixed, ai, weights),
        )
        relative = x - pred["position"][include]
        uniform = relative - logsumexp(relative, axis=1, keepdims=True)
        data.update(
            within_auc=within_folds(mixed, ai, weights, folds),
            balanced_loss=balanced(-hit(uniform)),
            balanced_exact=balanced(hit(shares(relative))),
            balanced_forced=balanced(hit(np.pad(shares(relative[:, :9]), ((0, 0), (0, 1)))), 9),
        )
        estimates[name] = validate(data)
        simulated[name] = data
    raw = features["margin"][include]
    adjacent = forced(raw[:, :, 0])
    sustained = forced(raw[:, :, 1])
    contrasts = {}
    for b, a in (("joint", "length"), ("length", "position"), ("scores", "position")):
        contrasts[b + "_minus_" + a] = {
            key: summarize(v - simulated[a][key]) for key, v in simulated[b].items()
        }
    reference = np.asarray([r["readers"] for r in valid])
    details = [
        dict(
            case=r["case"],
            group=r["group"],
            fold=r["fold"],
            model=r["model"],
            last=r["last"],
            probabilities={name: np.exp(v[i]).round(10).tolist() for name, v in pred.items()},
        )
        for i, r in enumerate(rows)
        if include[i]
    ]
    return dict(
        n=n,
        groups=len(labels),
        mixed=int(mixed.sum()),
        human=int((~mixed).sum()),
        folds=sizes,
        estimates=estimates,
        changes=contrasts,
        raw=dict(
            adjacent=summarize(adjacent),
            sustained=summarize(sustained),
            difference=summarize(sustained - adjacent),
        ),
        reader=validate(choice_stats(reference)),
        votes=sum(r["votes"] for r in valid),
    ), details


def main():
    rows, dropped = observations()
    features = dict(
        length=signal(np.log1p(np.asarray([r["units"] for r in rows]))),
        margin=signal([r["margins"] for r in rows]),
    )
    results = {}
    predictions = {}
    for name in ARMS:
        results[name], predictions[name] = statistics(rows, features, name)
        print(name, results[name]["n"], results[name]["changes"]["joint_minus_length"]["loss"], flush=True)
    original = load_json(story.OUT)["matched_null"]
    if not np.isclose(results["all"]["raw"]["adjacent"]["estimate"], original["hit"]["estimate"]):
        raise ValueError("Different adjacent baseline")
    provenance = dict(version=VERSION, observations=sha256(story.OUT))
    save_json(PREDICTIONS, dict(**provenance, arms=predictions))
    save_json(OUT, dict(**provenance, draws=DRAWS, dropped=dropped, arms=results))


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits

    with threadpool_limits(1):
        main()
