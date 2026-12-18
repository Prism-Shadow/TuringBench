"""Paired domain-macro contrasts on common prompts, including all abstentions."""

from __future__ import annotations

from collections import Counter

import numpy as np

from .catalog import RESULTS, load_json, save_json
from .challenge_files import MODELS
from .common import SEED
from .writing import TEXT_DOMAINS

ROOT = RESULTS / "text-transfer"
OUTPUT = ROOT / "paired-shifts.json"
METRICS = ("auc", "brier", "coverage", "issued_fpr", "issued_tpr", "model_as_human")
METHODS = ("review", "direct", "lora")
SOURCES = ("ai", *MODELS)
VIEWS = ("native", "matched", "equal")
DRAWS = 4000
BATCH = 128


def cdf_indices(h, m):
    """Pre-compute the two sides of each tie in the empirical CDF of historical scores."""
    order = np.argsort(h, kind="stable")
    left = np.searchsorted(h[order], m, side="left")
    right = np.searchsorted(h[order], m, side="right")
    return order, left, right


def estimates(human, model, weights):
    """Column j of weights always refers to both members of pair j."""
    h = np.asarray([v[0] for v in human], float)
    m = np.asarray([v[0] for v in model], float)
    decisions = np.asarray([[v[2] for v in items] for items in (human, model)])
    if (
        len(h) != len(m)
        or weights.ndim != 2
        or len(h) != weights.shape[1]
        or np.any(weights < 0)
        or not np.isin(decisions, ("human", "model", "uncertain")).all()
        or not np.isfinite(h + m).all()
        or min(h.min(), m.min()) < 0
        or max(h.max(), m.max()) > 1
    ):
        raise ValueError("Inconsistent paired predictions")
    order, left, right = cdf_indices(h, m)
    rates = np.column_stack(
        (
            (h**2 + (1 - m) ** 2) / 2,
            (decisions != "uncertain").mean(axis=0),
            decisions[0] == "model",
            decisions[1] == "model",
            decisions[1] == "human",
        )
    )
    answer = np.empty((len(weights), len(METRICS)), float)
    for i in range(0, len(weights), BATCH):
        w = weights[i : i + BATCH].astype(float)
        n = w.sum(axis=1)
        if (n <= 0).any():
            raise ValueError("No prompts in a resampled domain")
        prefix = np.zeros((len(w), len(h) + 1))
        np.cumsum(w[:, order], axis=1, out=prefix[:, 1:])
        rank = (prefix[:, left] + prefix[:, right]) * 0.5
        answer[i : i + BATCH, 0] = np.einsum("ij,ij->i", w, rank) / (n * n)
        answer[i : i + BATCH, 1:] = (w @ rates) / n[:, None]
    return answer


def interval(values):
    return [float(v) for v in np.quantile(values, [0.025, 0.975])]


def summarize(a):
    return {k: dict(estimate=float(a[0, j]), interval=interval(a[1:, j])) for j, k in enumerate(METRICS)}


def contrasts(scores):
    delta = {}
    for engine in METHODS:
        for model in MODELS:
            delta[engine, "generator", model] = (
                scores[engine, "native", model] - scores[engine, "native", "ai"]
            )
        for model in SOURCES:
            delta[engine, "shorter", model] = (
                scores[engine, "equal", model] - scores[engine, "matched", model]
            )
    return delta


def simultaneous(delta):
    tests = {}
    for (engine, change, model), values in delta.items():
        if engine != "review":
            continue
        keys = ["auc", "brier", "issued_tpr"]
        if change == "shorter" and model == "ai":
            keys.append("issued_fpr")
        for key in keys:
            tests[change, model, key] = values[:, METRICS.index(key)]
    if len(tests) != 22:
        raise ValueError("Incomplete contrast family")
    series = np.column_stack(list(tests.values()))
    sd = np.std(series[1:], axis=0, ddof=1)
    valid = sd > 1e-14
    if valid.any():
        largest = np.max(np.abs((series[1:, valid] - series[0, valid]) / sd[valid]), axis=1)
        critical = float(np.quantile(largest, 0.95))
    else:
        critical = None
    intervals = []
    for i, (change, model, key) in enumerate(tests):
        effect = float(series[0, i])
        limits = None
        if valid[i]:
            radius = critical * float(sd[i])
            limits = [effect - radius, effect + radius]
        intervals.append(dict(change=change, model=model, metric=key, estimate=effect, simultaneous=limits))
    return dict(tests=len(tests), valid=int(valid.sum()), critical=critical, comparisons=intervals)


def population(d):
    from .transfer_review import rows

    scores = {}
    full = {"human", *SOURCES}
    for r in rows("held-" + d):
        if r["split"] != "test":
            continue
        if r["case"] in scores or set(r["scores"]["native"]) != full:
            raise ValueError("Native comparisons require unique, complete test cases")
        scores[r["case"]] = (r["group"], r["scores"])
    eligible = [v for _, v in sorted(scores.items()) if set(v[1].get("equal", {})) == full]
    if not eligible:
        raise ValueError("No complete shortened tasks")
    return {"native": [v for _, v in sorted(scores.items())], "equal": eligible, "matched": eligible}


def evaluate(draws=DRAWS):
    samples = {d: population(d) for d in sorted(TEXT_DOMAINS)}
    counts = Counter(group for pop in samples.values() for group in {g for g, _ in pop["native"]})
    idx = {g: i for i, g in enumerate(sorted(counts))}
    w = np.ones((draws + 1, len(idx)), dtype=np.int16)
    rng = np.random.default_rng(SEED + 456201)
    for i in range(1, len(w), BATCH):
        w[i : i + BATCH] = rng.poisson(1, w[i : i + BATCH].shape)
    scores = {(e, k, m): np.zeros((len(w), len(METRICS))) for e in METHODS for k in VIEWS for m in SOURCES}
    sizes = {}
    for d, sample in samples.items():
        known = load_json(ROOT / "assessment" / ("held-" + d + ".json"))["test"]
        lookup = {(r["engine"], r["view"], r["model"]): r for r in known}
        sizes[d] = {}
        for tag in VIEWS:
            group_ids = [idx[g] for g, _ in sample[tag]]
            sizes[d][tag] = dict(pairs=len(group_ids), groups=len(set(group_ids)))
            weights = w[:, group_ids]
            view = "equal" if tag == "equal" else "native"
            for engine in METHODS:
                h = [r[view]["human"][engine] for _, r in sample[tag]]
                for model in SOURCES:
                    m = [r[view][model][engine] for _, r in sample[tag]]
                    values = estimates(h, m, weights)
                    if tag != "matched":
                        earlier = lookup[engine, tag, model]
                        if (
                            earlier["real"] != len(group_ids)
                            or earlier["groups"] != len(set(group_ids))
                            or not np.allclose(values[0], [earlier[k] for k in METRICS], rtol=0, atol=1e-10)
                        ):
                            raise ValueError(f"Disagreement with original scores: {d} {engine} {tag} {model}")
                    scores[engine, tag, model] += values / len(samples)
        print(d, sizes[d]["native"], sizes[d]["equal"], flush=True)
    # Common human scores stay identical across generators, even after matching output length.
    for engine in METHODS:
        for tag in VIEWS:
            k = METRICS.index("issued_fpr")
            if any(
                not np.array_equal(scores[engine, tag, m][:, k], scores[engine, tag, "ai"][:, k])
                for m in MODELS
            ):
                raise ValueError("Human false positives changed with generator")
    differences = contrasts(scores)
    return dict(
        draws=draws,
        domains=sizes,
        groups=len(idx),
        shared=sum(n > 1 for n in counts.values()),
        estimates=[dict(engine=e, view=k, model=m, metrics=summarize(a)) for (e, k, m), a in scores.items()],
        contrasts=[
            dict(engine=e, change=k, model=m, metrics=summarize(a)) for (e, k, m), a in differences.items()
        ],
        family=simultaneous(differences),
    )


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits

    with threadpool_limits(1):
        save_json(OUTPUT, evaluate())
