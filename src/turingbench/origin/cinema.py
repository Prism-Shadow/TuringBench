"""Exact conditional order models with out-of-director and out-of-year evaluation."""

from __future__ import annotations

import itertools
import math

import numpy as np

from .catalog import RESULTS, load_json, save_json, sha256
from .cinema_inputs import BATCHES, LENGTH, ROOT
from .common import read, uid
from .metrics import weights

OUT = RESULTS / "cinema"
VERSION = "cinema-v1"
DRAWS = 2000
EPS = 1e-10
ORDERS = np.asarray(
    [(0, *v, LENGTH - 1) for v in itertools.permutations(range(1, LENGTH - 1))], dtype=np.intp
)
MEASURES = ("abab", "aba", "equal", "triple", "jump", "difference", "match")
CONDITIONS = ("human", "random", "one_sample", "one_best", "two_sample", "two_best")
MODELS = ("one", "two")
DIAGNOSTICS = ("gain", "forward", "tie", "top_size")
COMPARISONS = (
    ("two_best", "human"),
    ("two_sample", "human"),
    ("two_best", "two_sample"),
    ("one_best", "human"),
    ("one_sample", "human"),
    ("random", "human"),
)


def decode(codes):
    if not codes or any(len(x) != LENGTH or not x.isascii() or not x.isdecimal() for x in codes):
        raise ValueError("Invalid cinema sequence")
    return (
        (np.frombuffer("".join(codes).encode(), dtype=np.uint8) - ord("0"))
        .astype(np.int32)
        .reshape(-1, LENGTH)
    )


def load(tag):
    path = ROOT / (tag + ".jsonl.gz")
    info = load_json(ROOT / "inputs.json")["counts"][tag]
    if sha256(path) != info["sha256"]:
        raise ValueError("Changed movie sequences")
    films = list(read(path))
    folds = {f["fold"] for f in films}
    if (
        len(films) != info["films"]
        or len({r["film"] for r in films}) != len(films)
        or len(folds) != info["folds"]
        or sum(len(x["blocks"]) for x in films) != info["blocks"]
    ):
        raise ValueError("Unexpected film counts")
    for row in films:
        x = decode(row["blocks"])
        if tag != "duration" and (x[:, 1:] == x[:, :-1]).any():
            raise ValueError("An uninterrupted run must collapse to one item")
        lo, hi = dict(scale=(0, 8), distance=(1, 7), duration=(0, 4))[tag]
        if x.min() < lo or x.max() > hi or not 0 < row["year"] < 2022:
            raise ValueError("Invalid category or year")
        row["x"] = x
    return films


def fit(x, n):
    """Estimate p(x), p(x|y) and p(x|y,z) without crossing window boundaries."""
    if x.min() < 0 or x.max() >= n or x.shape[1] != LENGTH:
        raise ValueError("Invalid training data")
    counts = np.bincount(x.ravel(), minlength=n)
    p = (counts + 0.5) / (counts.sum() + 0.5 * n)
    pair = x[:, :-1] * n + x[:, 1:]
    c1 = np.bincount(pair.ravel(), minlength=n**2).reshape(n, n)
    one = (c1 + 8.0 * p) / (c1.sum(-1, keepdims=True) + 8.0)
    triples = pair[:, :-1] * n + x[:, 2:]
    c2 = np.bincount(triples.ravel(), minlength=n**3).reshape(n, n, n)
    two = (c2 + 8.0 * one[None, :, :]) / (c2.sum(-1, keepdims=True) + 8.0)
    return np.log(p), np.log(one), np.log(two)


def train(films, held, tag):
    trainset = [r["x"] for r in films if r["fold"] != held]
    x = np.vstack(trainset)
    offset = int(tag == "distance")
    n = dict(scale=9, distance=7, duration=5)[tag]
    return fit(x - offset, n), dict(films=len(trainset), blocks=len(x))


def scores(tables, x):
    p, one, two = tables
    start = p[x[:, 0]]
    pairs = one[x[:, :-1], x[:, 1:]]
    triples = two[x[:, :-2], x[:, 1:-1], x[:, 2:]]
    return np.stack([start + pairs.sum(1), start + pairs[:, 0] + triples.sum(1)])


def properties(x):
    """Only the time bins have an ordinal interpretation."""
    same = x[:, 1:] == x[:, :-1]
    returns = (x[:, :-2] == x[:, 2:]) & ~same[:, :-1]
    delta = np.abs(x[:, 1:] - x[:, :-1])
    return np.column_stack(
        [
            (returns[:, :-1] & returns[:, 1:]).mean(1),
            returns.mean(1),
            same.mean(1),
            (same[:, :-1] & same[:, 1:]).mean(1),
            (delta >= 3).mean(1),
            delta.mean(1),
            (x == x[0]).all(1),
        ]
    )


def candidates(x, scale):
    all_rows = x[ORDERS]
    if scale:
        valid = (all_rows[:, 1:] != all_rows[:, :-1]).all(1)
        if not valid[0]:
            raise ValueError("Observed order is not feasible")
        all_rows = all_rows[valid]
    return all_rows


def encode(row):
    return (row.astype(np.uint8) + ord("0")).tobytes().decode()


def evaluate(x, tables, tag, key):
    """Exactly integrate over all admissible orders and all tied optima."""
    variants = candidates(x, tag != "duration")
    features = properties(variants)
    offset = int(tag == "distance")
    score = scores(tables, variants - offset)
    reverse = scores(tables, x[None, ::-1] - offset).ravel()
    multiplicity = int(features[:, -1].sum())
    if len(variants) % multiplicity:
        raise ValueError("Permutations did not preserve index multiplicity")
    n = len(variants) // multiplicity
    weights = np.exp(score - score.max(1, keepdims=True))
    weights /= weights.sum(1, keepdims=True)
    optimal = score.max(1, keepdims=True) - score <= EPS
    ntop = optimal.sum(1, keepdims=True)
    if (ntop % multiplicity).any():
        raise ValueError("Tie with inconsistent multiplicity")
    readings = np.vstack(
        [
            features[0],
            features.mean(0),
            (weights @ features)[0],
            (optimal @ features)[0] / ntop[0],
            (weights @ features)[1],
            (optimal @ features)[1] / ntop[1],
        ]
    )
    advantage = score[:, 0] - reverse
    tie = np.abs(advantage) <= EPS
    diag = np.column_stack(
        [
            np.log(weights[:, 0] * len(variants)),
            (advantage > EPS).astype(float) + 0.5 * tie,
            tie,
            ntop.ravel() / multiplicity,
        ]
    )
    examples = []
    for i, label in enumerate(MODELS):
        if ntop[i, 0] == multiplicity:
            examples.append(encode(variants[optimal[i].argmax()]))
        else:
            unique = sorted({encode(row) for row in variants[optimal[i]]})
            examples.append(unique[int(uid(VERSION, key, label), 16) % len(unique)])
    return n, readings, diag, examples


def average(indices, measure, other, size):
    return dict(
        blocks=int(indices.sum()),
        feasible=float(size[indices].mean()),
        measures=measure[indices].mean(0),
        diagnostics=other[indices].mean(0),
    )


def run_film(row, tag, tables):
    results = [evaluate(x, tables, tag, (tag, row["film"], i)) for i, x in enumerate(row["x"])]
    size, m, a, samples = zip(*results, strict=True)
    size = np.asarray(size)
    m = np.stack(m)
    a = np.stack(a)
    options = dict(all=average(size > 0, m, a, size))
    if (size > 1).any():
        options["choice"] = average(size > 1, m, a, size)
    demo = dict(
        film=row["film"], feasible=size.tolist(), one=[s[0] for s in samples], two=[s[1] for s in samples]
    )
    return options, demo


def dictionary(tag, measure, other):
    fields = MEASURES if tag == "duration" else ("abab", "aba", "match")
    m = {
        k: {f: float(row[MEASURES.index(f)]) for f in fields}
        for k, row in zip(CONDITIONS, measure, strict=True)
    }
    diag = {
        k: {p: float(y) for p, y in zip(DIAGNOSTICS, row, strict=True)}
        for k, row in zip(MODELS, other, strict=True)
    }
    return dict(outcomes=m, diagnosis=diag)


def summarize(tag, subset, results):
    y = [x[subset] for x in results if subset in x]
    folds = np.array([x["fold"] for x in results if subset in x])
    m = np.stack([v["measures"] for v in y])
    a = np.stack([v["diagnostics"] for v in y])
    n = len(y)
    groups = {}
    fmeans = []
    for fold in sorted(set(folds)):
        take = folds == fold
        mean = (m[take].mean(0), a[take].mean(0))
        fmeans.append(mean)
        groups[str(fold)] = dict(films=int(take.sum()), **dictionary(tag, *mean))
    mean_m, mean_a = m.mean(0), a.mean(0)
    equal = dictionary(tag, np.mean([x[0] for x in fmeans], 0), np.mean([x[1] for x in fmeans], 0))
    delta = np.stack([m[:, CONDITIONS.index(k)] - m[:, CONDITIONS.index(h)] for k, h in COMPARISONS], axis=1)
    data = np.column_stack((delta.reshape(n, -1), a.reshape(n, -1)))
    sample = np.concatenate([w @ data / n for w in weights(n, DRAWS, (VERSION, tag, subset))])
    lo, hi = np.quantile(sample, [0.025, 0.975], axis=0)
    bounds = np.column_stack([data.mean(0), lo, hi])
    differences = {}
    for j, (left, right) in enumerate(COMPARISONS):
        labels = MEASURES if tag == "duration" else ("abab", "aba", "match")
        differences[left + "_minus_" + right] = {
            p: bounds[j * len(MEASURES) + MEASURES.index(p)].tolist() for p in labels
        }
    diagnostic = bounds[delta.shape[1] * delta.shape[2] :].reshape(len(MODELS), len(DIAGNOSTICS), 3)
    return dict(
        films=n,
        blocks=sum(v["blocks"] for v in y),
        mean_choices=math.fsum(v["feasible"] for v in y) / n,
        **dictionary(tag, mean_m, mean_a),
        by_fold=groups,
        fold_weighted=equal,
        differences=differences,
        diagnostic_intervals={
            k: dict(zip(DIAGNOSTICS, vals.tolist(), strict=True))
            for k, vals in zip(MODELS, diagnostic, strict=True)
        },
    )


def study(tag):
    films = load(tag)
    results, models, archive, params = [], {}, [], {}
    for held in sorted({x["fold"] for x in films}):
        tables, models[held] = train(films, held, tag)
        params[held] = [np.round(t, 14).ravel().tolist() for t in tables]
        tested = 0
        for row in films:
            if row["fold"] != held:
                continue
            record, demo = run_film(row, tag, tables)
            results.append(dict(film=row["film"], fold=held, **record))
            archive.append(demo)
            tested += len(row["x"])
        print(tag, held, tested, flush=True)
        models[held].update(test=tested)
    if len(set(x["film"] for x in results)) != len(films):
        raise ValueError("Missing cross-fitted outputs")
    return (
        dict(training=models, **{s: summarize(tag, s, results) for s in ("all", "choice")}),
        archive,
        params,
    )


def main():
    tables = {}
    examples = {}
    params = {}
    for tag in BATCHES:
        tables[tag], examples[tag], params[tag] = study(tag)
    save_json(OUT / "transitions.json", params)
    save_json(OUT / "orders.json", examples)
    save_json(OUT / "summary.json", dict(version=VERSION, draws=DRAWS, panels=tables))


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        main()
