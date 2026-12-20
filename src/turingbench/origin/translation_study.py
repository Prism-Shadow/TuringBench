"""Hold translations fixed, resample news articles jointly and separate fidelity, source and ratings."""

from __future__ import annotations

import argparse
from collections import Counter
from functools import cached_property

import numpy as np
from threadpoolctl import threadpool_limits

from . import metrics, short_study, translation_inputs
from . import news_translation as wmt
from .catalog import load_json, save_json, sha256
from .classify import artifacts
from .decision import decide
from .evidence import calibrated, score

DRAWS = 2_000
DIAGNOSTICS = wmt.OUT / "diagnostics.json"


def divide(x, n):
    return np.divide(x, n, out=np.full_like(x, np.nan, dtype=float), where=n > 0)


def mean(x, axis):
    return divide(np.nansum(x, axis=axis), np.isfinite(x).sum(axis=axis))


def contrast(x):
    """First row is the observed value, the remainder refer to article draws."""
    if not np.isfinite(x).all():
        raise ValueError("Undefined or incomplete comparison")
    return dict(estimate=float(x[0]), interval=metrics.interval(x[1:]))


def center(x):
    """Within a system pair, using only segments rated for both systems."""
    return x - mean(x, axis=0)


def checked_ratings(cell, scope="verified", minimum=1, stat="z"):
    x = cell["da"][scope]
    if x is None or x["n"] < minimum:
        return np.nan
    if not (0 <= x["raw"] <= 100 and np.isfinite(x["z"]) and x["n"] > 0):
        raise ValueError("Invalid rating summary")
    return x[stat]


def within(p, q, centered=False):
    """Per segment, fraction with higher source score for the less-preferred machine translation."""
    if p.shape != q.shape or p.ndim != 2 or not np.isfinite(p).all() or p.shape[1] < 2:
        raise ValueError("Invalid score matrix")
    u, v = np.triu_indices(p.shape[1], 1)
    diff = p[:, u] - p[:, v]
    margin = q[:, u] - q[:, v]
    if centered:
        diff[~np.isfinite(margin)] = np.nan
        diff = center(diff)
        margin = center(margin)
    valid = np.isfinite(margin) & (np.abs(margin) > 1e-12)
    values = np.where(np.abs(diff) <= 1e-12, 0.5, (np.sign(diff) != np.sign(margin)).astype(float))
    size = valid.sum(axis=1)
    return divide((values * valid).sum(axis=1), size), size


class Articles:
    def __init__(self, groups, draws=DRAWS):
        ids, self.index = np.unique(groups, return_inverse=True)
        self.draws = draws
        self.n = len(groups)
        self.g = len(ids)
        self.weight = np.ones((draws + 1, self.g))
        for j, key in enumerate(ids):
            self.weight[1:, j] = metrics.rand("news-translation", str(key)).standard_exponential(draws)
        self.sizes = np.bincount(self.index)
        self.mass = self.weight @ self.sizes

    def apply(self, x):
        array = np.asarray(x, float)
        if array.shape[0] != self.n:
            raise ValueError("Unaligned news")
        sums = np.zeros((self.g, *array.shape[1:]))
        valid = np.zeros_like(sums)
        np.add.at(sums, self.index, np.nan_to_num(array))
        np.add.at(valid, self.index, np.isfinite(array))
        return divide(self.weight @ sums, self.weight @ valid)

    def estimate(self, vector):
        selected = np.isfinite(vector)
        groups = len(set(self.index[selected]))
        if not groups:
            return dict(items=0, groups=0, estimate=None, interval=None)
        result = contrast(self.apply(vector))
        if groups == 1:
            result["interval"] = None
        return dict(items=int(selected.sum()), groups=groups, **result)

    def auc(self, h, m):
        """Aggregate every human-machine comparison by article pair, with half-credit for ties."""
        if h.shape != m.shape or h.shape != (self.n,) or not np.isfinite(h + m).all():
            raise ValueError("Unaligned translation scores")
        kernel = np.empty((self.g, self.g))
        for i in range(self.g):
            subset = np.sort(h[self.index == i])
            win = (np.searchsorted(subset, m, side="left") + np.searchsorted(subset, m, side="right")) * 0.5
            kernel[i] = np.bincount(self.index, weights=win, minlength=self.g)
        result = ((self.weight @ kernel) * self.weight).sum(axis=1) / self.mass**2
        expected = metrics.roc(np.repeat([0, 1], self.n), np.concatenate((h, m)))
        if abs(result[0] - expected) > 1e-10:
            raise ValueError("Inconsistent AUC with ties")
        return result


class Panel:
    def __init__(self, rows, draws=DRAWS):
        self.rows = rows
        self.models = sorted(set(rows[0]["outputs"]) - set(wmt.HUMAN))
        self.names = [*wmt.HUMAN, *self.models]
        self.grid = [[r["outputs"][k] for k in self.names] for r in rows]
        self.sample = Articles([r["group"] for r in rows], draws)
        self.compare = [(k, name) for k, name in enumerate(wmt.HUMAN)]

    def array(self, func):
        return np.asarray([[func(cell) for cell in row] for row in self.grid], float)

    def align(self, x):
        """Equal-weight per-segment comparison, keeping the two references separate."""
        models = mean(x[:, 2:], axis=1)
        valid = np.isfinite(x[:, :2]).all(axis=1) & (np.isfinite(x[:, 2:]).sum(axis=1) >= 5)
        paired = np.where(valid[:, None], np.column_stack((x[:, :2], models)), np.nan)
        if not valid.any():
            return dict(items=0)
        joint = self.sample.apply(paired)
        groups = len(set(self.sample.index[valid]))
        return dict(
            items=int(valid.sum()),
            groups=groups,
            system_count=contrast(
                self.sample.apply(np.where(valid, np.isfinite(x[:, 2:]).sum(axis=1), np.nan))
            ),
            human={name: contrast(joint[:, j]) for j, name in self.compare},
            model=contrast(joint[:, 2]),
            model_minus_human={name: contrast(joint[:, 2] - joint[:, j]) for j, name in self.compare},
            model_minus_mean=contrast(joint[:, 2] - joint[:, :2].mean(axis=1)),
        )

    @cached_property
    def ratings(self):
        return {
            mode: self.array(lambda x: checked_ratings(x, scope, minimum, stat))
            for mode, scope, minimum, stat in (
                ("verified", "verified", 1, "z"),
                ("all", "all", 1, "z"),
                ("two", "verified", 2, "z"),
                ("raw", "verified", 1, "raw"),
                ("all_raw", "all", 1, "raw"),
            )
        }

    def anchors(self):
        output = {}
        for rule in ("strict", "relaxed", "corrected", "extended"):
            entry = {}
            for key in ("year", "percent"):
                n = self.array(lambda x: x[rule][key]["count"])
                if np.any(n != n[:, :1]):
                    raise ValueError("Different original text")
                missed = self.array(lambda x: x[rule][key]["missed"])
                extra = self.array(lambda x: x[rule][key]["new"])
                if np.any(missed > n) or min(missed.min(), extra.min()) < 0:
                    raise ValueError("Unrecognised missed number")
                entry[key] = dict(
                    original_values=int(n[:, 0].sum()),
                    missing=self.align(divide(missed, n)),
                    any_new=self.align((extra > 0).astype(float)),
                    counts={
                        name: dict(missed=int(missed[:, j].sum()), new=int(extra[:, j].sum()))
                        for j, name in enumerate(self.names)
                    },
                )
            output[rule] = entry
        return output

    def twins(self):
        results = {}
        for level in ("exact", "same"):
            pair = {}
            for j, name in self.compare:
                x = self.array(lambda cell: cell[level][j])
                if not np.all(x[:, j] == 1) and level == "exact":
                    raise ValueError("Reference alias mismatch")
                counts = Counter(map(int, x[:, 2:].sum(axis=1)))
                pair[name] = dict(
                    between_humans=int(x[:, 1 - j].sum()),
                    matched_models=int(x[:, 2:].sum()),
                    at_least_one=int((x[:, 2:].sum(axis=1) > 0).sum()),
                    histogram={str(k): n for k, n in counts.items()},
                )
            results[level] = pair
        return results

    def errors(self, p, label):
        codes = np.asarray(label)
        if codes.shape != p.shape or not set(codes.ravel()) <= {"uncertain", "model", "human"}:
            raise ValueError("Missing or invalid labels")
        positive = codes == "model"
        negative = codes == "human"
        outcomes = {
            name: dict(
                zip(
                    ("human", "uncertain", "model"),
                    [int((codes[:, j] == x).sum()) for x in ("human", "uncertain", "model")],
                    strict=True,
                )
            )
            for j, name in enumerate(self.names)
        }
        columns = dict(
            called_model=self.sample.apply(positive),
            called_human=self.sample.apply(negative),
            coverage=self.sample.apply(positive | negative),
            brier=self.sample.apply((p - (np.arange(len(self.names)) >= 2)) ** 2),
        )
        comparisons = {}
        for j, name in self.compare:
            h = p[:, j]
            machines = p[:, 2:]
            z = {k: v for k, v in columns.items()}
            values = dict(
                auc=np.column_stack([self.sample.auc(h, m) for m in machines.T]),
                matched=self.sample.apply((machines > h[:, None]) + 0.5 * (machines == h[:, None])),
                issued_fpr=np.repeat(z["called_model"][:, [j]], len(self.models), axis=1),
                issued_tpr=z["called_model"][:, 2:],
                model_as_human=z["called_human"][:, 2:],
                coverage=(z["coverage"][:, [j]] + z["coverage"][:, 2:]) * 0.5,
                brier=(z["brier"][:, [j]] + z["brier"][:, 2:]) * 0.5,
            )
            scores = {
                system: {k: contrast(v[:, i]) for k, v in values.items()}
                for i, system in enumerate(self.models)
            }
            averages = {k: contrast(v.mean(axis=1)) for k, v in values.items()}
            ranges = {k: [float(v[0].min()), float(v[0].max())] for k, v in values.items()}
            comparisons[name] = dict(macro=averages, systems=scores, ranges=ranges)
        return dict(outcomes=outcomes, reference=comparisons)

    def ranking(self, p):
        result = {}
        for name, x in self.ratings.items():
            for residual in [False, True] if name == "verified" else [False]:
                values, count = within(p[:, 2:], x[:, 2:], residual)
                k = "centered" if residual else name
                result[k] = dict(pairs=int(count.sum()), **self.sample.estimate(values))
        return result

    def predictions(self, revisions=None):
        """Score original detector inputs or explicitly keyed pairs of (replacement features, observation)."""
        changes = {} if revisions is None else dict(revisions)
        data = {}
        for key, item in translation_inputs.outputs():
            if key in data:
                raise ValueError("Repeated derived translation")
            data[key] = item
        if len(data) != len(self.names) * len(self.rows):
            raise ValueError("Translation lost during scoring")
        d = wmt.DOMAIN
        s, ref, cal, _ = artifacts(d)
        engines = ("reference", "direct", "review")
        scores = {k: np.zeros((len(self.rows), len(self.names))) for k in engines}
        labels = {k: np.full_like(x, "", dtype="<U10") for k, x in scores.items()}
        truncated = 0
        for i, r in enumerate(self.rows):
            for j, k in enumerate(self.names):
                x = self.grid[i][j]["x"]
                key = (r["case"], k)
                record = data.pop(key)
                if key in changes:
                    x, record = changes.pop(key)
                if x[s["columns"].index("units")] != record["desc"][0] or not 1 <= record["parts"] <= 6:
                    raise ValueError("Mismatched detector observation")
                truncated += int(record["clipped"])
                for engine in engines:
                    if engine == "reference":
                        cfg = cal[engine]
                        p = calibrated(score(ref, x), cfg)
                        verdict = decide(cfg, p, p, record["flags"])[0]
                    else:
                        p, _, verdict, _ = short_study.evaluate(engine, d, record)
                    scores[engine][i, j] = p
                    labels[engine][i, j] = verdict
        if data or changes:
            raise ValueError("Unexpected extra translations")
        return scores, labels, truncated


def summary(diagnostics=False):
    index = load_json(wmt.INDEX)
    panel = Panel(list(wmt.checked()))
    common = dict(selection=sha256(wmt.INDEX), items=panel.sample.n, groups=panel.sample.g, draws=DRAWS)
    if diagnostics:
        ratings = {k: panel.align(x) for k, x in panel.ratings.items()}
        output = dict(**common, anchors=panel.anchors(), ratings=ratings, identical=panel.twins())
        save_json(DIAGNOSTICS, output)
        print("rated news", ratings["verified"]["items"], flush=True)
        return
    p, labels, clipped = panel.predictions()
    included = np.array([not any(r["repeated"]) for r in panel.rows])
    if int(included.sum()) != len(panel.rows) - index["overlap"]["any"]:
        raise ValueError("Changed overlap policy")
    # In the released sample no segment met the overlap condition. Recompute if the dataset changes.
    subset = (
        None if included.all() else Panel([r for r, keep in zip(panel.rows, included, strict=True) if keep])
    )
    result = {}
    for engine, x in p.items():
        result[engine] = dict(
            **panel.errors(x, labels[engine]),
            ranking=panel.ranking(x),
            unseen=None if subset is None else subset.errors(x[included], labels[engine][included]),
        )
        print("translation", engine, result[engine]["ranking"]["verified"], flush=True)
    save_json(wmt.SUMMARY, dict(**common, unseen=int(included.sum()), clipped=clipped, scores=result))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--diagnostics", action="store_true")
    with threadpool_limits(1):
        summary(p.parse_args().diagnostics)
