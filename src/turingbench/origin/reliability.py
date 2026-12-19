"""Sensitivity to group reuse, calibration-tail selection and low numbers of independent groups."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.stats import beta
from threadpoolctl import threadpool_limits

from .catalog import (
    ARTIFACTS,
    CORE,
    DOMAINS,
    RESULTS,
    load_json,
    matrix,
    save_json,
    schema,
)
from .common import uid
from .decision import decide, test_flags
from .evidence import VERSION, calibrated, score
from .metrics import interval, rand
from .predictions import replay
from .writing import TEXT_DOMAINS

KEYS = ("auc", "brier", "fpr", "tpr", "issued_fpr", "issued_tpr", "coverage")
LEVELS = (0.01, 0.05)


def event_upper(n_events, n_groups, confidence=0.95):
    """One-sided exact binomial bound for groups with any false alarm; not a per-item bound."""
    if not 0 <= n_events <= n_groups or n_groups < 1 or not 0 < confidence < 1:
        raise ValueError("Invalid group event counts")
    return 1.0 if n_events == n_groups else float(beta.ppf(confidence, n_events + 1, n_groups - n_events))


def summarize_groups(g, issued):
    labels, ix = np.unique(g, return_inverse=True)
    totals = np.bincount(ix, weights=issued[:, 0])
    count = int((totals > 0).sum())
    sizes = np.bincount(ix)
    return dict(
        groups=len(labels),
        groups_flagged=count,
        any_alert=count / len(labels),
        upper95=event_upper(count, len(labels)),
        flagged_human=int(totals.sum()),
        max_group_alerts=int(max(totals)),
        max_group_pairs=int(max(sizes)),
        effective_groups=float(sizes.sum() ** 2 / (sizes @ sizes)),
    )


@dataclass
class Scores:
    cal_groups: list
    cal_h: np.ndarray
    groups: list
    p: np.ndarray
    issued: np.ndarray
    covered: np.ndarray
    high: float
    expected: dict

    def __post_init__(self):
        n = len(self.groups)
        if not (
            self.p.shape == self.issued.shape == self.covered.shape == (n, 2)
            and len(self.cal_groups) == len(self.cal_h)
        ):
            raise ValueError("Misaligned pair matrix")
        self.averages = np.stack(
            [
                ((self.p[:, 0] ** 2) + (1 - self.p[:, 1]) ** 2) / 2,
                *(self.p > self.high).T,
                *self.issued.T,
                self.covered.mean(axis=1),
            ],
            axis=1,
        )
        h, m = self.p.T
        # Half-credit for ties. A single vector of weights applies to both sides of every pair.
        self.order = np.argsort(h)
        hs = h[self.order]
        self.left = np.searchsorted(hs, m, side="left")
        self.right = np.searchsorted(hs, m, side="right")

    def weighted(self, w):
        w = w / w.sum(axis=1, keepdims=True)
        cum = np.column_stack((np.zeros(len(w)), np.cumsum(w[:, self.order], axis=1)))
        auc = (w * (cum[:, self.left] + cum[:, self.right])).sum(axis=1) * 0.5
        return np.column_stack((auc, w @ self.averages))

    def fixed(self):
        n = len(self.groups)
        _, ix, sizes = np.unique(self.groups, return_inverse=True, return_counts=True)
        two = self.weighted(np.stack((np.ones(n), 1 / sizes[ix])))
        for k, x in zip(KEYS, two[0], strict=True):
            if abs(self.expected[k] - x) > 1e-9:
                raise ValueError(f"Manual calculation differs from release for {k}")
        return dict(
            by_pair=dict(zip(KEYS, two[0].tolist())),
            by_group=dict(zip(KEYS, two[1].tolist())),
            alerts=summarize_groups(self.groups, self.issued),
        )

    def bootstrap(self, weights, index):
        local = np.array([index[g] for g in self.groups])
        step = max(1, min(500_000 // len(local), len(weights)))
        return np.concatenate(
            [self.weighted(weights[j : j + step, local]) for j in range(0, len(weights), step)]
        )


def scaled_tail(v, x, groups, cal_groups, draws, seed):
    """Re-select a strict upper tail by weighted order statistic in each bootstrap.

    Calibration groups and test groups are resampled independently. Unlike a smooth quantile,
    this keeps repeated discrete predictions tied and preserves variable cluster sizes.
    """
    cg, cix = np.unique(cal_groups, return_inverse=True)
    tg, tix = np.unique(groups, return_inverse=True)
    order = np.argsort(v)[::-1]
    ordered = v[order]
    if set(cg) & set(tg):
        raise ValueError("A calibration group occurs in test")
    a = rand("resample-cal", seed)
    b = rand("resample-test", seed)
    m = max(len(v), len(x))
    size = max(1, min(100, 500_000 // m))
    parts = {level: [] for level in LEVELS}

    def resample(rng, n, k):
        pos = rng.integers(0, n, size=(k, n)) + n * np.arange(k)[:, None]
        return np.bincount(pos.ravel(), minlength=k * n).reshape((k, n))

    for i in range(0, draws, size):
        n = min(size, draws - i)
        wc = resample(a, len(cg), n)[:, cix[order]]
        wt = resample(b, len(tg), n)[:, tix]
        counts = wc.cumsum(axis=1)
        for level in LEVELS:
            k = np.floor(counts[:, -1] * level)
            thresholds = ordered[np.argmax(counts > k[:, None], axis=1)]
            recal = [(wt * (z > thresholds[:, None])).sum(axis=1) / wt.sum(axis=1) for z in x.T]
            parts[level].append(np.stack([thresholds, *recal], axis=1))
    result = {}
    for level, records in parts.items():
        chosen = ordered[int(np.floor(level * len(v)))]
        f, t = (x > chosen).mean(axis=0)
        result[str(level)] = dict(
            threshold=float(chosen),
            fpr=float(f),
            tpr=float(t),
            calibration_human=len(v),
            calibration_groups=len(cg),
            tail_resolution=bool(level * len(v) >= 1),
            allowed_above=int(np.floor(level * len(v))),
            calibration_fpr=float((v > chosen).mean()),
            interval={k: interval(z) for k, z in zip(("threshold", "fpr", "tpr"), np.concatenate(records).T)},
        )
    return result


def scores(d, engine):
    ref = load_json(ARTIFACTS / "reference" / (d + ".json"))["reference"]
    s = schema(d)
    settings = load_json(ARTIFACTS / "calibration" / (d + ".json"))
    cache = {}
    if engine == "direct":
        from .direct_eval import replay as direct_cache
        from .segments import checks, support_flags

        cache = direct_cache(d)
        cfg = load_json(ARTIFACTS / "direct-calibration" / (d + ".json"))["direct"]
    else:
        cfg = settings[engine]
        if engine == "lora":
            cache = replay(d)
    expected = next(
        r
        for r in load_json(RESULTS / ("direct" if engine == "direct" else "domains") / (d + ".json"))
        if r["kind"] == "main" and r["split"] == "test" and r["engine"] == engine
    )
    cal_groups, cal_h, groups, P, I, A = [], [], [], [], [], []
    for r in matrix(d, ["cal", "test"]):
        validation = r["split"] == "cal"
        (cal_groups if validation else groups).append(r["group"])
        for side, x in enumerate(r["x"]):
            if validation and side == 1:
                continue
            if engine == "direct":
                raw = cache[r["case"]]["x"][side]
                z = raw["margin"]
            elif engine == "reference":
                z = score(ref, x)
            else:
                z = cache[uid(VERSION, d, x)]["margin"]
            p = calibrated(z, cfg)
            if validation:
                cal_h.append(p)
                continue
            flags = test_flags(r, side, s, ref, settings["languages"])
            if engine == "direct":
                flags += support_flags(checks(raw["codes"], z, raw["removed"]), p)
            decision = decide(cfg, p, p, flags)[0]
            P.append(p)
            I.append(decision == "model")
            A.append(decision != "uncertain")

    def pair(v):
        return np.array(v).reshape(-1, 2)

    return Scores(cal_groups, np.asarray(cal_h), groups, pair(P), pair(I), pair(A), cfg["high"], expected)


def bounds(samples):
    return {k: interval(samples[:, j]) for j, k in enumerate(KEYS)}


def examine(draws):
    membership = defaultdict(set)
    for d in DOMAINS:
        for r in matrix(d, ["test"]):
            membership[r["group"]].add(d)
    index = {g: i for i, g in enumerate(sorted(membership))}
    overlaps = Counter(" / ".join(sorted(ds)) for ds in membership.values() if len(ds) > 1)
    weights = rand("shared-groups").standard_exponential((draws, len(index)))
    results = {}
    simulation = {}
    for d in DOMAINS:
        results[d] = {}
        for engine in ["reference", "lora", "direct"] if d in TEXT_DOMAINS else ["reference", "lora"]:
            item = scores(d, engine)
            row = item.fixed()
            z = item.bootstrap(weights, index)
            row["interval"] = bounds(z)
            simulation[d, engine] = z
            row["tails"] = scaled_tail(item.cal_h, item.p, item.groups, item.cal_groups, draws, d)
            if row["tails"]["0.05"]["threshold"] != item.high:
                raise ValueError("Tail definition mismatch")
            results[d][engine] = row
        print("reliability", d, flush=True)
    macro = {}
    for name, domains in (("listed", CORE), ("text", sorted(TEXT_DOMAINS))):
        macro[name] = {}
        agg = {}
        engines = ["lora", "reference"] + (["direct"] if name == "text" else [])
        for engine in engines:
            sample = np.mean([simulation[d, engine] for d in domains], axis=0)
            agg[engine] = sample
            item = {"interval": bounds(sample)}
            for key in ("by_pair", "by_group"):
                item[key] = {k: float(np.mean([results[d][engine][key][k] for d in domains])) for k in KEYS}
            macro[name][engine] = item
        for k1, k2 in combinations(engines, 2):
            macro[name][k1 + "-minus-" + k2] = dict(
                interval=bounds(agg[k1] - agg[k2]),
                by_pair={k: macro[name][k1]["by_pair"][k] - macro[name][k2]["by_pair"][k] for k in KEYS},
            )
    return dict(unique_groups=len(index), overlap=dict(overlaps), draws=draws, domains=results, macro=macro)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--draws", type=int, default=2000)
    opt = p.parse_args()
    with threadpool_limits(1):
        save_json(RESULTS / "reliability.json", examine(opt.draws))
