"""Sensitivity to multiple image histories using previously studied historical collections."""

from __future__ import annotations

import argparse
import math
from bisect import bisect_left
from collections import defaultdict
from functools import lru_cache

import numpy as np

from . import photo_guard as guard
from . import photo_views as views
from .catalog import RESULTS, load_json, save_json, sha256
from .decision import LABELS_ZH
from .evidence import calibrated

MODEL = views.HOME / "archive-ranks.json"
VERSION = "photo-ranks-1"
ARCHIVES = {"bsds500": 500, "div2k": 900, "coco-other": 4000}
NAMES = {"bsds500": "BSDS500", "div2k": "DIV2K", "coco-other": "COCO 其余验证照片"}
SCENARIOS = {"joint": 1.0, "rank5": 0.05, "rank1": 0.01}
HELD = ("paired", "rated", "synthbuster", "lens")


def minimum(row, history):
    from .photo_guard_eval import at, online_keys

    config = guard.config()["calibration"]["ensemble"]
    return min(calibrated(at(row, k)["ensemble"], config) for k in online_keys(history))


def bank():
    from .photo_fit import inputs

    stores = defaultdict(list)
    seen = set()
    for f in ("historical", "unrated"):
        for r in inputs(f):
            if r["role"] != "human" or r["case"] in seen or r["split"] not in ARCHIVES:
                raise ValueError("Invalid historical calibration material")
            seen.add(r["case"])
            stores[r["split"]].append(max(minimum(r, h) for h in views.STRESS))
    if {k: len(v) for k, v in stores.items()} != ARCHIVES:
        raise ValueError("Incomplete historical reference")
    return dict(
        version=VERSION, model=sha256(guard.MODEL), archives={k: sorted(v) for k, v in stores.items()}
    )


@lru_cache(maxsize=1)
def reference():
    spec = load_json(MODEL)
    records = spec["archives"]
    if (
        spec["model"] != sha256(guard.MODEL)
        or spec["version"] != VERSION
        or {k: len(v) for k, v in records.items()} != ARCHIVES
        or any(v != sorted(v) or not all(0 <= x <= 1 for x in v) for v in records.values())
    ):
        raise ValueError("Invalid photo rank reference")
    return records


def tails(values, score):
    if not math.isfinite(score) or not 0 <= score <= 1 or not values:
        raise ValueError("Invalid consistency score")
    return {k: (1 + len(v) - bisect_left(v, score)) / (1 + len(v)) for k, v in values.items()}


def conservative(decision, rank, alpha):
    if decision not in LABELS_ZH or not 0 <= rank <= 1 or not 0 < alpha <= 1:
        raise ValueError("Invalid rank or verdict")
    return "uncertain" if decision == "model" and rank > alpha else decision


def report(review, decision):
    if tuple(r["transform"] for r in review["views"]) != guard.ONLINE:
        raise ValueError("Missing photo version")
    score = min(r["balanced_probability"] for r in review["views"])
    archives = reference()
    by_source = tails(archives, score)
    maximum = max(by_source.values())
    side = conservative(decision, maximum, SCENARIOS["rank5"])
    note = (
        "历史档案复核取三次视觉分数的最低值，与旧照片在多种压缩下的最高记录比较。"
        f"三个档案的最大上尾排名为 {maximum:.2%}。若另要求排名不高于 5%，结论为「{LABELS_ZH[side]}」。"
        "这是追加检查，不能当作当前图像的误报概率。"
    )
    return dict(
        score=score,
        rank=maximum,
        by_source=[dict(source=NAMES[k], n=len(archives[k]), rank=v) for k, v in by_source.items()],
        decision=side,
        conclusion=LABELS_ZH[side],
        note=note,
    )


def rates(rows, draws):
    """Compare every decision with the original on the same clustered set of images."""
    from .review_metrics import cluster_rates

    groups = [q["group"] for q in rows]
    _, ix = np.unique(groups, return_inverse=True)
    weights = 1 / np.bincount(ix)[ix]
    weights = weights / weights.sum()
    arrays = {}
    for name, alpha in SCENARIOS.items():
        positive = []
        for h in views.STRESS:
            decisions = [conservative(*r["history"][h], alpha) for r in rows]
            hit = np.asarray(decisions) == "model"
            positive.append(hit)
            arrays[name, h, "model"] = hit.astype(float)
            arrays[name, h, "uncertain"] = (np.asarray(decisions) == "uncertain").astype(float)
        arrays[name, "any", "model"] = np.any(positive, axis=0).astype(float)
    for (name, h, metric), col in list(arrays.items()):
        if name != "joint":
            arrays[name, h, metric + "_delta"] = col - arrays["joint", h, metric]
    raw = np.column_stack(list(arrays.values()))
    means, dist = cluster_rates(groups, raw, np.ones_like(raw), draws)
    group_balanced = weights @ raw
    intervals = (
        np.quantile(dist, [0.025, 0.975], axis=0).T.tolist() if dist is not None else [None] * len(means)
    )
    results = {}
    for j, (name, h, metric) in enumerate(arrays):
        cell = dict(
            rate=float(means[j]),
            total=int(np.sum(raw[:, j])),
            group_equal=float(group_balanced[j]),
            interval=intervals[j],
        )
        results.setdefault(name, {}).setdefault(h, {})[metric] = cell
    return dict(n=len(groups), groups=len(set(groups)), by_rule=results)


def evaluate(family, values, draws=2000):
    from . import photo_fit
    from . import photo_guard_eval as check

    rows = check.retained(photo_fit.inputs(family))
    z = check.lora(family, rows)
    buckets = defaultdict(list)
    for r in rows:
        scores = check.compute(family, r, z)
        history = {
            k: (scores[k]["joint"][2], max(tails(values, minimum(r, k)).values())) for k in views.STRESS
        }
        entry = dict(history=history, group=r["group"], near=r["near_fit"])
        if r["role"] == "human":
            key = r["split"] if family == "lens" else "human"
            buckets["human", key].append(entry)
        else:
            buckets["model", r["role"]].append(entry)
            if r["role"] == "primary":
                buckets["model", r["system"]].append(entry)
    for (label, source), pool in sorted(buckets.items()):
        for excluded in [False, True] if any(r["near"] for r in pool) else [False]:
            selected = [r for r in pool if not excluded or not r["near"]]
            if not selected:
                continue
            result = rates(selected, draws)
            print(
                family,
                source,
                len(selected),
                [result["by_rule"][u]["native"]["model"]["total"] for u in SCENARIOS],
                flush=True,
            )
            yield dict(family=family, source=source, label=label, exclude_near=excluded, **result)


def build():
    save_json(MODEL, bank())
    reference.cache_clear()


def summary():
    values = reference()
    results = [r for f in HELD for r in evaluate(f, values)]
    save_json(
        RESULTS / "photo-review" / "archive-ranks.json",
        dict(draws=2000, tail_limits=SCENARIOS, references=ARCHIVES, tests=results),
    )


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits

    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("build", "summary"))
    with threadpool_limits(1):
        if p.parse_args().stage == "build":
            build()
        else:
            summary()
