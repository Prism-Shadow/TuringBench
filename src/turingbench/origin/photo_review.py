"""Paired human judgments and detector transfer on caption-matched COCO validation images."""

from __future__ import annotations

import argparse
import math
from collections import Counter
from itertools import combinations
from statistics import mean

import numpy as np
from scipy.stats import spearmanr

from . import realism as data
from . import transfer
from .catalog import RESULTS, load_json, save_json, sha256
from .common import uid
from .evidence import calibrated
from .metrics import adjust_bh, grouped_metrics, paired

TASKS = {"otani": "photo"}
AI = data.SOURCES[1:]
CROSSED = RESULTS / "rated-photo-variance.json"
REPORT = RESULTS / "rated-photo-review.json"


def two_way(pairs):
    """Two-way clustered SE of mean paired differences in a complete, equally rated design."""
    if {len(x) for r in pairs for x in r[1:]} != {3}:
        raise ValueError("Use only balanced ratings")
    overall = [mean(value for r in pairs for _, value in r[j]) for j in (1, 2)]
    sizes = 3 * len(pairs)
    blocks = [Counter(), Counter(), Counter()]
    for g, h, m in pairs:
        for sign, cells, mu in zip((-1, 1), (h, m), overall, strict=True):
            for worker, value in cells:
                score = sign * (value - mu) / sizes
                for cell, k in zip(blocks, (g, worker, (g, worker)), strict=True):
                    cell[k] += score

    def variance(block):
        n = len(block)
        if n < 2:
            raise ValueError("Not enough clusters")
        return n / (n - 1) * math.fsum(x * x for x in block.values())

    variances = list(map(variance, blocks))
    v = variances[0] + variances[1] - variances[2]
    delta = overall[1] - overall[0]
    return dict(
        mean_diff=delta,
        clusters=list(map(len, blocks)),
        components=variances,
        se=math.sqrt(v) if v >= 0 else None,
        interval=[delta + a * math.sqrt(v) for a in (-1.959964, 1.959964)] if v >= 0 else None,
    )


def crossed():
    source = data.ratings()
    public = {r["case"]: r for r in data.records()}
    if len(public) != len(source):
        raise ValueError("Mismatched rating sets")
    for key, r in source.items():
        q = public[data.item_id(key)]
        if any(data.vote_counts(r[m]) != q["votes"][m] for m in data.SOURCES):
            raise ValueError("Ratings disagree with summary")
    reports = {}
    for gen in AI:
        reports[gen] = {}
        for metric in data.CRITERIA:
            pairs = [
                (
                    data.group_id(r),
                    *[[(i, v[metric]) for i, v in r[name]["scores"].items()] for name in (data.HUMAN, gen)],
                )
                for r in source.values()
            ]
            reports[gen][metric] = two_way(pairs)
    save_json(CROSSED, dict(data=sha256(data.PUBLIC), effects=reports))


def votes(r, system, criterion, mode="all"):
    counts = r["votes"][system][mode][criterion]
    if len(counts) != 5 or min(counts) < 0 or sum(counts) > 3:
        raise ValueError("Unexpected grade counts")
    return [j for j, n in enumerate(counts, 1) for _ in range(n)]


def rating(r, system, criterion, mode="all"):
    scores = votes(r, system, criterion, mode)
    return mean(scores) if scores else None


def agreement(rows, system, criterion):
    values = [votes(r, system, criterion) for r in rows]
    hist = Counter(v for vs in values for v in vs)
    return dict(
        mean=mean(mean(vs) for vs in values),
        histogram=[hist[j] for j in range(1, 6)],
        unanimous=mean(len(set(v)) == 1 for v in values),
        two_same=mean(a == b for v in values for a, b in combinations(v, 2)),
        unsure=3 * len(rows) - sum(len(votes(r, system, criterion, "confident")) for r in rows),
    )


def reader_ranking(rows, gen, average):
    """Reverse the perceived realism scale for ranking. No post-hoc calibration to source labels."""
    groups = []
    actual = []
    scores = []
    for r in rows:
        for j, m in enumerate((data.HUMAN, gen)):
            votes_v = votes(r, m, "realism")
            if average:
                votes_v = [mean(votes_v)]
            for v in votes_v:
                groups.append(r["group"])
                actual.append(j)
                scores.append((5 - v) / 4)
    stat, _ = grouped_metrics(actual, scores, groups, {"high": 0.5}, 1000)
    return dict(
        model=gen,
        unit="three_mean" if average else "individual",
        groups=stat["groups"],
        observations=len(actual),
        auc=stat["auc"],
        interval=stat["interval"]["auc"],
        ai_rated_human=mean(p < 0.5 for p, a in zip(scores, actual) if a),
        human_rated_ai=stat["fpr"],
        neutral=mean(s == 0.5 for s in scores),
    )


def report():
    rows = data.records()
    adjusted = load_json(CROSSED)
    if adjusted["data"] != sha256(data.PUBLIC):
        raise ValueError("Use matching crossed scores")
    out = []
    readers = []
    stats = {}
    for name in data.SOURCES:
        stats[name] = {k: agreement(rows, name, k) for k in data.CRITERIA}
    for gen in AI:
        readers.extend(reader_ranking(rows, gen, q) for q in (True, False))
        for metric in data.CRITERIA:
            point = dict(model=gen, criterion=metric)
            for mode in ("all", "confident"):
                eligible = [
                    (r["group"], rating(r, data.HUMAN, metric, mode), rating(r, gen, metric, mode))
                    for r in rows
                ]
                eligible = [q for q in eligible if q[1] is not None and q[2] is not None]
                signal = paired(*zip(*eligible), ("tti", gen, metric, mode), draws=2000, tests=mode == "all")
                if mode == "all":
                    point.update(signal)
                    point["two_way"] = adjusted["effects"][gen][metric]
                    if abs(point["diff"] - point["two_way"]["mean_diff"]) > 1e-8:
                        raise ValueError("Contrasts do not match")
                else:
                    point["without_unsure"] = signal
            out.append(point)
    adjust_bh(out)
    save_json(REPORT, dict(comparisons=out, agreement=stats, reader_ranking=readers))
    for v in out:
        print(v["model"], v["criterion"], v["n"], round(v["diff"], 4), round(v["q"], 5), flush=True)


def items(name, raw=False):
    if raw or name not in TASKS:
        raise ValueError("Not a text task")
    for r in data.records():
        for m in data.SOURCES:
            for kind in data.SCALES:
                yield dict(
                    uid=uid(name, r["case"], m, kind),
                    case=r["case"],
                    model=m,
                    variant=kind,
                    x=r["images"][m][kind],
                )


def transfer_scores():
    rows = data.records()
    cases = list(items("otani"))
    values = []
    systems = []
    for e in ("reference", "lora"):
        cfg = transfer.calibration(data.TASK, e)
        z = transfer.predictions("otani", e, data.TASK, cases)
        p = {(v["case"], v["model"], v["variant"]): calibrated(s, cfg) for v, s in zip(cases, z, strict=True)}
        for k in data.SCALES:
            for m in data.SOURCES:
                pred = [p[r["case"], m, k] for r in rows]
                corr = {}
                for metric in data.CRITERIA:
                    target = [rating(r, m, metric) for r in rows]
                    corr[metric] = (
                        float(spearmanr(target, pred).statistic)
                        if np.ptp(pred) > 0 and np.ptp(target) > 0
                        else None
                    )
                systems.append(
                    dict(
                        engine=e,
                        variant=k,
                        model=m,
                        mean_probability=mean(pred),
                        spearman=corr,
                        flagged=mean(v > cfg["high"] for v in pred),
                    )
                )
            for gen in AI:
                for exclude in (False, True):
                    subset = [r for r in rows if not exclude or not r["possible_overlap"]]
                    if exclude and len(subset) == len(rows):
                        continue
                    y = [0, 1] * len(subset)
                    groups = [r["group"] for r in subset for _ in (0, 1)]
                    scores = [p[r["case"], m, k] for r in subset for m in (data.HUMAN, gen)]
                    stat, _ = grouped_metrics(y, scores, groups, cfg, 1000)
                    values.append(dict(engine=e, variant=k, model=gen, exclude_near=exclude, **stat))
                    print(e, k, gen, round(stat["auc"], 3), round(stat["fpr"], 3), round(stat["tpr"], 3))
    save_json(RESULTS / "rated-photo-scores.json", dict(scores=values, systems=systems))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["crossed", "ratings", "infer", "summary"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--base")
    a = p.parse_args()
    if a.stage == "infer":
        import torch

        torch.set_num_threads(4)
        transfer.infer("lora", a.device, a.batch, a.base, TASKS, items)
    else:
        from threadpoolctl import threadpool_limits

        with threadpool_limits(1):
            {"crossed": crossed, "ratings": report, "summary": transfer_scores}[a.stage]()
