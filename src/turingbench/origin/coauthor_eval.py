"""Analyze frozen origin scores against retained text contributions in 2021 sessions."""

from __future__ import annotations

import argparse
from collections import defaultdict

import numpy as np

from . import coauthor as logs
from . import transfer
from .catalog import RESULTS, load_json, save_json, sha256
from .common import read, uid
from .evidence import calibrated
from .metrics import interval, weights

TASKS = {"coauthor-" + d: d for d in logs.DOMAINS.values()}
SPANS = ("0", "(0,5]", "(5,25)", "[25,50)", "[50,75)", "[75,100)", "100")


def bin_label(share):
    if not 0 <= share <= 1:
        raise ValueError("Invalid share")
    for i, member in enumerate(
        (share == 0, share <= 0.05, share < 0.25, share < 0.50, share < 0.75, share < 1, True)
    ):
        if member:
            return SPANS[i]


def items(name, raw=False, direct=False):
    d = TASKS[name]
    if sha256(logs.PUBLIC) != load_json(logs.AUDIT)["digest"]:
        raise ValueError("Stale inputs")
    original = {r["case"]: r for r in read(logs.PRIVATE) if r["domain"] == d} if raw else {}
    for r in read(logs.PUBLIC):
        if r["domain"] != d:
            continue
        private = original.pop(r["case"]) if raw else None
        todo = list(enumerate(r["windows"]))
        if not direct:
            todo.append((-1, r["full"]))
        for j, t in todo:
            obs = dict(
                uid=uid("contribution", r["case"], j),
                case=r["case"],
                group=r["group"],
                index=j,
                share=t["api"] / t["chars"],
                x=t["x"],
            )
            if raw:
                rec = private["full"] if j < 0 else private["windows"][j]
                if rec["chars"] != t["chars"] or rec["api"] != t["api"]:
                    raise ValueError("Different contribution measure")
                obs["text"] = rec["text"]
            yield obs
    if original:
        raise ValueError("Extra private inputs")


def ratios(points, seed, draws=2000):
    """Ratio of two sums, keeping the writer as the resampling unit."""
    if not points:
        return None
    g, numer, denom = zip(*points)
    writers, ix = np.unique(g, return_inverse=True)
    agg = np.column_stack([np.bincount(ix, weights=y) for y in (numer, denom)])
    bot = agg[:, 1].sum()
    if bot <= 0:
        return None
    result = dict(n=len(points), groups=len(writers), value=float(agg[:, 0].sum() / bot))
    if len(writers) > 1:
        resampled = np.concatenate([w @ agg for w in weights(len(writers), draws, seed)])
        good = resampled[:, 1] > 0
        result.update(draws=int(good.sum()), interval=interval(resampled[good, 0] / resampled[good, 1]))
    return result


def study(rows, cal, kind, seed):
    selected = [v for v in rows if (v["index"] < 0) == (kind == "whole")]
    by_session = defaultdict(list)
    by_level = defaultdict(list)
    for q in selected:
        by_session[q["case"]].append(q)
        by_level[bin_label(q["share"])].append(q)
    result = dict(
        observations=len(selected),
        sessions=len(by_session),
        groups=len({v["group"] for v in selected}),
        bands={},
    )
    for band in SPANS:
        cells = by_level[band]
        if cells:
            result["bands"][band] = dict(
                cases=len({r["case"] for r in cells}),
                fraction=float(np.mean([r["share"] for r in cells])),
                score=ratios([(r["group"], r["p"], 1) for r in cells], (seed, band)),
                above_threshold=ratios(
                    [(r["group"], int(r["p"] > cal["high"]), 1) for r in cells], (seed, band)
                ),
            )
    if kind == "whole":
        return result
    low, high, difference, order, slopes = [], [], [], [], []
    for values in by_session.values():
        writer = values[0]["group"]
        x = np.array([r["share"] for r in values])
        p = np.array([r["p"] for r in values])
        if x.min() <= 0.05 and x.max() >= 0.5:
            a, b = float(p[x <= 0.05].mean()), float(p[x >= 0.50].mean())
            low.append((writer, a, 1))
            high.append((writer, b, 1))
            difference.append((writer, b - a, 1))
            order.append((writer, int(b > a) + 0.5 * int(b == a), 1))
        if np.ptp(x) > 0:
            x -= x.mean()
            slopes.append((writer, x @ (p - p.mean()), x @ x))
    result.update(
        low=ratios(low, seed),
        high=ratios(high, seed),
        delta=ratios(difference, seed),
        ordering=ratios(order, seed),
        within_slope=ratios(slopes, (seed, "slope")),
    )
    return result


def summary(engines=transfer.ENGINES):
    out = {}
    for name, d in TASKS.items():
        out[d] = {}
        for engine in engines:
            direct = engine == "direct"
            rows = list(items(name, direct=direct))
            cal = transfer.calibration(d, engine)
            signals = transfer.predictions(name, engine, d, rows)
            for z, r in zip(signals, rows, strict=True):
                r["p"] = calibrated(z, cal)
            report = {"windows": study(rows, cal, "window", d)}
            if direct:
                report["clipped"] = sum(v["clipped"] for v in read(transfer.path(name, engine)))
            else:
                report["whole"] = study(rows, cal, "whole", (d, "whole"))
            out[d][engine] = report
            print(d, engine, report["windows"]["ordering"], flush=True)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["lora", "direct", "summary"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--base")
    a = p.parse_args()
    if a.stage == "summary":
        from threadpoolctl import threadpool_limits

        with threadpool_limits(1):
            save_json(RESULTS / "coauthor.json", summary())
    else:
        import torch

        torch.set_num_threads(4)
        transfer.infer(a.stage, a.device, a.batch, a.base, TASKS, lambda n, raw: items(n, raw, raw))
