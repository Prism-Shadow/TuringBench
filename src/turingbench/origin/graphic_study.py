"""Supplementary properties of CSS and declarative charts, conditional on the same content."""

from __future__ import annotations

import argparse
from collections import Counter
from statistics import mean

import numpy as np

from . import transfer
from .catalog import RESULTS, save_json
from .common import read, uid
from .evidence import calibrated
from .graphic_inputs import DEST, HOLD, PLOT, SYSTEMS, TASKS, WEB
from .metrics import grouped_metrics, paired


def items(name, raw=False):
    if raw:
        raise ValueError("Numerical measures only")
    for r in read(DEST):
        if r["domain"] != TASKS[name]:
            continue
        for s in SYSTEMS:
            v = r["systems"][s]
            for k in ("full", "limited"):
                if k in v:
                    yield dict(uid=uid(name, r["case"], s, k), case=r["case"], system=s, variant=k, x=v[k])


def repetition(groups, layout):
    """Only other themes from different historical author groups can be neighbours."""
    g = np.asarray(groups)
    x = np.asarray(layout, dtype=float)
    valid = g[:, None] != g[None, :]
    if not valid.any() or x.ndim != 2 or len(x) != len(g):
        raise ValueError("No independent comparisons")
    dist = np.abs(x[:, None, :] - x[None, :, :]).mean(axis=2)
    nearest = np.where(valid, dist, np.inf).min(axis=1)
    return dict(
        distance=float(dist[valid].mean()),
        nearest=float(nearest.mean()),
        duplicate=float((nearest == 0).mean()),
    )


def diversity(pairs, system):
    groups = sorted(set(r["group"] for r in pairs))
    if len(groups) < 3:
        return None

    def stats(omit):
        subset = [r for r in pairs if r["group"] != omit]
        h, m = [
            repetition([r["group"] for r in subset], [r["systems"][s]["layout"] for r in subset])
            for s in ("human", system)
        ]
        return {k: dict(human=h[k], model=m[k], difference=m[k] - h[k]) for k in h}

    main = stats(None)
    exclusions = [stats(g) for g in groups]
    for k in main:
        deleted = [v[k]["difference"] for v in exclusions]
        main[k]["difference_range"] = [min(deleted), max(deleted)]
    return main


def analyze(rows, system, d, split):
    pairs = [r for r in rows if all(r["systems"][s]["status"] == "ok" for s in ("human", system))]
    out = dict(
        system=system,
        domain=d,
        split=split,
        total=len(rows),
        status=Counter(r["systems"][system]["status"] for r in rows),
        clipped=sum(bool(r["systems"][system].get("clipped")) for r in rows),
        pairs=len(pairs),
    )
    if not pairs:
        return out
    groups = [r["group"] for r in pairs]
    out["groups"] = len(set(groups))
    if d == WEB:
        out["geometry"] = diversity(pairs, system)
    elif d == PLOT:
        out["same_mark"] = mean(r["systems"]["human"]["mark"] == r["systems"][system]["mark"] for r in pairs)
        out["marks"] = {s: Counter(r["systems"][s]["mark"] for r in pairs) for s in ("human", system)}
    out["checks"] = {}
    for k in sorted(set(pairs[0]["systems"]["human"]["checks"]) - {"paragraphs"}):
        a, b = ([r["systems"][s]["checks"][k] for r in pairs] for s in ("human", system))
        out["checks"][k] = paired(groups, a, b, (d, split, system, k), draws=1000, tests=False)
    return out


def summary():
    full = list(read(DEST))
    comparisons = []
    sensitivity = {"uncapped": [], "shared": []}
    scores = []
    for name, d in TASKS.items():
        examples = list(items(name))
        for split in HOLD:
            records = [r for r in full if r["domain"] == d and r["split"] == split]
            if not records:
                continue
            common = [
                r for r in records if all(r["systems"][s]["status"] == "ok" for s in SYSTEMS if s != "q25")
            ]
            for s in SYSTEMS[1:]:
                complete = [r for r in records if not r["systems"][s].get("clipped")]
                sensitivity["uncapped"].append(analyze(complete, s, d, split))
                if s != "q25":
                    sensitivity["shared"].append(analyze(common, s, d, split))
                stat = analyze(records, s, d, split)
                comparisons.append(stat)
                print(
                    d,
                    split,
                    s,
                    stat["status"],
                    stat.get("same_mark", stat.get("geometry", {}).get("nearest")),
                )
            for engine in ("reference", "lora"):
                cfg = transfer.calibration(d, engine)
                z = transfer.predictions(name, engine, d, examples)
                p = {
                    (r["case"], r["system"], r["variant"]): calibrated(v, cfg)
                    for r, v in zip(examples, z, strict=True)
                }
                for system in SYSTEMS[1:]:
                    for key in ("full", "limited"):
                        pair = ("human", system)
                        subset = [r for r in records if all((r["case"], s, key) in p for s in pair)]
                        if not subset:
                            continue
                        probs = [p[r["case"], s, key] for r in subset for s in pair]
                        groups = [r["group"] for r in subset for _ in pair]
                        stat, _ = grouped_metrics([0, 1] * len(subset), probs, groups, cfg, 1000)
                        scores.append(
                            dict(domain=d, split=split, engine=engine, system=system, variant=key, **stat)
                        )
    save_json(RESULTS / "graphics.json", dict(outcomes=comparisons, scores=scores, sensitivity=sensitivity))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("infer", "summary"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--base")
    p.add_argument("--batch", type=int, default=48)
    a = p.parse_args()
    if a.stage == "infer":
        import torch

        torch.set_num_threads(4)
        transfer.infer("lora", a.device, a.batch, a.base, TASKS, items)
    else:
        from threadpoolctl import threadpool_limits

        with threadpool_limits(1):
            summary()
