"""Compare the visual planning tests on explicit, publicly reproducible geometry."""

from __future__ import annotations

import argparse
from statistics import mean

import numpy as np

from . import conference as corpus
from . import conference_design as design
from . import review_metrics, transfer, vision_tasks
from .catalog import save_json
from .classify import artifacts, input_flags
from .common import rng, uid, write
from .decision import decide
from .evidence import calibrated
from .metrics import paired

N = corpus.LAYERS
GRID = vision_tasks.GRID
LATTICE = np.array([(x, y) for y in range(GRID + 1) for x in range(GRID + 1)], dtype=float)
GENERATORS = vision_tasks.GENERATORS


def intersections(a, b):
    """All pairs of boxes. Coordinates and sizes are fractions of the page."""
    top = np.maximum(a[:, None, :2], b[None, :, :2])
    bottom = np.minimum(a[:, None, :2] + a[:, None, 2:], b[None, :, :2] + b[None, :, 2:])
    return np.maximum(bottom - top, 0).prod(axis=2)


def greedy(wh, fixed):
    """One pass in descending heading priority. No access to original text positions."""
    used = fixed.copy()
    out = []
    for w, h in wh:
        points = LATTICE / GRID * [1 - w, 1 - h]
        options = np.column_stack((points, np.tile([w, h], (len(points), 1))))
        cost = intersections(options, used).sum(axis=1)
        index = int(np.argmin(cost))
        used = np.vstack((used, options[index]))
        out.append(LATTICE[index])
    return np.array(out)


def choices(r, decoded):
    moving = np.asarray(r["moving"])
    wh = moving[:, 2:]
    free = np.maximum(1 - wh, 0)
    snap = np.rint(np.clip(moving[:, :2] / np.maximum(1e-7, free), 0, 1) * GRID)
    fixed = np.asarray(r["fixed"])
    g = rng("acl-uniform", r["case"])
    random = np.array([g.choices(range(GRID + 1), k=2 * N) for _ in range(32)]).reshape(32, N, 2)
    result = {"snapped": [snap], "uniform": random, "greedy": [greedy(wh, fixed)]}
    for model in GENERATORS:
        result[model] = [decoded[model][r["case"], k]["grid"] for k in range(2)]
    return result, free


def evaluate(moving, fixed, figures, positions):
    wh = moving[:, 2:]
    pos = np.atleast_3d(np.array(positions, dtype=float))
    if pos.shape[1:] != (N, 2) or np.any(pos < 0) or np.any(pos + wh > 1.00001):
        raise ValueError("Out of canvas placement")
    area = wh.prod(axis=1).sum()
    a = np.concatenate((pos, np.broadcast_to(wh, pos.shape)), axis=2)
    flat = a.reshape(-1, 4)
    fixed_overlap = intersections(flat, fixed).sum(axis=1).reshape(-1, N).sum(axis=1) / area
    overlap = np.zeros(len(pos))
    for i in range(N):
        for j in range(i):
            left = np.maximum(pos[:, i], pos[:, j])
            right = np.minimum(pos[:, i] + wh[i], pos[:, j] + wh[j])
            overlap += np.maximum(0, right - left).prod(axis=1) / area
    pictures = intersections(flat, figures).sum(axis=1).reshape(-1, N).sum(axis=1) / area
    # Share of moved elements with a left or right edge aligned to the same edge of fixed text.
    left = np.abs(flat[:, None, 0] - fixed[None, :, 0])
    right = np.abs((flat[:, 0] + flat[:, 2])[:, None] - (fixed[:, 0] + fixed[:, 2])[None, :])
    align = (np.minimum(left, right).min(axis=1) <= 0.01).reshape(-1, N).mean(axis=1)
    return dict(
        text_overlap=fixed_overlap + overlap,
        among_moved=overlap,
        with_fixed=fixed_overlap,
        figure_overlap=pictures,
        aligned=align,
        dominant_y=pos[:, 0, 1] + 0.5 * wh[0, 1],
        position_mae=np.abs(pos - moving[:, :2]).mean(axis=(1, 2)),
    )


def metrics(r, decoded):
    a = np.asarray(r["moving"])
    b = np.asarray(r["fixed"])
    pics = np.asarray(r["figures"]).reshape(-1, 4)
    grids, free = choices(r, decoded)
    results = {}
    audit = {}
    for key in ("original", *grids):
        positions = a[None, :, :2] if key == "original" else np.asarray(grids[key]) / GRID * free
        indicators = evaluate(a, b, pics, positions)
        results[key] = {k: float(v.mean()) for k, v in indicators.items()}
        if key in GENERATORS:
            pair = [decoded[key][r["case"], i] for i in (0, 1)]
            audit[key] = dict(
                agreement=float(
                    np.mean(np.all(np.asarray(grids[key][0]) == np.asarray(grids[key][1]), axis=1))
                ),
                identical=bool(np.array_equal(grids[key][0], grids[key][1])),
                mae=float(np.abs(positions[0] - positions[1]).mean()),
                legal=mean(v["valid"] for v in pair),
                mass=mean(v["mass"] for v in pair),
            )
    return dict(case=r["case"], group=r["group"], author=r["author"], metrics=results, audit=audit)


def contrasts(results, by, draws=1000):
    out = []
    groups = [v[by] for v in results]
    systems = ("snapped", "uniform", "greedy", *GENERATORS)
    for label in systems:
        for base in ("original", "snapped"):
            if base == label:
                continue
            for indicator in sorted(results[0]["metrics"][label]):
                human = [v["metrics"][base][indicator] for v in results]
                model = [v["metrics"][label][indicator] for v in results]
                values = paired(
                    groups, human, model, ("acl-pages", by, label, base, indicator), draws=draws, tests=False
                )
                values["reference_mean"] = values.pop("human")
                values["comparison_mean"] = values.pop("ai")
                values["comparison_higher"] = values.pop("ai_higher")
                out.append(dict(groups_by=by, reference=base, comparison=label, measure=indicator, **values))
    return out


def provider(name, raw=False):
    d = name.removeprefix("conference-")
    if raw or d not in design.DOMAINS:
        raise ValueError("Unsupported page type")
    for v in corpus.records(d):
        yield dict(uid=uid(name, v["case"]), x=v["x"])


def detector(d, inputs):
    name = "conference-" + d
    s, ref, configs, _ = artifacts(d)
    data = list(provider(name))
    out = {}
    for engine in ("reference", "lora"):
        cal = configs[engine]
        z = transfer.predictions(name, engine, d, data)
        probabilities = [calibrated(v, cal) for v in z]
        choice = [
            decide(cal, p, p, input_flags(r["x"], s, ref, configs))[0]
            for r, p in zip(data, probabilities, strict=True)
        ]
        stats, _ = review_metrics.decisions([0] * len(inputs), choice, [q["group"] for q in inputs])
        out[engine] = dict(
            n=len(data),
            mean_probability=mean(probabilities),
            fpr=mean(p > cal["high"] for p in probabilities),
            **stats,
        )
    return out


def summary(d):
    rows = corpus.records(d)
    decoded = {m: design.outputs(d, m) for m in GENERATORS}
    results = [metrics(r, decoded) for r in rows]
    write(corpus.REPORT / (d + ".jsonl.gz"), results)
    audit = {
        m: {
            k: mean(v["audit"][m][k] for v in results)
            for k in ("agreement", "identical", "mae", "legal", "mass")
        }
        for m in GENERATORS
    }
    tests = contrasts(results, "group") + contrasts(results, "author")
    save_json(corpus.REPORT / (d + ".json"), dict(tests=tests, diagnostics=audit, detector=detector(d, rows)))
    for v in tests:
        if v["groups_by"] == "group" and v["reference"] == "original" and v["measure"] == "text_overlap":
            print(d, v["comparison"], v["reference_mean"], v["comparison_mean"], v["interval"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("infer", "summary"))
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--device", default="cuda")
    p.add_argument("--base")
    opt = p.parse_args()
    if opt.stage == "infer":
        import torch

        torch.set_num_threads(4)
        transfer.infer(
            "lora", opt.device, opt.batch, opt.base, {"conference-" + d: d for d in design.DOMAINS}, provider
        )
    else:
        from threadpoolctl import threadpool_limits

        with threadpool_limits(1):
            for d in design.DOMAINS:
                summary(d)
