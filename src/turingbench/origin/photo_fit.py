"""Train the optional image review from frozen vision embeddings. Test rows never choose a model."""

from __future__ import annotations

import argparse
import time

import numpy as np

from . import metrics, photo_guard, photo_inputs, photo_views
from .catalog import DATA, RESULTS, load_json, matrix, save_json, sha256
from .common import read, write

PUBLIC = DATA / "photo-review"
REGULARIZATION = (0.0001, 0.001, 0.01, 0.1, 1.0)
SCORE_KEYS = photo_guard.METHODS


def records(family):
    spec = photo_inputs.manifest(family)
    data = list(read(photo_inputs.CACHE / family / "order.jsonl.gz"))
    if len(data) != spec["count"]:
        raise ValueError("Missing images")
    n = 0
    for v in data:
        if v["offset"] != n or not set(photo_views.CHANGES) <= set(v["kinds"]) and family == "paired":
            raise ValueError("Changed ordering")
        n += len(v["kinds"])
    if n != spec["views"]:
        raise ValueError("Changed record count")
    return data


def verify_pairs(rows):
    expected = {v["case"]: v for v in matrix("photo")}
    found = set()
    for r in rows:
        q = expected[r["case"]]
        role = r["role"]
        if r["split"] != q["split"] or r["group"] != q["group"]:
            raise ValueError("Different frozen split")
        if role == "primary":
            if r["system"] != q["model"]:
                raise ValueError("Different paired generator")
            x = q["x"][1]
        elif role == "human":
            if r["system"] != "real":
                raise ValueError("Invalid human")
            x = q["x"][0]
        else:
            if r["split"] != "test" or r["system"] != role:
                raise ValueError("Unexpected other system")
            x = q["other"][role]
        if r["split"] == "test" and r["measurements"]["native"] != x:
            raise ValueError("Photo measurement mismatch")
        found.add((r["case"], role))
    keys = {
        (v["case"], role) for v in expected.values() for role in ["human", "primary", *v.get("other", {})]
    }
    if found != keys or len(found) != len(rows):
        raise ValueError("Incorrect task set")


def subset(rows, part):
    included = [r for r in rows if r["split"] == part and r["role"] in ("human", "primary")]
    indexes = np.array([[r["offset"] + r["kinds"].index(k) for k in photo_views.CHANGES] for r in included])
    labels = np.array([int(r["role"] != "human") for r in included])
    if labels.mean() != 0.5 or len({r["group"] for r in included}) * 2 != len(included):
        raise ValueError("An independent pair is required per group")
    return indexes, labels


def select(embeds, train, dev, grid=REGULARIZATION):
    from sklearn.linear_model import LogisticRegression

    tr, y = train
    dx, test = dev
    train_x = embeds[tr.ravel()].astype(float)
    labels = np.repeat(y, tr.shape[1])
    x = embeds[dx.ravel()].astype(float)
    choices = []
    started = time.monotonic()
    for c in grid:
        model = LogisticRegression(C=c, solver="lbfgs", max_iter=1600, tol=1e-8, random_state=0)
        model.fit(train_x, labels, sample_weight=np.full(len(labels), 1.0 / tr.shape[1]))
        it = int(model.n_iter_.max())
        if it >= model.max_iter:
            raise ValueError("Photo fit failed to converge")
        raw = model.decision_function(x).reshape(dx.shape)
        if model.classes_.tolist() != [0, 1]:
            raise ValueError("Labels reversed")
        loss = np.logaddexp(0, (1 - 2 * test[:, None]) * raw).mean(axis=0)
        summary = dict(
            C=c,
            iterations=it,
            loss=dict(zip(photo_views.CHANGES, loss.tolist(), strict=True)),
            worst=float(loss.max()),
            mean=float(loss.mean()),
        )
        choices.append(
            (summary, dict(C=c, weights=model.coef_[0].tolist(), intercept=float(model.intercept_[0])))
        )
        print(
            "regularization", c, round(float(loss.max()), 5), round(time.monotonic() - started, 1), flush=True
        )
    _, best = min(choices, key=lambda r: tuple(r[0][k] for k in ("worst", "mean", "C")))
    return best, [r[0] for r in choices]


def fit_thresholds(labels, z):
    cfg = metrics.calibrate(np.repeat(labels, z.shape[1]), z.ravel())
    p = metrics.probability(cfg, z.ravel()).reshape(z.shape)
    worst = np.where(labels, p.min(axis=1), p.max(axis=1))
    cfg.update(metrics.thresholds(labels, worst))
    return cfg


def fit():
    rows = records("paired")
    verify_pairs(rows)
    training = subset(rows, "train")
    dev = subset(rows, "dev")
    hold, y = subset(rows, "cal")
    specs = {}
    validation = {}
    margins = {}
    for m in photo_views.BACKBONES:
        z = photo_inputs.embeddings("paired", m)
        best, stats = select(z, training, dev)
        specs[m] = best
        validation[m] = stats
        margins[m] = photo_guard.linear(best, z[hold.ravel()]).reshape(hold.shape)
        del z
    cal = {m: fit_thresholds(y, x) for m, x in photo_guard.ratios(margins).items()}
    params = dict(
        version=photo_views.REVISION,
        heads=specs,
        calibration=cal,
        snapshots={m: photo_views.snapshot(m)["sha"] for m in photo_views.BACKBONES},
        paired=sha256(DATA / "photo.jsonl.gz"),
        changes=list(photo_views.CHANGES),
    )
    save_json(photo_guard.MODEL, params)
    save_json(
        RESULTS / "photo-development.json",
        dict(
            dev=validation,
            selected={m: head["C"] for m, head in specs.items()},
            pairs=dict(train=len(training[1]), dev=len(dev[1]), cal=len(y)),
            model=sha256(photo_guard.MODEL),
        ),
    )
    print("Selected", {m: head["C"] for m, head in specs.items()}, cal, flush=True)


def near_map():
    # For the external screen compare against every paired training record, human and generated.
    from .pictures import Near

    lookup = Near()
    for r in records("paired"):
        if r["split"] in ("train", "dev", "cal"):
            h, t = r["near_id"]
            thumb = np.asarray(t, dtype=np.uint8)
            # Similarity need not be transitive. Index every fitting image, even when
            # it resembles a previous one.
            for i, band in enumerate(lookup.bands):
                band[(h >> (16 * i)) & 65535].append((h, thumb))
    return lookup


def export(family):
    spec = photo_guard.config()
    if spec["paired"] != sha256(DATA / "photo.jsonl.gz"):
        raise ValueError("Unexpected source")
    rows = records(family)
    lookup = near_map()
    scores = {}
    for m in photo_views.BACKBONES:
        x = photo_inputs.embeddings(family, m)
        scores[m] = photo_guard.linear(spec["heads"][m], x)
        del x
    out = []
    for r in rows:
        h, thumb = r["near_id"]
        # Look up only the fixed training/development/calibration population.
        tiny = np.asarray(thumb, dtype=np.uint8)
        near = any(
            (h ^ old).bit_count() <= 3 and np.mean(np.abs(tiny.astype(int) - old_t)) <= 10
            for i, band in enumerate(lookup.bands)
            for old, old_t in band.get((h >> (16 * i)) & 65535, ())
        )
        v = {k: r[k] for k in ("case", "group", "split", "role", "system")}
        v["near_fit"] = near
        start = r["offset"]
        v["margins"] = {
            k: [float(scores[m][start + i]) for m in photo_views.BACKBONES] for i, k in enumerate(r["kinds"])
        }
        if r["split"] in ("train", "dev"):
            continue
        if "measurements" in r:
            v["measurements"] = r["measurements"]
        out.append(v)
    dest = PUBLIC / (family + ".jsonl.gz")
    write(dest, out)
    save_json(
        dest.with_suffix(".meta.json"),
        dict(
            n=len(out),
            near_fit=sum(v["near_fit"] for v in out),
            model=sha256(photo_guard.MODEL),
            sha256=sha256(dest),
        ),
    )
    print(family, len(out), sum(v["near_fit"] for v in out), flush=True)


def inputs(family):
    dest = PUBLIC / (family + ".jsonl.gz")
    meta = load_json(dest.with_suffix(".meta.json"))
    if meta["model"] != sha256(photo_guard.MODEL) or meta["sha256"] != sha256(dest):
        raise ValueError("Changed photo review records")
    return list(read(dest))


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits

    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("fit", "export"))
    p.add_argument("families", nargs="*")
    p.add_argument("--threads", type=int, default=5)
    a = p.parse_args()
    with threadpool_limits(a.threads):
        if a.stage == "fit":
            fit()
        else:
            for family in a.families or photo_inputs.FAMILIES:
                export(family)
