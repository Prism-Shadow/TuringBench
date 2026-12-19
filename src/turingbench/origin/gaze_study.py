"""Conditional forecasts of the next viewing region. Inference is clustered by site, conditional on 11 viewers."""

from __future__ import annotations

import argparse
from collections import Counter

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax

from . import gaze_archive as data
from .catalog import save_json, sha256
from .common import SEED

RIDGE = 0.02
BOOT = 5000
CENTER = 7
AXES = tuple(data.WINDOWS)


def fit(x, y, held):
    """Multinomial conditional choice; features and standardization fitted on other sites only."""
    mean = x.mean(axis=(0, 1))
    scale = x.std(axis=(0, 1))
    scale[scale < 1e-8] = 1
    x = (x - mean) / scale
    held = (held - mean) / scale

    def loss(w):
        logp = log_softmax(x @ w, axis=1)
        grad = ((np.exp(logp) - y)[:, :, None] * x).sum(axis=1).mean(axis=0)
        return -float((logp * y).sum(axis=1).mean()) + RIDGE * 0.5 * (w @ w), grad + RIDGE * w

    out = minimize(
        loss,
        np.zeros(x.shape[-1]),
        method="L-BFGS-B",
        jac=True,
        options={"ftol": 1e-13, "gtol": 1e-9, "maxiter": 500},
    )
    if not out.success or not np.all(np.isfinite(out.x)):
        raise ValueError("Site-held-out model failed to converge")
    return softmax(held @ out.x, axis=1)


def crossfit(rows, target):
    raw = np.asarray([r["measurements"] for r in rows], dtype=float)
    within = raw - raw.mean(axis=1, keepdims=True)
    x = np.concatenate((np.tile(np.eye(data.COUNT), (len(rows), 1, 1)), raw, abs(within)), axis=-1)
    design = np.full_like(target, np.nan)
    prior = np.full_like(target, np.nan)
    folds = np.asarray([r["fold"] for r in rows])
    for f in sorted(set(folds)):
        test = folds == f
        if set(r["group"] for r in rows if r["fold"] == f) & set(r["group"] for r in rows if r["fold"] != f):
            raise ValueError("Site split between folds")
        for i in range(target.shape[1]):
            y = target[~test, i]
            prior[test, i] = y.mean(axis=0)
            design[test, i] = fit(x[~test], y, x[test])
    return {"position": prior, "design": design}


def truth(rows):
    return np.asarray([[r["windows"][s]["grid"] for s in AXES] for r in rows], dtype=float) / (
        data.PEOPLE * data.STEPS
    )


def replacement(rows, same_fold=False):
    panel = np.asarray([r["panel"] for r in rows])
    group = np.asarray([r["group"] for r in rows])
    fold = np.asarray([r["fold"] for r in rows])
    ok = (panel[:, None] == panel) & (group[:, None] != group)
    if same_fold:
        ok &= fold[:, None] == fold
    n = ok.sum(axis=1, keepdims=True)
    if not np.all(n > 0):
        raise ValueError("Cannot replace a page without repeating a site")
    return ok / n


def weights(rows):
    groups, inv = np.unique([r["group"] for r in rows], return_inverse=True)
    x = np.random.default_rng(SEED + 701).multinomial(
        len(groups), np.full(len(groups), 1 / len(groups)), size=BOOT
    )
    return x[:, inv].astype(float)


def collect(rows, target, predictions):
    peer = np.asarray([[r["windows"][s]["other_hit"] for s in AXES] for r in rows])
    pos = (data.hits(predictions["position"]) * target).sum(axis=2)
    baseline = (data.hits(predictions["design"]) * target).sum(axis=2)
    mismatch = replacement(rows)
    within = replacement(rows, True)
    stats = {"other_ten": {"hit": peer, "over_position": peer - pos, "over_design": peer - baseline}}
    for name, p in predictions.items():
        if p.shape != target.shape or not np.allclose(p.sum(axis=-1), 1) or not np.all((0 <= p) & (p <= 1)):
            raise ValueError("Invalid forecast distribution")
        choices = data.hits(p)
        hit = (choices * target).sum(axis=-1)
        scores = np.einsum("itc,jtc->ijt", target, choices)
        # For each held page i and time t, use the predictions of the other pages j.
        alt = (scores * mismatch[:, :, None]).sum(axis=1)
        alt_in_fold = (scores * within[:, :, None]).sum(axis=1)
        swap = (choices[:, ::-1] * target).sum(axis=2)
        stats[name] = dict(
            hit=hit,
            over_position=hit - pos,
            over_design=hit - baseline,
            over_peers=hit - peer,
            square=((target - p) ** 2).sum(axis=-1),
            shuffled=alt,
            over_shuffled=hit - alt,
            shuffled_fold=alt_in_fold,
            over_shuffled_fold=hit - alt_in_fold,
            swapped=swap,
            over_swapped=hit - swap,
            order_change=np.broadcast_to(
                (1.0 - (choices[:, 0] * choices[:, 1]).sum(axis=-1))[:, None], hit.shape
            ),
        )
    return stats


def summarize(rows, target, predictions, stats):
    groups = Counter(r["group"] for r in rows)
    ww = weights(rows)
    output = {}
    for panel in ["all", "native", *data.PANELS, "site_mean"]:
        valid = np.asarray(
            [
                1 / float(groups[r["group"]])
                if panel == "site_mean"
                else float(
                    (tuple(r["size"]) == data.SIZE) if panel == "native" else panel in ("all", r["panel"])
                )
                for r in rows
            ]
        )
        mask = valid > 0
        w = ww * valid[None, :]
        w = w[w.sum(axis=1) > 0]
        if len(w) < BOOT * 0.99:
            raise ValueError("Unstable site subset")
        w = w / w.sum(axis=1, keepdims=True)
        normalized = valid / valid.sum()
        table = {}
        for source, vals in stats.items():
            names = list(vals)
            values = np.stack(list(vals.values()), axis=-1)
            a = np.concatenate((values, values.mean(axis=1, keepdims=True)), axis=1).reshape(len(rows), -1)
            mean = (normalized @ a).reshape(3, -1)
            ci = np.quantile(w @ a, [0.025, 0.975], axis=0).reshape(2, 3, -1)
            table[source] = {
                slot: {
                    field: [float(mean[j, i]), float(ci[0, j, i]), float(ci[1, j, i])]
                    for i, field in enumerate(names)
                }
                for j, slot in enumerate((*AXES, "average"))
            }

        def region(x):
            return {k: list(map(float, normalized @ x[:, j])) for j, k in enumerate(AXES)}

        mass = {name: region(p) for name, p in predictions.items()}
        top = {name: region(data.hits(p)) for name, p in predictions.items()}
        output[panel] = dict(
            pages=int(mask.sum()),
            sites=len({r["group"] for r, ok in zip(rows, mask, strict=True) if ok}),
            observed=region(target),
            probabilities=mass,
            choices=top,
            estimates=table,
        )
    return output


def baseline(rows):
    obs = truth(rows)
    pred = dict(
        uniform=np.full_like(obs, 1 / data.COUNT),
        center=np.broadcast_to(np.eye(data.COUNT)[CENTER], obs.shape),
        **crossfit(rows, obs),
    )
    return obs, pred


def run(step):
    rows = data.checked()
    deps = dict(archive=data.DIGEST, screens=sha256(data.DATA))
    obs, pred = baseline(rows)
    controls = {}
    if step == "summary":
        from . import gaze_predict

        for name in gaze_predict.LABELS:
            deps[name] = sha256(data.OUT / (name + ".jsonl.gz"))
            pred[name], flat, controls[name] = gaze_predict.read_votes(name, rows)
            pred["blank_" + name] = np.broadcast_to(flat, obs.shape)
    stats = collect(rows, obs, pred)
    results = summarize(rows, obs, pred, stats)
    for k, t in results["all"]["estimates"].items():
        print(k, *[round(t[j]["hit"][0], 5) for j in (*AXES, "average")], flush=True)
    save_json(
        data.OUT / (step + ".json"),
        dict(sources=deps, replicates=BOOT, features=list(data.FEATURES), controls=controls, panels=results),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=("baseline", "summary"))
    run(p.parse_args().step)
