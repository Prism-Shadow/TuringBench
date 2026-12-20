"""Counterfactual-only: withhold decisions lacking script- and size-matched training pairs."""

from __future__ import annotations

from statistics import mean

import numpy as np

from . import peers, transfer_review
from .catalog import RESULTS, save_json
from .challenge_pack import MODELS
from .metrics import interval, weights

DRAWS = 2000
OUT = RESULTS / "peer-review.json"
STATS = ("coverage", "error", "human_fp", "detected", "model_as_human", "human_recognized", "among_issued")
H = "human"


def events(choice, supported):
    if choice not in ("human", "model", "uncertain"):
        raise ValueError("Invalid decision")
    return np.array(
        [
            choice == "human",
            choice == "model",
            not supported,
            not supported and choice == "human",
            not supported and choice == "model",
        ],
        int,
    )


def metrics(matrix):
    n, human_pred, model_pred, missing, held_human, held_model = matrix[..., 0, :].T
    n2, other_human, other_model, other_missing, other_held_human, other_held_model = matrix[..., 1, :].T
    if not np.array_equal(n, n2):
        raise ValueError("Unequal sample sizes")

    def rates(good, fp, wrong, detected):
        issued = good + fp + wrong + detected
        errors = fp + wrong
        selective = np.divide(errors, issued, out=np.full_like(errors, np.nan, dtype=float), where=issued > 0)
        return np.column_stack(
            (issued / (2 * n), errors / (2 * n), fp / n, detected / n, wrong / n, good / n, selective)
        )

    return (
        rates(human_pred, model_pred, other_human, other_model),
        rates(
            human_pred - held_human,
            model_pred - held_model,
            other_human - other_held_human,
            other_model - other_held_model,
        ),
    )


def outputs(vector):
    keys = ("n", "human", "model", "missing", "withheld_human", "withheld_model")
    return {name: int(v) for name, v in zip(keys, vector, strict=True)}


def numbers(values):
    return {key: float(v) if np.isfinite(v) else None for key, v in zip(STATS, values, strict=True)}


def compare(groups, h, m, draws):
    ids, index = np.unique(groups, return_inverse=True)
    if not len(ids) or len(h) != len(m) or len(m) != len(groups):
        raise ValueError("Missing observations")
    total = np.zeros((len(ids), 2, 6), int)
    total[:, :, 0] = np.bincount(index)[:, None]
    np.add.at(total[:, 0, 1:], index, h)
    np.add.at(total[:, 1, 1:], index, m)
    counts = total.sum(axis=0)
    old, new = metrics(counts[None, :, :])
    dist = []
    for w in weights(len(ids), draws, "held-peers"):
        a, b = metrics((w @ total.reshape(len(ids), 12)).reshape(len(w), 2, 6))
        dist.append(b - a)
    delta = np.concatenate(dist)
    res = dict(
        input=outputs(counts[1]),
        actual=numbers(old[0]),
        simulated=numbers(new[0]),
        change=numbers(new[0] - old[0]),
        interval={k: interval(vals) for k, vals in zip(STATS, delta.T, strict=True)},
    )
    return outputs(counts[0]), res


def cohort(name, draws):
    d = transfer_review.SETTINGS[name]
    primary = name.startswith("held-")
    keys = (H, *(("ai",) if primary else ()), *MODELS)
    obs = {k: [] for k in keys}
    omitted = {k: 0 for k in keys}
    groups = []
    n = 0
    for r in transfer_review.rows(name):
        if r["split"] != ("test" if primary else "external"):
            continue
        n += 1
        scores = r["scores"]["native"]
        features = r["views"]["native"]
        if set(scores) != set(features) or not set(scores) <= set(keys):
            raise ValueError("Inconsistent answers")
        if set(scores) != set(keys):
            for k in keys:
                omitted[k] += int(k not in scores)
            continue
        groups.append(r["group"])
        for key in keys:
            ok = peers.attach(d, features[key], {})["available"]
            verdict = scores[key]["review"][2]
            obs[key].append(events(verdict, ok))

    results = {}
    counts = None
    for k in keys[1:]:
        human, entry = compare(groups, obs[H], obs[k], draws)
        if counts is not None and counts != human:
            raise ValueError("Inconsistent reference")
        counts = human
        results[k] = entry
    return dict(
        domain=d,
        primary=primary,
        tasks=n,
        missing=omitted,
        complete=len(groups),
        groups=len(set(groups)),
        historical=counts,
        results=results,
    )


def macro(cohorts):
    sets = [r for r in cohorts.values() if r["primary"]]
    if len(sets) != 12:
        raise ValueError("Incomplete textual domain list")

    def average(key, scope, metric):
        values = [r["results"][key][scope][metric] for r in sets]
        return None if None in values else mean(values)

    return {
        m: {mode: {k: average(m, mode, k) for k in STATS} for mode in ("actual", "simulated", "change")}
        for m in ("ai", *MODELS)
    }


def main():
    data = {}
    for name in transfer_review.SETTINGS:
        data[name] = cohort(name, DRAWS)
        print(name, data[name]["complete"], flush=True)
    save_json(OUT, dict(cohorts=data, draws=DRAWS, macro=macro(data)))


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits

    with threadpool_limits(1):
        main()
