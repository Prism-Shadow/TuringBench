"""Evaluate model recommendations against historical ratings, keeping the original survey panels."""

from __future__ import annotations

from collections import Counter
from itertools import combinations, product
from statistics import fmean

import numpy as np

from . import pun_choice as choice
from .agent_policy import revision
from .catalog import save_json, sha256
from .common import read
from .metrics import paired
from .puns import INDEX, METRICS, NAMES, OUTPUT, trials
from .puns_study import outcome, subset
from .rotations import consensus

DEST = OUTPUT / "selection.json"
READERS = tuple(f"{model}_{k}" for model, k in product(choice.MODELS, choice.GOALS))


def decisions(items):
    results = {}
    for name in choice.MODELS:
        required = product(sorted(items, key=lambda r: r["case"]), choice.GOALS)
        for row, (job, t) in zip(read(choice.public(name)), required, strict=True):
            choice.check(row, name, job, t)
            v = consensus(row["scores"], choice.shuffled(job))
            results.setdefault(job["case"], {})[name + "_" + t] = v
    return results


def stability(items, dec):
    out = {}
    for name in READERS:
        votes = [dec[r["case"]][name] for r in items]
        counts = Counter(NAMES[rec["choice"]] for rec in votes)
        out[name] = dict(
            n=len(votes),
            picks=counts,
            letter_wins=np.sum([v["letter_wins"] for v in votes], axis=0).tolist(),
            orientation_agree=sum(x["clockwise"] == x["reversed"] for x in votes),
            mean_mass=fmean(x["legal_mass"] for x in votes),
            unanimous=sum(max(x["design_wins"]) == 2 * len(NAMES) for x in votes),
            blank=sum(x["choice"] in row["blank"] for row, x in zip(items, votes, strict=True)),
            ties=sum(x["margin"] == 0 for x in votes),
        )
    cross = {}
    for m in choice.MODELS:
        cross[m] = {}
        for a, b in combinations(choice.GOALS, 2):
            cross[m][a + "_vs_" + b] = sum(
                row["same_as"][dec[row["case"]][m + "_" + a]["choice"]]
                != row["same_as"][dec[row["case"]][m + "_" + b]["choice"]]
                for row in items
            )
    return dict(cases=len(items), strategies=out, different_text=cross)


def same_text(row, i, vals):
    same = row["same_as"]
    return fmean(v for j, v in enumerate(vals) if same[j] == same[i])


def profile(rows, dec, d, part):
    matrix = [[outcome(r, d, j) for j in range(len(NAMES))] for r in rows]
    groups = [r["group"] for r in rows]
    controls = {
        "uniform": [fmean(v) for v in matrix],
        "human": [v[-1] for v in matrix],
        "best": [max(v) for v in matrix],
    }
    out = {}
    for name in READERS:
        indices = [dec[row["case"]][name]["choice"] for row in rows]
        values = [r[j] for j, r in zip(indices, matrix, strict=True)]
        same = [same_text(row, i, v) for row, i, v in zip(rows, indices, matrix, strict=True)]
        picks = Counter(NAMES[i] for i in indices)
        relative = {}
        for k, ref in controls.items():
            p = paired(groups, ref, values, [choice.VERSION, d, part], tests=False)
            relative[k] = {field: p[field] for field in ("diff", "interval")}
        out[name] = dict(
            mean=fmean(values),
            pooled_duplicates=fmean(same),
            best_or_tied=sum(x == y for x, y in zip(values, controls["best"], strict=True)),
            picks=picks,
            minus=relative,
        )
    return dict(
        tasks=len(rows),
        pages=len(set(groups)),
        strategies=out,
        controls={k: fmean(v) for k, v in controls.items()},
    )


def summary():
    rows = list(trials())
    choices = decisions(rows)
    panels = {
        t: {d: profile(subset(rows, d, t), choices, d, t) for d in METRICS}
        for t in ("recorded", "complete", "shared_complete")
    }
    stable = stability(rows, choices)
    stable_shared = stability(subset(rows, "pun", "shared_complete"), choices)
    origins = {m: dict(file=sha256(choice.public(m)), revision=revision(m)) for m in choice.MODELS}
    save_json(
        DEST,
        dict(
            inventory=sha256(INDEX),
            models=origins,
            panels=panels,
            stability=stable,
            complete_stability=stable_shared,
            choices=choices,
        ),
    )
    print("Blinded comparisons:", len(choices), len(choices) * len(READERS) * 2 * len(NAMES))


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        summary()
