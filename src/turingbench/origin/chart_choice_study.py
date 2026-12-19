"""Report what historical readers did with designs chosen independently by frozen models."""

from __future__ import annotations

from collections import Counter
from itertools import product

import numpy as np

from .agent_policy import revision
from .catalog import RESULTS, load_json, save_json, sha256
from .chart_choice import GOALS, MODELS, check, public, requests, shuffled
from .chart_readers import (
    BASE,
    BASIC,
    CHANNELS,
    POINTS,
    SETS,
    SUMMARY,
    TAG,
    TOPICS,
    distributions,
    key,
    point_jobs,
    simple_jobs,
)
from .common import read, uid
from .rotations import consensus

OUTPUT = RESULTS / "chart-readers" / "choices.json"
REPEATS = 1000
MEASURES = ("accuracy", "seconds", "bounded_seconds", "accurate_by_30s")
BASIC_MEASURES = MEASURES[:3] + ("rank", "first", "accuracy_if_error", "accuracy_if_correct")
REFS = ("other_topic_rank", "other_topic_accuracy", "other_topic_speed")
LEARN = ("fixed_accuracy", "fixed_speed", "task_accuracy", "task_speed")
READERS = tuple(f"{model}_{goal}" for model, goal in product(MODELS, GOALS))


def collect():
    decisions = {}
    cases = requests()
    for model in MODELS:
        for row, (job, goal) in zip(read(public(model)), cases, strict=True):
            check(row, model, job, goal)
            record = decisions.setdefault(key(job), {})
            name = f"{model}_{goal}"
            if name in record:
                raise ValueError("Repeated chart recommendation")
            record[name] = consensus(row["scores"], shuffled(job))
    return decisions


def stability(decisions, jobs, options):
    n = len(options)
    items = [decisions[key(job)] for job in jobs]
    result = {}
    for name in READERS:
        rows = [item[name] for item in items]
        result[name] = dict(
            counts={k: sum(r["choice"] == i for r in rows) for i, k in enumerate(options)},
            orientation_agree=sum(r["clockwise"] == r["reversed"] for r in rows),
            letter_wins=np.sum([r["letter_wins"] for r in rows], axis=0).tolist(),
            individual_agree=sum(r["design_wins"][r["choice"]] for r in rows) / (len(rows) * 2 * n),
            unanimous=sum(max(r["design_wins"]) == 2 * n for r in rows),
            mean_mass=float(np.mean([r["legal_mass"] for r in rows])),
            ties=sum(r["margin"] == 0 for r in rows),
        )
    changes = {
        m: sum(row[m + "_accuracy"]["choice"] != row[m + "_speed"]["choice"] for row in items) for m in MODELS
    }
    return dict(cases=len(items), designs=options, goal_changes=changes, strategies=result)


def convert(values, measures):
    x = np.array(values, dtype=float, copy=True)
    x[..., 1:3] = np.exp(x[..., 1:3])
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("Invalid measures")
    return dict(zip(measures, x.tolist(), strict=True))


def averages(samples, methods, measures):
    return {m: convert(x, measures) for m, x in zip(methods, samples, strict=True)}


def basic_values(col):
    n = col["n"]
    valid = col["valid"]
    if not 0 <= col["hits"] <= valid <= n or not 0 < valid:
        raise ValueError("Invalid chart denominator")
    return [
        col["hits"] / valid,
        col["logtime"] / n,
        col["bounded"] / n,
        col["ranks"] / n,
        col["first"] / n,
        col["hits"] / n,
        (col["hits"] + n - valid) / n,
    ]


def basic(decisions):
    jobs = simple_jobs()
    data = {}
    for job, row in zip(jobs, read(BASIC), strict=True):
        if key(job) != row["case"] or any(row[k] != v for k, v in job.items()):
            raise ValueError("Different chart task")
        a = np.asarray([basic_values(r) for r in row["conditions"]])
        if a.shape != (len(BASE), len(BASIC_MEASURES)):
            raise ValueError("Missing basic condition")
        data[key(job)] = a
    methods = ("uniform", *REFS, *READERS)
    base = {}
    outcomes = []
    for job in jobs:
        k = key(job)
        (other,) = [t for t in TOPICS if t != job["topic"]]
        train = data[key(dict(job, topic=other))]
        candidates = [int(train[:, 3].argmin()), int(train[:, 0].argmax()), int(train[:, 1].argmin())]
        base[k] = dict(zip(REFS, candidates, strict=True))
        picks = candidates + [decisions[k][m]["choice"] for m in READERS]
        outcomes.append(np.vstack([data[k].mean(axis=0), data[k][picks]]))
    outcomes = np.stack(outcomes)

    def mean(topic=None, task=None):
        mask = [
            i
            for i, j in enumerate(jobs)
            if (topic is None or j["topic"] == topic) and (task is None or j["task"] == task)
        ]
        tasks = Counter(jobs[i]["task"] for i in mask)
        weights = [1 / tasks[jobs[i]["task"]] for i in mask]
        return averages(np.average(outcomes[mask], axis=0, weights=weights), methods, BASIC_MEASURES)

    return dict(
        learning=base,
        pooled=mean(),
        by_topic={t: mean(topic=t) for t in TOPICS},
        by_task={t: mean(task=t) for t in sorted(set(j["task"] for j in jobs))},
        stability=stability(decisions, jobs, BASE),
    )


def point_values(col):
    n = col["n"]
    if n not in (4, 8) or not 0 <= col["under30"] <= col["hits"] <= n:
        raise ValueError("Invalid point reading summary")
    return [col["hits"] / n, col["logtime"] / n, col["bounded"] / n, col["under30"] / n]


def point_blocks():
    blocks = {}
    for (major, assignment), row in zip(product(SETS, distributions()), read(POINTS), strict=True):
        if (major, assignment) != (row["major"], row["assignment"]):
            raise ValueError("Unexpected distribution")
        data = {}
        for task in SETS[major]:
            a = np.asarray([[point_values(x) for x in r[task]] for r in row["readers"]])
            if a.shape != (20, len(CHANNELS), len(MEASURES)):
                raise ValueError("Missing reader observations")
            data[task] = a
        blocks[major, assignment] = data
    return blocks


def learn(blocks):
    # Keep the two comparison subtasks together so the four main tasks have equal weight.
    estimates = {k: {t: a[:10].mean(axis=0) for t, a in data.items()} for k, data in blocks.items()}
    common = np.mean([np.mean(list(data.values()), axis=0) for data in estimates.values()], axis=0)
    output = {}
    for group, tasks in SETS.items():
        for t in tasks:
            v = np.mean([estimates[group, z][t] for z in distributions()], axis=0)
            ids = [
                int(common[:, 0].argmax()),
                int(common[:, 1].argmin()),
                int(v[:, 0].argmax()),
                int(v[:, 1].argmin()),
            ]
            output[t] = dict(zip(LEARN, ids, strict=True))
    return output


def point_outcomes(blocks, decisions, rules=None):
    arrays = []
    for (_, z), by_task in blocks.items():
        sub = []
        for t, a in by_task.items():
            k = key(dict(task=t, assignment=z))
            strategies = [] if rules is None else [rules[t][m] for m in LEARN]
            picks = strategies + [decisions[k][m]["choice"] for m in READERS]
            observations = a if rules is None else a[10:]
            sub.append(
                np.concatenate([observations.mean(axis=1, keepdims=True), observations[:, picks, :]], axis=1)
            )
        arrays.append(np.mean(sub, axis=0))
    return np.stack(arrays)


def draws(data, repeats=REPEATS):
    # Same multiplicity for every recommendation, metric and paired comparison for a reader.
    strata, n, methods, dims = data.shape
    gen = np.random.default_rng(int(uid(TAG, "bootstrap", n), 16))
    counts = gen.multinomial(n, np.ones(n) / n, size=(repeats, strata))
    samples = counts.reshape(repeats, -1) @ data.reshape(strata * n, methods * dims) / (strata * n)
    return np.concatenate([data.mean(axis=(0, 1))[None], samples.reshape(repeats, methods, dims)])


def bands(values):
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("Invalid bootstrap values")
    readings = np.vstack([values[0], np.quantile(values[1:], [0.025, 0.975], axis=0)]).T
    return dict(zip(MEASURES, readings.tolist(), strict=True))


def point_report(data, methods, repeats=REPEATS):
    values = draws(data, repeats)
    values[:, :, 1:3] = np.exp(values[:, :, 1:3])
    details = {}
    for j, name in enumerate(methods):
        ref = {}
        for i, base in enumerate(methods):
            if base not in ("uniform", *LEARN) or i == j or name == "uniform":
                continue
            diff = values[:, j] - values[:, i]
            ref[base] = bands(diff)
        details[name] = dict(values=bands(values[:, j]), minus=ref)
    major = data.reshape(len(SETS), len(distributions()), *data.shape[1:]).mean(axis=(1, 2))
    return dict(
        readers=int(data.shape[0] * data.shape[1]),
        pooled=details,
        by_task={g: averages(x, methods, MEASURES) for g, x in zip(SETS, major, strict=True)},
    )


def points(decisions, repeats=REPEATS):
    blocks = point_blocks()
    rules = learn(blocks)
    full = point_outcomes(blocks, decisions)
    half = point_outcomes(blocks, decisions, rules)
    return dict(
        learning=rules,
        stability=stability(decisions, point_jobs(), CHANNELS),
        full=point_report(full, ("uniform", *READERS), repeats),
        held_out=point_report(half, ("uniform", *LEARN, *READERS), repeats),
    )


def summary():
    inputs = load_json(SUMMARY)
    if (
        inputs["version"] != TAG
        or inputs["basic"]["file"] != sha256(BASIC)
        or inputs["points"]["file"] != sha256(POINTS)
    ):
        raise ValueError("Mismatched reader data")
    choices = collect()
    if set(choices) != {key(job) for job in simple_jobs() + point_jobs()}:
        raise ValueError("Missing decision")
    stats = dict(
        version=TAG,
        sampling_rounds=REPEATS,
        source=sha256(SUMMARY),
        models={m: dict(revision=revision(m), file=sha256(public(m))) for m in MODELS},
        basic=basic(choices),
        points=points(choices),
        decisions=choices,
    )
    save_json(OUTPUT, stats)
    print(
        "Chart recommendation cases",
        len(choices),
        "presentations",
        sum(len(shuffled(job)) for job, _ in requests()) * len(MODELS),
        flush=True,
    )


if __name__ == "__main__":
    summary()
