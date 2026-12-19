"""Contrast a repetition rule with frozen systems under precisely matched utterances."""

from __future__ import annotations

import argparse
import math
from collections import Counter, defaultdict
from statistics import fmean

import numpy as np
from threadpoolctl import threadpool_limits

from . import referent_tasks as task
from . import referents as corpus
from .catalog import save_json
from .metrics import rand

DRAWS = 2000


def pick(delta):
    return 0 if delta > 0 else 1 if delta < 0 else -1


def collapse(scores):
    (a, b), (c, d) = scores
    margins = (a - b, d - c)
    score = sum(margins) / 2
    return dict(
        choice=pick(score),
        consistent=int(pick(a - b) == pick(d - c) != -1),
        mass=sum(math.exp(t) for t in (a, b, c, d)) / 2,
        tied=int(score == 0),
    )


def measures(row, raw):
    y = row["y"]
    data = dict(
        nearest=int(y == row["nearest"]),
        most=int(y == row["most"]),
        previous_contains=int(row["distance"] == 1),
        rounds=row["depth"],
        lag=row["distance"],
    )
    for model, saved in raw.items():
        answers = {k: collapse(saved[ident]) for ident, k in task.tags(row)}
        for k, t in answers.items():
            choice = t["choice"]
            acc = int(choice == y)
            data[f"{model}_{k}"] = acc
            for f in ("consistent", "mass", "tied"):
                data[f"{model}_{k}_{f}"] = t[f]
        full = data[model + "_full"]
        data[model + "_over_recent"] = full - data["nearest"]
        for k in ("previous", "blank"):
            data[model + "_over_" + k] = full - data[f"{model}_{k}"]
            data[model + "_changes_" + k] = int(answers[k]["choice"] != answers["full"]["choice"])
        data[model + "_stable_correct"] = int(full and answers["full"]["consistent"])
    return data


def combined(block, scores, raw):
    unit = {k: fmean(v[k] for v in scores) for k in scores[0]}
    if len(block) == 2:
        for model, saved in raw.items():
            indices = [{goal: key for key, goal in task.tags(t)} for t in block]
            for goal in task.GOALS:
                key = f"{model}_{goal}"
                correct = sum(t[key] for t in scores)
                choices = [collapse(saved[j[goal]])["choice"] for j in indices]
                unit[key + "_two"] = int(correct == 2)
                unit[key + "_one"] = int(correct == 1)
                unit[key + "_zero"] = int(correct == 0)
                unit[key + "_same"] = int(choices[0] == choices[1] != -1)
                if goal == "blank" and (choices[0] != choices[1] or correct > 1):
                    raise ValueError("Blind questions leaked pair direction")
            unit[f"{model}_two_gain"] = unit[f"{model}_full_two"] - unit[f"{model}_previous_two"]
    return unit


def estimate(rows, scenario):
    result = dict(groups=len(rows), wordings=len(set(r[0] for r in rows)))
    if not rows:
        return result
    cols = tuple(rows[0][1])
    data = np.asarray([[z[k] for k in cols] for _, z in rows], float)
    if not np.isfinite(data).all():
        raise ValueError("Nonfinite results")
    result["average"] = dict(zip(cols, data.mean(axis=0).tolist(), strict=True))
    for kind in ("groups", "wordings"):
        if result[kind] < 20:
            continue
        n = result[kind]
        clusters = (
            np.arange(len(data))
            if kind == "groups"
            else np.unique([r[0] for r in rows], return_inverse=True)[1]
        )
        mat = np.zeros((n, len(cols) + 1))
        np.add.at(mat, clusters, np.column_stack([data, np.ones(len(data))]))
        w = rand("referent-v1", scenario, kind).multinomial(n, np.full(n, 1 / n), DRAWS)
        draws = w @ mat
        q = np.quantile(draws[:, :-1] / draws[:, -1:], [0.025, 0.975], axis=0)
        result[kind + "_ci"] = dict(zip(cols, q.T.tolist(), strict=True))
    return result


def summarize(items, raw, language, kind):
    units = defaultdict(list)
    for q in items:
        if q["kind"] == kind and q["language"] == language:
            units[q["group"]].append(q)
    grouped = defaultdict(list)
    cases = []
    topics = Counter()
    for _, block in sorted(units.items()):
        topics[block[0]["topic"]] += 1
        scores = [measures(q, raw) for q in block]
        result = combined(block, scores, raw)
        cases.extend(scores)
        categories = ["all"]
        if kind == "both":
            categories.append("recent" if result["nearest"] else "earlier")
        else:
            key = sum(q["distance"] == 1 for q in block)
            categories.append("previous_" + str(key))
        for k in categories:
            grouped[k].append((block[0]["wording"], result))
    panels = {k: estimate(rows, (language, kind, k)) for k, rows in grouped.items()}
    totals = {k: int(sum(v[k] for v in cases)) for k in cases[0] if not k.endswith("_mass")}
    answer = dict(cases=len(cases), units=len(units), topics=dict(topics), counts=totals, panels=panels)
    if kind == "both" and {"recent", "earlier"} <= panels.keys():
        answer["balanced"] = {
            tag: (panels["recent"]["average"][tag] + panels["earlier"]["average"][tag]) / 2
            for tag in ("nearest", "most", *[m + "_full" for m in raw])
        }
    return answer


def study(stage):
    items = task.tasks()
    predictions = {m: task.results(m, items) for m in task.MODELS} if stage == "models" else {}
    report = dict(draws=DRAWS, stage=stage, version=corpus.VERSION)
    with threadpool_limits(1):
        for language in ("zh", "en"):
            report[language] = {k: summarize(items, predictions, language, k) for k in ("paired", "both")}
            print(language, [(k, v["cases"], v["units"]) for k, v in report[language].items()], flush=True)
    save_json(corpus.SUMMARY / (stage + ".json"), report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["baseline", "models"])
    study(p.parse_args().stage)
