"""Compare three independent recommendations with the observed first speaker at each boundary."""

from __future__ import annotations

import argparse
import math
from collections import Counter
from statistics import fmean

import numpy as np
from threadpoolctl import threadpool_limits

from . import meeting_archive as source
from . import meeting_tasks as task
from .catalog import RESULTS, save_json
from .metrics import rand

DRAWS = 4000
FAMILY = len(task.MODELS) * len(source.KINDS)
OUT = RESULTS / "meetings"


def ratio(a, b):
    return a / b if b else None


def actual(row, ms=4000):
    return row["first"] if row["lag"] is not None and row["lag"] <= ms else -1


def listeners(row):
    return tuple(i for i in range(3) if i != row["addressed"])


def target(row, ms=4000):
    return int(actual(row, ms) in listeners(row))


def compare(row, key, ms):
    person = actual(row, ms)
    return int(person != -1 and row[key] == person)


def historical(records, ms):
    taken = [r for r in records if actual(r, ms) != -1]
    n = len(taken)
    out = dict(
        first=n,
        stays=len(records) - n,
        counted=sum(target(r, ms) for r in records),
        rate=ratio(n, len(records)),
        extracted=sum(r["extracted"] for r in taken),
        linked=sum(r["linked"] for r in taken),
        both=sum(r["extracted"] and r["linked"] for r in taken),
    )
    for key in ("recent", "visible", "addressed"):
        available = sum(r[key] != -1 for r in taken)
        hits = sum(compare(r, key, ms) for r in taken)
        out[key] = dict(
            hits=hits,
            available=available,
            among_available=ratio(hits, available),
            of_first=ratio(hits, n) if available else None,
        )
    return out


def overview(records):
    return dict(
        cases=len(records),
        groups=len({r["group"] for r in records}),
        sessions=len({r["meeting"] for r in records}),
        acts=Counter(str(r["act"]) for r in records),
        windows={str(ms): historical(records, ms) for ms in (1000, 2000, 4000)},
    )


def decision(scores):
    (a, b), (c, d) = scores
    # A=wait, B=speak in order one. A=speak, B=wait in order two.
    forward = b - a
    reverse = c - d
    delta = (forward + reverse) / 2
    return dict(
        speak=int(delta > 0),
        delta=delta,
        order1=int(forward > 0),
        order2=int(reverse > 0),
        stable=int(forward * reverse > 0),
        tied=int(delta == 0),
        mass=math.fsum(math.exp(t) for t in (a, b, c, d)) / 2,
    )


def highest(scores, i):
    if i not in range(3):
        raise ValueError("Missing first speaker")
    best = max(scores)
    return int(scores[i] == best) / scores.count(best)


def decisions(row, scores):
    group = {k: [None] * 3 for k in task.goals(row)}
    for ident, goal, j in task.tags(row):
        group[goal][j] = decision(scores[ident])
    return group


def top_summary(records, choices, ms, annotation=None):
    total = first_choice = exclusive = 0
    wins = 0.0
    for row, actions in zip(records, choices, strict=True):
        i = actual(row, ms)
        if i == -1 or (annotation and not row[annotation]):
            continue
        total += 1
        wins += highest([s["delta"] for s in actions], i)
        first_choice += actions[i]["speak"]
        exclusive += int(actions[i]["speak"] and sum(v["speak"] for v in actions) == 1)
    return dict(
        first=total,
        highest=wins,
        rate=ratio(wins, total),
        chose_actual=first_choice,
        exclusive=exclusive,
        exclusive_rate=ratio(exclusive, total),
    )


def count(row, actions, key="speak"):
    return sum(actions[j][key] for j in listeners(row))


def describe(records, choices):
    pooled = [v for actions in choices for v in actions]
    dist = Counter(sum(a["speak"] for a in actions) for actions in choices)
    included = [count(r, a) for r, a in zip(records, choices, strict=True)]
    single = Counter(included)
    chosen = [
        a[r["addressed"]]["speak"] for r, a in zip(records, choices, strict=True) if r["addressed"] != -1
    ]
    n = len(records)
    return dict(
        cases=n,
        speakers=[dist[j] for j in range(4)],
        counted=[single[j] for j in range(len(listeners(records[0])) + 1)],
        counted_mean=fmean(included),
        primary_order_means=[
            fmean(count(r, a, k) for r, a in zip(records, choices, strict=True)) for k in ("order1", "order2")
        ],
        addressed=ratio(sum(chosen), len(chosen)),
        decisions=len(pooled),
        stable=sum(s["stable"] for s in pooled),
        ties=sum(s["tied"] for s in pooled),
        legal_mass=fmean(s["mass"] for s in pooled),
        top={str(ms): top_summary(records, choices, ms) for ms in (1000, 2000, 4000)},
        extracted=top_summary(records, choices, 4000, "extracted"),
        linked=top_summary(records, choices, 4000, "linked"),
        # A correct action set requires all three binary choices to match, even for single-address turns.
        exact_sets=sum(
            all(bool(a[j]["speak"]) == (j == r["first"]) for j in range(3))
            for r, a in zip(records, choices, strict=True)
        ),
    )


def changes(records, main, other):
    # Relative to the unmodified forecast.
    deltas = [
        [o["speak"] - b["speak"] for b, o in zip(baseline, compared, strict=True)]
        for baseline, compared in zip(main, other, strict=True)
    ]
    a = [v for block in deltas for v in block]
    b = [d[r["addressed"]] for r, d in zip(records, deltas, strict=True) if r["addressed"] != -1]
    return dict(
        decisions=len(a),
        to_speak=a.count(1),
        to_wait=a.count(-1),
        changed_cases=sum(any(x) for x in deltas),
        addressed_n=len(b),
        addressed_delta=ratio(sum(b), len(b)),
    )


def effects(records, choices, teams, weights):
    y = np.array([target(r) for r in records], dtype=float)
    model = np.array([count(r, a) for r, a in zip(records, choices, strict=True)], dtype=float)
    delta = model - y
    by_team = np.zeros((len(teams), 2))
    for r, d in zip(records, delta, strict=True):
        by_team[teams[r["group"]]] += (d, 1)
    reps = weights @ by_team
    q = 0.05 / (2 * FAMILY)
    bounds = np.quantile(reps[:, 0] / reps[:, 1], [q, 1 - q])
    group_diff = [a / b for a, b in by_team if b]
    jackknife = [(delta.sum() - a) / (len(delta) - b) for a, b in by_team if 0 < b < len(delta)]
    return dict(
        cases=len(y),
        groups=len(group_diff),
        observed=float(y.mean()),
        recommended=float(model.mean()),
        delta=float(delta.mean()),
        simultaneous=bounds.tolist(),
        equal_team=fmean(group_diff),
        leave_one_team=[float(min(jackknife)), float(max(jackknife))] if jackknife else None,
        one_second=float(model.mean() - fmean(target(r, 1000) for r in records)),
        two_seconds=float(model.mean() - fmean(target(r, 2000) for r in records)),
    )


def study(stage):
    items = task.tasks()
    teams = {t: i for i, t in enumerate(sorted({r["group"] for r in items}))}
    report = dict(version=task.VERSION, history={}, rows=len(items))
    predictions = {}
    if stage == "results":
        predictions = {m: task.results(m, items) for m in task.MODELS}
        report.update(draws=DRAWS, tests=FAMILY, systems={}, primary={})
    weights = rand(task.VERSION, "teams").exponential(size=(DRAWS, len(teams)))
    with threadpool_limits(1):
        for kind in source.KINDS:
            block = [r for r in items if r["kind"] == kind]
            report["history"][kind] = overview(block)
            print(kind, len(block), len({r["group"] for r in block}), flush=True)
            for name, scores in predictions.items():
                v = [decisions(r, scores) for r in block]
                by_goal = {g: [a[g] for a in v] for g in v[0]}
                main = effects(block, by_goal["recommend"], teams, weights)
                report["primary"].setdefault(name, {})[kind] = main
                details = {}
                for g, rows in by_goal.items():
                    details[g] = describe(block, rows)
                    if g != "forecast":
                        details[g]["change"] = changes(block, by_goal["forecast"], rows)
                report["systems"].setdefault(name, {})[kind] = details
                print(name, round(main["delta"], 3), main["simultaneous"], flush=True)
    save_json(OUT / (stage + ".json"), report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["history", "results"])
    study(p.parse_args().stage)
