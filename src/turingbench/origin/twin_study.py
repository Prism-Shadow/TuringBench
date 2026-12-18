"""Single-item accuracy versus following both directions of a cue change."""

from __future__ import annotations

from statistics import fmean

from threadpoolctl import threadpool_limits

from . import twin_tasks as queries
from . import twins
from .catalog import save_json
from .referent_study import DRAWS, collapse, estimate


def scores(y, raw):
    if sorted(y) != [0, 1] or len(raw) != 4:
        raise ValueError("Not an opposite-answer pair")
    sides = [collapse(raw[:2]), collapse(raw[2:])]
    chosen = [s["choice"] for s in sides]
    hits = sum(t == v for t, v in zip(y, chosen, strict=True))
    reversed_hits = [
        int((a > b and correct == 0) or (a < b and correct == 1))
        for (a, b), correct in zip(
            (raw[0], raw[1][::-1], raw[2], raw[3][::-1]), [y[0], y[0], y[1], y[1]], strict=True
        )
    ]
    return dict(
        accuracy=hits / 2,
        both=int(hits == 2),
        one=int(hits == 1),
        neither=int(hits == 0),
        same=int(chosen[0] == chosen[1] != -1),
        robust=int(all(reversed_hits)),
        consistent=fmean(s["consistent"] for s in sides),
        mass=fmean(s["mass"] for s in sides),
        tied=fmean(s["tied"] for s in sides),
        changed=int(chosen[0] != chosen[1] and -1 not in chosen),
    )


def measures(row, predictions):
    answer = {}
    for name, raw in predictions.items():
        result = {m: scores(row["y"], raw[row["pair"], m]) for m in queries.MODES}
        for m, r in result.items():
            for k, value in r.items():
                answer[name + "_" + m + "_" + k] = value
        for k in ("accuracy", "both", "robust"):
            answer[name + "_gain_" + k] = result["full"][k] - result["cue"][k]
    return row["group"], answer


def panel(rows, predictions, k):
    values = [measures(j, predictions) for j in rows]
    result = estimate(values, ("paired-cues", k))
    # Here the independent clusters are the source schema, not the visible wording.
    for old, new in [
        ("groups", "pairs"),
        ("wordings", "groups"),
        ("groups_ci", "pair_ci"),
        ("wordings_ci", "source_ci"),
    ]:
        if old in result:
            result[new] = result.pop(old)
    result["totals"] = {
        key: round(sum(row[key] for _, row in values))
        for key in values[0][1]
        if key.endswith(("_both", "_one", "_neither", "_same", "_changed", "_robust"))
    }
    return result


def study():
    items = queries.labels()
    raw = {name: queries.results(name, items) for name in queries.MODELS}
    panels = {k: [r for r in items if r["section"] == k] for k in twins.SECTIONS}
    panels["zh_static_question"] = [r for r in panels["zh"] if r["same_question"]]
    with threadpool_limits(1):
        results = {k: panel(rows, raw, k) for k, rows in panels.items()}
    save_json(twins.DEST, dict(version=queries.REV, draws=DRAWS, panels=results))
    for k, row in results.items():
        print(k, row["pairs"], row["groups"], [row["average"][m + "_full_both"] for m in raw])


if __name__ == "__main__":
    study()
