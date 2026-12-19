"""Study-level summaries only for historical writing classes. No text or individual keys exported."""

from __future__ import annotations

import argparse
import math
from collections import Counter, defaultdict
from statistics import fmean

from . import learner_inputs as source
from .catalog import RESULTS, load_json, save_json, sha256
from .common import uid
from .routes import MIN_CONFIDENCE

VERSION = "learner-contrast-1"
FOLDER = RESULTS / "learner"
FACTS = FOLDER / "totals.json"
SUMMARY = FOLDER / "summary.json"
VIEWS = ("auto", "fixed", "prefix")
MIN_WRITERS = 25
FIELDS = ("model", "uncertain", "human", "probability", "above90", "clipped", "low_route")
WEIGHTS = ("writer", "task")


def decisions(row, items, reader=None):
    if reader is None:
        from .short_study import evaluate

        reader = evaluate
    output = []
    if len(items) != 1 + int(row["versions"] > 1) or len(items) != len(row["marker"]):
        raise ValueError("Unmatched edition")
    for idx, (calls, route) in enumerate(zip(items, row["routes"], strict=True)):
        required = {"auto", "fixed"} | ({"prefix"} if route["units"] >= source.UNITS else set())
        if set(calls) != required:
            raise ValueError("Changed inputs")
        values = {}
        for view, item in calls.items():
            auto = view == "auto"
            d = route["domain"] if auto else source.DOMAIN
            confidence = route["confidence"] if auto else None
            expected = source.UNITS if view == "prefix" else route["units"]
            if item["desc"][0] != expected:
                raise ValueError("Mismatched submission length")
            p, _, result, _ = reader("review", d, item, confidence)
            if result not in ("model", "human", "uncertain") or not 0 <= p <= 1:
                raise ValueError("Unrecognized review response")
            reasons = dict(
                model=int(result == "model"),
                human=int(result == "human"),
                uncertain=int(result == "uncertain"),
                probability=p,
                above90=int(p >= 0.9),
                clipped=int(item["clipped"]),
                low_route=int(auto and confidence < MIN_CONFIDENCE),
            )
            if reasons["low_route"] and not reasons["uncertain"]:
                raise ValueError("Uncertain assignment should block a directional claim")
            values[view] = dict(**reasons, label=result, units=expected, route=d)
        output.append(values)
    return dict(
        case=row["case"],
        writer=row["writer"],
        task=row["task"],
        level=row["level"],
        genre=row["genre"],
        marker=row["marker"],
        changed=row["changed"],
        editions=output,
    )


def group_moments(pairs):
    return dict(
        groups=len(pairs),
        nn=sum(n * n for n, y in pairs),
        yy=math.fsum(y * y for n, y in pairs),
        yn=math.fsum(n * y for n, y in pairs),
        nonzero=sum(y != 0 for _, y in pairs),
    )


def totals(rows, values, axes=WEIGHTS, kind="rate"):
    if not rows or len(values) != len(rows):
        raise ValueError("Missing observations")
    record = dict(n=len(rows), total=math.fsum(values), kind=kind)
    for axis in axes:
        groups = defaultdict(list)
        for r, v in zip(rows, values, strict=True):
            groups[r[axis]].append(v)
        record[axis] = group_moments([(len(a), math.fsum(a)) for a in groups.values()])
    if record["writer"]["groups"] < MIN_WRITERS:
        raise ValueError("Too few writers to release a cell")
    return record


def index_by(rows, field):
    d = defaultdict(list)
    for r in rows:
        d[r[field]].append(r)
    return d


def enough(rows):
    return len({v["writer"] for v in rows}) >= MIN_WRITERS


def first(r, view):
    return r["editions"][0][view]


def exposures(rows, view):
    data = [first(r, view) for r in rows]
    result = {k: totals(rows, [z[k] for z in data]) for k in FIELDS}
    by_writer = index_by(rows, "writer")
    authors = [dict(writer=k) for k in by_writer]
    flags = [[first(r, view)["model"] for r in rs] for rs in by_writer.values()]
    result["writer_average"] = totals(authors, [fmean(f) for f in flags], ("writer",))
    result["ever"] = totals(authors, [max(f) for f in flags], ("writer",))
    return dict(records=len(rows), mean_units=fmean(r["units"] for r in data), measures=result)


def strata(rows, view):
    conditions = {"all": rows, "without_marker": [r for r in rows if not r["marker"][0]]}
    for genre in source.GENRES.values():
        conditions[genre] = [r for r in rows if r["genre"] == genre]
    for level in source.LEVELS:
        group = [r for r in rows if r["level"] == level]
        conditions["level_" + str(level)] = group
        for genre in source.GENRES.values():
            conditions[f"{genre}_{level}"] = [r for r in group if r["genre"] == genre]
    return {k: exposures(v, view) for k, v in conditions.items() if enough(v)}


def repeated(rows, view):
    groups = index_by(rows, "writer")
    selected = [
        sorted(v, key=lambda r: uid(VERSION, "order", r["case"]))[:5] for v in groups.values() if len(v) >= 5
    ]
    if len(selected) < MIN_WRITERS:
        return {}
    units = [dict(writer=r[0]["writer"]) for r in selected]
    return {
        str(n): totals(
            units, [max(first(r, view)["model"] for r in items[:n]) for items in selected], ("writer",)
        )
        for n in range(1, 6)
    }


def difference(rows, pre, post):
    measures = {}
    for k in ("model", "uncertain", "probability"):
        before = [z[k] for z in pre]
        after = [z[k] for z in post]
        measures[k + "_before"] = totals(rows, before)
        measures[k + "_after"] = totals(rows, after)
        measures[k + "_change"] = totals(
            rows, [y - x for x, y in zip(before, after, strict=True)], kind="change"
        )
    labels = Counter(a["label"] + "_" + b["label"] for a, b in zip(pre, post, strict=True))
    for k, op in (
        ("new", lambda a, b: b["model"] > a["model"]),
        ("lost", lambda a, b: a["model"] > b["model"]),
        ("reversed", lambda a, b: {a["label"], b["label"]} == {"human", "model"}),
        ("rerouted", lambda a, b: a["route"] != b["route"]),
    ):
        measures[k] = totals(rows, [int(op(a, b)) for a, b in zip(pre, post, strict=True)])
    return dict(transitions=labels, measures=measures)


def revisions(rows, view):
    possible = [r for r in rows if len(r["editions"]) == 2 and view in r["editions"][1]]
    samples = {
        "all": possible,
        "changed": [r for r in possible if r["changed"]],
        "without_marker": [r for r in possible if not any(r["marker"])],
    }
    for level in source.LEVELS:
        samples[f"level_{level}"] = [r for r in possible if r["level"] == level]
    return {
        name: difference(items, [first(r, view) for r in items], [r["editions"][1][view] for r in items])
        for name, items in samples.items()
        if enough(items)
    }


def progression(rows, view):
    groups = {writer: index_by(items, "level") for writer, items in index_by(rows, "writer").items()}
    result = {}
    for a, b in ((3, 4), (4, 5)):
        keep = [(w, g) for w, g in groups.items() if a in g and b in g]
        if len(keep) < MIN_WRITERS:
            continue
        authors = [dict(writer=w) for w, _ in keep]
        changes = {}
        for k in ("model", "uncertain", "probability"):
            pre = [fmean(first(r, view)[k] for r in g[a]) for _, g in keep]
            post = [fmean(first(r, view)[k] for r in g[b]) for _, g in keep]
            changes[k + "_before"] = totals(authors, pre, ("writer",))
            changes[k + "_after"] = totals(authors, post, ("writer",))
            changes[k + "_change"] = totals(
                authors, [y - x for x, y in zip(pre, post, strict=True)], ("writer",), "change"
            )
        result[f"{a}_{b}"] = changes
    return result


def facts(rows):
    answer = {}
    for name in VIEWS:
        keep = [r for r in rows if name in r["editions"][0]]
        answer[name] = dict(
            first=strata(keep, name),
            multiple=repeated(keep, name),
            edits=revisions(keep, name),
            stages=progression(keep, name),
        )
    for a, b in (("auto", "fixed"), ("fixed", "prefix")):
        keep = [r for r in rows if b in r["editions"][0]]
        answer[a + "_to_" + b] = difference(keep, [first(r, a) for r in keep], [first(r, b) for r in keep])
    routes = defaultdict(list)
    for row in rows:
        routes[first(row, "auto")["route"]].append(row)
    answer["routes"] = {name: exposures(items, "auto") for name, items in routes.items() if enough(items)}
    return answer


def collect():
    info = source.verify()
    rows = [decisions(r, o) for r, o in source.passages()]
    if (
        len({r["case"] for r in rows}) != info["cohort"]["kept"]
        or len(index_by(rows, "writer")) != info["cohort"]["writers"]
    ):
        raise ValueError("Missing records")
    save_json(
        FACTS, dict(version=VERSION, cohort=info["cohort"], source=info["signature"], facts=facts(rows))
    )


def cluster(summary, n, p, bounds):
    g = summary["groups"]
    if not 0 <= summary["nonzero"] <= g <= n or summary["nn"] < n or summary["nn"] > n * n:
        raise ValueError("Impossible cluster count")
    if g < 2:
        return dict(groups=g, se=None, interval=None)
    s = math.fsum([summary["yy"], -2 * p * summary["yn"], p * p * summary["nn"]])
    if s < -1e-7:
        raise ValueError("Inconsistent cluster moments")
    se = math.sqrt(max(0, s) * g / (g - 1)) / n
    ci = None
    # Grouped normal approximations collapse with zero events or a single influential writer.
    if g >= MIN_WRITERS and se > 1e-10 and summary["nonzero"] >= 5:
        ci = [max(bounds[0], p - 1.96 * se), min(bounds[1], p + 1.96 * se)]
    return dict(groups=g, nonzero=summary["nonzero"], se=se, interval=ci)


def estimate(t):
    n, y = t["n"], t["total"]
    bounds = {"rate": (0, 1), "change": (-1, 1)}[t["kind"]]
    if n < MIN_WRITERS or t["writer"]["groups"] < MIN_WRITERS or not bounds[0] <= y / n <= bounds[1]:
        raise ValueError("Unexpected estimand")
    p = y / n
    return dict(n=n, total=y, estimate=p, **{a: cluster(t[a], n, p, bounds) for a in WEIGHTS if a in t})


def summarize(item):
    if not isinstance(item, dict):
        return item
    if set(item) >= {"kind", "total", "writer", "n"}:
        return estimate(item)
    return {k: summarize(v) for k, v in item.items()}


def summary():
    data = load_json(FACTS)
    if data["version"] != VERSION or data["source"]["version"] != source.VERSION:
        raise ValueError("Changed source")
    out = summarize(data["facts"])
    for view in VIEWS:
        for group, part in out[view]["first"].items():
            stats = part["measures"]
            if sum(stats[k]["total"] for k in ("model", "uncertain", "human")) != part["records"]:
                raise ValueError("Missing decision")
        multiple = out[view]["multiple"]
        if multiple:
            counts = [multiple[str(i)]["total"] for i in range(1, 6)]
            if counts != sorted(counts):
                raise ValueError("Non-monotone cumulative risk")
        result = out[view]["first"]["all"]["measures"]
        print(
            view, result["model"]["total"], result["model"]["n"], result["ever"]["total"], result["ever"]["n"]
        )
    save_json(SUMMARY, dict(source=sha256(FACTS), cohort=data["cohort"], views=out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["collect", "summary"])
    args = parser.parse_args()
    if args.stage == "collect":
        collect()
    else:
        summary()
