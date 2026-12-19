"""Within-task and within-response comparisons for three separate reader surveys."""

from __future__ import annotations

from itertools import chain, combinations
from statistics import fmean

from .catalog import save_json, sha256
from .consistency import holm
from .metrics import paired
from .puns import INDEX, METRICS, NAMES, OUTPUT, TAG, trials

REPORT = OUTPUT / "ratings.json"
SETS = ("recorded", "complete", "shared", "shared_complete")


def subset(rows, d, part):
    if part not in SETS:
        raise ValueError("Unknown rating subset")
    return [
        r
        for r in rows
        if d in r["ratings"]
        and ("shared" not in part or set(r["ratings"]) == set(METRICS))
        and ("complete" not in part or not r["blank"])
    ]


def numeric(d, value, minimum=False):
    if d == "pun":
        return int(value == 1)
    if d == "fun" and not value:
        return 1 if minimum else None
    return value


def grades(r, d, k, *, minimum=False, distinct=False):
    items = r["ratings"][d]
    output = []
    for one in items:
        values = [numeric(d, v[k], minimum) for v in one]
        kept = [x for x in values if x is not None]
        if kept:
            output.extend([fmean(kept)] if distinct else kept)
    return output


def outcome(r, d, k, **options):
    values = grades(r, d, k, **options)
    return fmean(values) if values else 0.0


def compare_pairs(pairs):
    data = list(pairs)
    return dict(
        n=len(data),
        higher=sum(x > y for x, y in data),
        same=sum(x == y for x, y in data),
        lower=sum(x < y for x, y in data),
    )


def direct(rows, d, k):
    for row in rows:
        for vote in chain.from_iterable(row["ratings"][d]):
            left, right = numeric(d, vote[k]), numeric(d, vote[-1])
            if left is not None and right is not None:
                yield left, right


def measure(data, d, k):
    available = [grades(r, d, k) for r in data]
    counts = [len(a) for a in available]
    pairs = [(x, y) for a in available for x, y in combinations(a, 2)]
    return dict(
        mean=fmean(fmean(a) if a else 0 for a in available),
        min_one=fmean(outcome(r, d, k, minimum=True) for r in data),
        distinct_readers=fmean(outcome(r, d, k, distinct=True) for r in data),
        no_rating=counts.count(0),
        na=len(data) * METRICS[d][1] - sum(counts),
        no_sentence=sum(k in r["blank"] for r in data),
        tied_reader_pairs=sum(x == y for x, y in pairs),
        reader_pairs=len(pairs),
    )


def results(data, d, part):
    stats = {name: measure(data, d, k) for k, name in enumerate(NAMES)}
    ref = [outcome(r, d, -1) for r in data]
    groups = [r["group"] for r in data]
    contrasts = {}
    for k, name in enumerate(NAMES[:-1]):
        v = [outcome(r, d, k) for r in data]
        z = paired(groups, ref, v, [TAG, d, part], tests=part == "recorded")
        z["option"] = z.pop("ai")
        z["higher_fraction"] = z.pop("ai_higher")
        z["comparisons"] = compare_pairs(zip(v, ref, strict=True))
        z["same_ballot"] = compare_pairs(direct(data, d, k))
        contrasts[name] = z
    return dict(
        tasks=len(data),
        pages=len(set(groups)),
        duplicates=sum(len(set(r["same_as"])) < len(NAMES) for r in data),
        scores=stats,
        versus_human=contrasts,
    )


def summary():
    rows = list(trials())
    out = {part: {d: results(subset(rows, d, part), d, part) for d in METRICS} for part in SETS}
    tests = [v for t in out["recorded"].values() for v in t["versus_human"].values()]
    for r, p in zip(tests, holm([x["p"] for x in tests]), strict=True):
        r["p_holm"] = p
    other = {}
    for d in METRICS:
        data = subset(rows, d, "recorded")
        # A response value of 1 signals "yes". Show the full recoding check as well.
        if d == "pun":
            other["yes_if_two"] = {k: 1 - v["mean"] for k, v in out["recorded"][d]["scores"].items()}
        print(d, len(data), [round(v["mean"], 4) for v in out["recorded"][d]["scores"].values()])
    save_json(REPORT, dict(inventory=sha256(INDEX), measures=out, checks=other, tests=len(tests)))


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        summary()
