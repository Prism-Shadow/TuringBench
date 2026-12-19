"""Reconstruct schedules without reader identifiers, original question text or device metadata."""

from __future__ import annotations

import csv
import itertools
import json
import math
from collections import Counter, defaultdict

from .catalog import DATA, RESULTS, save_json, sha256
from .common import RAW, uid, write

HOME = DATA / "chart-readers"
ROOT = RAW / "chart-history"
BASIC = HOME / "basic.jsonl.gz"
POINTS = HOME / "points.jsonl.gz"
SUMMARY = RESULTS / "chart-readers" / "inputs.json"
BASE = ("barchart", "linechart", "piechart", "scatterplot", "table")
FIELDS = ("Nominal", "Numerical", "Ordinal")
TOPICS = ("CarData", "MovieData")
JOBS = (
    "Anomalies",
    "Cluster",
    "Correlation",
    "Derived",
    "Distribution",
    "Extremum",
    "Filter",
    "Order",
    "Range",
    "Retrieve",
)
SETS = {
    "readValue": ("value_q1",),
    "findExtremum": ("aggregate_q1",),
    "compareAggregatedValue": ("aggregate_avg_q1",),
    "compareValue": ("compareValue_q1_across", "compareValue_q1_within"),
}
CHANNELS = (
    "x y color",
    "x y row",
    "x color y",
    "x size y",
    "color x y",
    "size x y",
    "y x color",
    "y x row",
    "y color x",
    "y size x",
    "color y x",
    "size y x",
)
SPECS = ("HHH_H__W", "HLH_H__W", "LHH_H__W", "LLH_L__W")
TAG = "reader-choice-1"


def simple_jobs():
    return [
        dict(task=t, field=f, topic=z)
        for t, f, z in itertools.product(JOBS, FIELDS, TOPICS)
        if not (f == "Nominal" and t == "Correlation")
    ]


def distributions():
    return [f"{c}_{n}/{s}" for c, n, s in itertools.product((3, 10, 20), (3, 30), SPECS)]


def point_jobs():
    return [dict(task=k, assignment=z) for z in distributions() for names in SETS.values() for k in names]


def key(job):
    return uid(TAG, job)


def bounded(t):
    return min(60, max(0.5, t))


def basic():
    groups = defaultdict(lambda: defaultdict(list))
    missing = empty = 0
    with (ROOT / "gt-basic.csv").open(encoding="utf-8-sig", newline="") as f:
        for item in csv.DictReader(f):
            if not any(item.values()):
                empty += 1
                continue
            c = key(dict(task=item["task"], field=item["x"], topic=item["dataset"]))
            idx = BASE.index(item["visualization"].lower())
            a, r, t = int(item["accuracy"]), int(item["rank"]), float(item["time"])
            if (
                item["y"] != "Numerical"
                or r not in range(1, 6)
                or a not in (0, 100, 10)
                or not (0 < t < math.inf)
            ):
                raise ValueError("Unexpected basic chart observation")
            missing += int(a == 10)
            groups[c][idx].append((a, r, t))
    counts = Counter()
    observations = []
    for job in simple_jobs():
        c = key(job)
        block = groups.pop(c)
        alternatives = []
        if set(block) != set(range(len(BASE))):
            raise ValueError("Missing chart condition")
        for idx in range(len(BASE)):
            records = block[idx]
            n = len(records)
            counts[n] += 1
            alternatives.append(
                dict(
                    n=n,
                    valid=sum(a != 10 for a, r, t in records),
                    hits=sum(a == 100 for a, r, t in records),
                    first=sum(r == 1 for a, r, t in records),
                    ranks=sum(r for a, r, t in records),
                    logtime=math.fsum(math.log(t) for a, r, t in records),
                    bounded=math.fsum(math.log(bounded(t)) for a, r, t in records),
                )
            )
        observations.append(dict(case=c, **job, conditions=alternatives))
    if groups:
        raise ValueError("Unexpected chart combination")
    write(BASIC, observations)
    return dict(
        cells=len(observations),
        observations=sum(k * v for k, v in counts.items()),
        empty=empty,
        invalid_accuracy=missing,
        counts={str(k): v for k, v in counts.items()},
        file=sha256(BASIC),
    )


def channels():
    values = json.loads((ROOT / "uw-specs.json").read_text(encoding="utf-8"))
    if len(values) != len(CHANNELS):
        raise ValueError("Changed chart options")
    for index, v in enumerate(values):
        dims = {data["field"]: k for k, data in v["encoding"].items()}
        spec = " ".join(dims[k] for k in ("Q1", "Q2", "name"))
        if v["mark"] != "point" or v["description"]["id"] != index or spec != CHANNELS[index]:
            raise ValueError("Different channel mapping")


def point_cell(records):
    n = len(records)
    return dict(
        n=n,
        hits=sum(v for v, t in records),
        under30=sum(v and t <= 30000 for v, t in records),
        logtime=round(math.fsum(math.log(t / 1000) for v, t in records), 11),
        bounded=round(math.fsum(math.log(bounded(t / 1000)) for v, t in records), 11),
    )


def points():
    channels()
    people = {}
    strata = defaultdict(set)
    datasets = {}
    schedule = defaultdict(list)
    clocks = Counter()
    total = 0
    with (ROOT / "uw-responses.csv").open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            total += 1
            worker, major, task, z = r["userID"], r["taskGroup"], r["questionName"], r["assignmentID"]
            idx = int(r["specID"])
            if task not in SETS[major] or people.setdefault(worker, (major, z)) != (major, z):
                raise ValueError("Different participant assignment")
            if not 0 <= idx < len(CHANNELS) or r["channel"] != CHANNELS[idx]:
                raise ValueError("Invalid chart code")
            test = f"{r['cardinality']}_{r['nPerCategory']}/{r['Q1_entropy_class']}{r['Q2_entropy_class']}{r['N_entropy_class']}{r['clusteredness_class']}{r['correlation_class']}"
            if test != z or datasets.setdefault(r["dataset"], (idx, z)) != (idx, z):
                raise ValueError("Unmatched point distribution")
            strata[major, z].add(worker)
            correct = int(r["userChoice"] == r["correctOption"])
            if r["isCorrect"] != ("TRUE" if correct else "FALSE"):
                raise ValueError("Wrong accuracy flag")
            t = int(r["completionTime"])
            if t <= 0:
                raise ValueError("Impossible duration")
            clocks["below_half_second"] += int(t < 500)
            clocks["over_60s"] += int(t > 60000)
            schedule[worker, task, idx].append((correct, t))
    records = []
    for group, z in itertools.product(SETS, distributions()):
        ids = sorted(strata.pop((group, z)), key=lambda w: uid(TAG, group, z, w))
        if len(ids) != 20:
            raise ValueError("Expected twenty readers per condition")
        tasks = SETS[group]
        readers = []
        for worker in ids:
            measurements = {}
            for k in tasks:
                data = [point_cell(schedule.pop((worker, k, j))) for j in range(len(CHANNELS))]
                if any(v["n"] != 8 // len(tasks) for v in data):
                    raise ValueError("Missing reader responses")
                measurements[k] = data
            readers.append(measurements)
        # The order is meaningful only within this block. Omit the local worker key.
        records.append(dict(assignment=z, major=group, readers=readers))
    if strata or schedule:
        raise ValueError("Unexpected task")
    write(POINTS, records)
    return dict(
        users=len(people),
        observations=total,
        stimuli=len(datasets),
        strata=len(records),
        cells=len(point_jobs()),
        clocks=clocks,
        file=sha256(POINTS),
    )


def prepare():
    info = dict(version=TAG, basic=basic(), points=points())
    save_json(SUMMARY, info)
    print(info, flush=True)


if __name__ == "__main__":
    prepare()
