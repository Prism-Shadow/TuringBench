"""Vary the observation scheme on two human-only cohorts, holding the event count fixed."""

from __future__ import annotations

import argparse
import gc

import numpy as np

from . import actions, games, team_scores, team_study, teams
from .catalog import DATA, load_json, save_json, schema, sha256, vector
from .common import read, rng, write

VERSION = "censored-waits-v1"
DATASET = DATA / "team-gaps.jsonl.gz"
META = teams.FOLDER / "gaps-readings.json"
CACHE = teams.FOLDER / "gaps-readings.jsonl.gz"
SUMMARY = teams.FOLDER / "gaps.json"
LEVELS = (25, 50, 75, 90, 100)
VIEWS = ("prefix", "span", *(str(x) for x in LEVELS))
COHORTS = (teams.HH19, teams.HH20)


def filters(events, n, case, seat):
    run = rng(VERSION, case, seat)
    marks = [run.random() for _ in events]
    indices = {}
    for percent in LEVELS:
        active = [
            i for i, (e, r) in enumerate(zip(events, marks, strict=True)) if e[0] != "W" or r >= percent / 100
        ]
        if len(active) < n:
            raise ValueError("Lost non-wait actions")
        indices[str(percent)] = active[:n]
    last = indices["100"][-1]
    indices["prefix"] = list(range(n))
    indices["span"] = sorted(run.sample(range(last), n - 1)) + [last]
    return indices


def cohort(name, originals):
    cols = schema(teams.D)["columns"]
    length = cols.index("n_events")
    c = teams.columns(name)
    for meta, order in teams.sessions(c, name):
        case = meta["case"]
        if case not in originals:
            continue
        before = originals.pop(case)
        if before["cohort"] != name or any(before[k] != meta[k] for k in ("seat", "group")):
            raise ValueError("Changed seat order")
        seq = teams.continuous(c, order)
        size = min(400, len(seq["state"]))
        for k in (0, 1):
            events = games.player_view(seq, range(size), meta["seat"] ^ k)["events"]
            reference = before["signals"]["active"][k]
            n = int(reference[length])
            if not 30 <= n <= 80:
                raise ValueError("Changed eligibility filter")
            idx = filters(events, n, case, k)
            spans = {t: ids[-1] + 1 for t, ids in idx.items()}
            x = {
                t: vector(cols, actions.game(dict(events=[events[i] for i in ids]))) for t, ids in idx.items()
            }
            if x["100"] != reference:
                raise ValueError("Changed all-active observations")
            yield dict(case=case, seat=k, group=meta["group"], cohort=name, n=n, span=spans, x=x)


def eligible():
    return {
        r["case"]: r
        for r in read(teams.DATASET)
        if r["cohort"] in COHORTS and set(r["signals"]) == set(teams.SHAPES)
    }


def generate():
    originals = eligible()
    for c in COHORTS:
        yield from cohort(c, originals)
        gc.collect()
    if originals:
        raise ValueError("Missing team")


def validate():
    before = eligible()
    remaining = {(k, s) for k in before for s in (0, 1)}
    cols = schema(teams.D)["columns"]
    length, wait = cols.index("n_events"), cols.index("wait")
    for row in read(DATASET):
        case, seat, n = row["case"], row["seat"], row["n"]
        old = before[case]
        remaining.remove((case, seat))
        spans, vals = row["span"], row["x"]
        if (
            row["group"] != old["group"]
            or row["cohort"] != old["cohort"]
            or set(spans) != set(VIEWS)
            or set(vals) != set(VIEWS)
            or vals["100"] != old["signals"]["active"][seat]
            or vals["100"][wait] != 0
            or any(len(x) != len(cols) or x[length] != n for x in vals.values())
        ):
            raise ValueError("Invalid treatment matching")
        extent = [spans[t] for t in VIEWS if t != "span"]
        if (
            spans["span"] != spans["100"]
            or extent[0] != n
            or extent != sorted(extent)
            or extent[-1] > min(400, old["length"])
        ):
            raise ValueError("Bad observation length")
        waits = [vals[t][wait] for t in VIEWS if t != "span"]
        if waits != sorted(waits, reverse=True):
            raise ValueError("Non-nested treatment")
        yield row
    if remaining:
        raise ValueError("Missing team record")


def queries(rows):
    vectors = {}
    for r in rows:
        for v in r["x"].values():
            if vectors.setdefault(team_scores.key(v), v) != v:
                raise ValueError("Non-unique table key")
    return sorted(vectors.items())


def identity():
    return dict(team_scores.sources(), treatment=sha256(DATASET), design=VERSION)


def report(rows, engine, predictions, prior):
    b = team_study.Bootstrap(rows)
    wait = schema(teams.D)["columns"].index("wait")
    scores = {k: [team_study.endpoint(r["x"][k], engine, predictions) for r in rows] for k in VIEWS}

    def positive(k):
        return np.array([int(z["label"] == "model") for z in scores[k]])

    measures = {}
    for k, values in scores.items():
        measures[k] = dict(
            positive=b.prevalence(positive(k)),
            uncertain=b.prevalence([v["label"] == "uncertain" for v in values]),
            mean_wait=float(np.mean([r["x"][k][wait] for r in rows])),
            mean_span=float(np.mean([r["span"][k] for r in rows])),
            minus_prefix=b.prevalence(positive(k) - positive("prefix")),
        )
    drift = None
    if engine == "lora":
        baseline = [team_study.endpoint(r["x"]["100"], engine, prior) for r in rows]
        diff = [abs(p["p"] - q["p"]) for p, q in zip(baseline, scores["100"], strict=True)]
        drift = dict(
            changed=sum(p["label"] != q["label"] for p, q in zip(baseline, scores["100"], strict=True)),
            mean_abs=float(np.mean(diff)),
            max_abs=max(diff),
        )
    return dict(
        n=len(rows),
        groups=len(b.labels),
        mean_length=float(np.mean([r["n"] for r in rows])),
        methods=measures,
        drift=drift,
        minus_span=b.prevalence(positive("100") - positive("span")),
    )


def summary():
    meta = load_json(META)
    rows = list(validate())
    scores = {v["id"]: v for v in read(CACHE)}
    if (
        meta["sources"] != identity()
        or sha256(CACHE) != meta["sha256"]
        or len(scores) != meta["n"]
        or sorted(scores) != [k for k, x in queries(rows)]
    ):
        raise ValueError("Unknown team scores")
    prior = team_scores.replay()
    out = {
        c: {e: report([r for r in rows if r["cohort"] == c], e, scores, prior) for e in ("lora", "reference")}
        for c in COHORTS
    }
    save_json(SUMMARY, dict(record=sha256(META), original=sha256(team_scores.META), estimates=out))
    for c, data in out.items():
        print(
            c, data["lora"]["n"], {k: m["positive"]["numerator"] for k, m in data["lora"]["methods"].items()}
        )


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits

    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "infer", "summary"])
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()
    if args.stage == "prepare":
        write(DATASET, generate())
        print("Different tables", len(queries(validate())))
    elif args.stage == "infer":
        team_scores.run(args.device, args.batch, queries(validate()), identity(), CACHE, META)
    else:
        with threadpool_limits(limits=1):
            summary()
