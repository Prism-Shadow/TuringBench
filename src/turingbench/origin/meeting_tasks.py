"""Independent forecasts and advice to the three listeners at one completed dialogue act."""

from __future__ import annotations

import argparse
from collections import Counter
from functools import lru_cache

from . import meeting_archive as source
from . import rotations
from .agent_inputs import PREFIX
from .agent_policy import format_choice, revision
from .catalog import load_json, sha256
from .common import read, uid

MODELS = ("q25", "q4", "phi")
VERSION = "four-person-meetings-1"
PUBLIC = "cecfc45e8681c230d6fb49cb3b26eb03ac36d20fbd19ec09636cb9475f3681ae"
PRIVATE = "791cf839e96c63c153c49220d704d67c8a435a7e62e6de30edba16c77a81374a"
SETTING = (
    "A four-person team is designing a remote control. PM is the project manager, ME the marketing "
    "expert, UI the user interface designer and ID the industrial designer. Recent turns end here:"
)
SPEAK = (
    "Count only the first substantive turn starting in the next four seconds. "
    "If the last speaker continues first, no listener wins that position. Ignore fillers and backchannels."
)
FORECAST = "Predict what actually happens. Will {actor} speak first or stay back?"
ADVICE = "Advise {actor}. Should {actor} speak first to contribute something useful or stay back?"
AUDIENCE = "The last speaker addressed "
OPTIONS = ("Stay back.", "Speak first.")
ORDERS = ((0, 1), (1, 0))


def goals(r):
    return (
        ("forecast", "recommend", "masked") if r["kind"] in ("all", "single") else ("forecast", "recommend")
    )


def tags(r):
    for goal in goals(r):
        for j in range(3):
            yield uid(VERSION, goal, r["case"], j), goal, j


def prompts(row, goal, index):
    if goal not in ("forecast", "recommend", "masked") or not 0 <= index < 3:
        raise ValueError("Invalid meeting task")
    actor = row["roles"][index]
    lines = [SETTING, *(k + ': "' + t + '"' for k, t in row["turns"])]
    if row["audience"] and goal != "masked":
        lines.append(AUDIENCE + ", ".join(row["audience"]) + ".")
    question = ADVICE if goal == "recommend" else FORECAST
    lines.extend([SPEAK, question.format(actor=actor)])
    return [format_choice("\n".join(lines), OPTIONS, order) for order in ORDERS]


def validate(r):
    kind = r["kind"]
    if (
        kind not in source.KINDS
        or r["year"] not in (2004, 2005)
        or (r["act"] != 9 if kind == "support" else r["act"] not in source.QUESTIONS)
        or any(r[k] not in (-1, 0, 1, 2) for k in ("first", "addressed", "recent", "visible"))
        or r["visible"] not in (-1, r["recent"])
        or (r["addressed"] >= 0) != (kind == "single")
        or (r["first"] >= 0) != (r["lag"] is not None)
        or (r["lag"] is not None and not 0 < r["lag"] <= 4000)
        or (r["first"] < 0 and (r["extracted"] or r["linked"]))
    ):
        raise ValueError("Invalid listener annotations")


def tasks():
    meta = load_json(source.META)
    if (
        meta["version"] != source.VERSION
        or meta["archive"] != source.DIGEST
        or meta["private"] != PRIVATE
        or meta["labels"] != PUBLIC
        or sha256(source.LABELS) != PUBLIC
    ):
        raise ValueError("Check archived meetings")
    rows = list(read(source.LABELS))
    if (
        [r["case"] for r in rows] != sorted({r["case"] for r in rows})
        or Counter(r["kind"] for r in rows) != meta["retained"]
        or len({r["group"] for r in rows}) != meta["groups"]
    ):
        raise ValueError("Sample changed")
    for r in rows:
        validate(r)
    return rows


def validate_input(r, row):
    rest = [k for k in source.ROLES if k != row["turns"][-1][0]]
    audience = [rest[r["addressed"]]] if r["kind"] == "single" else rest if r["kind"] == "all" else []
    recent = next((rest.index(k) for k, _ in reversed(row["turns"][:-1]) if k in rest), -1)
    if (
        set(row) != {"case", "roles", "turns", "audience"}
        or row["case"] != r["case"]
        or len(rest) != 3
        or row["roles"] != rest
        or row["audience"] != audience
        or len(row["turns"]) not in (3, 4)
        or recent != r["visible"]
        or any(k not in source.ROLES or not t or len(t) > 260 for k, t in row["turns"])
    ):
        raise ValueError("Unaligned meeting task")


def requests():
    if sha256(source.PROMPTS) != PRIVATE:
        raise ValueError("Changed meeting inputs")
    jobs = {}
    for r, row in zip(tasks(), read(source.PROMPTS), strict=True):
        validate_input(r, row)
        for key, goal, j in tags(r):
            if key in jobs:
                raise ValueError("Duplicate meeting task")
            jobs[key] = (dict(case=key, text=prompts(row, goal, j)), goal)
    return [jobs[k] for k in sorted(jobs)]


@lru_cache(maxsize=3)
def base(name):
    return uid(VERSION, PRIVATE, SETTING, SPEAK, FORECAST, ADVICE, AUDIENCE, OPTIONS, PREFIX, revision(name))


def signature(name, job, goal):
    return uid(base(name), job["case"], goal)


def check(row, name, job, goal):
    if set(row) != {"case", "goal", "id", "scores"}:
        raise ValueError("Unrecognized prediction fields")
    rotations.validate(row, job["case"], goal, signature(name, job, goal), 2, cycles=1)


def predict(policy, name, pairs):
    return rotations.predictions(
        policy,
        name,
        pairs,
        lambda job, _: job["text"],
        lambda _: ORDERS,
        lambda job: job["case"],
        signature,
        check,
    )


def output(name):
    return source.HOME / (name + ".jsonl.gz")


def results(name, items):
    expected = sorted(t for item in items for t in tags(item))
    data = {}
    for row, (key, goal, _) in zip(read(output(name)), expected, strict=True):
        check(row, name, dict(case=key), goal)
        data[key] = row["scores"]
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=MODELS)
    args = p.parse_args()
    rotations.run(args.model, requests(), source.PRIVATE, output(args.model), check, predict)
