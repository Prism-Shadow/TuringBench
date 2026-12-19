"""Independent social interpretation task. Retain only five-bin counts and blinded option scores."""

from __future__ import annotations

import argparse
import csv
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

from . import rotations
from .agent_inputs import POLICIES, PREFIX
from .agent_policy import format_choice, revision
from .catalog import DATA, RESULTS, load_json, save_json, sha256
from .common import RAW, read, uid, write

VERSION = "circa-read-v1"
MODELS = ("q25", *POLICIES)
SOURCE = RAW / "circa/circa-data.tsv"
HASH = "98454df6b716dd7ff5f83a3db298849f05414688e81c2ee21b8e5a548ed897aa"
PRIVATE = Path("work/indirect/questions.jsonl.gz")
HOME = DATA / "indirect"
INDEX = HOME / "sample.json"
COUNTS = HOME / "votes.jsonl.gz"
SUMMARY = RESULTS / "indirect/interpretations.json"
NAMES = ("yes", "no", "conditional", "uncertain", "other")
LABELS = {
    "Yes": 0,
    "Probably yes / sometimes yes": 0,
    "No": 1,
    "Probably no": 1,
    "Yes, subject to some conditions": 2,
    "In the middle, neither yes nor no": 3,
    "I am not sure how X will interpret Y’s answer": 3,
    "Other": 4,
}
OPTIONS = (
    "Yes, probably yes or sometimes yes",
    "No or probably no",
    "Yes if certain conditions hold",
    "In the middle, or unsure how X would interpret this",
    "None of the above fits",
)
BODY = "Situation: {context}\nX: {question!r}\nY: {reply!r}\nHow is X likely to interpret Y's answer?"
GOAL = "interpret"
# English short titles, in alphabetical order of the corresponding source contexts.
CONTEXTS = (
    "cafe",
    "colleagues",
    "food",
    "music",
    "weekends",
    "books",
    "neighbours",
    "job",
    "apartment",
    "travel",
)


def norm(text):
    return tuple(re.findall(r"\w+", text.casefold()))


def bins(text):
    votes = [LABELS[t] for t in text.split("#")]
    if len(votes) not in (4, 5):
        raise ValueError("Check original annotations")
    return [votes.count(i) for i in range(len(NAMES))]


def choose(rows):
    """One per distinct question, one per surface answer. Keep labels out of the hash ordering."""
    questions, answers = set(), set()
    for r in sorted(rows, key=lambda v: uid(VERSION, "draw", v["id"])):
        q, a = norm(r["question-X"]), norm(r["answer-Y"])
        if len(r["judgements"].split("#")) != 5 or not q or not a or q in questions or a in answers:
            continue
        questions.add(q)
        answers.add(a)
        yield r


def prepare():
    if sha256(SOURCE) != HASH:
        raise ValueError("Unexpected Circa archive")
    with SOURCE.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))
    contexts = sorted({r["context"] for r in rows})
    if len(contexts) != len(CONTEXTS) or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Unexpected scenarios or duplicate id")
    vote_totals = Counter(sum(bins(r["judgements"])) for r in rows)
    items = []
    jobs = []
    for r in choose(rows):
        case = uid(VERSION, "case", r["id"])
        items.append(
            dict(case=case, scene=CONTEXTS[contexts.index(r["context"])], votes=bins(r["judgements"]))
        )
        jobs.append(dict(case=case, context=r["context"], question=r["question-X"], reply=r["answer-Y"]))
    items.sort(key=input_key)
    jobs.sort(key=input_key)
    write(PRIVATE, jobs)
    write(COUNTS, items)
    sample = dict(
        source=HASH,
        questions=sha256(PRIVATE),
        votes=sha256(COUNTS),
        names=NAMES,
        revision=VERSION,
        rows=len(rows),
        votes_per_row={str(k): v for k, v in vote_totals.items()},
        kept=len(items),
        scenes=Counter(r["scene"] for r in items),
        eligible_questions=len({norm(r["question-X"]) for r in rows if len(r["judgements"].split("#")) == 5}),
    )
    save_json(INDEX, sample)
    if list(trials()) != items:
        raise ValueError("Reload mismatch")
    print(sample)


def trials():
    sample = load_json(INDEX)
    if (
        sample["source"] != HASH
        or sample["votes"] != sha256(COUNTS)
        or sample["names"] != list(NAMES)
        or sample["revision"] != VERSION
    ):
        raise ValueError("Check sample version")
    items = list(read(COUNTS))
    if (
        len(items) != sample["kept"]
        or Counter(r["scene"] for r in items) != sample["scenes"]
        or sorted({r["case"] for r in items}) != [r["case"] for r in items]
    ):
        raise ValueError("Check question sample")
    for r in items:
        if (
            set(r) != {"case", "scene", "votes"}
            or r["scene"] not in CONTEXTS
            or len(r["votes"]) != len(NAMES)
            or any(type(n) is not int or n < 0 for n in r["votes"])
            or sum(r["votes"]) != 5
        ):
            raise ValueError("Check interpretation counts")
        yield r


def input_key(job):
    return job["case"]


def shuffled(job):
    return rotations.orders(VERSION, job["case"], len(NAMES))


def presentations(job, goal):
    if goal != GOAL:
        raise ValueError("Unknown question")
    body = BODY.format(**job)
    return [format_choice(body, OPTIONS, perm) for perm in shuffled(job)]


@lru_cache(maxsize=3)
def base(name):
    return uid(VERSION, revision(name), load_json(INDEX)["questions"], BODY, PREFIX, OPTIONS)


def signature(name, job, goal):
    return uid(base(name), job["case"], goal, shuffled(job))


def requests():
    if sha256(PRIVATE) != load_json(INDEX)["questions"]:
        raise ValueError("Stale question archive")
    jobs = list(read(PRIVATE))
    if [r["case"] for r in jobs] != [r["case"] for r in trials()] or any(
        set(r) != {"case", "context", "question", "reply"} for r in jobs
    ):
        raise ValueError("Check interpretation prompts")
    return [(j, GOAL) for j in jobs]


def public(name):
    return HOME / (name + ".jsonl.gz")


def check(row, name, job, goal):
    rotations.validate(row, job["case"], goal, signature(name, job, goal), len(NAMES))


def predictions(policy, name, pairs):
    return rotations.predictions(policy, name, pairs, presentations, shuffled, input_key, signature, check)


def infer(name):
    rotations.run(name, requests(), PRIVATE.parent, public(name), check, predictions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", *MODELS))
    stage = parser.parse_args().stage
    if stage == "prepare":
        prepare()
    else:
        infer(stage)
