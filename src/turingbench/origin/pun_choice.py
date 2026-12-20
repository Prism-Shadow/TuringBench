"""Blinded choice between 2019 candidates. The frozen models never see a source label or rating."""

from __future__ import annotations

import argparse
from functools import lru_cache

from . import puns, rotations
from .agent_inputs import POLICIES, PREFIX
from .agent_policy import format_choice, revision
from .catalog import load_json, sha256
from .common import read, uid

VERSION = "homophones-v1"
MODELS = ("q25", *POLICIES)
GOALS = {
    "fun": "Which sentence is the funniest?",
    "pun": "Which sentence most clearly makes a pun by evoking both meanings?",
    "grammar": "Which sentence is the most grammatical?",
}
TEMPLATE = "The target word {word!r} sounds like {alternative!r}. {goal}"
EMPTY = "[no sentence recorded]"


def input_key(job):
    return job["case"]


def shuffled(job):
    return rotations.orders(VERSION, job["case"], len(puns.NAMES))


def presentations(job, goal):
    body = TEMPLATE.format(word=job["word"], alternative=job["alternative"], goal=GOALS[goal])
    options = [text.strip() or EMPTY for text in job["options"]]
    return [format_choice(body, options, perm) for perm in shuffled(job)]


@lru_cache(maxsize=3)
def base(name):
    return uid(VERSION, revision(name), load_json(puns.INDEX)["questions"], TEMPLATE, PREFIX, EMPTY, GOALS)


def signature(name, job, goal):
    return uid(base(name), job["case"], goal, shuffled(job))


def requests():
    if sha256(puns.QUESTIONS) != load_json(puns.INDEX)["questions"]:
        raise ValueError("Stale question archive")
    items = list(read(puns.QUESTIONS))
    if [r["case"] for r in items] != sorted(r["case"] for r in puns.trials()):
        raise ValueError("Missing candidates")
    return [(job, t) for job in items for t in GOALS]


def public(name):
    return puns.HOME / (name + ".jsonl.gz")


def check(row, name, job, goal):
    rotations.validate(row, job["case"], goal, signature(name, job, goal), len(puns.NAMES))


def predictions(policy, name, pairs):
    return rotations.predictions(policy, name, pairs, presentations, shuffled, input_key, signature, check)


def infer(name):
    rotations.run(name, requests(), puns.QUESTIONS.parent, public(name), check, predictions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=MODELS)
    infer(parser.parse_args().model)
