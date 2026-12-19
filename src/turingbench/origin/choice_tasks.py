"""Validate the archive and blindly score both the real and an immediate horizon."""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import expit

from . import choice_values as cv
from . import rotations
from .agent_policy import revision
from .catalog import RESULTS, save_json, sha256
from .common import RAW, read, uid, write

HASHES = {
    1: "e84d9a294f1119913f0f4ae781b5f18b3c361193d8825746cb7e232a65e943ef",
    2: "577ae6c97ba8377006e9e32cad3f590712be04016dfe64b0c696e0e9ab8a46e2",
}
PRIVATE = Path("work/choices")
HOME = RESULTS / "choices"
ARCHIVE = HOME / "archive.json"
EXPOSURES = PRIVATE / "turns.jsonl.gz"
PROMPTS = PRIVATE / "scenarios.jsonl.gz"
MODELS = ("q25", "q4", "phi")
VERSION = "points-v1"
LETTERS = "AB"
# (index of the option called A, index of the option printed first)
PERMS = ((0, 0), (1, 0), (0, 1), (1, 1))
GOAL = "points"


def games(task):
    path = RAW / "choices" / f"data{task}.csv"
    if sha256(path) != HASHES[task]:
        raise ValueError("Unexpected choice archive")
    people = {1: 45, 2: 44}[task]
    with path.open(encoding="utf8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ["subject", "block", "trial", "mu1", "mu2", "choice", "reward", "RT"]:
            raise ValueError("Different trial layout")
        rows = defaultdict(list)
        for item in reader:
            person, game, step, mu1, mu2, which, reward = [int(item[k]) for k in reader.fieldnames[:-1]]
            ms = float(item["RT"])
            if not (1 <= game <= 20 and 1 <= step <= 10 and which in (1, 2) and ms.is_integer() and ms > 0):
                raise ValueError("Invalid decision")
            if task == 1 and (mu2 or (which == 2 and reward)):
                raise ValueError("Expected fixed second return")
            rows[person, game].append(
                dict(step=step, mu=[mu1, mu2], option=which - 1, points=reward, ms=int(ms))
            )
    if len(rows) != people * 20 or len({k[0] for k in rows}) != people:
        raise ValueError("Incomplete study")
    for (person, game), decisions in sorted(rows.items()):
        decisions.sort(key=lambda r: r["step"])
        if [r["step"] for r in decisions] != list(range(1, 11)) or len(
            {tuple(r["mu"]) for r in decisions}
        ) != 1:
            raise ValueError("Unstable mean or missing decision")
        yield uid(VERSION, "group", task, person), game, decisions


def task_spec(task, past, remaining):
    """Exchangeable options are put in canonical order. Preserve the within-option event order."""
    if task not in (1, 2) or remaining not in range(1, 11):
        raise ValueError("Unknown task")
    flip = task == 2 and past[0] > past[1]
    a, b = past[::-1] if flip else past
    if any(b) and task == 1:
        raise ValueError("Fixed option scored above or below zero")
    key = uid(VERSION, task, a, b, remaining)
    return dict(case=key, task=task, history=[list(a), list(b)], remaining=remaining), int(flip)


def presentations(job, goal=GOAL):
    if goal != GOAL:
        raise ValueError("Unknown task")
    remaining = job["remaining"]
    instruction = (
        "Select one button to maximize the sum of your points from now on. "
        "You see the points of the chosen button after each choice. A variable button's points vary "
        "around its own unknown average, which stays the same throughout the game. "
        "You can use either button on any turn. Choices left including this one: " + str(remaining) + "."
    )
    heads = []
    for k, shown in enumerate(job["history"]):
        kind = "always zero" if k == 1 and job["task"] == 1 else "variable"
        values = ", ".join(map(str, shown)) if shown else "not tried"
        heads.append(f"{kind}. Earlier points: {values}.")
    result = []
    for letter, first in PERMS:
        table = "\n".join(f"{LETTERS[i ^ letter]}. {heads[i]}" for i in (first, first ^ 1))
        result.append(f"{instruction}\n{table}\nSelect the next button. Reply with A or B only.")
    return result


def prepare():
    all_jobs = {}
    turns = []
    info = {}
    for task in (1, 2):
        coarse, actual = [{s: cv.Bellman(task, s, grid) for s in cv.SETTINGS} for grid in (0.02, 0.01)]
        residuals = []
        values = []
        max_change = {k: 0 for k in cv.SETTINGS}
        diff = {k: 0 for k in cv.SETTINGS}
        rows = []
        for group, block, choices in games(task):
            past = [[], []]
            valid_game = max(row["ms"] for row in choices) < 20000
            values.append(choices[0]["mu"])
            for row in choices:
                step = row["step"]
                score = row["points"]
                chosen = row["option"]
                mu = row["mu"]
                if task == 2 or chosen == 0:
                    residuals.append(score - mu[chosen])
                job, flip = task_spec(task, past, 11 - step)
                last, _ = task_spec(task, past, 1)
                for q in (job, last):
                    all_jobs[q["case"]] = q
                preds = {}
                for cfg in cv.SETTINGS:
                    p = cv.predictions(actual[cfg], past)
                    old = cv.predictions(coarse[cfg], past)
                    diff[cfg] += int(old["dynamic"] != p["dynamic"])
                    max_change[cfg] = max(max_change[cfg], abs(p["gap"] - old["gap"]))
                    preds[cfg] = p
                rows.append(
                    dict(
                        group=group,
                        task=task,
                        case=job["case"],
                        last=last["case"],
                        flip=flip,
                        step=step,
                        human=1 - chosen,
                        delta=mu[0] - mu[1],
                        ms=row["ms"],
                        complete=valid_game,
                        comparison=preds,
                    )
                )
                past[chosen].append(score)
        info[str(task)] = dict(
            n=len(rows),
            people=len(set(x["group"] for x in rows)),
            games=len(values),
            slow=sum(x["ms"] >= 20000 for x in rows),
            fast=sum(x["ms"] < 100 for x in rows),
            analyzed=sum(x["ms"] < 20000 for x in rows),
            clean=sum(x["complete"] for x in rows),
            ties=sum(a == b for a, b in values),
            mu_variance=np.var(values, axis=0).tolist(),
            residual_variance=float(np.var(residuals)),
            variable_observations=len(residuals),
            max_change=max_change,
            changed=diff,
            states=len({r["case"] for r in rows}),
            jobs=len({k for r in rows for k in (r["case"], r["last"])}),
        )
        turns.extend(rows)
        print(task, info[str(task)], flush=True)
        del coarse, actual
    write(EXPOSURES, turns)
    ordered = sorted(all_jobs.values(), key=lambda r: (len(presentations(r)[0]), r["case"]))
    write(PROMPTS, ordered)
    distinct = sum(len(set(presentations(j))) for j in ordered)
    index = dict(
        version=VERSION,
        hashes=HASHES,
        summary=info,
        scenarios=len(ordered),
        prompts=distinct,
        uncollapsed_prompts=len(ordered) * 4,
    )
    save_json(ARCHIVE, index)
    print("scenarios", len(ordered), "messages", distinct, flush=True)


@lru_cache(maxsize=3)
def model_key(model):
    return revision(model)


def identity(name, job):
    return uid(VERSION, model_key(name), presentations(job))


def checks(row, model, job, goal):
    rotations.validate(row, job["case"], goal, identity(model, job), 2)


def predict(policy, name, pairs):
    inputs = dict.fromkeys(p for job, goal in pairs for p in presentations(job, goal))
    outputs = policy.scores(list(inputs))
    for message, vector in zip(inputs, outputs, strict=True):
        inputs[message] = [float(v) for v in vector[:2]]
    for job, goal in pairs:
        row = dict(
            case=job["case"],
            goal=goal,
            id=identity(name, job),
            scores=[inputs[p] for p in presentations(job, goal)],
        )
        checks(row, name, job, goal)
        yield row


def summarize(logs):
    # Convert the four prompts back to the original semantic order before pooling log odds.
    if len(logs) != 4:
        raise ValueError("Incomplete permutations")
    delta = [p[letter] - p[1 - letter] for (letter, _), p in zip(PERMS, logs, strict=True)]
    mass = sum(math.exp(z) for row in logs for z in row) / 4
    if not all(math.isfinite(z) for z in delta) or not 0 <= mass <= 1.00002:
        raise ValueError("Invalid logits")
    score = sum(delta) / 4
    p = float(expit(score))
    return dict(
        p=p,
        action=cv.pick(score),
        consistent=int(len({cv.pick(z) for z in delta}) == 1),
        letter_change=(
            int(cv.pick(delta[0]) != cv.pick(delta[1])) + int(cv.pick(delta[2]) != cv.pick(delta[3]))
        )
        / 2,
        line_change=(
            int(cv.pick(delta[0]) != cv.pick(delta[2])) + int(cv.pick(delta[1]) != cv.pick(delta[3]))
        )
        / 2,
        mass=mass,
    )


def output(name):
    return HOME / f"{name}.jsonl.gz"


def results(name):
    items = list(read(PROMPTS))
    outcomes = {}
    for job, row in zip(items, read(output(name)), strict=True):
        checks(row, name, job, GOAL)
        outcomes[job["case"]] = summarize(row["scores"])
    if len(outcomes) != len(items):
        raise ValueError("Duplicate action")
    return outcomes


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", *MODELS))
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare()
    else:
        pairs = [(job, GOAL) for job in read(PROMPTS)]
        rotations.run(args.stage, pairs, PRIVATE, output(args.stage), checks, predict)
