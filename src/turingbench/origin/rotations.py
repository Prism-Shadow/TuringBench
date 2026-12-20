"""Position-balanced letter scoring shared by independent reading experiments."""

from __future__ import annotations

import math
from time import perf_counter

import numpy as np

from .agent_policy import Policy
from .common import dump, read, rng, write


def orders(tag, case, size):
    if not 2 <= size <= 26:
        raise ValueError("Expected 2 to 26 alternatives")
    initial = list(range(size))
    rng(tag, case).shuffle(initial)
    return [seq[i:] + seq[:i] for seq in (initial, initial[::-1]) for i in range(size)]


def validate(row, case, goal, sig, size, *, cycles=2):
    if (row["case"], row["goal"], row["id"]) != (case, goal, sig):
        raise ValueError("Stale choice scores")
    if cycles not in (1, 2) or len(row["scores"]) != cycles * size:
        raise ValueError("Unbalanced presentation count")
    for logs in row["scores"]:
        if len(logs) != size or not all(math.isfinite(s) and s <= 0 for s in logs):
            raise ValueError("Bad score vector")
        if math.fsum(math.exp(s) for s in logs) > 1.00002:
            raise ValueError("Invalid letter probability mass")


def predictions(policy, name, pairs, presentations, shuffled, key, signature, check):
    messages = [p for job, goal in pairs for p in presentations(job, goal)]
    values = iter(policy.scores(messages))
    for job, goal in pairs:
        scores = [[float(s) for s in next(values)[: len(order)]] for order in shuffled(job)]
        row = dict(case=key(job), goal=goal, id=signature(name, job, goal), scores=scores)
        check(row, name, job, goal)
        yield row
    if next(values, None) is not None:
        raise ValueError("Extra scores")


def run(name, pairs, private, published, check, predict):
    dest = private / (name + ".jsonl")
    dest.parent.mkdir(parents=True, exist_ok=True)
    saved = list(read(dest)) if dest.exists() else []
    for row, (job, goal) in zip(saved, pairs[: len(saved)], strict=True):
        check(row, name, job, goal)
    if len(saved) < len(pairs):
        start = perf_counter()
        policy = Policy(name)
        with dest.open("a", encoding="utf-8", newline="\n") as out:
            for i in range(len(saved), len(pairs), 12):
                for row in predict(policy, name, pairs[i : i + 12]):
                    out.write(dump(row) + "\n")
                    saved.append(row)
                out.flush()
                print(name, len(saved), len(pairs), round(perf_counter() - start, 2), flush=True)
    write(published, saved)


def consensus(logs, orders):
    scores = np.asarray(logs, dtype=float)
    perms = np.asarray(orders)
    size = len(perms[0])
    if (
        scores.shape != (2 * size, size)
        or scores.shape != perms.shape
        or not np.isfinite(scores).all()
        or np.any(np.sort(perms, axis=1) != np.arange(size))
        or np.any(np.sort(perms, axis=0) != np.repeat(np.arange(size), 2)[:, None])
    ):
        raise ValueError("Unbalanced recommendation")
    aligned = np.take_along_axis(scores, np.argsort(perms, axis=1), axis=1)
    individual = scores.argmax(axis=1)
    winners = perms[np.arange(2 * size), individual]
    average = aligned.mean(axis=0)
    index = int(average.argmax())
    return dict(
        choice=index,
        clockwise=int(aligned[:size].mean(axis=0).argmax()),
        reversed=int(aligned[size:].mean(axis=0).argmax()),
        letter_wins=np.bincount(individual, minlength=size).tolist(),
        design_wins=np.bincount(winners, minlength=size).tolist(),
        legal_mass=float(np.exp(scores).sum(axis=1).mean()),
        margin=float(average[index] - np.sort(average)[-2]),
    )
