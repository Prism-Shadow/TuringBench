"""Choose one next step in a historical dialogue. No live users and no text generation."""

from __future__ import annotations

import argparse
from collections import Counter
from functools import lru_cache
from statistics import NormalDist

import numpy as np

from . import rotations
from . import support_human as h
from .agent_inputs import POLICIES, PREFIX
from .agent_policy import format_choice, revision
from .catalog import load_json, save_json, sha256
from .common import read, uid

VERSION = "support-menu-v1"
MODELS = ("q25", *POLICIES)
GOAL = "choose"
BODY = (
    "The Speaker is sharing a difficulty. As the Listener, choose a strategy for the very next message. "
    "In general, explore the issue, offer comfort, then help with action. Be flexible about the order.\n"
    "Conversation so far:\n{history}\nWhat would you do next?"
)
OPTIONS = (
    "Ask a question about their experience",
    "Restate or paraphrase what they said",
    "Reflect their feelings back to them",
    "Share something from your own experience",
    "Offer affirmation and reassurance",
    "Suggest an action they could take",
    "Give relevant factual information",
    "Use another response, e.g. greeting or closing",
)
OUTPUT = h.OUTPUT / "choices.json"


def case(job):
    return job["case"]


def shuffled(job):
    return rotations.orders(VERSION, case(job), h.N)


def presentations(job, goal):
    if goal != GOAL or set(job) != {"case", "history", "clipped"}:
        raise ValueError("Unexpected dialogue fields")
    return [format_choice(BODY.format(history=job["history"]), OPTIONS, order) for order in shuffled(job)]


@lru_cache(maxsize=3)
def base(name):
    return uid(VERSION, revision(name), h.checked()["decisions"]["questions"], BODY, PREFIX, OPTIONS)


def signature(name, job, goal):
    return uid(base(name), case(job), goal, shuffled(job))


def check(row, name, job, goal):
    rotations.validate(row, case(job), goal, signature(name, job, goal), h.N)


def predictions(policy, name, pairs):
    return rotations.predictions(policy, name, pairs, presentations, shuffled, case, signature, check)


def requests():
    meta = h.checked()["decisions"]
    if sha256(h.PROMPTS) != meta["questions"]:
        raise ValueError("Stale history")
    jobs = list(read(h.PROMPTS))
    if len(jobs) != len({case(j) for j in jobs}) or len(jobs) != 2 * meta["paired"]:
        raise ValueError("Unexpected choice sample")
    return [(job, GOAL) for job in jobs]


def private(name):
    return h.WORK / "scores" / (name + ".jsonl.gz")


def tally(name, jobs):
    """Release only a histogram of the strategy sequence, diagnostic totals and position frequencies."""
    meta = h.checked()["decisions"]
    if sha256(h.TARGETS) != meta["targets"]:
        raise ValueError("Stale human strategies")
    diagnostics = {phase: Counter() for phase in h.PHASES}
    wins = {phase: np.zeros(h.N, int) for phase in h.PHASES}
    decisions = []
    for i, ((job, goal), target, row) in enumerate(
        zip(jobs, read(h.TARGETS), read(private(name)), strict=True)
    ):
        check(row, name, job, goal)
        phase = h.PHASES[i % 2]
        if target["case"] != case(job) or target["stage"] != phase or target["strategy"] not in range(h.N):
            raise ValueError("Unpaired scoring record")
        stat = rotations.consensus(row["scores"], shuffled(job))
        out = diagnostics[phase]
        out.update(
            dict(
                mass=stat["legal_mass"],
                stable=int(max(stat["design_wins"]) == 2 * h.N),
                different=int(stat["clockwise"] != stat["reversed"]),
                ties=int(stat["margin"] == 0),
                forward_advice=int(stat["clockwise"] == h.SUG),
                reverse_advice=int(stat["reversed"] == h.SUG),
            )
        )
        wins[phase] += stat["letter_wins"]
        decisions.append((target["strategy"], stat["choice"]))
    cells = Counter(a + b for a, b in zip(decisions[::2], decisions[1::2], strict=True))
    histogram = [[*key, n] for key, n in sorted(cells.items())]
    for phase in h.PHASES:
        diagnostics[phase]["letter_wins"] = wins[phase].tolist()
    return dict(
        revision=revision(name),
        signature=base(name),
        index=sha256(h.INDEX),
        diagnostics=diagnostics,
        columns=["listener_early", "model_early", "listener_later", "model_later", "count"],
        cells=histogram,
    )


def aggregate_file(name):
    return h.HOME / (name + ".json")


def infer(name):
    pairs = requests()
    rotations.run(name, pairs, h.WORK, private(name), check, predictions)
    save_json(aggregate_file(name), tally(name, pairs))


def effect(values, counts):
    n = int(counts.sum())
    avg = float(values @ counts / n)
    se = float(np.sqrt((values - avg) ** 2 @ counts / (n * (n - 1))))
    radius = NormalDist().inv_cdf(1 - 0.05 / (2 * 6)) * se
    return dict(mean=avg, se=se, interval=[avg - radius, avg + radius])


def estimate(cells, n):
    rows = np.array(cells)
    if (
        rows.ndim != 2
        or rows.shape[1] != 5
        or rows.dtype.kind not in "iu"
        or np.any(rows[:, :4] < 0)
        or np.any(rows[:, :4] >= h.N)
        or np.any(rows[:, 4] < 1)
        or rows[:, 4].sum() != n
        or len(np.unique(rows[:, :4], axis=0)) != len(rows)
        or n <= 1
    ):
        raise ValueError("Malformed support strategy histogram")
    totals = rows[:, 4]
    choices = rows[:, :4]
    advice = (choices == h.SUG).astype(int)
    early = advice[:, 1] - advice[:, 0]
    later = advice[:, 3] - advice[:, 2]
    out = dict(early_advice_gap=effect(early, totals), increase_gap=effect(later - early, totals))
    for i, phase in enumerate(h.PHASES):
        pair = choices[:, 2 * i : 2 * i + 2]
        matrix = np.zeros((h.N, h.N), int)
        np.add.at(matrix, (pair[:, 0], pair[:, 1]), totals)
        out[phase] = dict(
            matrix=matrix.tolist(),
            human_listener=matrix.sum(axis=1).tolist(),
            model=matrix.sum(axis=0).tolist(),
            same=int(matrix.trace()),
        )
    for i, kind in enumerate(("original_changes", "model_changes")):
        matrix = np.zeros((h.N, h.N), int)
        np.add.at(matrix, (choices[:, i], choices[:, i + 2]), totals)
        out[kind] = matrix.tolist()
    return out


def summary():
    paired = h.checked()["decisions"]["paired"]
    stats = {}
    human = None
    for name in MODELS:
        agg = load_json(aggregate_file(name))
        if (
            agg["index"] != sha256(h.INDEX)
            or agg["revision"] != revision(name)
            or agg["signature"] != base(name)
        ):
            raise ValueError("Stale support decision histogram")
        values = estimate(agg["cells"], paired)
        if human is not None and human != values["original_changes"]:
            raise ValueError("Compared different human decisions")
        human = values["original_changes"]
        values["histogram"] = sha256(aggregate_file(name))
        for phase in h.PHASES:
            d = agg["diagnostics"][phase]
            if sum(d["letter_wins"]) != paired * 2 * h.N or not 0 <= d["mass"] <= paired * 1.00002:
                raise ValueError("Unbalanced support decisions")
            values[phase]["diagnostics"] = dict(mean_mass=d["mass"] / paired, **d)
        stats[name] = values
        print(name, paired, values["early_advice_gap"], values["increase_gap"])
    save_json(OUTPUT, dict(n=paired, models=stats, labels=h.LABELS, index=sha256(h.INDEX)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("summary", *MODELS))
    stage = parser.parse_args().stage
    if stage == "summary":
        summary()
    else:
        infer(stage)
