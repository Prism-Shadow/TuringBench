"""Predict task-specific chart designs without access to the archived readers' responses."""

from __future__ import annotations

import argparse
from itertools import chain
from pathlib import Path

from . import rotations
from .agent_inputs import POLICIES
from .agent_policy import format_choice, revision
from .chart_readers import BASE, CHANNELS, HOME, TAG, key, point_jobs, simple_jobs
from .common import uid

MODELS = ("q25", *POLICIES)
GOALS = {
    "accuracy": "Maximize the probability that a reader gives the correct answer.",
    "speed": "Minimize the time a reader takes to give an answer.",
}
BASIC_TASKS = {
    "Anomalies": "Spot an abnormal value given what the quantities mean.",
    "Cluster": "Identify groups of records with similar values.",
    "Correlation": "Decide whether the variables have a strong correlation.",
    "Derived": "Compute an aggregate, such as the sum for a subset.",
    "Distribution": "Characterize how the values are distributed, such as the fraction above a threshold.",
    "Extremum": "Identify the record with an extreme value.",
    "Filter": "Find records satisfying a given condition on their values.",
    "Order": "Identify the correct order of the records by a measured quantity.",
    "Range": "Identify the span of values of a variable.",
    "Retrieve": "Read off the value for a specified record.",
}
POINT_TASKS = {
    "value_q1": "Read the Q1 value of a marked data point.",
    "aggregate_q1": "Find the category containing the largest Q1 value.",
    "aggregate_avg_q1": "For two specified categories, decide which has a higher average Q1.",
    "compareValue_q1_across": "Compare Q1 for two marked points from different categories.",
    "compareValue_q1_within": "Compare Q1 for two marked points in the same category.",
}
NAMES = dict(zip(BASE, ("Bar chart", "Line chart", "Pie chart", "Scatterplot", "Table"), strict=True))
TRIALS = Path("work/chart-readers")


def shuffled(job):
    size = len(BASE) if "topic" in job else len(CHANNELS)
    return rotations.orders(TAG, key(job), size)


def prompt(job, goal):
    task = job["task"]
    if "topic" in job:
        topic = {"CarData": "cars", "MovieData": "movies"}[job["topic"]]
        body = (
            f"Choose a display for data about {topic}. One field is {job['field'].lower()} "
            f"and the other is numerical. Reader task: {BASIC_TASKS[task]} {GOALS[goal]}"
        )
        return body, [NAMES[k] for k in BASE]
    values, spec = job["assignment"].split("/")
    groups, per = values.split("_")
    entropy, cluster, correlation = spec.replace("__", "_").split("_")
    levels = {"H": "high", "L": "low"}
    q1, q2, n = [levels[a] for a in entropy]
    if correlation != "W":
        raise ValueError("Unsupported correlation")
    body = (
        "Choose an encoding for a point plot. Q1 and Q2 are quantitative weather measurements. "
        f"N is the state, with {groups} categories and {per} records per category. "
        f"Entropy is {q1} for Q1, {q2} for Q2 and {n} for N. "
        f"Clustering is {levels[cluster]} and the correlation between Q1 and Q2 is weak. "
        "Each option lists the visual channels for Q1, Q2 and N in that order. "
        "x and y are positions, row means a separate panel per category. "
        f"Reader task: {POINT_TASKS[task]} {GOALS[goal]}"
    )
    return body, list(CHANNELS)


def presentations(job, goal):
    body, options = prompt(job, goal)
    return [format_choice(body, options, order) for order in shuffled(job)]


def requests():
    return [(job, goal) for job in chain(simple_jobs(), point_jobs()) for goal in GOALS]


def signature(name, job, goal):
    return uid(TAG, name, revision(name), presentations(job, goal))


def public(name):
    return HOME / (name + ".jsonl.gz")


def check(row, name, job, goal):
    size = len(BASE) if "topic" in job else len(CHANNELS)
    rotations.validate(row, key(job), goal, signature(name, job, goal), size)


def predictions(policy, name, pairs):
    return rotations.predictions(policy, name, pairs, presentations, shuffled, key, signature, check)


def infer(name):
    rotations.run(name, requests(), TRIALS, public(name), check, predictions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=MODELS)
    infer(parser.parse_args().model)
