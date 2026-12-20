"""Recheck the language proxies and feedback alignment against the 2021 support conversations.

Only aggregate statistics are published. No transcript, respondent, issue label or
case-level sequence is exported. The file released in 2024 is not an input.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from . import quality, writing
from .catalog import DATA, RESULTS, load_json, save_json, sha256
from .common import RAW, uid, write

SOURCE = RAW / "support/ESConv.json"
HASH = "aa0556c5b330562ba009c1cd5137486bfa2a7255f33225a6524cd58f7efdd9af"
WORK = Path("work/support")
PROMPTS = WORK / "prompts.jsonl.gz"
TARGETS = WORK / "targets.jsonl.gz"
HOME = DATA / "support"
INDEX = HOME / "totals.json"
OUTPUT = RESULTS / "support"
HUMAN = OUTPUT / "feedback.json"
VERSION = "esconv-feedback-2021-v1"
LABELS = (
    "Question",
    "Restatement or Paraphrasing",
    "Reflection of feelings",
    "Self-disclosure",
    "Affirmation and Reassurance",
    "Providing Suggestions",
    "Information",
    "Others",
)
N = len(LABELS)
SUG = 5
COMFORT = (2, 4)
APOLOGY = writing.RULES["apology"]
ADVICE = writing.RULES["advice"]
MARKERS = ("advice", "apology", "ack")
ROLE = {"supporter": "Listener", "seeker": "Speaker"}
PHASES = ("early", "later")
VARIANTS = ("narrow", "broad")
CATEGORIES = ("no_suggestion", "suggestion", "after_ack")
COVARIATES = ("suggestion", "ack", "second", "third", "fourth", "fifth", "sixth_or_more")


def tag(turn):
    return LABELS.index(turn["annotation"]["strategy"])


def feedback_windows(turns):
    """Never slide past a malformed interval or credit a whole rating to its last message."""
    tags = []
    order = 0
    for turn in turns:
        if turn["speaker"] == "supporter":
            tags.append(tag(turn))
        elif "feedback" in turn["annotation"]:
            stars = int(turn["annotation"]["feedback"])
            if not 1 <= stars <= 5:
                raise ValueError("Bad feedback")
            order += 1
            yield order, tuple(tags), stars
            tags = []


def category(tags, allowed):
    if len(tags) != 2:
        raise ValueError("Two replies required")
    if SUG not in tags:
        return CATEGORIES[0]
    if tags[0] in allowed and tags[1] == SUG:
        return CATEGORIES[2]
    return CATEGORIES[1]


def design(windows, allowed):
    """Within-conversation transformation. The first feedback position is the reference."""
    xs, ys = [], []
    for j, strategies, feedback in windows:
        if len(strategies) == 2:
            xs.append(
                [
                    int(SUG in strategies),
                    int(any(s in allowed for s in strategies)),
                    *(int(min(j, 6) == i) for i in range(2, 7)),
                ]
            )
            ys.append(feedback)
    if not xs:
        return np.zeros((len(COVARIATES), len(COVARIATES))), np.zeros(len(COVARIATES))
    x = np.asarray(xs, float)
    x -= x.mean(axis=0)
    y = np.asarray(ys, float)
    y -= y.mean()
    return x.T @ x, x.T @ y


def aggregate(windows, allowed):
    stars = {key: [0] * 5 for key in CATEGORIES}
    diff = []
    products = []
    groups = 0
    contributing = 0
    for obs in windows:
        by_action = [[], []]
        for _, tags, rating in obs:
            if len(tags) != 2:
                continue
            stars[category(tags, allowed)][rating - 1] += 1
            by_action[int(SUG in tags)].append(rating)
        groups += int(any(by_action))
        if all(by_action):
            diff.append(float(np.mean(by_action[1]) - np.mean(by_action[0])))
        xx, xy = design(obs, allowed)
        if np.any(xx):
            contributing += 1
            products.append(np.column_stack((xy, xx)))
    if not products or not diff:
        raise ValueError("Unusable conversation sample")
    stats = np.stack(products)
    # Sums A_g=[X_g' y_g, X_g' X_g] and sum of their outer products allow a
    # cluster-robust sandwich at any beta without releasing a single group.
    Z = stats.reshape(len(stats), -1)
    return dict(
        eligible=groups,
        clusters=contributing,
        stars=stars,
        mean_difference=dict(n=len(diff), total=float(sum(diff)), squares=float(sum(v * v for v in diff))),
        moments=stats.sum(axis=0).tolist(),
        outer=(Z.T @ Z).tolist(),
    )


def cue_table(dialogues):
    cells = np.zeros((N, 4), int)
    for turns in dialogues:
        for t in turns:
            if t["speaker"] == "supporter":
                text = writing.clean(t["content"])
                cells[tag(t)] += [
                    1,
                    *[int(bool(rule.search(text))) for rule in (ADVICE, APOLOGY, quality.ACK)],
                ]
    return cells.tolist()


def opportunities(turns):
    """Return two first eligible prefixes or fewer. Read the following strategy only after freezing a prefix."""
    count = words = 0
    seen = set()
    earlier = []
    for i, t in enumerate(turns):
        if t["speaker"] == "supporter":
            phase = "early" if count <= 2 else "later" if 5 <= count <= 7 else None
            if phase and phase not in seen and words >= 10 and i and turns[i - 1]["speaker"] == "seeker":
                parts = "\n".join(earlier)
                boundaries = list(re.finditer(r"\S+", parts))
                clipped = len(boundaries) > 320
                if clipped:
                    parts = parts[boundaries[-320].start() :]
                yield phase, dict(history=parts, clipped=clipped), tag(t)
                seen.add(phase)
            count += 1
        elif t["speaker"] == "seeker":
            words += len(re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", t["content"]))
        else:
            raise ValueError("Unknown role")
        earlier.append(ROLE[t["speaker"]] + ": " + " ".join(t["content"].split()))


def prompts(dialogues):
    eligible = Counter()
    prompts = []
    targets = []
    for j, turns in enumerate(dialogues):
        options = list(opportunities(turns))
        entered = [phase for phase, _, _ in options]
        eligible["+".join(entered) or "none"] += 1
        if tuple(entered) != PHASES:
            continue
        for phase, record, action in options:
            case = uid(VERSION, "prompt", j, phase)
            prompts.append(dict(case=case, **record))
            targets.append(dict(case=case, stage=phase, strategy=action))
    write(PROMPTS, prompts)
    write(TARGETS, targets)
    clipped = Counter(t["stage"] for p, t in zip(prompts, targets, strict=True) if p["clipped"])
    return dict(
        counts=eligible,
        paired=len(targets) // 2,
        clipped=clipped,
        questions=sha256(PROMPTS),
        targets=sha256(TARGETS),
    )


def prepare():
    if sha256(SOURCE) != HASH:
        raise ValueError("Unexpected conversation archive")
    dialogues = [t["dialog"] for t in json.loads(SOURCE.read_text(encoding="utf-8"))]
    windows = [list(feedback_windows(t)) for t in dialogues]
    gaps = Counter(str(len(seq)) for obs in windows for _, seq, _ in obs)
    measures = {
        variant: aggregate(windows, COMFORT if variant == "narrow" else (*COMFORT, 1)) for variant in VARIANTS
    }
    counts = dict(
        version=VERSION,
        source=HASH,
        conversations=len(dialogues),
        messages=sum(map(len, dialogues)),
        labels=LABELS,
        markers=MARKERS,
        terms=COVARIATES,
        table=cue_table(dialogues),
        spans=gaps,
        windows=measures,
        decisions=prompts(dialogues),
    )
    save_json(INDEX, counts)
    print(counts["spans"], counts["decisions"])


def fit(stats):
    matrices = np.asarray(stats["moments"])
    outer = np.asarray(stats["outer"])
    p = len(COVARIATES)
    if matrices.shape != (p, p + 1) or outer.shape != (p * (p + 1),) * 2 or not np.allclose(outer, outer.T):
        raise ValueError("Inconsistent sufficient statistics")
    xtx = matrices[:, 1:]
    bread = np.linalg.inv(xtx)
    beta = bread @ matrices[:, 0]
    t = np.kron(np.eye(p), np.r_[1.0, -beta][None, :])
    meat = t @ outer @ t.T
    cov = bread @ meat @ bread.T
    if np.linalg.eigvalsh(cov).min() < -1e-10:
        raise ValueError("Invalid robust covariance")
    se = np.sqrt(np.maximum(0, np.diag(cov)))
    return {
        term: dict(coefficient=float(b), se=float(s), interval=[float(b - 1.96 * s), float(b + 1.96 * s)])
        for term, b, s in zip(COVARIATES, beta, se, strict=True)
    }


def describe(stats):
    distributions = {}
    for key, counts in stats["stars"].items():
        distributions[key] = dict(n=sum(counts), mean=float(np.average(np.arange(1, 6), weights=counts)))
    m = stats["mean_difference"]
    avg = m["total"] / m["n"]
    se = float(np.sqrt((m["squares"] - m["n"] * avg**2) / (m["n"] * (m["n"] - 1))))
    return dict(
        stars=distributions,
        raw_same_conversation=dict(n=m["n"], mean=avg, se=se, interval=[avg - 1.96 * se, avg + 1.96 * se]),
        adjusted=fit(stats),
    )


def cue_rates(cells):
    data = np.asarray(cells)
    if (
        data.shape != (N, 4)
        or (data < 0).any()
        or data.dtype.kind not in "iu"
        or (data[:, 1:] > data[:, 0, None]).any()
    ):
        raise ValueError("Invalid cue counts")
    results = {}
    for i, key in enumerate(MARKERS, 1):
        selected = [SUG] if key == "advice" else list(COMFORT)
        hits = int(data[selected, i].sum())
        truth = int(data[selected, 0].sum())
        marked = int(data[:, i].sum())
        results[key] = dict(
            hits=hits,
            targets=truth,
            matched=marked,
            precision=hits / marked if marked else None,
            recall=hits / truth if truth else None,
        )
    return results


def checked():
    src = load_json(INDEX)
    if (
        src["version"] != VERSION
        or src["source"] != HASH
        or src["labels"] != list(LABELS)
        or src["markers"] != list(MARKERS)
        or src["terms"] != list(COVARIATES)
        or sum(src["decisions"]["counts"].values()) != src["conversations"]
        or src["decisions"]["paired"] != src["decisions"]["counts"]["early+later"]
    ):
        raise ValueError("Inconsistent support experiment")
    for key in VARIANTS:
        if sum(sum(count) for count in src["windows"][key]["stars"].values()) != src["spans"]["2"]:
            raise ValueError("Rating mismatch")
    return src


def summary():
    src = checked()
    result = dict(
        index=sha256(INDEX),
        cues=cue_rates(src["table"]),
        ratings={k: describe(src["windows"][k]) for k in VARIANTS},
    )
    save_json(HUMAN, result)
    print(result["cues"])
    for k, v in result["ratings"].items():
        print(k, v["stars"], v["raw_same_conversation"], v["adjusted"]["suggestion"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "summary"))
    if parser.parse_args().action == "prepare":
        prepare()
    else:
        summary()
