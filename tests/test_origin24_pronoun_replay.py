"""Independently recover single and paired decisions from public anonymous letter scores."""

import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import pytest

BASE = Path(__file__).resolve().parents[1] / "research" / "origin24"


def records(name):
    with gzip.open(BASE / "data" / (name + ".jsonl.gz"), "rt", encoding="utf8") as f:
        return list(map(json.loads, f))


def study(name):
    return json.loads((BASE / "results/referents" / (name + ".json")).read_text(encoding="utf8"))


def choose(two):
    first, second = two
    difference = (first[0] - first[1]) - (second[0] - second[1])
    if not difference:
        return None
    return int(difference < 0)


@pytest.mark.parametrize("model", ["q25", "q4", "phi"])
def test_paired_distractor_labels_and_recency(model):
    answers = records("referents/" + model)
    assert len(answers) == 10115
    selected = {(r["case"], r["goal"]): choose(r["scores"]) for r in answers}
    assert len(selected) == len(answers)
    grouped = defaultdict(list)
    for item in records("referents/tasks"):
        grouped[item["language"], item["kind"]].append(item)
    summary = study("models")
    used = set()
    for (language, kind), items in grouped.items():
        tab = summary[language][kind]
        for goal in ("full", "previous", "blank"):
            correct = 0
            pairs = defaultdict(list)
            for item in items:
                ctrl = goal == "blank" and kind == "paired"
                base = item["group" if ctrl else "case"]
                signature = [743359, "referent-orders-v1", goal, base]
                digest = hashlib.sha256(json.dumps(signature, separators=(",", ":")).encode()).hexdigest()
                identity = digest[:24], goal
                used.add(identity)
                decision = selected[identity]
                correct += int(decision == item["y"])
                pairs[item["group"]].append((decision, item["y"]))
            prefix = model + "_" + goal
            assert correct == tab["counts"][prefix]
            assert len(pairs) == tab["units"]
            if kind == "paired":
                totals = Counter()
                for (a, y), (b, z) in pairs.values():
                    assert sorted([y, z]) == [0, 1]
                    if goal == "blank":
                        assert a == b
                    totals[int(a == y) + int(b == z)] += 1
                for hits, label in enumerate(("zero", "one", "two")):
                    assert tab["panels"]["all"]["average"][prefix + "_" + label] == pytest.approx(
                        totals[hits] / len(pairs)
                    )
            else:
                assert all(len(q) == 1 for q in pairs.values())
    assert used == set(selected)


@pytest.mark.parametrize("model", ["q25", "q4", "phi"])
def test_opposite_answer_twins_and_individual_order_checks(model):
    labels = records("twins/labels")
    targets = {r["pair"]: r for r in labels}
    assert len(targets) == len(labels) == 5432
    rows = records("twins/" + model)
    expected = {(key, goal) for key in targets for goal in ("full", "cue")}
    stats = defaultdict(Counter)
    for row in rows:
        expected.remove((row["case"], row["goal"]))
        r = targets[row["case"]]
        assert sorted(r["y"]) == [0, 1]
        scores = row["scores"]
        assert len(scores) == 4
        answers = [choose(scores[j : j + 2]) for j in (0, 2)]
        correct = sum(a == b for a, b in zip(r["y"], answers, strict=True))
        stable = all(v[tag] > v[1 - tag] for i, v in enumerate(scores) for tag in [r["y"][i // 2] ^ (i % 2)])
        panels = [r["section"]]
        if r["section"] == "zh" and r["same_question"]:
            panels.append("zh_static_question")
        for panel in panels:
            prefix = model + "_" + row["goal"] + "_"
            stats[panel][prefix + ("neither", "one", "both")[correct]] += 1
            stats[panel][prefix + "robust"] += int(stable)
            stats[panel][prefix + "same"] += int(answers[0] == answers[1] and None not in answers)
    assert not expected
    published = study("twins")["panels"]
    assert set(published) == set(stats)
    for name, data in published.items():
        for term in ("both", "robust", "neither", "one", "same"):
            for mode in ("full", "cue"):
                k = model + "_" + mode + "_" + term
                assert data["totals"][k] == stats[name][k]
