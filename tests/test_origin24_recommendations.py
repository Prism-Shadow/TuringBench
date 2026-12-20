"""Recompute reader outcomes from archived tables and individual letter scores with the standard library."""

from collections import defaultdict
from itertools import chain
from math import exp, fsum
from statistics import fmean

import pytest

from turingbench.origin import chart_readers
from turingbench.origin.catalog import DATA, RESULTS, load_json
from turingbench.origin.common import read, rng, uid

MODELS = ("q25", "q4", "phi")


def validate_rotations(folder, tag, records):
    """Accumulate each design's scores in original coordinates and check both orientations."""
    total = 0
    for model in MODELS:
        seen = set()
        for row in read(DATA / folder / (model + ".jsonl.gz")):
            size = len(row["scores"][0])
            case, method = row["case"], model + "_" + row["goal"]
            assert (case, method) not in seen
            seen.add((case, method))
            order = list(range(size))
            rng(tag, case).shuffle(order)
            scores = [[] for _ in order]
            wins = [0] * size
            for j, values in enumerate(row["scores"]):
                step = j % size
                winner = values.index(max(values))
                for position, value in enumerate(values):
                    offset = (position + step) % size
                    item = order[offset if j < size else -1 - offset]
                    scores[item].append(value)
                    wins[item] += position == winner
                total += 1
            assert all(len(terms) == 2 * size for terms in scores)
            published = records[case][method]
            assert wins == published["design_wins"]
            for label, lo, hi in (
                ("choice", 0, 2 * size),
                ("clockwise", 0, size),
                ("reversed", size, 2 * size),
            ):
                by_item = [fsum(x[lo:hi]) for x in scores]
                assert published[label] == by_item.index(max(by_item))
        assert seen == {(k, g) for k, z in records.items() for g in z if g.startswith(model + "_")}
    return total


def test_recommendations_against_reader_aggregates():
    report = load_json(RESULTS / "chart-readers" / "choices.json")
    choices = report["decisions"]
    assert validate_rotations("chart-readers", chart_readers.TAG, choices) == 20760
    groups = defaultdict(lambda: defaultdict(list))
    for row in read(chart_readers.BASIC):
        for method, result in choices[row["case"]].items():
            cell = row["conditions"][result["choice"]]
            groups[method][row["task"]].append((cell["hits"] / cell["valid"], cell["logtime"] / cell["n"]))
    for method, tasks in groups.items():
        expected = report["basic"]["pooled"][method]
        accuracy = fmean(fmean(u[0] for u in cells) for cells in tasks.values())
        log_time = fmean(fmean(u[1] for u in cells) for cells in tasks.values())
        assert expected["accuracy"] == pytest.approx(accuracy, abs=1e-11)
        assert expected["seconds"] == pytest.approx(exp(log_time), abs=1e-11)


@pytest.mark.parametrize(("start", "panel"), [(0, "full"), (10, "held_out")])
def test_weight_each_reader_once_even_when_two_questions_contribute(start, panel):
    report = load_json(RESULTS / "chart-readers" / "choices.json")
    results = defaultdict(list)
    for row in read(chart_readers.POINTS):
        for reader in row["readers"][start:]:
            for task, cells in reader.items():
                case = uid(chart_readers.TAG, {"task": task, "assignment": row["assignment"]})
                for method, chosen in report["decisions"][case].items():
                    cell = cells[chosen["choice"]]
                    n = cell["n"]
                    results[method].append(
                        (1 / len(reader), cell["hits"] / n, cell["logtime"] / n, cell["under30"] / n)
                    )
    for method, items in results.items():
        expected = report["points"][panel]["pooled"][method]["values"]
        denominator = fsum(t[0] for t in items)
        assert denominator == (960 if start else 1920)
        for i, measure in enumerate(("accuracy", "seconds", "accurate_by_30s"), 1):
            value = fsum(t[0] * t[i] for t in items) / denominator
            if measure == "seconds":
                value = exp(value)
            assert expected[measure][0] == pytest.approx(value, abs=1e-11)


def test_selected_sentences_against_original_two_item_survey_pages():
    report = load_json(RESULTS / "wordplay" / "selection.json")
    choices = report["choices"]
    assert validate_rotations("wordplay", "homophones-v1", choices) == 16848
    results = defaultdict(list)
    for page in read(DATA / "wordplay" / "readers.jsonl.gz"):
        if len(page["surveys"]) < 3:
            continue
        for i, item in enumerate(page["trials"]):
            if item["blank"]:
                continue
            for task, sessions in page["surveys"].items():
                answers = list(chain.from_iterable(sessions))
                for label, rec in choices[item["case"]].items():
                    raw = [a[i][rec["choice"]] for a in answers]
                    usable = [(v == 1) if task == "pun" else v for v in raw if v]
                    results[task, label].append(fmean(usable or [0]))
    assert len(results) == 27
    for (task, label), values in results.items():
        assert len(values) == 137
        expected = report["panels"]["shared_complete"][task]["strategies"][label]
        assert fmean(values) == pytest.approx(expected["mean"], abs=1e-11)
