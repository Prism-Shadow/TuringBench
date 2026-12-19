"""The choice protocol is independent of reader time, preferences and answers."""

import math

import pytest

from turingbench.origin import chart_readers as records
from turingbench.origin.catalog import load_json, sha256
from turingbench.origin.common import read


def test_two_archives_and_privacy_preserving_aggregation():
    report = load_json(records.SUMMARY)
    prior = list(read(records.BASIC))
    points = list(read(records.POINTS))
    assert len(prior) == 58 and len(points) == 96
    assert report["basic"]["file"] == sha256(records.BASIC)
    assert report["points"]["file"] == sha256(records.POINTS)
    assert sum(x["n"] for item in prior for x in item["conditions"]) == 5220
    assert sum(x["n"] - x["valid"] for item in prior for x in item["conditions"]) == 1
    assert all(set(item) == {"major", "assignment", "readers"} for item in points)
    assert all(len(item["readers"]) == 20 for item in points)
    total = 0
    for item in points:
        for person in item["readers"]:
            assert set(person) == set(records.SETS[item["major"]])
            for cols in person.values():
                assert len(cols) == 12
                for col in cols:
                    assert set(col) == {"n", "hits", "under30", "logtime", "bounded"}
                    assert col["n"] == 8 // len(person)
                    total += col["n"]
    assert total == 184320
    val = records.point_cell([(1, 200), (0, 2000), (1, 30000), (1, 61000)])
    assert val["under30"] == 2
    assert val["bounded"] == pytest.approx(math.log(0.5 * 2 * 30 * 60))


def modules():
    pytest.importorskip("scipy")
    from turingbench.origin import chart_choice as choice
    from turingbench.origin import chart_choice_study as study

    return choice, study


def test_design_rotation_and_reversal_are_balanced_and_correctly_unshuffled():
    c, s = modules()
    assert len(c.requests()) == 356
    assert sum(len(c.shuffled(j)) for j, g in c.requests()) == 6920
    for job in records.simple_jobs() + records.point_jobs():
        seq = c.shuffled(job)
        n = len(seq[0])
        assert seq[0] == seq[n][::-1]
        for position in zip(*seq, strict=True):
            assert sorted(position) == sorted(list(range(n)) * 2)
        logs = [[-1 if j == 1 else -9 for j in perm] for perm in seq]
        out = s.consensus(logs, seq)
        assert out["choice"] == out["clockwise"] == out["reversed"] == 1
        assert out["design_wins"][1] == 2 * n
        assert out["letter_wins"] == [2] * n
        with pytest.raises(ValueError):
            s.consensus(logs, seq[:-1])


def test_malformed_logs_and_mismatched_versions_cannot_change_a_choice():
    c, s = modules()
    name = c.MODELS[0]
    job, goal = c.requests()[0]
    row = dict(case=records.key(job), goal=goal, id=c.signature(name, job, goal), scores=[[-3] * 5] * 10)
    c.check(row, name, job, goal)
    for new in (dict(id="wrong"), dict(scores=[[-1] * 5] * 10), dict(scores=[[-math.inf] * 5] * 10)):
        with pytest.raises(ValueError):
            c.check(dict(row, **new), name, job, goal)
    a = s.basic_values(dict(n=10, valid=9, hits=8, ranks=20, first=4, logtime=10, bounded=10))
    assert a[0] == 8 / 9 and a[-2:] == [0.8, 0.9]


def test_two_comparison_tasks_stay_with_same_reader_and_training_ignores_held_out():
    c, s = modules()
    import numpy as np

    data = s.point_blocks()
    choices = {records.key(j): {m: dict(choice=1) for m in s.READERS} for j in records.point_jobs()}
    train = s.learn(data)
    a = s.point_outcomes(data, choices, train)
    assert a.shape == (96, 10, 11, 4)
    x, y = data["compareValue", records.distributions()[0]].values()
    assert np.allclose(a[72, 0, -1], (x[10, 1] + y[10, 1]) / 2)
    for block in data.values():
        for value in block.values():
            value[10:, :, :] = 0
    assert train == s.learn(data)
    example = np.arange(20, dtype=float).reshape(2, 10, 1, 1)
    values = s.draws(np.concatenate([example, example + 10], axis=2), repeats=60)
    assert np.allclose(values[:, 1] - values[:, 0], 10)
