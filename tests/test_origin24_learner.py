"""Algebra and privacy tests for historical coursework. No student data needed."""

import math
from datetime import datetime
from statistics import stdev

import pytest

from turingbench.origin import learner_inputs as inputs
from turingbench.origin import learner_study as s


def test_inconsistent_submission_history_is_not_an_edition_pair():
    def edit(version, month):
        return dict(text="This is some ordinary text.", v=version, date=datetime(2010, month, 1))

    first, second = edit(1, 4), edit(2, 5)
    assert inputs.usable([second, first]) is None
    assert inputs.usable([first, edit(2, 2)]) == "date"
    assert inputs.usable([first, first, second]) == "duplicates"
    assert inputs.usable([second]) == "edition_gap"
    assert inputs.usable([first, edit(3, 5)]) == "edition_gap"
    assert inputs.usable([dict(first, text="")]) == "text"


def test_group_sums_reproduce_standard_error_with_unequal_numbers_of_submissions():
    rows = [dict(writer=k, task=j) for k in range(35) for j in range(1 + k % 3)]
    values = [int(r["writer"] % 3 == 0) for r in rows]
    result = s.estimate(s.totals(rows, values))
    p = sum(values) / len(rows)
    contributions = [
        sum(v - p for r, v in zip(rows, values, strict=True) if r["writer"] == g) for g in range(35)
    ]
    assert result["estimate"] == p
    assert result["writer"]["se"] == pytest.approx(stdev(contributions) * math.sqrt(35) / len(rows))
    assert result["task"]["interval"] is None
    assert s.estimate(s.totals(rows, [0] * len(rows)))["writer"]["interval"] is None
    with pytest.raises(ValueError):
        s.totals(rows[:20], values[:20])


def fake(row, scores):
    def reader(engine, d, item, p):
        assert engine == "review"
        y = item["label"]
        return 0.95 if y == "model" else 0.1, 0.9, y, []

    rec = dict(
        case=row,
        writer=f"h-{row // 6}",
        task=f"t-{row % 51}",
        genre="essay",
        level=3 + row % 2,
        versions=len(scores),
        changed=True,
        marker=[False] * len(scores),
        routes=[dict(domain="personal-essay", confidence=0.9, units=123)] * len(scores),
    )
    items = [
        {v: dict(desc=[96 if v == "prefix" else 123], clipped=False, label=k) for v in s.VIEWS}
        for k in scores
    ]
    return s.decisions(rec, items, reader)


def test_grouped_alerts_preserve_same_text_and_author_denominators():
    rows = [fake(i, ["model" if i % 6 == 0 else "human", "human"]) for i in range(180)]
    metrics = s.summarize(s.facts(rows))["auto"]
    assert metrics["first"]["all"]["measures"]["model"]["estimate"] == pytest.approx(1 / 6)
    assert metrics["first"]["all"]["measures"]["ever"]["estimate"] == 1
    assert metrics["edits"]["all"]["measures"]["lost"]["total"] == 30
    assert metrics["edits"]["all"]["measures"]["model_change"]["estimate"] == pytest.approx(-1 / 6)
    assert metrics["stages"]["3_4"]["model_change"]["estimate"] == pytest.approx(-1 / 3)
    risks = [metrics["multiple"][str(i)]["estimate"] for i in range(1, 6)]
    assert risks == sorted(risks)
    assert all(v["n"] == 30 for v in metrics["multiple"].values())
    assert all("h-" not in str(k) and "t-" not in str(k) for k in metrics.values())
