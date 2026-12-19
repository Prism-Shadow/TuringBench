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


def test_json_escaping_may_expand_a_bounded_prompt_without_changing_readable_input():
    pytest.importorskip("torch")
    from turingbench.origin import decoder, direct, segments

    assert segments.BUDGET == 300
    plain = object.__new__(decoder.Codec)
    quoted = object.__new__(direct.PassageCodec)
    plain.pad = quoted.pad = 0
    long_prompt = [9] * 647
    tokens, mask = quoted.pad_left([[3], long_prompt], "cpu")
    assert tokens.shape == (2, 647)
    assert mask.sum(dim=1).tolist() == [1, 647]
    assert tokens[1].tolist() == long_prompt and tokens[0, -1].item() == 3
    with pytest.raises(ValueError, match="prompt length"):
        plain.pad_left([long_prompt], "cpu")
    with pytest.raises(ValueError, match="prompt length"):
        quoted.pad_left([[1] * 1025], "cpu")


def test_public_files_contain_aggregates_and_consistent_denominators_only():
    assert {p.name for p in s.FOLDER.iterdir()} == {"totals.json", "summary.json"}
    facts, result = s.load_json(s.FACTS), s.load_json(s.SUMMARY)

    def check_aggregate(obj):
        if isinstance(obj, dict):
            assert not obj.keys() & {"case", "text", "editions", "routes_by_writer", "writer_id", "prompt"}
            if {"total", "n", "writer"} <= obj.keys():
                assert s.MIN_WRITERS <= obj["writer"]["groups"] <= obj["n"]
            for value in obj.values():
                check_aggregate(value)
        elif isinstance(obj, list):
            assert len(obj) == 2 and all(isinstance(t, (float, int)) for t in obj)
        else:
            assert obj is None or isinstance(obj, (float, int)) or obj in {"rate", "change"}

    check_aggregate(facts["facts"])
    check_aggregate(result["views"])
    cohort = result["cohort"]
    assert cohort == facts["cohort"]
    assert cohort["writers"] == 1056 and cohort["tasks"] == 802
    assert max(map(int, cohort["years"])) < 2022
    assert sum(cohort["versions"].values()) == cohort["kept"] == 7599
    assert sum(int(k) * v for k, v in cohort["versions"].items()) == sum(cohort["years"].values())
    for view in ("auto", "fixed", "prefix"):
        report = result["views"][view]
        first = report["first"]["all"]
        measured = first["measures"]
        assert sum(measured[k]["total"] for k in ("model", "uncertain", "human")) == first["records"]
        assert measured["low_route"]["total"] <= measured["uncertain"]["total"]
        assert measured["ever"]["total"] <= measured["model"]["total"]
        edits = report["edits"]["all"]
        events = edits["measures"]
        assert sum(edits["transitions"].values()) == events["new"]["n"]
        assert events["new"]["total"] - events["lost"]["total"] == events["model_change"]["total"]
        if view != "prefix":
            assert first["records"] == cohort["kept"]
            assert measured["ever"]["n"] == cohort["writers"]
            assert events["new"]["n"] == cohort["versions"]["2"] + cohort["versions"]["3"]
