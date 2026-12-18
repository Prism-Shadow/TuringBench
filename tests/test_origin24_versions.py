"""Revision controls and checks against treating changes in authorship scores as authorship labels."""

import pytest

from turingbench.origin import drafts


@pytest.mark.parametrize(
    "raw,canonical",
    [
        ("1903.0083300000001", "1903.00833"),
        ("1903.0083399999999", "1903.00834"),
        ("1903.0083", "1903.00830"),
        ("1812.00001", "1812.00001"),
    ],
)
def test_digit_recovery_is_exact(raw, canonical):
    assert drafts.identifier(raw) == canonical


@pytest.mark.parametrize("raw", ["1913.00001", "1811.000011", "1801.0", "1807.00001v2", "19-03.00001"])
def test_reject_uncertain_numbers(raw):
    with pytest.raises(ValueError):
        drafts.identifier(raw)


def test_only_second_submission_before_cutoff():
    versions = [
        dict(created="Fri, 21 Jun 2019 11:50:39 GMT", version="v1"),
        dict(created="Fri, 31 Dec 2021 11:50:39 GMT", version="v2"),
    ]
    assert drafts.timestamps(versions, 2019) == ("2019-06-21", "2021-12-31")
    assert drafts.timestamps(versions, 2018) is None
    assert drafts.timestamps(versions[:1], 2019) is None
    versions[1]["created"] = "Sat, 1 Jan 2022 00:00:00 GMT"
    assert drafts.timestamps(versions, 2019) is None
    versions[1]["created"] = "Tue, 31 Dec 2019 00:00:00 GMT"
    assert drafts.timestamps(versions, 2019) is None


def test_only_first_text_sent_for_polishing(monkeypatch):
    row = dict(case="test1", request=True, first="The original version.", last="Additional information")
    skip = dict(row, case="test2", request=False)
    monkeypatch.setattr(drafts, "subjects", lambda: [row, skip])
    (job,) = drafts.jobs()
    assert job["instruction"].endswith(row["first"])
    assert row["last"] not in str(job)
    assert job["max_tokens"] == 512


def test_revision_plot_uses_correct_denominators():
    from turingbench.origin import explorer

    values = explorer.edits_panel()
    assert len(values) == 63
    for row in values:
        if row["cohort"] == "matched":
            assert row["n"] == 186 and row["groups"] == 184
        if row["step"] == 0:
            assert row["ratio"] == 0 and row["counts"]["up"] == 0
        c = row["counts"]
        assert 0 <= c["fall_if_up"] <= c["up"] <= row["n"]
        assert c["review_alert"] + c["uncertain"] <= row["n"]
        assert c["review_alert"] / row["n"] == pytest.approx(row["review_alert"])
        assert c["uncertain"] / row["n"] == pytest.approx(row["uncertain"])


def test_edit_distance_counts_literal_changes_only():
    pytest.importorskip("scipy")
    from turingbench.origin import draft_study as study

    assert study.distance([], ["domain"]) == 1
    assert study.distance(["one", "two", "three"], ["two", "four"]) == 2
    assert study.distance(["two", "four"], ["one", "two", "three"]) == 2
    assert study.numerals(r"Model3 in 2018: 7.9\% and 7.9 %") == {"2018", "7.9%"}
    t = study.properties("10% up", ["10", "up"], {"10%"}, {"10%"})
    assert t["changes"] == 0 and t["introduced"] == 0 and t["shared_kept"] == 1


def test_date_markers_ignore_invalid_days_and_future_references_in_title():
    pytest.importorskip("scipy")
    from turingbench.origin import news_detail as markers

    assert not markers.recent_day("2023年2月29日")
    assert markers.recent_day("2024年 2月29日")
    assert not markers.recent_day("12024年2月29日")
    first = markers.observe("2025年计划", "发布于2008年", "2025年计划预计实施")
    assert first["title"] and first["recent"] and not first["novel"] and not first["earlier"]
    x = markers.observe("活动", "2005年", "2020年3月15日")
    assert x["recent"] and x["novel"] and x["dated"] and x["earlier"]


def test_numeric_reading_only_accepts_the_registered_masked_form():
    pytest.importorskip("scipy")
    from turingbench.origin import revision_values as values

    sides = {m: {"shared_kept": 1} for m in values.study.MODELS}
    sides[values.study.MODELS[0]]["shared_kept"] = 0
    sample = dict(case="book", group="writer", request=True, common=1, sides=sides)
    skip = dict(request=False)
    valid = dict(index=1, labels=["notation"])
    (x,) = values.align([sample, skip], [valid])
    assert x["source"] == values.study.MODELS[0] and x["case"] == "book"
    for case in (
        [dict(valid, index=2)],
        [dict(valid, source="unknown")],
        [dict(valid, labels=["not-reviewed"])],
        [dict(valid, labels=[])],
        [valid, valid],
        [],
    ):
        with pytest.raises(ValueError):
            values.align([sample], case)
    with pytest.raises(ValueError, match="Repeated blind"):
        values.ordering([sample] * 2)


def test_numeric_reader_excludes_truncation_only_from_paired_score_comparison():
    pytest.importorskip("scipy")
    from turingbench.origin import revision_values as values

    def row(key, label, p, clipped):
        a = dict(p=0.3, present=True, label="human", truncated=False)
        return dict(
            group=key,
            common=1,
            sides=dict(first=dict(a, truncated=clipped), last=a, polish=dict(a, p=p, label=label)),
        )

    selected = [row("A", "model", 0.9, True), row("B", "uncertain", 0.3, False)]
    x = values.crosscheck(selected, ["B", "A"], "polish", dict(observed=[True, False]))
    assert x["full_reader"] == {"n": 1, "paired_win": 0.5}
    assert x["alerts"]["observed"] == dict(both=0, only_alert=1, only_reading=1, neither=0)
    with pytest.raises(ValueError):
        values.crosscheck(selected, ["C", "A"], "polish", {})


def test_numeric_labels_reconcile_each_automatic_miss_and_paper():
    pytest.importorskip("scipy")
    from turingbench.origin import revision_values as values
    from turingbench.origin.catalog import load_json

    marks, groups, header = values.results()
    assert header["assignments"] == 800 and header["shared"] == 838 and len(groups) == 321
    out = load_json(values.RESULTS)
    assert len(marks) == 88 and sum(out["all_labels"].values()) == 139
    base = load_json(values.study.OUT / "summary.json")
    for model, r in out["models"].items():
        counts = base["models"][model]["numbers"]
        assert sum(r["readings"].values()) == counts["targets"] - counts["kept"]
        assert r["manuscripts"] == counts["n"] - counts["complete"]
        for k, cells in r["alerts"].items():
            assert sum(cells.values()) == len(groups)
            assert cells["both"] + cells["only_reading"] == r["with_issue"][k]


def test_historical_polishing_context_never_leaks_to_other_tasks_or_engines():
    from turingbench.origin import transfer_note

    details = transfer_note.study("abstract", "review")
    context = details["archives"][-1]
    assert context["key"] == "revisions"
    assert len(context["rows"]) == 3
    assert {x["n"] for x in context["rows"]} == {800}
    assert {x["issued_fpr"] for x in context["rows"]} == {0.01}
    assert "润色" in details["summary"]
    for name, engine in (("abstract", "direct"), ("architecture", "review")):
        assert all(x["key"] != "revisions" for x in transfer_note.study(name, engine)["archives"])
