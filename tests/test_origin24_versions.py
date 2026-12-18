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
