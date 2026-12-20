"""Position-preserving word probes must be chosen independently of scores and labels."""

import pytest

from turingbench.origin import word_checks as check
from turingbench.origin.brief import highlights


def stats(side="model"):
    return dict(human=7, model=17, pairs=70, groups=30, direction=side, group_gap=0.12, strength=0.12)


def test_text_boundaries_matching_controls_and_markup():
    assert check.shape("since") == ("latin", 1)
    assert check.shape("for instance") == ("latin", 2)
    assert check.shape("可以试试") == ("han", 4)
    assert check.shape("太") is None and check.shape(". .") is None
    assert check.shape("so") is None and check.shape("123") is None
    assert check.cut("one hello world", 4, 9) == "one world"
    assert check.cut("one hello.", 4, 9) == "one."
    assert check.cut("one hello", 0, 3) == "hello"
    assert not check.legal("hello <hello| world", 7, 12, 2)
    assert check.legal("one hello world", 4, 9, 2)
    with pytest.raises(ValueError):
        check.assessment(1, 0, float("nan"), [0.1, 0.2, 0.3])


def test_candidates_do_not_depend_on_deletion_or_cherry_pick_a_stronger_model_result():
    first = "A very bright idea could work, however other people may object."
    second = "文中因此提到门前的小路。"
    p = dict(parts=[first, second], clipped=False)
    table = dict(opposition=stats(), hedge=stats(), reason=stats("human"))
    items = check.select(p, table)
    assert len(items) == 2 and [v["target"] for v in items] == ["however", "因此"]
    assert items[0]["control"] not in {"however", "very", "may"}
    for v in items:
        assert check.shape(v["target"]) == check.shape(v["control"])
        part = check.CUES.index(v["meta"]["fragment"])
        a, b, c = v["problems"]
        assert c["parts"][part] is None
        assert v["target"] not in a["parts"][part] and v["target"] in b["parts"][part]
        assert a["parts"][1 - part] == b["parts"][1 - part] == p["parts"][1 - part]
    assert p["parts"] == [first, second]
    assert not check.select(dict(parts=[first]), table)
    assert not check.select(dict(parts=["however,", second], clipped=True), dict(opposition=stats()))


def test_a_comparable_removal_or_weak_segment_invalidates_the_claim():
    assert check.assessment(1, 1, 1, [0.6, 0.9, 0.5])["passed"]
    assert check.assessment(-1, 1, 1, [1.4, 1.1, 1.5])["passed"]
    assert "control" in check.assessment(1, 1, 1, [0.6, 0.4, 0.5])["failures"]
    assert "fragment" in check.assessment(1, 1, 1, [0.6, 0.9, 1.1])["failures"]
    assert "replay" in check.assessment(1, 0.61, 1, [0.6, 0.9, 0.5])["failures"]
    assert "replay" in check.assessment(1, 1, 1, [0.6, 0.9, 0.5], 1.1)["failures"]


def test_opposite_response_is_not_confused_with_instability():
    reversed_effect = check.assessment(1, 0, 0, [1, 0, 2])
    assert reversed_effect["stable"] and not reversed_effect["passed"]
    reason = check.status(reversed_effect)
    assert "与预期相反" in reason and "两次读数相差" not in reason
    shortfall = check.assessment(1, 0, 0, [-0.02, 0, -0.1])
    assert "未达到" in check.status(shortfall) and "相反" not in check.status(shortfall)
    stable = check.assessment(-1, 0, 0, [1, 0, 2])
    assert stable["highlight"] and "通过四项" in check.status(stable)


def test_brief_shows_only_supported_categories_and_does_not_quote_text():
    p = dict(
        parts=["A very bright idea could work, however other people may object.", "文中因此提到门前的小路。"],
        clipped=False,
    )
    items = check.select(p, dict(opposition=stats(), reason=stats("human")))
    info = check.inspect(
        items, 1, 1, [[0.6, 0.9, 0.5], [1.4, 1.7, 1.5]], "AXXB", [0.5, 1.5], {"slope": 1, "offset": 0}, 0.5
    )
    assert [t["passed"] for t in info["tests"]] == [True, False]
    report = dict(word_check=info, evidence=dict(for_model=[], against_model=[]), engine="review")
    lines = "".join(highlights(report))
    assert "转折用语" in lines and "因果连接词" not in lines
    assert "however" not in lines and "因此" not in lines and items[0]["control"] not in lines


def test_published_numerical_recomputation_matches_online_decision():
    pytest.importorskip("scipy")
    from turingbench.origin import word_study as study

    meta = dict(direction="human", fragment="B")
    old = dict(margin=1, codes="XXBX")
    probe = dict(margin=1.1, removed=[1.4, 1, 1.3])
    reading = study.check_values(meta, old, probe, 1.5)
    assert reading["suggested"] and reading["passed"]
    assert reading["target_change"] == pytest.approx(0.3)
    assert reading["comparison"] == pytest.approx(0.4)
    rows = [dict(reading, group=i) for i in range(18)]
    points = study.terms(rows, "trial")
    assert points["interval"]["passed"] == [1, 1]


def test_passing_probe_with_volatile_replay_is_kept_for_review_only():
    items = check.select(
        dict(
            parts=[
                "A very bright idea could work, however other people may object.",
                "The reader asks about an example.",
            ],
            clipped=False,
        ),
        dict(opposition=stats()),
    )
    assert len(items) == 1
    info = check.inspect(items, 1, 1.2, [[0.6, 0.95, 0.5]], "AXXX", [0.5], {"slope": 1, "offset": 0}, 0.5)
    (row,) = info["tests"]
    assert row["passed"] and not row["stable"] and not row["highlight"]
    assert "不列为主要线索" in row["status"]
    displayed = highlights(
        dict(word_check=info, evidence=dict(for_model=[], against_model=[]), engine="review")
    )
    assert "转折用语" not in "".join(displayed)


def test_published_word_checks_do_not_confuse_probe_and_document_counts():
    pytest.importorskip("scipy")
    from turingbench.origin import word_study as study
    from turingbench.origin.catalog import load_json

    r = load_json(study.DEST)
    for values in r["pooled"].values():
        papers = values["materials"]
        terms = values["probes"]
        p = papers["counts"]
        q = terms["counts"]
        assert papers["n"] == 7335
        assert p["eligible"] + p["two_directions"] == terms["n"]
        assert p["highlight"] <= p["passed"] <= p["eligible"]
        assert p["none_passed"] + p["passed"] == p["eligible"]
        assert p["both_highlight"] + p["highlight"] == q["highlight"]
        assert p["both_passed"] + p["passed"] == q["passed"]
        assert q["passed"] <= q["controls_agree"] <= q["target"]
        assert q["highlight"] + q["drift_over_threshold"] <= terms["n"]
