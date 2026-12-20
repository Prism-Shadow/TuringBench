"""Compare analytical selection bounds with all choices on a tiny paired sample."""

from itertools import product

import pytest

from turingbench.origin import selection_bounds as sel


def test_prompt_choice_bounds_are_sharp_with_zeroes_and_rejections():
    keys = list("1234")
    generators = ("a", "b", "c")
    for label in sel.LABELS:
        for marks in ("000000000000", "000101001111", "101011000101", "111111111111"):
            for human in ("0000", "1000", "1111"):
                scores = {
                    k: {
                        m: {50: label if z == "1" else "uncertain"}
                        for m, z in zip(
                            ("human", *generators), human[j] + marks[j * 3 : j * 3 + 3], strict=True
                        )
                    }
                    for j, k in enumerate(keys)
                }
                events = sel.indicators(keys, scores, generators, 50, label)
                counts = {m: {"n": v} for m, v in events.items()}
                actual = sel.envelope(counts, len(keys), generators, 10, label)
                for mode, choices in (
                    ("fixed", [(m,) * 4 for m in generators]),
                    ("varying", product(generators, repeat=4)),
                ):
                    shares = []
                    absent = False
                    for seq in choices:
                        h = human.count("1") * 9
                        a = sum(scores[k][m][50] == label for k, m in zip(keys, seq, strict=True))
                        if h + a:
                            shares.append((h if label == "human" else a) / (h + a))
                        else:
                            absent = True
                    row = actual[mode]
                    assert row["no_alert_possible"] == absent
                    if shares:
                        assert row["share"] == pytest.approx([min(shares), max(shares)])
                    else:
                        assert row["share"] is None


def test_simultaneous_limits_contain_observed_extremes_and_keep_directed_denominators():
    panels = sel.data()
    assert len(panels) == 16
    for d, tab in panels.items():
        one = tab["one"]
        assert one["n"] == tab["groups"] and tab["full"]["n"] == tab["common"]
        for s in one["scenarios"]:
            for label in sel.LABELS:
                a = s[label]["varying"]
                b = s[label]["fixed"]
                assert a["frequency"][0] <= b["frequency"][0] <= b["frequency"][1] <= a["frequency"][1]
                assert a["joint"][0] <= b["joint"][0] <= b["joint"][1] <= a["joint"][1]
                if a["share"]:
                    assert a["joint"][0] <= a["share"][0] <= a["share"][1] <= a["joint"][1]
    ex = sel.context("localization", "model", 0.5)
    assert (ex["groups"], ex["all"], ex["any"], ex["human"]) == (52, 0, 12, 1)
    assert ex["rows"][0]["share"] == pytest.approx([0.75, 10 / 11])
    assert ex["rows"][1]["share"] == pytest.approx([0.0, 12 / 13])
    assert not sel.context("localization", "uncertain", 0.5)
    assert not sel.context("fiction", "human", 0.3)
    assert not sel.context("speech", "model", 0.5)


def test_alert_bound_condition_for_empty_rectangle():
    assert sel.bound((0, 0), 0, 0, 0.1, "human") is None
    assert sel.bound((0, 0.4), 0, 0, 0.5, "human") == [1.0, 1.0]
    with pytest.raises(ValueError):
        sel.region(1, 0.5, 0.2, 0.1, "human")
