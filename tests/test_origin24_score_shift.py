"""Balanced input cohorts, unknown mixtures and probability bands, including empty bins."""

from copy import deepcopy

import pytest

from turingbench.origin import bands
from turingbench.origin import score_shift as shift


def test_intersection_keeps_historical_fixed_and_exposes_all_exclusions():
    a = ("x", "g", dict(human=0.22, gen=0.51))
    b = ("y", "g", dict(human=0.19))
    n, data = shift.align([a, b], ("human", "gen"))
    assert n == dict(n=2, pairs=1, excluded=1, missing=dict(gen=1))
    assert set(data) == {"x"}
    for rows in ([a, a], [b], [("n", "q", dict(human=0.5, gen=float("nan")))], [("i", "g", dict(gen=0.5))]):
        with pytest.raises(ValueError):
            shift.align(rows, ("human", "gen"))


def test_fixed_assignments_and_per_group_control():
    pytest.importorskip("scipy")
    # Repeated history for two groups, equal human and model score for some cases.
    rows = {str(i): (str(i // 2), dict(human=0.11, ai=0.11, b=0.3 if i < 20 else 0.11)) for i in range(48)}
    t = shift.slice_of_scores(rows, ("human", "ai", "b"), "demo")
    assert t[0]["range"] is None and t[0]["by_source"][0]["rate"] is None
    assert t[0]["one_per_group"]["sources"]["b"] == dict(share=None, interval=[0.0, 1.0])
    assert t[1]["range"] == [28 / 76, 0.5]
    assert t[1]["by_source"][0]["effective_groups"] == 24
    x = t[1]["one_per_group"]
    assert x["tests"] == 30 and x["n"] == 24
    assert x["counts"]["human"]["hits"] == 24 and x["counts"]["b"]["hits"] == 14
    assert x["sources"]["b"]["share"] == pytest.approx(14 / 38)
    assert t[3]["by_source"][1]["model"] == 20 and t[3]["range"] is None


def test_score_degradation_is_paired_before_averaging():
    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    labels = {"a": 0, "b": 1}
    weights = np.array([[1.0, 1.0], [2.0, 1.0], [1.0, 3.0]])
    rows = {"x": ("a", dict(human=0.1, ai=1, b=0)), "y": ("b", dict(human=0.3, ai=1, b=0.5))}
    sides = ("human", "ai", "b")
    bins = shift.slice_of_scores(rows, sides, "demo")
    summary, draws = shift.calculate(bins, rows, sides, (labels, weights))
    assert summary["ai"]["brier"] == pytest.approx(0.025)
    assert summary["b"]["difference"] == pytest.approx((1 + 0.25) / 4)
    assert summary["ai"]["bias"] == pytest.approx(0.1)
    assert list(draws["b"] - draws["ai"]) == pytest.approx([0.3125, 0.375, 0.21875])
    assert bins[-1]["by_source"][0]["model"] == 2


def test_same_band_keeps_distinct_denominators_in_saved_review():
    x = shift.read_archive("review")
    assert sum(q["pairs"] for q in x.values() if not q["external"]) == 7335
    assert sum(q["pairs"] for q in x.values() if q["external"]) == 2198
    item = bands.lookup("banter", "review", 0.45)
    t = item["shift"]
    assert t["pairs"] == 701 and t["groups"] == 306
    assert [(v["human"], v["model"]) for v in t["rows"]] == [(49, 28), (49, 69), (49, 10), (49, 75)]
    assert t["range"] == [10 / 59, 75 / 124]
    assert t["description"] in bands.describe(item)
    for mode in ("auto", "other"):
        assert shift.lookup("review", "banter", dict(item, routing=mode)) is None
    assert shift.lookup("lora", "banter", item) is None
    assert "shift" not in bands.lookup("banter", "review", 0.45, automatic=True)
    assert "shift" not in bands.lookup("banter", "direct", 0.45)
    shifted = bands.lookup("context-recall", "review", 0.82)["shift"]["external"]
    assert shifted[0]["pairs"] == 370
    assert [(x["human"], x["model"]) for x in shifted[0]["rows"]] == [(40, 93), (40, 61), (40, 8)]
    with pytest.raises(ValueError):
        shift.lookup("review", "banter", dict(item, high=0.51))
    body = deepcopy(shift.load_json(shift.HOME / "review.json"))
    body["archives"]["held-banter"]["bands"][4]["by_source"][2]["human"] += 1
    with pytest.raises(ValueError, match="Misaligned"):
        shift.verify(body)


def test_count_adapter_can_invert_two_probability_bands():
    from turingbench.origin import counts as c
    from turingbench.origin import counts_sensitivity

    archives = shift.read_archive("counts")
    assert len(archives) == 12 and sum(r["pairs"] for r in archives.values()) == 7104
    assert all(not a["external"] and not a["excluded"] for a in archives.values())
    assert sum(b["range"] is not None for a in archives.values() for b in a["bands"]) == 60
    profile = shift.load_json(c.SUMMARY)["domains"]["open-qa"]["test"]
    for value, h, ai in ((0.02, 755, [33, 567, 1038, 757]), (0.6, 88, [116, 150, 5, 104])):
        b = counts_sensitivity.band(profile, value)
        assert counts_sensitivity.band(profile, value, True) is None
        result = shift.lookup("counts", "open-qa", b)
        assert [(t["human"], t["model"]) for t in result["rows"]] == [(h, x) for x in ai]
        assert result["range"] == [min(ai) / (h + min(ai)), max(ai) / (h + max(ai))]
        assert result["description"] in bands.describe(dict(b, shift=result))
