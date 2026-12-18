"""A group is one opportunity to issue a false alert, irrespective of its length."""

from itertools import combinations
from math import comb

import pytest

from turingbench.origin import group_alerts as g
from turingbench.origin.catalog import CORE, DOMAINS, load_json
from turingbench.origin.writing import TEXT_DOMAINS


@pytest.mark.parametrize("pct,n", [(5, 19), (1, 99)])
def test_smallest_feasible_calibration(pct, n):
    assert g.threshold(range(n - 1), pct)["threshold"] is None
    limit = g.threshold(range(n), pct)
    assert limit["threshold"] == n - 1
    assert limit["bound"] == pct / 100
    assert limit["k"] == 1


def test_ties_count_against_alert_and_maxima_use_each_group_once():
    cal = [(str(i), i) for i in range(19)] + [("0", 17.5)] * 50
    cut = g.cutoffs(cal, 5)
    assert cut["windows"]["threshold"] == 17.5
    assert cut["maxima"]["threshold"] == 18
    pairs = [g.Pair("a", "x", (18, 19), (True, True)), g.Pair("b", "x", (18, 100), (True, False))]
    test = g.evaluate(pairs, {5: cut}, dict(groups=1, real=2, issued_fpr=1, issued_tpr=0.5))
    assert test["original"]["human_groups"] == 1 and test["original"]["human"] == 2
    assert test["levels"]["5"]["windows"]["human"] == 2
    assert test["levels"]["5"]["maxima"]["human"] == 0
    assert test["levels"]["5"]["maxima"]["model"] == 1
    assert test["levels"]["5"]["raw_maxima"]["model"] == 2
    with pytest.raises(ValueError):
        g.evaluate(pairs * 2, {5: cut}, {})
    with pytest.raises(ValueError):
        g.threshold([float("nan")], 5)


def test_no_groups_no_claims():
    cut = g.threshold(range(8), 5)
    p = g.Pair("a", "b", (998, 999), (True, True))
    assert g.totals([p], 1, cut, False)["model_groups"] == 0
    assert g.totals([p], 1, cut)["human_groups"] == 0
    assert g.excess(8, 4, 0, 0) == 1


def test_exchangeable_rank_tail_matches_exhaustive_allocations():
    pytest.importorskip("scipy")
    for n, m in ((3, 2), (5, 3), (2, 6)):
        for k in range(1, n + 1):
            # In descending order, if the kth calibration rank is j, j-k test
            # ranks were higher. Enumerate every possible set of n ranks.
            hits = [s[k - 1] - k for s in combinations(range(1, n + m + 1), n)]
            for x in range(m + 1):
                assert g.excess(n, m, k, x) == pytest.approx(sum(v >= x for v in hits) / comb(n + m, n))
            assert sum(hits) / len(hits) / m == pytest.approx(k / (n + 1))


def test_adjustment_and_frozen_results():
    assert g.adjusted({"b": 0.02, "a": 0.015, "c": 0.6}) == pytest.approx({"a": 0.045, "b": 0.045, "c": 0.6})
    cache = load_json(g.SUMMARY)
    assert cache["tests"] == len(DOMAINS) + len(TEXT_DOMAINS) == 42
    assert set(cache["domains"]) == set(DOMAINS)
    assert len(cache["archives"]) == 4
    for scope, domains in [("review", TEXT_DOMAINS), ("core", CORE), ("all", DOMAINS)]:
        for pct in [5, 1]:
            summary = cache["macro"][scope][str(pct)]["all"]
            assert summary["original"]["domains"] == len(domains)
            for k in g.FIELDS:
                assert summary["maxima"][k] <= min(summary["original"][k], summary["raw_maxima"][k])
    for d in TEXT_DOMAINS:
        assert cache["domains"][d]["direct"]["limits"] == cache["domains"][d]["review"]["limits"]
    for name, data in cache["archives"].items():
        for values in data["scores"].values():
            assert len(values) == 3
            for field in ("original", "maxima"):
                sets = [
                    row["original"] if field == "original" else row["levels"]["5"]["maxima"]
                    for row in values.values()
                ]
                assert len({(r["human"], r["human_groups"]) for r in sets}) == 1, name


def test_one_sided_rank_has_same_false_exclusions_as_previous_two_sided_check():
    from turingbench.origin.catalog import RESULTS

    old = load_json(RESULTS / "group-ranks.json")
    current = load_json(g.SUMMARY)
    for d, engines in current["domains"].items():
        for e, r in engines.items():
            baseline = old["domains"][d]["engines"]["direct" if e == "review" else e]["test"]
            exclusion = r["test"]["levels"]["5"]["raw_maxima"]
            assert (baseline["human_missed"], baseline["human_groups_missed"]) == (
                exclusion["human"],
                exclusion["human_groups"],
            )
