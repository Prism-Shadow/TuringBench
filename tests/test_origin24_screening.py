"""Inspect within-generator task failures without pooling source labels."""

from collections import Counter

import pytest

np = pytest.importorskip("numpy")
from turingbench.origin import screening as scr
from turingbench.origin.catalog import RESULTS, load_json


def brute(p, y, weights):
    # Expand the weights first, then count every positive/negative comparison.
    a, b = np.repeat(p, weights), np.repeat(y, weights)
    positive = a[b == 1]
    negative = a[b == 0]
    if not len(positive) or not len(negative):
        return np.nan, np.nan if not len(positive) else scr.FRACTION
    auc = np.mean([float(x > z) + 0.5 * (x == z) for x in positive for z in negative])
    left = len(a) * scr.FRACTION
    expected = 0.0
    for value, n in sorted(Counter(a).items(), reverse=True):
        take = min(n, left)
        expected += take * np.sum(positive == value) / n
        left -= take
    return auc, expected / len(positive)


def test_weighted_top_fraction_and_rank_match_brute_force():
    rng = np.random.default_rng(42)
    for n in (3, 11, 25, 120):
        p = np.sort(rng.integers(0, 5, size=n))[::-1]
        y = rng.integers(0, 2, size=n)
        w = rng.integers(0, 4, size=(10, n))
        w[:, 0] += 1
        start = np.r_[0, np.flatnonzero(np.diff(p)) + 1]
        got = scr.rank_summary(w, start, y)
        target = [brute(p, y, row) for row in w]
        np.testing.assert_allclose(got, target, equal_nan=True)


def test_flat_scores_and_group_floor():
    data = [(str(i), i % 2, 0.55, "uncertain") for i in range(20)]
    x = scr.describe(data, draws=35)
    assert x["top_recall"] == pytest.approx(0.2)
    assert x["issue_auc_interval"] == pytest.approx([0.5, 0.5])
    assert x["uncertain"] == 20 and x["missed_issues"] == 10
    assert "issue_auc" not in scr.describe(data[:-1] * 4, draws=5)
    assert scr.pair_rank([(0.9, True), (0.1, False), (0.9, False)]) == 0.75
    assert scr.pair_rank([(0.9, False)]) is None


def test_published_screening_counts_cover_all_original_tests():
    table = load_json(RESULTS / "screening.json")
    assert len(table["cohorts"]) == 52 and len(table["same_question"]) == 4
    for r in table["cohorts"]:
        assert r["n"] == r["alerts"] + r["uncertain"] + r["human"]
        assert r["issues"] == r["alerted_issues"] + r["missed_issues"]
        assert 0 <= r["alerted_issues"] <= r["alerts"]
        if r["domain"] == "python" and r["check"] == "failed":
            assert r["n"] == {"test": 146, "external": 159}[r["split"]]
        if "issue_auc" in r:
            assert r["groups"] >= 20 and min(r["issue_groups"], r["other_groups"]) >= 10
