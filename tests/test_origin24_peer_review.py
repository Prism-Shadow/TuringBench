"""The low-support simulation can only change an issued decision to an abstention."""

import pytest

np = pytest.importorskip("numpy")
from turingbench.origin import peer_review, peers
from turingbench.origin.catalog import load_json


def test_withholding_in_both_directions_preserves_denominators():
    f = peer_review.events
    h = [f("human", True), f("model", False), f("uncertain", True), f("human", False)]
    m = [f("model", False), f("model", True), f("human", False), f("uncertain", False)]
    refs, out = peer_review.compare(["a", "b", "b", "c"], h, m, draws=60)
    assert refs["withheld_model"] == 1
    assert out["input"]["withheld_human"] == 1
    assert out["actual"]["coverage"] == 0.75
    assert out["actual"]["among_issued"] == pytest.approx(1 / 3)
    assert out["simulated"]["coverage"] == 0.25
    assert out["simulated"]["detected"] == 0.25
    assert out["simulated"]["error"] == 0
    assert out["change"]["human_fp"] == -0.25


def test_no_alerts_is_not_zero_conditional_error():
    x = [peer_review.events("human", False)] * 3
    _, result = peer_review.compare(["a", "b", "c"], x, x, draws=20)
    assert result["actual"]["among_issued"] == 0.5
    assert result["simulated"]["among_issued"] is None
    assert result["interval"]["among_issued"] is None


def test_frozen_decisions_and_availability_match_independent_replay():
    report = load_json(peer_review.OUT)
    primary = [row for row in report["cohorts"].values() if row["primary"]]
    total = load_json(peers.OUT)["total"]
    assert len(primary) == 12 and len(report["cohorts"]) == 16
    assert total["eligible"] == sum(
        2 * r["complete"] - r["historical"]["missing"] - r["results"]["ai"]["input"]["missing"]
        for r in primary
    )
    assert sum(v["historical"]["model"] for v in primary) == 52
    assert sum(v["historical"]["withheld_model"] for v in primary) == 0
    for v in report["cohorts"].values():
        for row in v["results"].values():
            assert row["input"]["n"] == v["historical"]["n"] == v["complete"]
            for key in peer_review.STATS:
                if key != "among_issued":
                    assert row["simulated"][key] <= row["actual"][key]
