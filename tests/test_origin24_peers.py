"""Training-only comparable pairs are secondary to the actual deletion tests."""

from collections import Counter

import pytest

from turingbench.origin import peers
from turingbench.origin.catalog import load_json, matrix
from turingbench.origin.classify import artifacts
from turingbench.origin.evidence import explain, table, target


def test_script_class_and_length_round_inward():
    assert peers.script(0.4, 0.2) == "han"
    assert peers.script(0.1, 0.5) == "latin"
    assert peers.script(0.3, 0.3) == "mixed"
    assert peers.script(0.11, 0) == "mixed"
    assert peers.limits(21) == (17, 26)
    assert peers.limits(48) == (39, 60)
    assert peers.limits(0) == (0, 0)


def test_peers_require_both_documents_from_the_same_training_pair():
    d = "personal-essay"
    s, ref, _, _ = artifacts(d)
    cols = s["columns"]
    x = matrix(d, {"test"})[0]["x"][0]
    signals = explain(ref, x, target(table(ref, x)), s)
    result = peers.attach(d, x, signals)
    assert result["available"]
    n = x[cols.index("units")]

    def close(v):
        q = dict(zip(cols, v, strict=True))
        return (
            peers.script(q["han"], q["latin"]) == result["script"]
            and 4 * n <= 5 * q["units"]
            and 4 * q["units"] <= 5 * n
        )

    sample = [r for r in matrix(d, {"train"}) if all(map(close, r["x"]))]
    assert len(sample) == result["pairs"]
    assert len({r["group"] for r in sample}) == result["groups"]
    for side in signals.values():
        for e in side:
            j = cols.index(e["key"])
            a, b = e["training_bin"]

            def inside(v):
                return (a is None or a <= v[j]) and (b is None or v[j] < b)

            assert e["peers"]["human"] == sum(inside(r["x"][0]) for r in sample)
            assert e["peers"]["model"] == sum(inside(r["x"][1]) for r in sample)


def test_no_support_does_not_create_an_effect():
    d = "personal-essay"
    s, ref, _, _ = artifacts(d)
    x = [0] * len(s["columns"])
    signals = explain(ref, x, target(table(ref, x)), s)
    group = peers.attach(d, x, signals)
    assert group["warning"] and not group["available"]
    assert all("peers" not in t for side in signals.values() for t in side)


def test_stratified_frequency_can_reverse_and_size_is_not_number_of_groups():
    items = [("g", [1], [0])] * 3 + [("h", [0], [1])]
    v = peers.measure(items, 0, 1, 2, 0.5, Counter(g=3, h=1))
    assert v["human"] == 3 and v["model"] == 1
    assert v["model_rate"] == 0.25 and v["human_rate"] == 0.75
    assert v["direction"] == "opposite" and v["group_difference"] == pytest.approx(0)
    assert peers.association(2, 2, -1) == "equal"


def test_whole_peer_audit_covers_12_text_domains():
    outcome = load_json(peers.OUT)
    assert len(outcome["conditions"]) == 24
    t = outcome["total"]
    assert t["observations"] == 14670
    assert t["reported"] == sum(t["peer_" + k] for k in ("same", "opposite", "equal"))
    assert 0 < t["previously_same_now_opposite"] <= t["peer_opposite"] <= t["reported"]
    assert t["has_opposite"] <= t["eligible"]
