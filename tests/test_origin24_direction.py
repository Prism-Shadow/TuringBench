"""Controls for the cross-generator analysis. All measurements are artificial."""

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")


def test_sign_test_has_one_vote_per_group_and_distinct_weights():
    from scipy.stats import binomtest

    from turingbench.origin.consistency import describe, tail

    samples = [("a", 1, 2)] * 1000 + [("b", 4, 1), ("c", 1e-7, 0)]
    r = describe(samples)
    assert r["gap"] > 0 > r["group_gap"]
    assert (r["up"], r["down"], r["ties"]) == (1, 1, 1)
    assert tail(19, 0) == 1
    for n in (20, 30, 153, 421, 850):
        for k in (0, n // 3, n // 2, n - 4, n):
            assert tail(k, n - k) == pytest.approx(
                binomtest(k, n, 0.5, alternative="greater").pvalue, abs=0, rel=1e-11
            )
    with pytest.raises(ValueError):
        describe([("c", 1, float("inf"))])


def test_all_generators_required_for_same_direction_and_holm():
    from turingbench.origin.consistency import ANSWERERS, compare, holm

    samples = [(i, i < 13, {m: (0, 1) for m in ANSWERERS}) for i in range(20)]
    result, parts = compare(samples, "failed")
    assert result == dict(p=2**-19, direction=1, means=1, retained_means=1)
    assert all(p["up"] == 20 and p["retained_up"] == 13 for p in parts)
    assert compare(samples, "retrieval")[0]["p"] == 1
    assert holm([0.05, 1.0, 0.04, 0.01]) == pytest.approx([0.12, 1, 0.12, 0.04])
    with pytest.raises(ValueError):
        holm([1.01])
    for _, _, values in samples:
        values[ANSWERERS[-1]] = (0, -1)
    result, _ = compare(samples, "failed")
    assert result["p"] == 1 and result["means"] == 0
    assert compare([], "failed")[0]["retained_means"] == 0


def test_matching_endpoints_and_counts_require_identical_references():
    from turingbench.origin.consistency import ANSWERERS, joint_items

    r = dict(
        checks={m: dict(gap=[1, 2], reuse=[0, 1], recurrence=[3, 4]) for m in ANSWERERS},
        repeated=dict(human=0.5, **{m: 0.4 for m in ANSWERERS}),
    )
    del r["checks"][ANSWERERS[1]]["recurrence"]
    r["checks"]["ai"]["gap"][0] += 2e-7
    out = dict(joint_items(r))
    assert set(out) == {"bank", "gap"} and set(out["bank"].values()) == {(0.5, 0.4)}
    r["checks"]["ai"]["gap"][0] += 2e-7
    with pytest.raises(ValueError, match="Human reference"):
        dict(joint_items(r))
