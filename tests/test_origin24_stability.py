"""A shared refusal is not a shared explanation. A group has one weight across all panels."""

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")

from turingbench.origin import why_study as study


def test_seed_changes_retain_direction_and_condition_on_nonempty():
    x = study.proposal("XXXX", "XXXX")
    assert x["both_empty"] and x["signed_set"]
    assert x["same_given_nonempty"] is x["overlap_given_nonempty"] is None
    x = study.proposal("ABCX", "BACX")
    assert x["signed_set"] and not x["exact"] and x["overlap_given_nonempty"] == 1
    x = study.proposal("AXCX", "CXAX")
    assert x["any_opposite"] and x["overlap_given_nonempty"] == 0
    x = study.proposal("AFCX", "AXCX")
    assert x["overlap_given_nonempty"] == pytest.approx(2 / 3)
    for bad in ("ABC", "AXAX", "RXXX", "XXXC", "XAXX", "AAXX"):
        with pytest.raises(ValueError):
            study.proposal("XXXX", bad)


def test_recheck_recovers_verified_then_fallback_candidates():
    fixed = dict(slope=1.0, offset=0.0)
    item = dict(parts=5, codes="AXDX", margin=2.0, removed=[1.91, 0, 1.96, 3, -1])
    view, effects = study.visible(item, fixed)
    assert view == {"model": ["A", "E"], "human": ["D"]}
    assert effects == {"A": 1, "B": 1, "D": -1, "E": 1}
    with pytest.raises(ValueError):
        study.visible(dict(item, codes="FXDX"), fixed)
    with pytest.raises(ValueError):
        study.visible(dict(item, removed=[]), fixed)
    single, effects = study.visible(dict(parts=1, codes="XXXX", margin=2.0, removed=[]), fixed)
    assert not single["model"] and not single["human"] and not effects


def test_matched_primary_fraction_does_not_credit_abstentions():
    old = ({"model": ["A", "B"], "human": ["C"]}, {"A": 1, "B": 1, "C": -1})
    new = ({"model": ["B", "C"], "human": ["A"]}, {"A": -1, "B": 1, "C": 1})
    result = study.paired(old, new, "model", "model", 0.88, 0.93)
    assert result["same_decisive"] and result["changed_fragment_sign"]
    assert not result["first_given_agreement"] and not result["disjoint_given_agreement"]
    result = study.paired(old, new, "model", "human", 0.88, 0.03)
    assert result["opposite_conclusion"] and result["model_to_human"]
    assert result["first_given_agreement"] is None and result["disjoint_given_agreement"] is None
    result = study.paired(old, new, "uncertain", "uncertain", 0.5, 0.51)
    assert not result["same_decisive"] and result["same_conclusion"]
    assert result["changed_direction_given_decisive"] is None
    assert result["absolute_probability_change"] == pytest.approx(0.01)


def test_shared_cluster_weights_pooled_and_domain_denominators():
    a = study.resample([("g", dict(first=True, unseen=None)), ("g", dict(first=True, unseen=None))], 100)
    b = study.resample(
        [
            ("g", dict(first=False, unseen=True)),
            ("h", dict(first=None, unseen=None)),
            ("h", dict(first=None, unseen=None)),
        ],
        100,
    )
    x = study.summarize({"a": a, "b": b})
    assert x["items"] == 5 and x["groups"] == 2
    v = x["metrics"]["first"]
    assert v["estimate"] == pytest.approx(2 / 3) and v["domain_mean"]["estimate"] == 0.5
    assert v["groups"] == 1 and v["interval"] is None
    assert x["metrics"]["unseen"]["domain_mean"]["domains"] == 1
    assert study.summarize({"a": a})["metrics"]["unseen"]["estimate"] is None
    c = study.resample([("h", dict(first=False, unseen=False))], 100)
    d = study.resample(
        [
            ("g", dict(first=True, unseen=None)),
            ("g", dict(first=True, unseen=None)),
            ("h", dict(first=False, unseen=False)),
        ],
        100,
    )
    assert np.allclose(a["values"] + c["values"], d["values"])
    assert study.summarize({"d": d})["metrics"]["first"]["interval"] == pytest.approx(
        study.summarize({"a": a, "c": c})["metrics"]["first"]["interval"]
    )
