"""A more selective policy cannot claim benefits on the basis of fewer alerts alone."""

from itertools import permutations

import pytest

from turingbench.origin import joint_text
from turingbench.origin.application import Review
from turingbench.origin.catalog import RESULTS, load_json
from turingbench.origin.classify import Detector
from turingbench.origin.writing import TEXT_DOMAINS


def test_same_verdict_and_refusal_for_every_pair():
    for a in ("uncertain", "human", "model"):
        for b in ("uncertain", "human", "model"):
            assert joint_text.verdict(a, b) == (a if a == b else "uncertain")
    with pytest.raises(ValueError):
        joint_text.verdict("machine", "human")


def test_paired_report_preserves_each_score_without_blending():
    def example(d="context-recall"):
        shared = dict(
            domain=d, domain_zh="上下文承接", prior=0.15, candidates=[], clipped=False, caution="test"
        )
        a = dict(**shared, engine="review", probability=0.95, decision="model")
        b = dict(
            **shared,
            engine="passages",
            probability=0.16,
            decision="human",
            ledger=dict(units=26, retained=26),
        )
        return a, b

    a, b = example()
    r = joint_text.combine(a, b)
    assert (r["decision"], r["estimates"]) == ("uncertain", {"review": 0.95, "passages": 0.16})
    assert "probability" not in r
    assert "相反" in r["flags"][0] and "CrossWOZ" in r["limits"][0]
    assert "19 份" in r["limits"][0] and "20 份" in r["limits"][0]
    assert r["readers"] == dict(review=a, passages=b)
    for name, val in (("domain", "fiction"), ("prior", 0.5), ("engine", "review")):
        with pytest.raises(ValueError):
            joint_text.combine(a, {**b, name: val})
    with pytest.raises(ValueError):
        joint_text.combine(*example("poster"))
    b["decision"] = "uncertain"
    assert "有一种" in joint_text.combine(a, b)["flags"][0]
    b["decision"] = "model"
    assert joint_text.combine(a, b)["decision"] == "model"


def test_use_both_without_holding_two_models(monkeypatch):
    from turingbench.origin import direct

    reader = Detector("agreement", "cpu")
    reader.prepare()
    review = reader.application
    assert isinstance(review, Review)
    # No feature measurements in this scheduler fixture. A real vector triggers the distance report.
    sample = ("fiction", None, [], "一个测试片段")
    calls = []

    def direct_read(det, obs, prior, adjusted_length):
        assert obs is sample and adjusted_length and review.parts.model is None
        det.model = object()
        calls.append("text")
        return {"a": prior}

    def piece_read(obs, prior):
        assert obs is sample and review.text.model is None
        calls.append("parts")
        review.parts.model = object()
        return {"b": prior}

    monkeypatch.setattr(direct, "analyze", direct_read)
    monkeypatch.setattr(review.parts, "predict", piece_read)
    monkeypatch.setattr(joint_text, "combine", lambda a, b: a | b)
    assert reader.predict(sample, prior=0.1) == {"a": 0.1, "b": 0.1}
    assert reader.predict(sample, prior=0.6) == {"a": 0.6, "b": 0.6}
    assert calls == ["text", "parts", "parts", "text"]
    with pytest.raises(ValueError):
        reader.predict(("speech", {}, [], "x"))
    with pytest.raises(ValueError):
        reader.predict(sample, 0)


def test_published_denominators_and_common_history():
    data = load_json(RESULTS / "agreement.json")
    assert set(data["domains"]) == set(TEXT_DOMAINS)
    assert len(data["archives"]) == 4
    assert len(data["news"]["common"]) == 9
    assert data["news"]["human"]["real"] == 2735
    assert all(r["real"] == 1846 for r in data["news"]["common"].values())
    for study in (data["domains"], data["archives"]):
        for variants in study.values():
            assert len({v["reports"]["both"]["false_model"] for v in variants.values()}) == 1
            for item in variants.values():
                reports = item["reports"]
                t = reports["both"]
                for k in (
                    "accepted",
                    "errors",
                    "detections",
                    "false_human",
                    "false_model",
                    "groups_affected",
                ):
                    assert t[k] <= min(reports["review"][k], reports["passages"][k])
                assert t["accepted"] == sum(x["n"] for x in item["same_volume"].values())
                assert t["errors"] == sum(x["agreement_errors"] for x in item["same_volume"].values())
                assert t["false_model"] == item["cells"]["human"]["model"]["model"]
                assert t["false_human"] == item["cells"]["model"]["human"]["human"]
    rows = [v["ai"] for v in data["domains"].values()]
    assert sum(r["real"] for r in rows) == 7335
    assert sum(r["reports"]["both"]["errors"] for r in rows) == 31
    assert sum(r["same_volume"][k]["score_errors"] for r in rows for k in ("model", "human")) == 24
    assert data["domains"]["localization"]["ai"]["reports"]["both"]["accepted"] == 0


def test_quota_respects_direction_and_fractional_ties_without_labels():
    pytest.importorskip("numpy")
    from turingbench.origin.agreement import Reading, same_volume

    for source, opp, high, low in [("human", "model", 0.01, 0.04), ("model", "human", 0.99, 0.96)]:
        rows = [
            Reading("g", source, high, source, source),
            Reading("g", opp, low, source, source),
            Reading("h", source, low, source, "uncertain"),
            Reading("h", source, low, source, opp),
        ]
        for order in permutations(rows):
            x = same_volume(order, source)
            assert (x["n"], x["available"], x["tied"], x["fractional"]) == (2, 4, 3, 1)
            assert x["score_errors"] == pytest.approx(1 / 3)
            assert x["agreement_errors"] == 1
            assert same_volume(order, opp)["n"] == 0


def test_disagreement_is_distinct_from_abstention():
    pytest.importorskip("numpy")
    from turingbench.origin.agreement import Reading, assess

    items = [
        Reading("g", "model", 0.87, "model", "human"),
        Reading("h", "human", 0.2, "human", "uncertain"),
        Reading("h", "human", 0.92, "model", "model"),
    ]
    r, _ = assess(items, draws=0)
    assert r["opposite"] == 1
    assert r["reports"]["both"]["accepted"] == 1
    assert r["reports"]["both"]["group_fpr"] == 1
    assert r["reports"]["both"]["issued_fpr"] == 0.5
    assert r["reports"]["both_minus_review"]["issued_tpr"] == -1
    with pytest.raises(ValueError):
        Reading("g", "human", float("nan"), "model", "human")
    with pytest.raises(ValueError):
        assess([], 0)
