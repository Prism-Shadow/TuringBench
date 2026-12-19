"""Recover terminal punctuation sensitivity and verify that alerts never change the main verdict."""

import json
from types import SimpleNamespace

import pytest

from turingbench.origin import ending_check as check
from turingbench.origin import ending_inputs as source
from turingbench.origin import short_text
from turingbench.origin.catalog import load_json, sha256
from turingbench.origin.common import read
from turingbench.origin.evidence import calibrated


def test_edit_is_one_character_only():
    for raw, lang, mark in [
        ("Let &amp;lt; stand here  \n", "en", "."),
        ("我想起了那张旧车票", "zh", "。"),
        ("Ratio 3.14", "en", "."),
        ("东西南北  11", "zh", "。"),
    ]:
        op, letter, modified = check.alternative(raw, lang)
        assert op == "add" and letter == mark
        assert modified == raw.rstrip() + mark + raw[len(raw.rstrip()) :]
        assert check.alternative(modified, lang) == ("remove", letter, raw)
        n = short_text.describe(raw)[0]
        assert short_text.describe(modified) == [n, 0, 0]
    for text in ["", " ", "？", "a?", "OK!", "again...", "Hello .", "好。。", "好。”", "...", "a" * 20000]:
        assert check.alternative(text, "en") is None
    assert check.alternative("Hello", "unknown") is None
    assert check.alternative("句尾.", "zh") == ("remove", ".", "句尾")


def test_both_orders_are_exact_for_the_specified_prior():
    low = dict(offset=0.17, slope=1.7)
    high = dict(offset=-0.15, slope=2.9)
    for prior in (0.5, 0.1, 0.9):
        a, b, raw, curve = check.decompose(-1, 0.35, low, high, prior)
        assert a == calibrated(-1, low, prior)
        assert b == calibrated(0.35, high, prior)
        assert raw == pytest.approx(
            ((calibrated(0.35, low, prior) - a) + (b - calibrated(-1, high, prior))) / 2
        )
        assert raw + curve == pytest.approx(b - a)
        assert check.decompose(0.35, -1, high, low, prior) == pytest.approx((b, a, -raw, -curve))
        assert check.decompose(-1, -1, low, high, prior)[2] == 0
        assert check.decompose(-1, 0.35, high, high, prior)[3] == 0
    with pytest.raises(ValueError):
        check.decompose(1, 2, low, high, 1)


def test_lexical_matching_keeps_internal_punctuation_and_numbers():
    n, clips = source.matched("It's rainy. Really!", "3,200 people, waiting.", "en", 2)
    assert n == 2
    assert clips["human"] == dict(bare="It's rainy", stop="It's rainy.")
    assert clips["ai"] == dict(bare="3,200 people", stop="3,200 people.")
    assert source.matched("他给我 1.25 元。", "你好！", "zh", 48)[1]["human"]["stop"] == "他给。"
    assert source.matched("?", "Some", "en", 5) == (0, {})
    with pytest.raises(ValueError):
        source.matched("A", "B", "en", 0)


def test_public_predictions_match_transitions_without_excerpts():
    d = load_json(source.CACHE / "summary.json")
    assert sorted(d["sources"]) == sorted(source.PANELS)
    assert len(d["by_domain"]) == 12 and len(d["extended"]) == 20
    for panel in source.PANELS:
        root = source.CACHE / source.label(panel)
        assert sha256(root.with_suffix(".json")) == d["sources"][panel]
        path = root.with_suffix(".jsonl.gz")
        meta = load_json(root.with_suffix(".json"))
        assert meta["sha256"] == sha256(path)
        rows = list(read(path))
        assert len(rows) == meta["info"]["samples"]
        if panel == source.REPLAY:
            assert len(rows) == sum(q["pairs"] for q in d["extended"]) == 1331
        else:
            assert len(rows) == d["by_domain"][panel]["pairs"]
        for r in rows:
            assert set(r) == {"case", "views", "y"}
            assert set(r["views"]) == {"human_bare", "human_stop", "ai_bare", "ai_stop"}
            for view in r["views"].values():
                keys = {"clipped", "codes", "desc", "flags", "margin", "parts", "removed"}
                assert set(view) in (keys, keys | {"same_input"})
            for side in ("human", "ai"):
                a, b = (r["views"][side + "_" + v] for v in ("bare", "stop"))
                assert not a["same_input"] and a["desc"][2] == 1
                assert b["desc"] == [a["desc"][0], 0, 0]
    pool = d["pooled"]
    assert (pool["groups"], pool["pairs"], pool["selected"]) == (4026, 7335, 7335)
    for side, bare, stop, both, opposite in [("human", 34, 108, 16, 14), ("ai", 3726, 4124, 3430, 6)]:
        q = pool[side]
        assert sum(q["decisions"].values()) == pool["pairs"]
        assert q["decisions"]["human_model"] == opposite
        assert q["decisions"]["model_model"] == both
        for k, num in [
            ("bare_model", bare),
            ("stop_model", stop),
            ("both_model", both),
            ("opposite", opposite),
        ]:
            assert q["values"][k] * pool["pairs"] == pytest.approx(num)
            assert q["interval"][k][0] <= q["values"][k] <= q["interval"][k][1]
        assert q["values"]["both_human"] + q["values"]["both_model"] == pytest.approx(
            q["values"]["both_decisive"]
        )
        assert q["values"]["change"] == pytest.approx(q["values"]["reader"] + q["values"]["calibration"])


def test_alternate_score_is_identical_to_second_independent_read(monkeypatch):
    from turingbench.origin import brief, decoder, direct, word_checks
    from turingbench.origin.classify import text_observation

    def encode(text, add_special_tokens):
        return SimpleNamespace(ids=list(text), offsets=[(i, i + 1) for i in range(len(text))])

    calls = []

    def simulate(model, codec, domain, items, device, batch):
        calls.append(len(items))
        return [
            dict(margin=0 if None in t["parts"] else 8 if t["parts"][-1].endswith(".") else -8, codes="XXXX")
            for t in items
        ]

    monkeypatch.setattr(direct, "predict", simulate)
    monkeypatch.setattr(decoder, "predict", simulate)
    monkeypatch.setattr(word_checks, "examine", lambda *args: None)
    detector = SimpleNamespace(
        model=None,
        codec=SimpleNamespace(tok=SimpleNamespace(backend_tokenizer=SimpleNamespace(encode=encode))),
        device="cpu",
        prepare=lambda: None,
    )

    def result(value):
        return direct.analyze(detector, text_observation(value, "empathy"), 0.25, adjusted_length=True)

    sample = "We waited for another train outside in the cold and I still remember the old blue suitcase"
    a = result(sample)
    b = result(sample + ".")
    for v, t in [(a, b), (b, a)]:
        item = v["ending_check"]
        assert item["original"] == v["probability"]
        assert item["counterfactual"] == t["probability"]
        assert item["decision"] == t["decision"]
        assert item["opposite"] == ({v["decision"], t["decision"]} == {"human", "model"})
        assert item["alert"] and item["reader"] + item["calibration"] == pytest.approx(item["delta"])
        assert sample not in json.dumps(item)
        assert item["message"] in brief.attach(v)["brief"]["text"]
    assert len(calls) == 4 and min(calls) > 1
    assert "ending_check" not in result(sample + "?")
    long = result((sample + " ") * 6)
    assert len(calls) == 6 and long["ending_check"]["identical_input"]
    assert long["ending_check"]["reader"] == 0 and long["ending_check"]["clipped"]
