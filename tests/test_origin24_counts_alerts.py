"""Zero observed false alerts do not demonstrate that future alerts will be right."""

import pytest

from turingbench.origin import counts_alerts as risk


def test_all_correct_and_abstaining_are_distinct():
    pytest.importorskip("scipy")

    def make(label):
        return {v: label for v in risk.method.PRIORS}

    def tally(x, y):
        records = {str(i): dict(human=make(x), ai=make(y)) for i in range(15)}
        return risk.evaluate(sorted(records), records)

    perfect = tally("human", "model")
    blind = tally("uncertain", "uncertain")
    frames = perfect["scenarios"]
    assert len(frames) == 9 and risk.TOTAL == 720
    for side in ("human", "model"):
        for r in frames:
            v = r[side]
            assert v["precision"] == 1 and v["true"] == 15 and v["false"] == 0
            assert 0 < v["joint"][0] < v["interval"][0] < 1
        for r in blind["scenarios"]:
            assert r[side]["precision"] is r[side]["interval"] is r[side]["joint"] is None
    first = risk.summary([perfect, blind])[0]["model"]
    assert first["available"] == first["no_false"] == 1
    assert first["joint"]["50"] == 0


def test_rates_and_prevalence_are_separate():
    pytest.importorskip("scipy")
    cases = {
        str(i): {
            s: {p: "model" if (s == "ai" or i == 3) else "uncertain" for p in risk.method.PRIORS}
            for s in risk.SOURCES
        }
        for i in range(100)
    }
    data = risk.evaluate(list(cases), cases)["scenarios"]
    tiny = data[0]["model"]
    assert tiny["correct_per_1000"] == 10 and tiny["false_per_1000"] == pytest.approx(9.9)
    assert tiny["precision"] == pytest.approx(10 / 19.9)
    assert data[-1]["model"]["precision"] == pytest.approx(100 / 101)
    assert risk.display("python", 0.11, "model") is None
    assert risk.display("python", 0.01, "uncertain") is None


def test_released_group_size_adjustment_and_coverage(monkeypatch):
    risk.verify()
    saved = risk.load_json(risk.OUTPUT)
    assert sum(r["groups"] for r in saved["domains"].values()) == 19884
    p = risk.display("personal-essay", 0.1, "model")
    assert p["groups"] == 388 and p["true"] == 52 and p["false"] == 0
    assert p["interval"][0] == pytest.approx(0.3609402853)
    assert p["joint"][0] == pytest.approx(0.2411048730)
    assert risk.display("fiction", 0.1, "model")["precision"] is None
    for group in saved["panels"].values():
        assert next(v for v in group if v["prevalence"] == v["setting"] == 10)["model"]["joint"]["80"] == 0
    load = risk.load_json
    monkeypatch.setattr(risk, "load_json", lambda p: saved if p == risk.OUTPUT else load(p))
    saved["domains"]["personal-essay"]["scenarios"][4]["model"]["false"] += 1
    with pytest.raises(ValueError, match="predictive"):
        risk.verify()


def test_manual_replay_shows_both_base_rate_and_single_probability():
    from turingbench.origin import counts_app as app

    item, key = app.sample("personal-essay", 2, 1)
    r = app.review(item, 0.1, record=(key, 1))
    assert r["decision"] == "model" and r["probability"] == pytest.approx(0.82132672425)
    a = r["alert_stream"]
    assert a["precision"] == 1 and a["note"] in app.brief(r)["text"]
    assert "alert_stream" not in app.review(item, 0.11, record=(key, 1))
    item, key = app.sample("open-qa", 0, 1)
    absent = app.review(item, 0.5, record=(key, 1))
    assert absent["decision"] == "uncertain" and "alert_stream" not in absent
    assert "917" in app.brief(absent)["text"]
