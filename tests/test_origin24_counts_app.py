"""No GPU or remote weights. Check input windows, rendering, saved decision parity and release counts."""

import json

import pytest

from turingbench.origin import batch, brief, classify, counts_app, genres, local
from turingbench.origin import counts as c
from turingbench.origin.__main__ import parser, summary
from turingbench.origin.catalog import load_json


def test_manual_genre_never_routes_to_original_reader_and_has_80_units(tmp_path):
    words = " ".join(["first", *(["quick"] * 83), "second"])
    a = classify.text_observation(words, "recipes")
    assert a[-1].endswith("second") and "first" not in a[-1]
    assert a[1]["units"] == 80
    assert a == local.observe(words.encode(), "text", "recipes")
    assert a == batch.observe(json.dumps(dict(domain="recipes", text=words)).encode(), tmp_path)
    b = classify.text_observation(words, "reviews")
    assert b[-1].startswith("first") and "second" not in b[-1]
    assert b[2] == []
    with pytest.raises(ValueError, match="80"):
        local.observe(b"too short", "text", "books")
    with pytest.raises(ValueError, match="counts"):
        classify.Detector("review").predict(b)
    assert parser().parse_args(["--engine", "counts", "--domain", "news", "--text", "X"]).domain == "news"


def test_abridged_sample_is_one_version_and_has_no_target_field():
    for field in ("books", "copywriting", "slide-aesthetics"):
        h, k = counts_app.sample(field, 0, 0)
        a, g = counts_app.sample(field, 0, 1)
        assert k == g
        assert h[0] == a[0] == field and h[-1] == a[-1] is None and h[2] == a[2] == []
        assert set(h[1]) == set(a[1]) == set(c.definition(field)["columns"])
        assert not (set(h[1]) & {"group", "year", "case", "tag", "side"})
    with pytest.raises(ValueError):
        counts_app.sample("web-ui", 0, 2)


def test_inference_replay_has_an_audited_numeric_report_and_does_not_read_text(monkeypatch):
    import hashlib

    from turingbench.origin import counts_reader as cr
    from turingbench.origin.common import dump

    domain = "data-viz"
    item, key = counts_app.sample(domain, 0, 1)
    ref = c.reference(domain)
    params = dict(offset=0, slope=2, n=40, groups=40, dev_auc=0.8, human=[-1] * 40, model=[2] * 40)
    metric = dict(
        auc=0.7,
        brier=0.24,
        ece=0.08,
        coverage=0.2,
        fpr=0.03,
        tpr=0.14,
        reverse=0.04,
        interval=dict(auc=[0.5, 0.8]),
        any_alert_groups=1,
    )
    monkeypatch.setattr(
        cr,
        "resources",
        lambda d: (
            ref,
            dict(parameters=dict(simple=params, chinese=params)),
            dict(test=dict(pairs=32, groups=30, chinese=metric, simple=metric, evidence=dict(exact=0.9))),
        ),
    )
    cells = c.clues(ref, [item[1][j] for j in ref["columns"]])
    assert "model" in c.leaders(cells)
    messages = {k: c.generate(domain, v) for k, v in c.variants(cells)}
    scores = {
        "full": dict(margin=2, tokens=78, choice=1, corrections=3),
        **{name: 2 - (0.1 if name == "model" else -0.1) for name in c.leaders(cells)},
    }
    raw = dict(
        split="test",
        case=key,
        tag="M",
        input=hashlib.sha256(dump(messages).encode()).hexdigest()[:32],
        output=scores,
        free=None,
    )
    monkeypatch.setattr(counts_app, "read", lambda _: iter([raw]))
    result = counts_app.review(item, 0.5, record=(key, 1))
    assert result["decision"] == "model"
    assert result["audit"]["corrections"] == 3 and "3 处" in result["audit"]["note"]
    assert result["evidence"]["model"]["confirmed"]
    assert summary(result) == brief.attach(result)["brief"]["text"]
    assert result["explanation"] in messages["full"][1]
    raw["input"] = "bad"
    with pytest.raises(ValueError, match="prompt"):
        counts_app.review(item, 0.5, record=(key, 1))


def test_36_release_domains_and_live_free_replay():
    results = load_json(c.SUMMARY)
    assert set(results["domains"]) == set(c.NAMES)
    assert sum(v["pairs"] for v in results["panels"].values()) == 30587
    assert sum(v["evidence"]["greedy"]["n"] for v in results["panels"].values()) == 864
    for d in genres.LABELS:
        assert len(load_json(c.path(d, "detail"))["test"]) == len(genres.CONFIGS)
    for d in ("news", "copywriting", "photo", "game-cooperation"):
        item, key = counts_app.sample(d, 0, 1)
        answer = counts_app.review(item, 0.5, record=(key, 1))
        assert answer["test"]["real"] == results["domains"][d]["test"]["pairs"]
        assert answer["engine"] == "counts" and answer["replayed"] and answer["audit"]["tokens"] > 0
        assert all(e["model"] + e["human"] >= 8 for e in answer["evidence"].values())
        assert "计数" in brief.attach(answer)["brief"]["text"]
