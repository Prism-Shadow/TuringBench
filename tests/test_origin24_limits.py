"""Stopping reason and terminal punctuation controls, with no source material in fixtures."""

from collections import Counter

import pytest

from turingbench.origin.catalog import DATA, RESULTS, load_json
from turingbench.origin.common import read


def test_all_initial_limit_hits_replayed_twice():
    table = list(read(DATA / "challenge" / "budget.jsonl.gz"))
    result = load_json(RESULTS / "text-transfer" / "budget" / "summary.json")
    assert len(table) == len({(r["case"], r["source"]) for r in table}) == result["n"] == 1331
    assert sum(r["archive"] == "primary" for r in table) == 999
    assert Counter(r["source"] for r in table) == dict(ministral14=1322, glm9=8, qwen9=1)
    assert all(v["relaxed"]["limit"] == min(1440, 3 * v["repeat"]["limit"]) for v in table)
    assert all(v[k]["readable"] for v in table for k in ["repeat", "relaxed"])
    assert sum(v["same"] and v["prefix"] for v in table) == 9
    assert len(result["cells"]) == 20 and sum(r["n"] for r in result["cells"]) == 1331
    assert len(result["uncapped"]) == 402
    # Keep this ancillary table synchronized with the comma fix in the held-out translation records.
    fixed = {
        (v["source"], v["measure"]): v
        for v in result["uncapped"]
        if v["domain"] == "localization"
        and v["split"] == "test"
        and v["measure"] in ("anchor_loss", "missing_year")
    }
    assert len(fixed) == 6 and all(v["human"] == 0 for v in fixed.values())
    for (m, label), v in fixed.items():
        assert v["n"] == (52 if label == "anchor_loss" else 48)
        expected = 1 / 52 if (m, label) == ("ministral14", "anchor_loss") else 0
        assert v["ai"] == expected
    assert [
        sum(r[key] for r in result["cells"])
        for key in ("repeated_cap", "relaxed_cap", "same", "prefix", "strict")
    ] == [1021, 21, 15, 92, 9]
    chinese = next(r for r in result["cells"] if r["archive"] == "d2l-zh" and r["source"] == "ministral14")
    assert chinese["groups"] == 9 and chinese["strict"] == 4
    assert all(sum(r["transitions"].values()) == r["n"] for r in result["cells"])
    assert chinese["transitions"] == {
        "as_model_to_uncertain": 135,
        "uncertain_to_as_model": 13,
        "as_model_to_as_model": 38,
        "uncertain_to_uncertain": 129,
    }
    rate = chinese["all_effects"]["as_model"]
    assert rate["repeat"] == 173 / 315 and rate["relaxed"] == 51 / 315


def functions():
    pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    from turingbench.origin import ending_inputs, ending_study

    return ending_inputs, ending_study


def test_same_words_one_new_character_in_both_languages():
    source, _ = functions()
    n, both = source.matched("第一，二。", "横跨日历？？", "zh", 48)
    assert n == 3
    assert both["human"] == {"bare": "第一，二", "stop": "第一，二。"}
    assert both["ai"] == {"bare": "横跨日", "stop": "横跨日。"}
    n, both = source.matched("I'd walk 3.5 mi.", "... then a bell!", "en", 3)
    assert n == 3
    assert both["human"] == {"bare": "I'd walk 3.5", "stop": "I'd walk 3.5."}
    assert both["ai"]["stop"] == "... then a bell."
    assert source.matched("?!", "!!!", "en", 10) == (0, {})
    with pytest.raises(ValueError):
        source.matched("a", "b", "en", 0)


def test_probability_decomposition_and_shared_groups():
    _, analysis = functions()
    c0 = dict(offset=-0.55, slope=0.91)
    c1 = dict(offset=0.13, slope=0.31)
    for a, b, x, y in [(-0.7, 1.1, c0, c1), (0, 0, c0, c1), (-1, 2, c1, c1)]:
        u, v, model, other = analysis.decompose(a, b, x, y)
        assert v - u == pytest.approx(model + other)
        reverse = analysis.decompose(b, a, y, x)
        assert reverse == pytest.approx((v, u, -model, -other))
        if a == b:
            assert model == 0
        if x == y:
            assert other == 0
    x = [dict(f=1), dict(f=0), dict(f=0)]
    # Each resampled cluster has a fixed outcome per domain.
    group = ["a", "a", "b"]
    assert analysis.means(x, group, draws=30)["values"]["f"] == pytest.approx(1 / 3)
    t = analysis.means(x, group, ["d", "e", "e"], 100)
    assert t["values"]["f"] == 0.5
    assert t["interval"]["f"] == [0.5, 0.5]
    assert 0 < t["draws"] < 100
    assert "interval" not in analysis.means(x, ["a"] * 3)


def test_primary_and_replay_denominators_match_the_frozen_pairs():
    source, _ = functions()
    pairs = [r for d in source.PANELS[:-1] for r in source.primary(d)]
    assert len(pairs) == 7335 and all(0 < r["units"] <= 48 for r in pairs)
    extra = list(source.extended())
    assert len(extra) == 1331 and all(0 < r["units"] <= 192 for r in extra)
    assert set(r["case"] for r in extra) & set(r["case"] for r in pairs)
