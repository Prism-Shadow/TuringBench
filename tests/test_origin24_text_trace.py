"""Reader-visible arithmetic, source excerpts, code-point offsets and terms with no matches."""

from __future__ import annotations

import pytest

from turingbench.origin import counts_board, writing
from turingbench.origin import text_trace as trace


@pytest.mark.parametrize(
    "text",
    [
        "我想先喝杯茶。她说：“如果来得及，还能去河边走一会儿。”她说‘别忘了钥匙！’",
        "Long-Winded notes… Working, I'd rather use Python3 or API_v1. API_v1. Í, İ'm learning. 😃",
        "🚃  去 哪 ？一、设置 0.72。2,000.0人；（补: 例子）。“约定” ‘年’\t",
        "37..\nΔ. This is great. This is great. however, We saw 3 cases. Look, Again!!!",
        "#!(...) \u200b\u3000（】【〉<>&amp; ！！！",
        "Once;    This😊 . \u200bI\u0307在这里，我在这里。",
        "!",
        "🗻",
        "42",
        "第一个实验\t<em>标点</em>，我想了又想…",
    ],
)
def test_normalized_locations_and_all_features(text):
    obj = trace.Trace(text)
    actual = writing.features(text)
    assert set(actual) == set(writing.TEXT_NAMES)
    for k, value in actual.items():
        result = obj.inspect(k, value)
        assert result["value"] == value and result["calculation"] and result["qualification"]
        assert len(result["locations"]) <= trace.LIMIT
        for loc in result["locations"]:
            span = obj.text[loc["start"] - 1 : loc["end"]]
            assert span[: trace.VISIBLE] == loc["excerpt"]
            assert loc["truncated"] == (len(span) > trace.VISIBLE)


def test_repeated_terms_and_spans_are_counted_independently():
    ex = trace.Trace("🚲 蓝天白云。蓝天白云，也有蓝天白云。")
    v = ex.inspect("word_repeat4")
    assert [i["excerpt"] for i in v["locations"]] == ["蓝天白云"] * 3
    assert v["locations"][0]["start"] == 3
    assert v["value"] == round(2 / 11, 7)
    assert ex.inspect("first")["locations"] == []
    with pytest.raises(ValueError):
        ex.inspect("max_freq", 2)


def test_explanations_do_not_reveal_words_in_the_arithmetic():
    s = "Norimagnus " * 7
    words = {"model": dict(key="max_freq", value=1.0)}
    trace.attach(s, words)
    d = words["model"]["trace"]
    assert "Norimagnus" not in d["calculation"] + d["qualification"]
    assert d["locations"][0]["excerpt"] == "Norimagnus"
    assert len(d["locations"]) == trace.LIMIT
    long = trace.Trace("q" * 5000).inspect("word_len")
    assert len(long["locations"][0]["excerpt"]) == 30
    assert long["locations"][0]["truncated"]


def test_source_panels_are_connected_and_escape_text():
    for n, call, func in (
        ("evidence", "measurementTrace(data.excerpts", "escape"),
        ("app", "measurementTrace(v.trace)", "labelText"),
    ):
        code = (counts_board.VIEW / (n + ".js")).read_text(encoding="utf8")
        assert call in code and all(f"{func}(v.{name})" in code for name in ("excerpt", "before", "after"))
    with pytest.raises(KeyError):
        trace.Trace("X").inspect("made-up")
