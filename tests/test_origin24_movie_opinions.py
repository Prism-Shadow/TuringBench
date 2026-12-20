"""Verify archival metadata, independent word references, prompt shifts, and equal-film study design."""

from __future__ import annotations

import pytest

pytest.importorskip("numpy")

from turingbench.origin import movie_archive as src
from turingbench.origin import movie_comparisons as compare
from turingbench.origin import movie_reuse as reuse
from turingbench.origin import movie_study as summary
from turingbench.origin import movie_words as words
from turingbench.origin.catalog import load_json
from turingbench.origin.common import read


def test_strict_link_is_not_loose_key_and_excludes_ambiguous_accounts():
    record = ("title", "name", "2015-10-21", "2017-01-01", "4", "同 一篇文字。" * 7)
    base = dict(original="1", title="title", text="同一篇文字。" * 7, hits=[record])
    # Allow whitespace in the archived edition, disallow changed punctuation, repeated authors and hits.
    assert src.legacy_key("谢 谢？") == src.legacy_key("谢谢。")
    actual, counts = src.retain(
        [dict(base, case=k) for k in "ab"]
        + [
            dict(base, case="c", text=base["text"].replace("。", "，")),
            dict(base, case="d", hits=[record] * 2),
            dict(base, case="e", hits=[(*record[:3], "2022-01-01", *record[4:])]),
        ]
    )
    assert [x["case"] for x in actual] == ["a"]
    assert counts == dict(included=1, duplicate_user=1, different=1, many=1, dates=1)
    assert not src.dated("2018-01-02", "2017-03-02")
    assert not src.dated("bad", "2020-01-02")


def test_movie_pairs_do_not_recycle_ratings_or_show_archived_reviews():
    sample = [
        dict(case=str(j), stars=s, length=n, group=g, title="春天", text="隐藏的私有原文")
        for j, (s, n, g) in enumerate(
            [(1, 110, "a"), (5, 113, "a"), (2, 112, "a"), (3, 110, "a"), (4, 110, "b"), (5, 123, "a")]
        )
    ]
    p = list(src.pair_opinions(sample))
    assert p == list(src.pair_opinions(sample[::-1]))
    assert len(p) == 1 and p[0]["low"] == "2" and p[0]["high"] == "1"
    lo, hi = (src.task(p[0], sample[int(p[0][s])]) for s in ("low", "high"))
    assert lo["sample_seed"] == hi["sample_seed"]
    assert lo["instruction"].replace("2星", "5星") == hi["instruction"]
    assert "私有" not in str(lo)
    with pytest.raises(ValueError):
        src.task(p[0], sample[4])


def test_excluded_film_does_not_set_the_attitude_score():
    a = [
        dict(group="target", side=s, text="今天天气" + ("难过" if s else "明朗"))
        for s in (0, 1)
        for _ in range(20)
    ]
    b = [
        dict(group="elsewhere", side=s, text="另外" + ("明朗" if s else "难过"))
        for s in (0, 1)
        for _ in range(5)
    ]
    c = words.Words(a + b)
    assert c.evaluate("target", "明朗")["attitude"] > 0
    assert c.evaluate("elsewhere", "明朗")["attitude"] < 0
    assert c.evaluate("target", "今天天气")["other_terms"] == 0
    assert c.evaluate("target", "今天天气")["hit"] == 1
    assert c.evaluate("target", "天气")["attitude"] == 0
    assert c.evaluate("target", "")["hit"] == 0.5
    with pytest.raises(ValueError):
        words.Words(a + b[:-1])


def test_exclude_own_film_and_treat_continuity_conservatively():
    owners = compare.ownership({"a": ("x", ["q", "q", "p"]), "b": ("x", ["q"]), "c": ("y", ["p"])})
    assert owners["a"] == dict(shared=1, positions=3)
    assert owners["b"]["shared"] == 0
    assert reuse.overlap(["p", "q", "q"], 0, reuse.index([(0, ["p", "q"]), (1, ["p"])])) == 1
    film = words.mask(["星河"])
    for gap in ("，", "  ", "《星河》", "星河", "三星", "5分", "AAA", "8", "\t"):
        t = "甲乙丙" + gap + "丁戊己"
        assert words.redact(t, film) == "甲乙丙丁戊己"
        assert reuse.contiguous(t, film, set(), 64)["intact"] == []
    t = "甲乙丙丁戊己"
    assert reuse.contiguous(t, film, set(), 64)["intact"] == [t]
    assert not reuse.contiguous(t, film, {t}, 64)["intact"]
    assert reuse.contiguous(t * 3, film, set(), 18)["inner"] == [t]


def test_public_opinions_are_dated_and_have_no_free_text_or_user_names():
    meta = load_json(src.META)
    assert sum(meta["selection"].values()) == meta["candidates"] == 2960
    assert all(2000 <= int(k) < 2022 for k in meta["years"])
    assert sum(meta["years"].values()) == meta["selection"]["included"] == 2611
    pairs = list(read(src.SCHEDULE))
    assert len(pairs) == 255
    assert len({z[k] for z in pairs for k in ("low", "high")}) == 2 * len(pairs)
    assert all(0 <= z["difference"] <= src.MAX_DIFFERENCE for z in pairs)
    ref = load_json(words.REF_META)
    assert sum(ref["per_side"].values()) * 2 == ref["n"] == 41608
    assert max(map(int, ref["years"])) < 2022
    assert len(ref["per_side"]) == 28
    n = 0
    for r in read(compare.OPEN):
        assert set(r) == {
            "case",
            "group",
            "year",
            "prompt",
            "model",
            "target",
            "width",
            "screened",
            "human",
            "output",
        }
        assert r["year"] < 2022 and r["prompt"] in src.TEMPLATES.values()
        for side in ("human", "output"):
            assert all(v is None or type(v) in (bool, float, int) for v in r[side].values())
        n += 1
    assert n == compare.public_meta()["counts"]["pairs"] == 23498
    view = load_json(reuse.STUDY)
    assert view["pairs"] == load_json(summary.PUBLISHED)["prompts"]["personal"]["pairs"] == 2377


def test_resampling_is_matched_at_movie_level():
    result = summary.bootstrap([[[0, 1, 0.2], *[[1, 0.5, 0.5] for _ in range(3)]]] * 3)
    assert result["attitude"]["interval"] == pytest.approx([1, 1])
    assert result["hit"]["change"] == pytest.approx(-0.5)
    assert result["repeat"]["change"] == pytest.approx(0.3)
    assert result["repeat"]["higher"] == 3


def test_movie_warning_uses_shared_native_controls_and_separate_equal_prefix_estimate():
    from turingbench.origin import transfer_note

    extra, note = transfer_note.movie_followup("review")
    assert "510 份历史短评" in note and "48.6%" in note and "91.2%" in note
    assert {r["n"] for r in extra["rows"]} == {510}
    assert all(r["groups"] == 27 and r["issued_fpr"] == 0 for r in extra["rows"])
    assert extra in transfer_note.study("personal-essay", "review")["archives"]
    assert all(r["key"] != "opinion" for r in transfer_note.study("personal-essay", "direct")["archives"])
    _, risk = transfer_note.movie_followup("counts")
    assert "4.7%" in risk and "24.4%" in risk and "等长开头" in risk
    with pytest.raises(ValueError):
        transfer_note.movie_followup("direct")
