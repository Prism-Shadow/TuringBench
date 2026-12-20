"""A newly sampled web address alone cannot show an independent article or byline."""

from collections import Counter

import pytest

from turingbench.origin import writer_inputs as wi
from turingbench.origin import writer_source as ws


def test_locator_and_overlap():
    assert ws.domain("chinawriter.com.cn/n1/2021/0412/c404018-030.html") == "personal-essay"
    with pytest.raises(ValueError):
        ws.domain("chinawriter.com.cn/n1/2022/0412/c404017-030.html")
    s = "甲 乙！丙，\n丁"
    assert ws.canonical(s) == "甲乙丙丁"
    assert list(ws.grams("abcabc", 3)) == ["abc", "bca", "cab", "abc"]
    assert list(ws.grams("A" * 23)) == []
    assert wi.comparison("甲 乙。", "甲乙") == dict(identical=True, reference_present=True, common=2)
    assert wi.comparison("甲 乙。", "甲乙丙") == dict(identical=False, reference_present=True, common=2)


def test_choice_is_independent_of_listing_order_and_prior_material():
    def source(name, group, letter, archive="commoncrawl"):
        return dict(
            key=name,
            group=group,
            source=name,
            year=2020,
            archive=archive,
            asof="2021-03-02",
            choices=[("1", letter * 30, letter * 32)],
        )

    pools = {
        "personal-essay": [source("B", "g1", "乙"), source("A", "g1", "甲"), source("C", "old", "丙")],
        "fiction": [
            source("D", "g1", "丁"),
            source("E", "g3", "庚"),
            source("F", "g4", "辛"),
            source("G", "g4", "壬", "wayback"),
        ],
    }

    def sample():
        stat = {k: Counter() for k in ws.DOMAINS}
        group = {"old"}
        selected = ws.select(pools, group, {"庚" * 24}, stat)
        assert len(selected) == len({r["group"] for r in selected}) == 2
        assert selected[1]["source"] == "F" and selected[1]["archive"] == "commoncrawl"
        assert stat["personal-essay"] == Counter(kept=1, primary_byline=1, repeated_byline=1)
        assert stat["fiction"] == Counter(kept=1, repeated_byline=2, overlap=1)
        return selected

    first = sample()
    for records in pools.values():
        records.reverse()
    assert sample() == first


def test_six_unit_positions_ignore_within_text_echo():
    grams = {"a": ["abc", "abc", "xyz"], "b": ["xyz", "def"], "c": ["nnn"]}
    hits = wi.reuse(grams)
    assert hits == {
        "a": dict(shared=1, positions=3),
        "b": dict(shared=1, positions=2),
        "c": dict(shared=0, positions=1),
    }
    texts = dict(zip(wi.SIDES, ["四十" * 40, "山" * 40, "天" * 31, "海" * 70], strict=True))
    width, views, meta, pieces = wi.measure(texts)
    assert width == 31 and set(views["human"]) == {"native", *("equal-" + m for m in wi.MODELS)}
    for name, limit in zip(wi.MODELS, (40, 31, 48), strict=True):
        key = "equal-" + name
        assert len(wi.terms(views[name][key])) == len(wi.terms(views["human"][key])) == limit
    assert all(len(v) == 26 for v in pieces.values())
    assert all(set(item["matched"]) == set(wi.MARKERS) for item in meta.values())
    texts[wi.MODELS[-1]] = ""
    width, views, meta, pieces = wi.measure(texts)
    assert width == 0 and not pieces and not views[wi.MODELS[-1]] and "native" in views["human"]
    assert all("matched" not in v for v in meta.values())


def test_summary_requires_real_dates_and_byline():
    pytest.importorskip("bs4")

    def sample(when="2019年5月6日", name="甲乙"):
        return (
            f"<div class='end_info'>来源 | {name} {when}</div>"
            + "<div class='end_article'>"
            + "<p>我在春天看见一树海棠开了。</p>" * 4
            + "</div>"
        )

    counts = Counter()

    def parse(html):
        return ws.article(html, "2019-05-07", "personal-essay", counts)

    assert parse(sample())[1] == 2019
    assert not parse(sample("2019年6月2日"))
    assert not parse(sample(name="编辑部"))
    assert not parse(sample().replace("我", "你"))
    assert counts == Counter(late=1, byline=1, structure=1)


def test_prose_fiction_reports_keep_misses_and_share_byline_groups():
    from turingbench.origin import transfer_note
    from turingbench.origin.catalog import RESULTS, load_json

    data = load_json(RESULTS / "writer" / "summary.json")["domains"]
    for d, size, flagged, uncapped in (("personal-essay", 426, 0, 216), ("fiction", 73, 1, 42)):
        sample = data[d]
        historical = sample["sources"]["human"]
        assert historical["n"] == sample["pairs"] == size
        assert sum(historical["decisions"].values()) == size
        assert historical["decisions"].get("model", 0) == flagged
        assert historical["human_flag_interval"][1] > flagged / size
        assert sample["uncapped"]["n"] == uncapped
        assert len({v["total"] for v in sample["writing"]["reuse"].values()}) == 1
        notice = transfer_note.study(d, "review")
        assert notice["archives"][-1]["key"] == "archived-writer"
        assert str(size) in notice["summary"] and "二项区间" in notice["summary"]
        assert all(v["key"] != "archived-writer" for v in transfer_note.study(d, "direct")["archives"])
        for m, v in sample["comparisons"].items():
            assert v["pairs"] == v["matched"] == size
            assert sample["uncapped"]["comparisons"][m]["matched"] == uncapped
            assert v["native"]["by_human"] == historical["decisions"]
            assert v["native"]["by_model"] == sample["sources"][m]["decisions"]
            assert v["native"]["groups"] == size
            assert sample["sources"][m]["longest"] < 24


def test_phrase_intersection_by_reference_document_not_by_position():
    from turingbench.origin import writer_echo as e

    sample = e.windows("甲乙，丙丁乙丁", 6, 2, {("丙", "丁")})
    assert len(sample["loose"]) == 5 and len(sample["compact"]) == 4 and len(sample["unprompted"]) == 3
    assert ("乙", "丙") not in sample["compact"]
    bank = e.library([["p"] * 4 + ["q"], ["p"], ["z"] * 2])
    assert bank[0]["p"] == 2 and list(bank[1]) == ["p"]
    assert e.query(["p", "q", "q", "out"], bank, reduced=True) == dict(
        positions=4, hits=3, peak=2, drop1=2, drop10=2, singleton=2, strict=0
    )
    assert e.query(["q", "q"], bank, reduced=True)["strict"] == 2
    with pytest.raises(ValueError):
        e.windows("甲乙", 3, 2, set())


def test_reference_and_lookup_halves_are_disjoint_in_all_conditions():
    from turingbench.origin import writer_echo as e
    from turingbench.origin.catalog import load_json

    tables = e.lookup()
    assert len(tables) == 2 * 2 * 3 * 4 * 3
    report = load_json(e.OUT)
    for repeat in e.SPLITS:
        for d, n in (("personal-essay", 213), ("fiction", 37)):
            for side in wi.SIDES:
                group = f"{d}/{repeat}/6/{side}/unprompted"
                assert len(tables[group]) == n
                count = sum(v["strict"] > 0 for v in tables[group].values())
                result = report["results"][f"{d}/{repeat}/6/strict"]
                assert count == result["observations"][side]["matches"]
    assert e.split([0, 1, 2], "test") == e.split([2, 0, 1], "test")
