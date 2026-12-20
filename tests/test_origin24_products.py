"""Mechanism tests for matched catalogue measurements. These strings are test fixtures."""

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
from turingbench.origin import briefs
from turingbench.origin import catalogue_inputs as catalog
from turingbench.origin import catalogue_study as study


def test_reuse_retains_multiplicity_and_drops_overlapping_spans():
    seq = briefs.tokens("甲" * 8 + "灰色" + "乙" * 8 + "优雅" + "丙" * 6)
    attrs = {briefs.tokens("灰色")}
    raw, no_attr, strict = briefs.windows(seq, attrs, len(seq))
    assert sum(raw.values()) == len(seq) - 5
    assert sum(no_attr.values()) == sum(raw.values()) - 7
    assert sum(strict.values()) == 7
    assert briefs.counts(strict, strict) == 9 + 9 + 1
    # A term that crosses the matched length limit must not leave an apparent new window.
    _, cut, _ = briefs.windows(seq, attrs, 9)
    assert sum(cut.values()) == 3 and all(len(set(w)) == 1 for w in strict)
    assert briefs.tokens("A，b 甲1.2") == ("a", "b", "甲", "1.2")


def test_pair_weights_count_copies_but_no_self_edges():
    i, j = np.array([0, 0, 1]), np.array([1, 2, 2])
    weights = np.array([[1, 1, 1], [0, 2, 1], [2, 1, 0], [1, 1, 2]])
    x = np.array([[2, 4], [5, 10], [7, 14]])
    actual = briefs.bootstrap(i, j, x, weights)
    np.testing.assert_allclose(actual[:, 0], [14 / 3, 7, 2, 26 / 5])
    np.testing.assert_allclose(actual[:, 1], 2 * actual[:, 0])
    with pytest.raises(ValueError, match="No eligible"):
        briefs.bootstrap(i, j, x, np.array([[3, 0, 0]]))


def test_ties_and_different_word_list_sizes():
    sizes = np.array([[1, 2], [3, 2]])
    hits = np.array([[[1, 1, 1, 2]], [[3, 2, 1, 0]]])
    r = briefs.attribute_scores(sizes, hits)
    assert r["credit"][:, 0].tolist() == [0.75, 0.25]
    assert r["tied"][:, 0].tolist() == [0.5, 0.5]
    assert r["own"][0, 0] == 1
    assert r["rival"][0, 0] == 0.75
    assert not briefs.distinguish({briefs.tokens("牛仔")}, {briefs.tokens("牛仔布")})


def test_prompt_change_and_counters(monkeypatch):
    a = ["类型#裙", "颜色#黑色", "质地#牛仔布"]
    r = dict(case="ex", early=a, aligned=a, human="这段话只在历史材料里")
    edit = catalog.variants(r["case"], a)
    assert edit["new"] in catalog.COLORS and edit["old"] != edit["new"]
    assert edit["context"].split("*") == sorted([a[0], a[2], "颜色#" + edit["new"]])
    assert catalog.variants("none", a + ["风格#黑色系"]) is None
    assert catalog.variants("two", a + ["颜色#白色"]) is None
    r["change"] = edit
    monkeypatch.setattr(catalog, "subjects", lambda: [r])
    jobs = list(catalog.jobs())
    assert len(jobs) == 2 and {v["sample_seed"] for v in jobs} == {"ex"}
    assert all(r["human"] not in v["instruction"] for v in jobs)
    targets = catalog.dictionaries(r)
    both = catalog.score("甲" * 80 + "黑色" + edit["new"], targets, edit)
    assert (both["lead"]["both"], both["full"]["both"]) == (0, 1)
    assert study.color_case(both) == "both"
    assert study.color_case(catalog.score("", targets, edit)) == "neither"


def test_published_product_tables_retain_distinct_analyses():
    from turingbench.origin.catalog import load_json

    data = load_json(briefs.STATS)
    assert data["draws"] == 2000
    assert data["all"]["products"] == 514
    assert (
        data["all"]["attributes"]["pairs"] > data["all"]["strict"]["pairs"] > data["all"]["strict10"]["pairs"]
    )
    assert data["all"]["alignment"]["pairs"] == 23723
    assert "credit" in data["all"]["alignment"] and "per_million" in data["all"]["attributes"]


def test_catalogue_additional_products_and_reused_inputs():
    from turingbench.origin.catalog import load_json

    spec, rows = study.inputs()
    report = load_json(study.OUT)
    assert len(rows) == len(set(r["case"] for r in rows)) == 1200
    assert sum(r["equal"] for r in rows) == 833
    for m in catalog.MODELS:
        for r in rows:
            if r["equal"]:
                assert r["models"][m]["early"] == r["models"][m]["aligned"]
        cases = [r["models"][m] for r in rows if "color" in r["original"]]
        result = report["models"][m]["color"]
        assert sum(result["changed"].values()) == len(cases) == 193
        assert result["changed"]["new"] == sum(study.color_case(c["changed"]) == "new" for c in cases)
        assert sum(result["transitions"].values()) == len(cases)
        assert not any(x["clipped"] or x["missing"] for x in report["models"][m]["diagnostics"].values())
        assert report["models"][m]["measures"]["full"]["aligned"]["n"] == 334
    assert spec["unique"] == report["unique"] == 1200 * 2 - 833 + 193
    assert report["all"]["products"] == 702
    assert report["all"]["pairs"] == report["uncapped"]["pairs"] == 124972
