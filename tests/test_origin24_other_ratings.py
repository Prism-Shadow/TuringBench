"""Held historical human judgements, news alignment and non-destructive numeric corrections."""

from __future__ import annotations

import csv
import math
from collections import Counter
from copy import deepcopy
from decimal import Decimal
from itertools import combinations, product
from xml.etree.ElementTree import fromstring

import pytest

from turingbench.origin import anchor_review as revision
from turingbench.origin import fed_ratings as fed
from turingbench.origin import news_translation as news
from turingbench.origin.catalog import RESULTS, load_json, matrix, sha256
from turingbench.origin.common import read


def study():
    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    pytest.importorskip("threadpoolctl")
    from turingbench.origin import translation_study

    return np, translation_study


def test_fed_counts_ignore_only_explicit_abstentions():
    assert fed.histogram([0, "N/A", 0, 2, "N/A (skip)"], 2) == [2, 0, 1]
    for row in ([0] * 4, [2] * 6, [True] * 5, ["3"] * 5, [-1] * 5, [3] * 5, [None] * 5):
        with pytest.raises(ValueError):
            fed.histogram(row, 2)
    rows = list(read(fed.FILE))
    assert Counter(r["system"] for r in rows) == dict(Human=41, Meena=40, Mitsuku=44)
    assert len({r["item"] for r in rows}) == len(rows) == 125
    assert all(set(r) == {"system", "item", "turn", "conversation"} for r in rows)
    total = 0
    for key in fed.FIELDS:
        for row in rows:
            total += sum(n for n, _, _ in fed.ballots(row, *key))
    saved = load_json(fed.OUTPUT)
    assert saved["ballots"] == 23750 and total == saved["numeric"] == 23583
    assert len(saved["items"]) == 20 and saved["data"] == sha256(fed.FILE)
    assert sum(len(entry["comparison"]) for entry in saved["items"]) == 40


def test_fed_panel_means_and_missingness_do_not_overweight_more_votes():
    np = pytest.importorskip("numpy")
    key = ("turn", "Specific", 2)

    def sample(*votes):
        return dict(turn=[{**dict.fromkeys(fed.SURVEY["turn"]), "Specific": counts} for counts in votes])

    a = sample([5, 0, 0], [0, 0, 1], [0, 0, 0])
    b = sample([0, 0, 0], [0, 0, 0], [0, 2, 3])
    assert list(fed.ballots(b, *key))[-1] == (5, 8, 4)
    values, extra = fed.aggregate([a, b], key)
    assert values == pytest.approx([1.0, 1.6])
    assert extra["mean"] == pytest.approx(1.3)
    assert extra["extremes"] == pytest.approx([10 / 30, 48 / 30])
    assert (extra["votes"], extra["unrated"], extra["scored_panels"]) == (11, 19, 3)
    assert extra["agreement"] == 14 / 20
    w = np.array([[1, 2], [3, 0], [0, 0]], dtype=float)
    sample = np.array([[1, np.nan], [4, 3]], dtype=float)
    got = fed.weighted(w, sample)
    assert got[0] == pytest.approx([3, 3])
    assert got[1, 0] == 1.0 and np.isnan(got[1, 1]) and np.isnan(got[2]).all()


def test_wmt_schema_numbering_and_different_sources(monkeypatch):
    monkeypatch.setattr(news, "N_SYSTEMS", 1)
    doc = fromstring("""
        <doc id="doc">
          <src lang="en"><seg id="1">First.</seg><seg id="2">Second.</seg></src>
          <ref lang="zh" translator="B"><seg id="2">乙后</seg><seg id="1">乙先</seg></ref>
          <hyp lang="zh" system="sys"><seg id="1">机先</seg><seg id="2">机后</seg></hyp>
          <ref lang="zh" translator="A"><seg id="1">甲先</seg><seg id="2">甲后</seg></ref>
        </doc>
    """)
    a, b = list(news.parse(doc))
    assert (a[0], b[0]) == tuple(news.identifier("doc", i) for i in (1, 2))
    assert a[1] == b[1]
    assert a[2:] == ("First.", dict(zip((*news.HUMAN, "sys"), ["甲先", "乙先", "机先"], strict=True)))
    doc[1][1].set("id", "2")
    with pytest.raises(ValueError, match="Invalid segment"):
        list(news.parse(doc))
    doc[1][1].set("id", "0")
    with pytest.raises(ValueError, match="non-consecutive|Non-consecutive"):
        list(news.parse(doc))


def test_control_uses_non_ties_and_duplicate_judge_is_counted_once():
    assert not news.control(9, 0)
    assert news.control(9, 1) and not news.control(8, 2)
    assert news.control(10, 0) and not news.control(0, 10)

    def entry(i, score, who="a", kind="TGT", whole="False", lang="zho"):
        return [who, "s", str(i), kind, "eng", lang, str(score), "d", whole, "", ""]

    lines = [entry(i, 50 + i) for i in range(10)]
    lines.extend(entry(i, 15, kind="BAD") for i in range(10))
    lines += [
        entry(0, 70),
        entry(0, 0, "b"),
        entry(1, 20, "b"),
        entry(0, 0, whole="True"),
        entry(0, 0, lang="deu"),
    ]
    cases = {news.identifier("d", i + 1) for i in range(10)}
    result, info = news.ratings(lines, cases, {"s"})
    assert (info["TGT"], info["whole"], info["targets_collapsed"], info["valid_collapsed"]) == (13, 1, 12, 10)
    assert (info["judges"], info["valid_judges"], info["checks_matched"]) == (2, 1, 10)
    a = result[(news.identifier("d", 1), "s")]
    assert a["verified"]["raw"] == 60 and a["verified"]["n"] == 1
    assert a["verified"]["z"] == pytest.approx(4.5 / math.sqrt(8.25))
    assert a["all"]["raw"] == 30 and a["all"]["n"] == 2
    assert result[(news.identifier("d", 2), "s")]["verified"]["raw"] == 51
    for extra in (entry(10, 60), entry(-1, 60), entry(1, 101), entry(1, 40, kind="wrong"), entry(1, 50)[:-1]):
        with pytest.raises(ValueError):
            news.ratings(lines + [extra], cases, {"s"})


def test_numeric_forms_and_preceding_punctuation():
    for phrase, expected in [
        ("零", "0"),
        ("零点二", "0.2"),
        ("十二点五", "12.5"),
        ("九十九", "99"),
        ("一百零三", "103"),
        ("两千零三十", "2030"),
        ("二〇二一", "2021"),
        ("十", "10"),
    ]:
        assert news.number(phrase) == Decimal(expected)
    for malformed in ["三成", "一百二", "点一", "十十", "一百零", "百", "二十十", "十万", "一二十"]:
        assert news.number(malformed) is None
    s = "甲，２０１８年，增幅，３．５％，金额 1,900 和 2,2020 。.5%"
    assert news.quality.anchors(s) == (set(), set())
    assert news.quality.anchors(news.punctuation(s)) == ({2018}, {Decimal("3.5")})
    assert news.relaxed("二〇二一年，百分之三十和百分之五点三") == ({2021}, {Decimal(30), Decimal("5.3")})
    assert news.relaxed("三成、二零二四五、六十年代") == (set(), set())
    cell = news.flags("丙，2012年增百分之五", ({2012}, {5}), ({2012}, {5}), ["丙", "丙，2012年增百分之五"])
    assert cell["strict"]["year"]["missed"] == 1 and cell["relaxed"]["year"]["missed"] == 1
    assert cell["corrected"]["year"]["missed"] == 0 and cell["corrected"]["percent"]["missed"] == 1
    assert cell["extended"]["percent"]["missed"] == 0
    assert cell["exact"] == cell["same"] == [False, True]


def test_primary_correction_replays_but_does_not_replace_detector_inputs():
    raw = matrix(news.DOMAIN, ["test"])
    assert len(raw) == 623
    restored = revision.apply(deepcopy(raw), "primary", "initial")
    assert raw == restored
    revised = revision.apply(deepcopy(raw), "primary")
    assert [r["x"] for r in raw] == [r["x"] for r in revised]
    y = [r["checks"]["missing_year"] for r in revised if "missing_year" in r["checks"]]
    assert len(y) == 48 and tuple(map(sum, zip(*y))) == (0, 2)
    assert sum("anchor_loss" in r["checks"] for r in revised) == 52
    edited = deepcopy(raw)
    edited[0]["checks"]["anchor_new"] = [99, 99]
    with pytest.raises(ValueError, match="Raw translation"):
        revision.apply(edited, "primary")
    with pytest.raises(ValueError, match="Incomplete"):
        revision.apply(deepcopy(raw[1:]), "primary")

    def by_key(path):
        with path.open(encoding="utf-8-sig", newline="") as f:
            return {(r["domain"], r["key"]): r for r in csv.DictReader(f)}

    initial = by_key(revision.STATS / "initial.csv")
    corrected = by_key(RESULTS / "outcomes.csv")
    assert corrected.keys() == initial.keys() and len(initial) == 197
    assert {k for k in corrected if corrected[k]["diff"] != initial[k]["diff"]} == {
        ("localization", "anchor_loss"),
        ("localization", "missing_year"),
    }
    assert sum(corrected[k]["q"] != initial[k]["q"] for k in initial) == 17
    flags = lambda tab: {k for k, v in tab.items() if float(v["q"]) < 0.05}
    assert len(flags(initial)) == 120 and flags(initial) == flags(corrected)


def test_all_anonymous_cells_align_with_verified_counts_and_two_human_refs():
    index = load_json(news.INDEX)
    assert index["version"] == 2 and index["groups"] == 68 and index["cases"] == 1002
    assert index["overlap"]["any"] == 0 and len(index["systems"]) == 29
    count = Counter()
    for row in news.checked():
        assert not any(row["repeated"])
        for key, cell in row["outputs"].items():
            assert set(cell) == {"x", "strict", "relaxed", "corrected", "extended", "exact", "same", "da"}
            for mode, rating in cell["da"].items():
                if rating:
                    assert set(rating) == {"raw", "n", "z"} and math.isfinite(rating["z"])
                    count[mode] += rating["n"]
                    count[mode + " outputs"] += 1
            if key in news.HUMAN:
                assert cell["exact"][news.HUMAN.index(key)] is True
    assert count == {"all": 70234, "verified": 67190, "all outputs": 28708, "verified outputs": 28465}
    diag = load_json(news.OUT / "diagnostics.json")
    assert diag["selection"] == sha256(news.INDEX)
    assert (diag["ratings"]["raw"]["items"], diag["ratings"]["raw"]["groups"]) == (691, 48)
    assert diag["ratings"]["raw"]["model_minus_mean"]["estimate"] == pytest.approx(-3.31694354)


def test_preference_ranking_is_macro_within_prompt_with_ties_and_pair_centering():
    np, ts = study()
    p = np.array([[0.4, 0.7, 0.7], [0.3, 0.6, 0.2], [0.4, 0.9, 0.1], [0.1, 0.5, 0.9]])
    q = np.array([[4, 2, 1], [2, 2, 2], [np.nan, 2, 1], [5, 1, 0]], float)
    ratio, sizes = ts.within(p, q)
    assert sizes.tolist() == [3, 0, 1, 3]
    assert np.isnan(ratio[1]) and ratio[[0, 2, 3]] == pytest.approx([5 / 6, 0, 1])
    comparison = [[] for _ in p]
    for u, v in combinations(range(3), 2):
        seen = [i for i in range(len(q)) if np.isfinite(q[i, u] + q[i, v])]
        d, r = [a[seen, u] - a[seen, v] for a in (p, q)]
        for i, x, y in zip(seen, d - d.mean(), r - r.mean(), strict=True):
            if abs(y) > 1e-12:
                comparison[i].append(0.5 if abs(x) < 1e-12 else int(x * y < 0))
    ratio, sizes = ts.within(p, q, True)
    assert sizes.tolist() == list(map(len, comparison))
    assert ratio == pytest.approx([sum(v) / len(v) for v in comparison])


def test_news_auc_article_resampling_equals_all_pairs_with_half_ties():
    np, ts = study()
    groups = ["A", "A", "B", "C"]
    sample = ts.Articles(groups, 7)
    h = np.array([0, 0.3, 0.6, 0.8])
    m = np.array([0.3, 0.4, 0.9, 0.8])
    got = sample.auc(h, m)
    for w, val in zip(sample.weight, got, strict=True):
        wt = w[sample.index]
        brute = sum(
            wt[i] * wt[j] * (1 if m[j] > h[i] else 0.5 if m[j] == h[i] else 0)
            for i, j in product(range(4), repeat=2)
        )
        assert val == pytest.approx(brute / wt.sum() ** 2)
    assert sample.estimate([1, 0, np.nan, np.nan])["interval"] is None
    assert sample.estimate([np.nan] * 4)["items"] == 0
    assert sample.apply([0, 0, 1, 1])[0] == 0.5


def test_two_references_share_the_same_machine_scores_but_not_the_fpr():
    np, ts = study()
    cells = dict.fromkeys((*news.HUMAN, *list("abcde")))
    panel = ts.Panel([dict(group=i, outputs=cells) for i in range(3)], draws=10)
    p = np.array([[0.1, 0.9, 0.8, 0.8, 0.9, 0.1, 0.1]] * 3)
    label = np.array([["human", "model", "model", "uncertain", "model", "human", "human"]] * 3)
    out = panel.errors(p, label)
    a, b = [out["reference"][k]["macro"] for k in news.HUMAN]
    assert (a["issued_fpr"]["estimate"], b["issued_fpr"]["estimate"]) == (0, 1)
    assert a["issued_tpr"]["estimate"] == 0.4 and b["model_as_human"]["estimate"] == 0.4
    assert a["auc"]["estimate"] == 0.8 and b["auc"]["estimate"] == 0.1
    assert a["coverage"]["estimate"] == 0.9
    assert b["brier"]["estimate"] == pytest.approx((0.9**2 + (0.2**2 * 2 + 0.1**2 + 0.9**2 * 2) / 5) / 2)
    ratings = np.array([[1, 3, 1, 1, 1, 1, 1], [2, 5, 0, 0, 0, 0, np.nan], [4, 4, 7, 7, 7, 7, 7]], float)
    paired = panel.align(ratings)
    assert paired["items"] == paired["groups"] == 2
    assert paired["model_minus_mean"]["estimate"] == 1
    assert paired["model"]["estimate"] == 4


def test_news_typography_only_removes_adjacent_ascii_spaces():
    study()
    from turingbench.origin.news_space import normalize

    text = " 伦敦  2013 ， 价格  2  元  （  批发 ） 。 \t 店名 A, B  C. ！\u3000"
    edited = " 伦敦  2013，价格  2  元（批发）。\t 店名 A, B  C.！\u3000"
    assert normalize(text) == normalize(edited) == edited
    assert normalize("A  B\n   C\tD  .\u00a0") == "A  B\n   C\tD  .\u00a0"


def test_spacing_drift_preserves_unedited_and_counts_only_full_reversals():
    np, ts = study()
    from turingbench.origin import news_space as spacing

    outputs = dict.fromkeys((*news.HUMAN, spacing.SELECTED[0], "extra"))
    panel = ts.Panel([dict(group=i, outputs=outputs) for i in range(3)], draws=10)
    panel.ratings = {"verified": np.array([[1, 2, 3, 4]] * 3)}
    p = np.array([[0.3, 0.7, 0.1, 0.5]] * 3)
    q = p.copy()
    q[0, 2] = 0.95
    q[1, 3] = 0.8
    before = np.array([["human", "model", "human", "uncertain"]] * 3)
    after = before.copy()
    after[0, 2] = after[1, 3] = "model"
    counts = (p != q).astype(int)
    counts[0, 2] = 3
    with pytest.raises(ValueError, match="without a change"):
        spacing.drift(panel, p, q, before, after, counts * 0)
    obs = spacing.drift(panel, p, q, before, after, counts)
    models = obs["versions"]["all"]
    assert models["opposite"] == 1 and models["changed"] == models["edited"] == 2
    assert models["spaces"] == 4 and models["n"] == 6
    assert models["transitions"]["uncertain_to_model"] == 1
    assert models["absolute"]["estimate"] == pytest.approx(1.15 / 6)
    assert obs["versions"]["selected"]["opposite"] == 1
    assert obs["versions"]["other"]["opposite"] == 0
    for ref in news.HUMAN:
        assert obs["auc"][ref]["selected"]["change"]["estimate"] == pytest.approx(1 / 3)
    assert obs["ranking"]["pairs"] == 3
    with pytest.raises(ValueError, match="Unmatched verdicts"):
        spacing.transitions(before, np.full(before.shape, "unexpected"))


@pytest.mark.parametrize("engine", ["review", "direct"])
def test_wmt_averages_retain_both_human_references_and_count_abstentions(engine):
    from turingbench.origin import transfer_note
    from turingbench.origin.catalog import load_json

    query = transfer_note.study("localization", engine)
    assert "反向排序" in query["warning"]
    observed = query["archives"][-1]
    assert observed["key"] == "wmt21"
    a, b = observed["rows"]
    stats = load_json(news.SUMMARY)["scores"][engine]
    assert a["auc"] > 0.5 > b["auc"]
    systems = set(stats["outcomes"]) - set(news.HUMAN)
    assert len(systems) == 29
    for r, source in zip((a, b), news.HUMAN, strict=True):
        assert r["n"] == 1002 and r["groups"] == 68
        assert r["issued_fpr"] == pytest.approx(stats["outcomes"][source]["model"] / r["n"])
        expected = sum(stats["outcomes"][k]["model"] for k in systems)
        assert r["issued_tpr"] == pytest.approx(expected / (r["n"] * 29))
        assert r["auc"] == pytest.approx(
            sum(v["auc"]["estimate"] for v in stats["reference"][source]["systems"].values()) / 29
        )
    assert all(x["key"] != "wmt21" for x in transfer_note.study("localization", "lora")["archives"])


def test_news_spacing_denominators_and_direction_of_migrations():
    from turingbench.origin.catalog import load_json

    stats = load_json(news.OUT / "spacing.json")
    intro = load_json(news.SUMMARY)
    assert stats["edited"] == 3680 and stats["spaces"] == 12075
    for engine, view in stats["scores"].items():
        group = view["versions"]
        for k, x in group.items():
            assert 0 <= x["opposite"] <= x["changed"] <= x["edited"] <= x["n"]
            assert sum(x["transitions"].values()) == x["n"]
            if k in intro["scores"][engine]["outcomes"]:
                for y, v in intro["scores"][engine]["outcomes"][k].items():
                    assert sum(c for code, c in x["transitions"].items() if code.startswith(y + "_to_")) == v
        for field in ("n", "changed", "opposite", "spaces", "edited"):
            assert group["all"][field] == group["selected"][field] + group["other"][field]
        assert sum(group[k]["edited"] for k in (*news.HUMAN, "all")) == stats["edited"]
    x = stats["scores"]["review"]["versions"]["all"]
    assert (x["edited"], x["changed"], x["opposite"]) == (3670, 1252, 4)
