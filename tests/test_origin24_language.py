"""Scored pairs, observed scripts and routing denominators are distinct."""

import pytest

from turingbench.origin import script_note
from turingbench.origin.catalog import RESULTS, load_json, sha256


def test_per_language_orderings_reconstruct_pooled_rank():
    r = load_json(RESULTS / "languages/by-language.json")
    assert sha256(script_note.SOURCE) == r["context_sha256"]
    assert sum(v["pairs"] for v in r["domains"].values()) == 7335
    totals = {"zh": 0, "en": 0}
    for data in r["domains"].values():
        for k, row in data["profiles"]["review"]["languages"].items():
            totals[k] += row["pairs"]
        for p in data["profiles"].values():
            t = p["order"]
            n = data["pairs"]
            assert sum(v["comparisons"] for v in t["cells"].values()) == n * n
            assert sum(v["twice_points"] for v in t["cells"].values()) / (2 * n * n) == pytest.approx(
                p["primary"]["auc"]
            )
            assert t["equal"] == pytest.approx(
                sum(x["by_pair"]["auc"] for x in p["languages"].values()) / len(p["languages"])
            )
            assert t["matched"] == sum(x["pairs"] ** 2 for x in p["languages"].values())
            for x in p["languages"].values():
                assert x["human_group_alerts"]["groups"] == x["groups"]
                assert x["human_group_alerts"]["flagged_human"] == x["human_flags"]
    assert totals == dict(zh=3327, en=4008)


def test_observed_script_and_route_context_never_reclassifies_text():
    def item(mode, lang="zh", profile="review"):
        return dict(
            domain="personal-essay",
            engine=profile,
            score_band=dict(reader=profile, script=lang, routing=mode),
        )

    known = script_note.context(item("known"))
    assert known["rows"]["human"]["decisions"] == dict(human=4, uncertain=39)
    assert known["rows"]["human"]["groups"] == 9
    assert "20" in known["warning"]
    auto = script_note.context(item("auto"))
    assert "45 份选错" in auto["summary"]
    assert auto["rows"]["human"]["n"] == 48
    assert script_note.context(item("auto", "unknown")) is None
    assert script_note.context(item("known", "en", "passages")) is None
    assert script_note.describe(None, "en", False)["rows"] == {}
    assert "coursework" not in auto and "coursework" not in known
    en_auto = script_note.context(item("auto", "en"))
    assert "误报 37 份" in en_auto["coursework"] and "33 位" in en_auto["coursework"]
    assert en_auto["coursework"] in script_note.lines(en_auto)
    original = item("known", "en")
    fixed = script_note.context(original)
    assert "误报 28 份" in fixed["coursework"] and "26 位" in fixed["coursework"]
    original.update(domain="fiction")
    assert "集中" in script_note.context(original)["warning"]
    assert "coursework" not in script_note.context(original)


def test_cross_language_order_includes_half_points_and_keeps_direction():
    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    from turingbench.origin.language_study import ordering

    z = ordering(np.array([[0.0, 0.0], [0.4, 0.6], [1.0, 0.5]]), np.array(["en", "en", "zh"]))
    assert z["cells"]["en_vs_zh"]["auc"] == 0
    assert z["cells"]["zh_vs_en"]["auc"] == 1
    assert z["cells"]["en_vs_en"]["auc"] == 0.625
    assert z["auc"] == 0.5 and z["equal"] == 0.3125 and z["matched"] == 5 and z["within"] == 0.5
