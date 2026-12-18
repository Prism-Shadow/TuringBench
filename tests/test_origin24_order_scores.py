"""Archived permutations must retain the first observation and budget."""

from turingbench.origin.catalog import RESULTS, load_json


def test_complete_order_coverage():
    ans = load_json(RESULTS / "choice-order.json")
    for model, amount in (("q4", 48), ("phi", 47)):
        row = ans[model]
        typing = row["typing"]
        assert (typing["actions"], typing["questions"]) == (7956, 596)
        assert typing["first"]["new"] == [0, 1326, 0]
        assert typing["first"]["observed"] == [634, 203, 489]
        assert typing["accuracy"]["current"] < typing["simple"]
        audit = row["calculation"]["all"]
        assert audit["same"] == amount and audit["menus"] == 528
        for mode in ("cycle", "literal"):
            t = row["grid"][mode]
            assert sum(v["episodes"] for v in t.values()) == 96
            assert sum(v["decisions"] for v in t.values()) == 11520
            assert t["best"]["group"]["prior"]["interval"][1] < 0
            for e in t.values():
                assert e["map"]["human"]["diff"] == e["group"]["human"]["diff"]
                assert e["map"]["human"]["interval"][1] < 0
